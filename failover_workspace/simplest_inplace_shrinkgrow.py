"""Replace failed NCCL GIN ranks in place on two nodes with eight GPUs each.

Example: All 16 ranks run dispatch/combine, then ranks 4–7 and 12–15 exit.
The survivors shrink their original communicators in place and verify the
active rank mask. Replacements join their original slots as the survivors grow
the same communicators in place. All 16 ranks then verify dispatch/combine again.

The in-place EP kernels need every reserved slot to be active, so there is
no dispatch/combine round while ranks are out.

Grow timing starts after all ranks confirm replacement setup is complete.
It covers in-place admission through membership publication.
"""

import argparse
import os
import subprocess
from time import perf_counter

from validate_nccl_failover import (
    CRASH_EXIT_CODE,
    DEFAULT_FAILED_RANKS,
    HIDDEN,
    MAX_TOKENS,
    TOPK,
    FailoverLauncher,
    FailoverWorker,
    Round,
)


class InplaceWorker(FailoverWorker):
    def _make_buffer(self, namespace, members):
        raise AssertionError("the in-place test must not create a temporary buffer")

    def _make_inplace_buffer(self, namespace, members):
        if self.buffer is not None:
            raise AssertionError(f"rank {self.rank}: cannot create a second buffer")
        from mooncake.mooncake_elastic_buffer import ElasticBuffer

        class TimedElasticBuffer(ElasticBuffer):
            def _check_inplace_status(self, collectives, operation, error):
                super()._check_inplace_status(collectives, operation, error)
                if operation == "inplace-joiner-setup":
                    self._grow_admit_and_publish_started = perf_counter()

            def _grow_nccl_inplace(self, previous, target, *, ep=None):
                super()._grow_nccl_inplace(previous, target, ep=ep)
                self.grow_admit_and_publish_ms = (
                    perf_counter() - self._grow_admit_and_publish_started
                ) * 1000

        return TimedElasticBuffer.create_elastic(
            self.rank,
            len(members),
            self.store,
            store_namespace=namespace,
            store_timeout_secs=self.config.timeout_s,
            num_max_tokens_per_rank=MAX_TOKENS,
            hidden=HIDDEN,
            num_topk=TOPK,
            explicitly_destroy=True,
            num_gpu_timeout_secs=30,
            transport="nccl",
            inplace_membership=True,
            capacity_ranks=self.config.world_size,
            active_members=members,
            previous_members=self.config.survivors if self.is_replacement else (),
        )

    def _check_membership(self, runtime, members):
        expected_mask = [int(rank in members) for rank in self.all_ranks]
        if (
            self.buffer.runtime is not runtime
            or self.buffer.rank_idx != self.rank
            or self.buffer._active_ranks.tolist() != expected_mask
        ):
            raise AssertionError(f"rank {self.rank}: unexpected runtime or slot mask")

    def run(self):
        failed = self.config.failed_ranks
        survivors = self.config.survivors
        namespace = "simplest-inplace"
        if not self.is_replacement:
            self.buffer = self._make_inplace_buffer(namespace, self.all_ranks)
            runtime = self.buffer.runtime
            stale_round = self._run_round(
                self.buffer, self.all_ranks, Round.PRE_FAILURE
            )
            # Fence completed GPU work before any rank exits.
            self.store.set(f"quiesced/{self.rank}", "1")
            self.store.wait(
                [f"quiesced/{rank}" for rank in self.all_ranks], self.timeout
            )
            self._report_pass(Round.PRE_FAILURE, self.all_ranks)
            if self.rank in failed:
                print(f"rank {self.rank}: crashing", flush=True)
                os._exit(CRASH_EXIT_CODE)

            self.store.wait([f"exited/{rank}" for rank in failed], self.timeout)
            started = perf_counter()
            self.buffer.set_membership(survivors)
            self._check_membership(runtime, survivors)
            elapsed_ms = (perf_counter() - started) * 1000
            # Release the supervisors once every survivor has shrunk in place.
            self.store.set(f"{Round.FAILURE.label}/{self.rank}", str(elapsed_ms))

        if self.is_replacement:
            self.buffer = self._make_inplace_buffer(namespace, self.all_ranks)
        else:
            self.buffer.set_membership(self.all_ranks)
            self._check_membership(runtime, self.all_ranks)
            self._check_stale_handle(*stale_round)
        self.store.set(
            f"grow_admit_and_publish_ms/{self.rank}",
            str(self.buffer.grow_admit_and_publish_ms),
        )

        self._run_round(self.buffer, self.all_ranks, Round.AFTER_RECOVERY)
        self.buffer.destroy()
        self._report_pass(Round.AFTER_RECOVERY, self.all_ranks)


def worker(rank, is_replacement, config):
    InplaceWorker(rank, is_replacement, config).run()


class InplaceLauncher(FailoverLauncher):
    def _start(self, rank, is_replacement=False):
        proc = self.ctx.Process(
            target=worker,
            args=(rank, is_replacement, self.config),
            name=f"rank{rank}" + ("-replacement" if is_replacement else ""),
        )
        proc.start()
        self.workers[rank] = (proc, is_replacement)

    def _report_buffer_setup_times(self):
        survivors = self.config.survivors
        replacements = self.config.failed_ranks
        shrink_ms = max(map(float, self.store.multi_get(self.failure_round_keys)))

        def max_grow_admit_and_publish_ms(ranks):
            return max(
                map(
                    float,
                    self.store.multi_get(
                        [f"grow_admit_and_publish_ms/{rank}" for rank in ranks]
                    ),
                )
            )

        survivor_ms = max_grow_admit_and_publish_ms(survivors)
        replacement_ms = max_grow_admit_and_publish_ms(replacements)
        print(f"PASS inplace_shrink survivors={list(survivors)} max_ms={shrink_ms:.3f}")
        print(
            f"PASS inplace_grow restored={list(replacements)} phase=admit_and_publish "
            f"survivor_max_ms={survivor_ms:.3f} replacement_max_ms={replacement_ms:.3f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--node-idx", type=int, default=os.getenv("SLURM_NODEID", "0"))
    parser.add_argument("--master-addr", default=os.getenv("MASTER_ADDR"))
    parser.add_argument("--port", type=int, default=29756)
    parser.add_argument("--timeout-s", type=int, default=900)
    parser.add_argument(
        "--failed-ranks",
        default=os.getenv("FAILED_RANKS", DEFAULT_FAILED_RANKS),
        help="comma-separated slot IDs (default: %(default)s)",
    )
    config = parser.parse_args()
    config.nodes = 2
    config.ranks_per_node = 8
    config.world_size = config.nodes * config.ranks_per_node
    if config.node_idx not in (0, 1):
        parser.error("--node-idx must be 0 or 1")
    if not 1 <= config.port <= 65535 or config.timeout_s <= 0:
        parser.error("port must be in 1..65535 and timeout must be positive")

    try:
        failed = [int(slot) for slot in config.failed_ranks.split(",")]
    except ValueError:
        parser.error("--failed-ranks must be a comma-separated list of integers")
    slots = set(range(config.world_size))
    if len(set(failed)) != len(failed) or not set(failed) < slots:
        parser.error(
            "--failed-ranks must contain distinct slots in 0..15 and leave a survivor"
        )
    config.failed_ranks = tuple(sorted(failed))
    config.survivors = tuple(sorted(slots.difference(failed)))

    if not config.master_addr:
        nodelist = os.getenv("SLURM_JOB_NODELIST")
        if not nodelist:
            parser.error("--master-addr is required outside Slurm")
        hosts = subprocess.check_output(
            ["scontrol", "show", "hostnames", nodelist], text=True
        ).splitlines()
        if len(hosts) != config.nodes:
            parser.error("this example requires exactly two Slurm nodes")
        config.master_addr = hosts[0]

    import torch

    if torch.cuda.device_count() < config.ranks_per_node:
        parser.error("each node needs eight visible CUDA GPUs")

    InplaceLauncher(config).run()


if __name__ == "__main__":
    main()
