"""Replace failed NCCL GIN ranks in place on two nodes with eight GPUs each.

Example: All 16 ranks enter a dispatch, then ranks 7 and 15 exit while the
dispatch is in flight. Survivors read the GPU fault reports and use those
reports to decide which ranks to exclude before shrinking in place.

Survivors also run dispatch/combine after in-place shrink and before grow.

Grow timing starts after all ranks confirm replacement setup is complete.
It covers in-place admission through membership publication.
"""

import argparse
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "failover_workspace"))

from validate_nccl_failover import (
    CRASH_EXIT_CODE,
    EXPERTS_PER_RANK,
    HIDDEN,
    MAX_TOKENS,
    NUM_SMS,
    TOPK,
    FailoverLauncher,
    FailoverWorker,
    Round,
    RoundValidation,
)


class InplaceWorker(FailoverWorker):
    def _detect_from_inflight_dispatch(self, namespace):
        torch = self.torch
        check = RoundValidation(
            self.rank, self.all_ranks, Round.PRE_FAILURE, self.config
        )
        x, topk, weights = check.dispatch_inputs()
        torch.cuda.synchronize()
        ready = [f"{namespace}/dispatch-ready/{rank}" for rank in self.all_ranks]
        self.store.set(ready[self.rank], "1")
        self.store.wait(ready, self.timeout)

        # Delay the failed ranks' dispatch on their compute stream. All ranks
        # enqueue dispatch; the victims exit while the survivor kernels wait.
        if self.rank in self.config.failed_ranks:
            torch.cuda._sleep(20_000_000_000)
        result = self.buffer.dispatch(
            x,
            topk_idx=topk,
            topk_weights=weights,
            num_experts=self.config.world_size * EXPERTS_PER_RANK,
            num_max_tokens_per_rank=MAX_TOKENS,
            expert_alignment=1,
            do_cpu_sync=False,
            num_sms=NUM_SMS,
            async_with_compute_stream=False,
        )
        launched = [f"{namespace}/dispatch-launched/{rank}" for rank in self.all_ranks]
        self.store.set(launched[self.rank], "1")
        self.store.wait(launched, self.timeout)
        if self.rank in self.config.failed_ranks:
            print(f"rank {self.rank}: exiting with dispatch queued", flush=True)
            os._exit(CRASH_EXIT_CODE)

        # Keep the asynchronous dispatch tensors alive until the GPU reports
        # the timeout. Its output is discarded on every survivor.
        torch.cuda.synchronize()
        status = self.buffer.query_fault_status()
        if not status["aborted"]:
            raise AssertionError(f"rank {self.rank}: dispatch did not report a fault")
        print(f"rank {self.rank}: kernel fault report {status}", flush=True)
        self.store.set(f"{namespace}/fault-report/{self.rank}", pickle.dumps(status))

        deadline = time.monotonic() + self.config.timeout_s
        keys = [f"{namespace}/fault-report/{rank}" for rank in self.all_ranks]
        while time.monotonic() < deadline:
            reports = [
                pickle.loads(self.store.get(key))
                for key in keys
                if self.store.check([key])
            ]
            detected = set()
            for report in reports:
                so, su = report["reporter_so"], report["reporter_su"]
                detected.update(
                    so * self.config.ranks_per_node + peer
                    for peer in range(self.config.ranks_per_node)
                    if report["failed_su_mask"] & (1 << peer)
                )
                detected.update(
                    peer * self.config.ranks_per_node + su
                    for peer in range(self.config.nodes)
                    if report["failed_so_mask"] & (1 << peer)
                )
            predicted = set(self.all_ranks) - detected
            if detected and all(self.store.check([keys[rank]]) for rank in predicted):
                break
            time.sleep(0.05)
        else:
            raise TimeoutError(
                f"incomplete kernel failure reports: detected={detected}"
            )
        if detected != set(self.config.failed_ranks):
            raise AssertionError(
                f"kernel detected {sorted(detected)}, injected {self.config.failed_ranks}"
            )
        del result
        return tuple(sorted(predicted))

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
        namespace = "inplace-survivors-poc"
        if not self.is_replacement:
            self.buffer = self._make_inplace_buffer(namespace, self.all_ranks)
            runtime = self.buffer.runtime
            stale_round = self._run_round(
                self.buffer, self.all_ranks, Round.PRE_FAILURE
            )
            self._report_pass(Round.PRE_FAILURE, self.all_ranks)
            survivors = self._detect_from_inflight_dispatch(namespace)
            started = perf_counter()
            decision = self.buffer.consensus_update_mask(
                f"{namespace}/consensus",
                policy="rail",
                gather_window_secs=3,
                timeout_secs=self.config.timeout_s,
            )
            if tuple(decision.alive_members) != survivors:
                raise AssertionError("mask consensus disagrees with the kernel reports")
            self._check_membership(runtime, survivors)
            elapsed_ms = (perf_counter() - started) * 1000
            # Keep stable rank slots and full-capacity expert IDs in this round.
            self._run_round(self.buffer, self.all_ranks, Round.FAILURE)
            self._report_pass(Round.FAILURE, survivors)
            # Only restart replacements after every survivor completes the round.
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
        default=os.getenv("FAILED_RANKS", "7,15"),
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
    survivor_su = {rank % config.ranks_per_node for rank in config.survivors}
    expected = {
        node * config.ranks_per_node + slot
        for node in range(config.nodes)
        for slot in survivor_su
    }
    if set(config.survivors) != expected:
        parser.error("the POC requires the same surviving GPU slots on both nodes")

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
