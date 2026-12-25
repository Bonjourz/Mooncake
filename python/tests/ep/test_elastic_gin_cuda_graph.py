#!/usr/bin/env python3
# Copyright 2026 KVCache.AI
"""Standalone pure Mooncake EP (NCCL GIN/LSA) CUDA Graph capture & replay test.

Decoupled from internal Mooncake implementation details: uses the unified
public ``ElasticBuffer.set_membership()`` API so the underlying membership
mechanism (communicator rebuild in PR #5376/#6013 vs. NCCL in-place
shrink/grow in PR #6032) can evolve without changing the test flow.

Modes:
  --mode rebuild (default, compatible with main / PR #5376 / PR #6013):
      Phase 1: Init 2 ranks [0,1] (capacity=8) -> capture CUDA Graph -> replay
      Phase 2: Grow 2 -> 8 via set_membership() (or prepare/commit with
               --test-overlap) -> recapture 8-rank CUDA Graph -> replay
      Phase 3: (If recover_in_place is available) SIGKILL rank 7 -> timeout
               -> recover_in_place() -> replay the SAME old 8-rank CUDA Graph
               WITHOUT recapture
      Phase 4: Shrink back to 2 ranks [0,1] via set_membership()
               -> recapture 2-rank CUDA Graph -> replay

  --mode inplace (for PR #6032 inplace_membership=True):
      Phase 1: Init all 8 reserved ranks [0..7] with inplace_membership=True
               -> capture CUDA Graph -> replay
      Phase 2: SIGKILL failed rank(s) (default [7]) -> survivors call
               set_membership(survivors) -> verify CUDA Graph replay
               (reusing the old graph by default, or recapture with
               --inplace-recapture)
      Phase 3: Recover failed rank(s) via create_elastic(previous_members=...)
               while survivors call set_membership([0..7]) -> verify 8-rank
               CUDA Graph replay

Usage:
  python test_gin_elastic_cuda_graph.py
  python test_gin_elastic_cuda_graph.py --test-overlap --dot-dir ./dots
  python test_gin_elastic_cuda_graph.py --mode inplace
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from datetime import timedelta
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid


TOKENS = 32
MAX_TOKENS = 128
HIDDEN = 4096
NUM_EXPERTS = 256
NUM_TOPK = 8
NUM_SMS = 24
EXPERT_FACTOR = 2.0


def _detect_nccl_version() -> int | None:
    candidates = []
    nccl_home = os.environ.get("NCCL_HOME") or os.environ.get("NCCL_ROOT")
    if nccl_home:
        candidates.append(os.path.join(nccl_home, "lib", "libnccl.so.2"))
        candidates.append(os.path.join(nccl_home, "lib64", "libnccl.so.2"))
    candidates.append("libnccl.so.2")
    for lib_path in candidates:
        try:
            lib = ctypes.CDLL(lib_path)
            ver = ctypes.c_int()
            if lib.ncclGetVersion(ctypes.byref(ver)) == 0:
                return int(ver.value)
        except OSError:
            continue
    return None


def _parse_graph_dot(dot_path: Path) -> dict:
    text = dot_path.read_text(encoding="utf-8", errors="replace")
    node_ids = re.findall(r'^"(graph_\d+_node_\d+)"\[', text, flags=re.MULTILINE)
    ep_kernels = re.findall(r"(mooncake_ep_jit_[a-zA-Z0-9_]+)", text)
    has_dispatch = any("dispatch" in k for k in ep_kernels)
    has_combine = any("combine" in k for k in ep_kernels)
    return {
        "total_nodes": len(node_ids),
        "ep_kernel_nodes": len(ep_kernels),
        "has_dispatch": has_dispatch,
        "has_combine": has_combine,
        "sample_ep_kernels": ep_kernels,
    }


def run_worker(args: argparse.Namespace) -> int:
    import torch
    import torch.distributed as dist
    from mooncake.mooncake_elastic_buffer import ElasticBuffer

    nccl_ver = _detect_nccl_version()
    expected_nccl = int(os.environ.get("EXPECTED_NCCL_VERSION", "23102"))
    if nccl_ver is not None and nccl_ver < expected_nccl:
        raise RuntimeError(
            f"NCCL runtime {nccl_ver} < required {expected_nccl} for NCCL GIN"
        )

    device_idx = args.rank % 8
    torch.cuda.set_device(device_idx)

    store = dist.TCPStore(
        args.host,
        args.port,
        world_size=None,
        is_master=False,
        wait_for_workers=False,
        timeout=timedelta(seconds=args.store_timeout),
    )

    def key(name: str) -> str:
        return f"cg/{args.ident}/{name}"

    def publish(name: str, payload: dict) -> None:
        store.set(key(name), json.dumps(payload).encode())

    def wait_key(full_key: str) -> None:
        deadline = time.monotonic() + args.store_timeout
        while not store.check([full_key]):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"rank {args.rank}: timeout waiting for {full_key}")
            time.sleep(0.02)

    buf: ElasticBuffer | None = None
    members: list[int] = []
    inplace_mode = False
    pool = ThreadPoolExecutor(max_workers=1)
    prepare_future = None
    prepared = None
    captured: dict | None = None
    dot_dir = Path(args.dot_dir)
    dot_dir.mkdir(parents=True, exist_ok=True)

    create_params = inspect.signature(ElasticBuffer.create_elastic).parameters
    set_membership_params = inspect.signature(ElasticBuffer.set_membership).parameters

    def check_not_faulted(context: str) -> None:
        query = getattr(buf, "query_fault_status", None)
        if query is not None:
            fault = query()
            if fault.get("aborted"):
                raise AssertionError(
                    f"rank {args.rank}: faulted during {context}: {fault}"
                )

    def active_logical_ranks(
        so_mask: int | None, su_mask: int | None, active_members: list[int] | None
    ) -> list[int]:
        if active_members is not None:
            if inplace_mode:
                return sorted(int(r) for r in active_members)
            return [members.index(int(r)) for r in active_members]
        _, num_su = buf.get_logical_domain_size()
        return [
            r
            for r in range(buf.num_ranks)
            if (so_mask & (1 << (r // num_su))) and (su_mask & (1 << (r % num_su)))
        ]

    def make_round_inputs(
        so_mask: int | None,
        su_mask: int | None,
        active_members: list[int] | None,
        round_id: int,
    ):
        logical = int(buf.rank_idx)
        active = active_logical_ranks(so_mask, su_mask, active_members)
        if logical not in active:
            raise AssertionError(
                f"rank {args.rank} (logical {logical}) is not in active {active}"
            )
        experts_per_rank = NUM_EXPERTS // buf.num_ranks
        base = torch.arange(TOKENS, device="cuda", dtype=torch.float32)
        h = (torch.arange(HIDDEN, device="cuda", dtype=torch.float32) % 4) * 0.25
        x = (
            (logical * 8.0 + round_id * 0.5 + (base[:, None] % 8) * 0.25 + h[None, :])
            .to(torch.bfloat16)
            .contiguous()
        )
        pos = active.index(logical)
        dst_indices = [active[(pos + k) % len(active)] for k in range(NUM_TOPK)]
        topk = (
            torch.tensor(
                [
                    dst * experts_per_rank + (k % experts_per_rank)
                    for k, dst in enumerate(dst_indices)
                ],
                device="cuda",
                dtype=torch.int64,
            )
            .view(1, NUM_TOPK)
            .repeat(TOKENS, 1)
            .contiguous()
        )
        weights = torch.ones((TOKENS, NUM_TOPK), device="cuda", dtype=torch.float32)
        sources = []
        for s_pos, src in enumerate(active):
            src_dsts = {active[(s_pos + k) % len(active)] for k in range(NUM_TOPK)}
            if logical in src_dsts:
                sources.append(src)
        return x, topk, weights, sources, len(set(dst_indices))

    def expected_recv_values(src: torch.Tensor, tok: torch.Tensor, round_id: int):
        h = (torch.arange(HIDDEN, device="cuda", dtype=torch.float32) % 4) * 0.25
        return (
            (
                src[:, None].float() * 8.0
                + round_id * 0.5
                + (tok[:, None] % 8).float() * 0.25
                + h[None, :]
            )
            .to(torch.bfloat16)
            .contiguous()
        )

    def capture_graph(
        so_mask: int | None,
        su_mask: int | None,
        active_members: list[int] | None,
        tag: str,
    ) -> dict:
        nonlocal captured
        captured = None
        torch.cuda.synchronize()

        static_x, static_topk, static_weights, _, _ = make_round_inputs(
            so_mask, su_mask, active_members, round_id=0
        )
        cap_stream = torch.cuda.Stream()
        cap_stream.wait_stream(torch.cuda.current_stream())

        # Warmup on the capture stream to finish JIT compilation & allocator warmup.
        with torch.cuda.stream(cap_stream):
            for w in range(2):
                wx, wt, ww, _, _ = make_round_inputs(
                    so_mask, su_mask, active_members, round_id=100 + w
                )
                static_x.copy_(wx)
                static_topk.copy_(wt)
                static_weights.copy_(ww)
                recv_x, _, recv_w, h, _ = buf.dispatch(
                    static_x,
                    topk_idx=static_topk,
                    topk_weights=static_weights,
                    num_experts=NUM_EXPERTS,
                    num_max_tokens_per_rank=MAX_TOKENS,
                    expert_alignment=1,
                    do_cpu_sync=False,
                    num_sms=NUM_SMS,
                    async_with_compute_stream=False,
                )
                if h is None:
                    raise AssertionError(
                        f"rank {args.rank}: warmup dispatch returned handle=None"
                    )
                expert_out = (recv_x.float() * EXPERT_FACTOR).to(torch.bfloat16)
                buf.combine(
                    expert_out,
                    h,
                    topk_weights=recv_w,
                    num_sms=NUM_SMS,
                    async_with_compute_stream=False,
                )
        torch.cuda.current_stream().wait_stream(cap_stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        graph.enable_debug_mode()
        was_capturing = False
        with torch.cuda.graph(graph, stream=cap_stream):
            was_capturing = bool(torch.cuda.is_current_stream_capturing())
            if not was_capturing:
                raise AssertionError(
                    f"rank {args.rank}: stream is not capturing inside torch.cuda.graph"
                )
            recv_x, _, recv_w, handle, _ = buf.dispatch(
                static_x,
                topk_idx=static_topk,
                topk_weights=static_weights,
                num_experts=NUM_EXPERTS,
                num_max_tokens_per_rank=MAX_TOKENS,
                expert_alignment=1,
                do_cpu_sync=False,
                num_sms=NUM_SMS,
                async_with_compute_stream=False,
            )
            if handle is None:
                raise AssertionError(
                    f"rank {args.rank}: dispatch returned handle=None during capture"
                )
            expert_out = (recv_x.float() * EXPERT_FACTOR).to(torch.bfloat16)
            static_out, _, _ = buf.combine(
                expert_out,
                handle,
                topk_weights=recv_w,
                num_sms=NUM_SMS,
                async_with_compute_stream=False,
            )
        torch.cuda.synchronize()

        dot_path = dot_dir / f"{tag}-rank{args.rank}.dot"
        graph.debug_dump(str(dot_path))
        dot_info = _parse_graph_dot(dot_path)
        if (
            dot_info["total_nodes"] == 0
            or not dot_info["has_dispatch"]
            or not dot_info["has_combine"]
        ):
            raise AssertionError(
                f"rank {args.rank}: captured graph missing EP kernels: {dot_info}"
            )

        captured = {
            "graph": graph,
            "graph_id": id(graph),
            "tag": tag,
            "static_x": static_x,
            "static_topk": static_topk,
            "static_weights": static_weights,
            "recv_x": recv_x,
            "static_out": static_out,
            "handle": handle,
        }
        return {
            "captured": True,
            "was_capturing": was_capturing,
            "graph_id": id(graph),
            **dot_info,
        }

    def replay_and_verify(
        so_mask: int | None,
        su_mask: int | None,
        active_members: list[int] | None,
        rounds: int,
        round_offset: int = 1,
        overlap: bool = False,
    ) -> dict:
        if captured is None:
            raise RuntimeError(f"rank {args.rank}: no captured graph available")
        graph = captured["graph"]
        static_x = captured["static_x"]
        static_topk = captured["static_topk"]
        static_weights = captured["static_weights"]
        recv_x = captured["recv_x"]
        static_out = captured["static_out"]
        handle = captured["handle"]

        max_err = 0.0
        prev_out_fingerprint = None
        for i in range(rounds):
            if overlap and (prepare_future is None or prepare_future.done()):
                raise AssertionError(
                    f"rank {args.rank}: prepare_membership not running before replay round {i}"
                )
            round_id = round_offset + i
            new_x, new_topk, new_w, sources, unique_dst_count = make_round_inputs(
                so_mask, su_mask, active_members, round_id=round_id
            )
            static_x.copy_(new_x)
            static_topk.copy_(new_topk)
            static_weights.copy_(new_w)
            static_out.zero_()

            # Pure CUDA Graph replay — zero Python buf.dispatch() or buf.combine() calls!
            graph.replay()
            torch.cuda.synchronize()
            check_not_faulted(f"graph replay round {round_id}")

            expected_count = len(sources) * TOKENS
            actual_count = int(handle.psum_num_recv_tokens_per_scaleup_rank[-1].item())
            if actual_count != expected_count:
                raise AssertionError(
                    f"rank {args.rank}: replay round {round_id} recv count {actual_count} != {expected_count}"
                )
            meta = handle.recv_src_metadata[:actual_count, 0].long()
            expected_ids = torch.tensor(
                [s * MAX_TOKENS + t for s in sources for t in range(TOKENS)],
                device="cuda",
                dtype=torch.long,
            )
            if not torch.equal(torch.sort(meta).values, expected_ids):
                raise AssertionError(
                    f"rank {args.rank}: replay round {round_id} recv source/token mismatch"
                )
            src = torch.div(meta, MAX_TOKENS, rounding_mode="floor")
            tok = meta % MAX_TOKENS
            exp_recv = expected_recv_values(src, tok, round_id)
            if not torch.equal(recv_x[:actual_count], exp_recv):
                diff = (
                    (recv_x[:actual_count].float() - exp_recv.float())
                    .abs()
                    .max()
                    .item()
                )
                raise AssertionError(
                    f"rank {args.rank}: replay round {round_id} dispatch payload mismatch, max_diff={diff}"
                )
            exp_out = (new_x.float() * EXPERT_FACTOR * unique_dst_count).to(
                torch.bfloat16
            )
            diff = (static_out.float() - exp_out.float()).abs().max().item()
            max_err = max(max_err, diff)
            if not torch.equal(static_out, exp_out):
                raise AssertionError(
                    f"rank {args.rank}: replay round {round_id} combine mismatch, max_diff={diff}"
                )
            cur_fingerprint = float(static_out[0, 0].item())
            if (
                prev_out_fingerprint is not None
                and cur_fingerprint == prev_out_fingerprint
            ):
                raise AssertionError(
                    f"rank {args.rank}: replay round {round_id} output did not change across distinct inputs"
                )
            prev_out_fingerprint = cur_fingerprint
            if overlap and (prepare_future is None or prepare_future.done()):
                raise AssertionError(
                    f"rank {args.rank}: prepare_membership finished during replay round {i}"
                )
        return {
            "replayed_rounds": rounds,
            "graph_id": captured["graph_id"],
            "graph_tag": captured["tag"],
            "max_abs_err": max_err,
            "recv_tokens_per_round": len(sources) * TOKENS,
        }

    def call_prepare(target, namespace):
        with torch.cuda.device(device_idx):
            return buf.prepare_membership(target, namespace)

    def execute(cmd: dict) -> dict:
        nonlocal buf, members, inplace_mode, prepare_future, prepared, captured
        op = cmd["op"]
        if op == "init":
            members = list(cmd["members"])
            inplace_mode = bool(cmd.get("inplace_membership", False))
            kwargs = dict(
                store_namespace=cmd["namespace"],
                capacity_ranks=cmd["capacity"],
                active_members=members,
                previous_members=cmd.get("previous", []),
                num_max_tokens_per_rank=MAX_TOKENS,
                hidden=HIDDEN,
                num_topk=NUM_TOPK,
                use_fp8_dispatch=False,
                allow_hybrid_mode=True,
                num_cpu_timeout_secs=args.store_timeout,
                num_gpu_timeout_secs=args.gpu_timeout,
                explicitly_destroy=True,
                transport="nccl",
                store_timeout_secs=args.store_timeout,
            )
            if inplace_mode:
                if "inplace_membership" not in create_params:
                    raise RuntimeError(
                        "Current Mooncake build does not support inplace_membership=True (PR #6032)"
                    )
                kwargs["inplace_membership"] = True
            buf = ElasticBuffer.create_elastic(args.rank, len(members), store, **kwargs)
            if buf.transport != "nccl":
                raise AssertionError(f"expected nccl transport, got {buf.transport}")
            return {
                "topology": buf.get_logical_domain_size(),
                "members": members,
                "rank_idx": buf.rank_idx,
                "num_ranks": buf.num_ranks,
                "has_recover_in_place": hasattr(buf, "recover_in_place"),
                "has_plan_recovery_options": hasattr(buf, "plan_recovery_options"),
            }

        if op == "capture":
            return capture_graph(
                cmd.get("so"), cmd.get("su"), cmd.get("active_members"), cmd["tag"]
            )

        if op == "replay":
            return replay_and_verify(
                cmd.get("so"),
                cmd.get("su"),
                cmd.get("active_members"),
                cmd["rounds"],
                round_offset=cmd.get("round_offset", 1),
                overlap=cmd.get("overlap", False),
            )

        if op == "set_membership":
            if cmd.get("drop_graph", True):
                captured = None
            torch.cuda.synchronize()
            target = list(cmd["target"])
            ns = cmd.get("namespace", "")
            kwargs = {}
            if (
                "alive" in cmd
                and "allow_faulted_old" in set_membership_params
                and "alive_old_members" in set_membership_params
            ):
                kwargs["allow_faulted_old"] = True
                kwargs["alive_old_members"] = cmd["alive"]
            if ns:
                buf.set_membership(target, ns, **kwargs)
            else:
                buf.set_membership(target, **kwargs)
            members = target
            return {
                "members": members,
                "kept_graph_id": None if captured is None else captured["graph_id"],
            }

        if op == "prepare":
            prepare_future = pool.submit(call_prepare, cmd["target"], cmd["namespace"])
            # Give the background thread a brief moment to enter prepare_membership.
            time.sleep(0.1)
            if prepare_future.done():
                prepare_future.result()
                raise RuntimeError("prepare_membership returned unexpectedly early")
            return {"pending": True}

        if op == "prepared":
            prepared = prepare_future.result(timeout=args.store_timeout)
            return {"prepared": True}

        if op == "commit":
            captured = None
            torch.cuda.synchronize()
            buf.commit_membership(prepared)
            members = list(cmd["target"])
            prepared = None
            return {"members": members}

        if op == "fault_replay":
            if captured is None:
                raise RuntimeError("fault_replay requires a captured graph")
            captured["graph"].replay()
            torch.cuda.synchronize()
            query = getattr(buf, "query_fault_status", None)
            fault = query() if query is not None else {"aborted": True}
            if not fault.get("aborted"):
                raise AssertionError(
                    f"rank {args.rank}: expected aborted=True after peer kill, got {fault}"
                )
            return {"fault": fault, "graph_id": captured["graph_id"]}

        if op == "recover_in_place":
            alive = list(cmd["alive"])
            if hasattr(buf, "plan_recovery_options"):
                options = buf.plan_recovery_options(alive)
                if not options:
                    raise AssertionError(
                        f"rank {args.rank}: plan_recovery_options({alive}) returned empty"
                    )
                chosen = options[0]
                policy = chosen.policy
                so_mask = chosen.active_scaleout_mask
                su_mask = chosen.active_scaleup_mask
            else:
                policy = "rail"
                so_mask = 0b1
                su_mask = sum(1 << members.index(r) for r in alive)
            state = buf.recover_in_place(so_mask, su_mask, cmd["namespace"], alive)
            return {
                "policy": policy,
                "active_scaleout_mask": so_mask,
                "active_scaleup_mask": su_mask,
                "state": state,
                "kept_graph_id": None if captured is None else captured["graph_id"],
            }

        if op == "exit":
            captured = None
            if buf is not None:
                (
                    buf.abort_and_destroy
                    if hasattr(buf, "abort_and_destroy")
                    else buf.destroy
                )()
                buf = None
            return {"exited": True}

        raise ValueError(f"unknown op: {op}")

    publish(
        "online",
        {
            "rank": args.rank,
            "pid": os.getpid(),
            "nccl": nccl_ver,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "supports_inplace_membership": "inplace_membership" in create_params,
        },
    )
    seq = 0
    try:
        while True:
            seq += 1
            cmd_key = key(f"cmd/{seq}")
            wait_key(cmd_key)
            cmd = json.loads(store.get(cmd_key))
            try:
                res = execute(cmd)
                publish(f"ack/{seq}", {"ok": True, "result": res})
            except BaseException as exc:
                publish(
                    f"ack/{seq}",
                    {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                )
                return 1
            if cmd["op"] == "exit":
                return 0
    finally:
        pool.shutdown(wait=False)


class Controller:
    def __init__(self, args: argparse.Namespace, dot_dir: str):
        import torch.distributed as dist

        self.args = args
        self.dot_dir = dot_dir
        self.run_id = "gin-cg-" + uuid.uuid4().hex[:12]
        self.store = dist.TCPStore(
            "127.0.0.1",
            0,
            world_size=None,
            is_master=True,
            wait_for_workers=False,
            timeout=timedelta(seconds=args.phase_timeout),
        )
        self.port = self.store.port
        self.agents: dict[int, dict] = {}
        self.generations: dict[int, int] = {}
        self.phase = 0
        self.deadline = time.monotonic() + args.watchdog
        print(
            f"[SETUP] mode={args.mode} run_id={self.run_id} "
            f"tcpstore=127.0.0.1:{self.port} dot_dir={self.dot_dir}",
            flush=True,
        )

    def ns(self, label: str) -> str:
        self.phase += 1
        return f"{self.run_id}/{self.phase}-{label}"

    def _check_deadline(self, deadline: float) -> None:
        if time.monotonic() > min(deadline, self.deadline):
            raise TimeoutError("watchdog or phase timeout expired")

    def spawn(self, ranks: list[int]) -> None:
        script = str(Path(__file__).resolve())
        for rank in ranks:
            gen = self.generations.get(rank, 0) + 1
            self.generations[rank] = gen
            ident = f"{self.run_id}-r{rank}-g{gen}"
            cmd = [
                sys.executable,
                "-u",
                script,
                "--worker",
                "--rank",
                str(rank),
                "--ident",
                ident,
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--store-timeout",
                str(self.args.phase_timeout),
                "--gpu-timeout",
                str(self.args.gpu_timeout),
                "--dot-dir",
                self.dot_dir,
            ]
            proc = subprocess.Popen(cmd, start_new_session=True)
            self.agents[rank] = {
                "proc": proc,
                "ident": ident,
                "seq": 0,
                "killed": False,
            }

        deadline = time.monotonic() + self.args.phase_timeout
        pending = set(ranks)
        while pending:
            self._check_deadline(deadline)
            for rank in list(pending):
                agent = self.agents[rank]
                k = f"cg/{agent['ident']}/online"
                if self.store.check([k]):
                    info = json.loads(self.store.get(k))
                    if rank == ranks[0]:
                        print(
                            f"[ONLINE] sample rank={rank} pid={info['pid']} "
                            f"nccl={info['nccl']} torch={info['torch']} "
                            f"cuda={info['cuda']} inplace_api={info['supports_inplace_membership']}",
                            flush=True,
                        )
                    pending.remove(rank)
                elif agent["proc"].poll() is not None:
                    raise RuntimeError(
                        f"rank {rank} exited before online: rc={agent['proc'].returncode}"
                    )
            time.sleep(0.05)

    def send(self, ranks: list[int], op: str, **kwargs) -> list[tuple[int, str, int]]:
        tickets = []
        for rank in ranks:
            agent = self.agents[rank]
            if agent["proc"].poll() is not None:
                raise RuntimeError(f"rank {rank} is not running")
            agent["seq"] += 1
            seq = agent["seq"]
            self.store.set(
                f"cg/{agent['ident']}/cmd/{seq}",
                json.dumps({"op": op, **kwargs}).encode(),
            )
            tickets.append((rank, agent["ident"], seq))
        return tickets

    def wait(self, tickets: list[tuple[int, str, int]]) -> dict[int, dict]:
        deadline = time.monotonic() + self.args.phase_timeout
        pending = set(tickets)
        out: dict[int, dict] = {}
        while pending:
            self._check_deadline(deadline)
            for rank, ident, seq in list(pending):
                k = f"cg/{ident}/ack/{seq}"
                if self.store.check([k]):
                    msg = json.loads(self.store.get(k))
                    if not msg["ok"]:
                        raise RuntimeError(f"rank {rank} failed: {msg['error']}")
                    out[rank] = msg["result"]
                    pending.remove((rank, ident, seq))
                elif self.agents[rank]["proc"].poll() is not None:
                    raise RuntimeError(
                        f"rank {rank} exited unexpectedly: rc={self.agents[rank]['proc'].returncode}"
                    )
            time.sleep(0.05)
        return out

    def command(self, ranks: list[int], op: str, **kwargs) -> dict[int, dict]:
        return self.wait(self.send(ranks, op, **kwargs))

    def kill_ranks(self, ranks: list[int]) -> None:
        for rank in ranks:
            agent = self.agents[rank]
            agent["killed"] = True
            os.killpg(agent["proc"].pid, signal.SIGKILL)
            agent["proc"].wait(timeout=10)
            print(f"[FAULT] SIGKILL rank={rank} pid={agent['proc'].pid}", flush=True)

    def cleanup(self) -> None:
        alive_ranks = [
            r
            for r, a in self.agents.items()
            if not a["killed"] and a["proc"].poll() is None
        ]
        if alive_ranks:
            try:
                self.command(alive_ranks, "exit")
            except Exception:
                pass
        for rank, agent in self.agents.items():
            proc = agent["proc"]
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=10)

    def run_rebuild_flow(self) -> None:
        rounds = self.args.rounds

        # Phase 1: Initial 2-rank ElasticBuffer (capacity=8) -> capture -> replay.
        init2 = [0, 1]
        self.spawn(init2)
        init_res = self.command(
            init2, "init", members=init2, capacity=8, namespace=self.ns("init2")
        )
        has_recover = bool(init_res[0]["has_recover_in_place"])
        cap2 = self.command(init2, "capture", so=0b1, su=0b11, tag="phase1_2ranks")
        rep2 = self.command(
            init2, "replay", so=0b1, su=0b11, rounds=rounds, round_offset=10
        )
        print(
            f"[PHASE 1 PASS] 2-rank capture & replay: "
            f"r0_nodes={cap2[0]['total_nodes']} r0_ep_kernels={cap2[0]['ep_kernel_nodes']} "
            f"kernels={cap2[0]['sample_ep_kernels']} r0_replay={rep2[0]}",
            flush=True,
        )

        # Phase 2: Scale-out 2 -> 8 via unified set_membership() (or optional
        # overlapped prepare_membership + commit_membership).
        full8 = list(range(8))
        joiners = [2, 3, 4, 5, 6, 7]
        grow_ns = self.ns("grow2to8")
        if self.args.test_overlap:
            self.command(init2, "prepare", target=full8, namespace=grow_ns)
            overlap_rep = self.command(
                init2,
                "replay",
                so=0b1,
                su=0b11,
                rounds=rounds,
                round_offset=30,
                overlap=True,
            )
            print(
                f"[PHASE 2a PASS] 2-rank CUDA Graph replay overlapped with prepare_membership: "
                f"r0_overlap_replay={overlap_rep[0]}",
                flush=True,
            )
            self.spawn(joiners)
            join_tickets = self.send(
                joiners,
                "init",
                members=full8,
                capacity=8,
                previous=init2,
                namespace=grow_ns,
            )
            self.command(init2, "prepared")
            self.command(init2, "commit", target=full8)
            self.wait(join_tickets)
        else:
            self.spawn(joiners)
            old_tickets = self.send(
                init2, "set_membership", target=full8, namespace=grow_ns
            )
            join_tickets = self.send(
                joiners,
                "init",
                members=full8,
                capacity=8,
                previous=init2,
                namespace=grow_ns,
            )
            self.wait(old_tickets + join_tickets)

        cap8 = self.command(
            full8, "capture", so=0b1, su=0b1111_1111, tag="phase2_8ranks"
        )
        rep8 = self.command(
            full8, "replay", so=0b1, su=0b1111_1111, rounds=rounds, round_offset=50
        )
        print(
            f"[PHASE 2 PASS] Scale-out 2->8 ({'overlap prepare/commit' if self.args.test_overlap else 'set_membership'}) "
            f"capture & replay: r0_nodes={cap8[0]['total_nodes']} "
            f"r0_ep_kernels={cap8[0]['ep_kernel_nodes']} r2_ep_kernels={cap8[2]['ep_kernel_nodes']} "
            f"r0_replay={rep8[0]}",
            flush=True,
        )

        # Phase 3: Optional in-place fault recovery without recapturing the graph.
        if has_recover:
            alive_ranks = [0, 1, 2, 3, 4, 5, 6]
            old_graph_ids = {r: cap8[r]["graph_id"] for r in alive_ranks}
            self.kill_ranks([7])
            self.command(alive_ranks, "fault_replay")
            rec_res = self.command(
                alive_ranks,
                "recover_in_place",
                alive=alive_ranks,
                namespace=self.ns("recover7"),
            )
            so_mask = rec_res[0]["active_scaleout_mask"]
            su_mask = rec_res[0]["active_scaleup_mask"]
            rep7 = self.command(
                alive_ranks,
                "replay",
                so=so_mask,
                su=su_mask,
                rounds=rounds,
                round_offset=70,
            )
            for r in alive_ranks:
                if rep7[r]["graph_id"] != old_graph_ids[r]:
                    raise AssertionError(f"rank {r}: graph_id changed unexpectedly!")
            print(
                f"[PHASE 3 PASS] Fault + recover_in_place + SAME CUDA Graph replay (NO recapture!): "
                f"policy={rec_res[0]['policy']} masks=({bin(so_mask)},{bin(su_mask)}) "
                f"r0_replay={rep7[0]}",
                flush=True,
            )
            shrink_kwargs = {"alive": alive_ranks}
        else:
            alive_ranks = full8
            shrink_kwargs = {}
            print(
                "[PHASE 3 SKIP] recover_in_place() not present in this Mooncake build",
                flush=True,
            )

        # Phase 4: Scale-in back to 2 ranks [0,1] via unified set_membership().
        shrink2 = [0, 1]
        leavers = [r for r in alive_ranks if r not in shrink2]
        self.command(
            alive_ranks,
            "set_membership",
            target=shrink2,
            namespace=self.ns("shrink_to_2"),
            **shrink_kwargs,
        )
        self.command(leavers, "exit")
        for r in leavers:
            self.agents[r]["proc"].wait(timeout=15)
            self.agents[r]["killed"] = True

        cap2_after = self.command(
            shrink2, "capture", so=0b1, su=0b11, tag="phase4_2ranks_after_shrink"
        )
        rep2_after = self.command(
            shrink2, "replay", so=0b1, su=0b11, rounds=rounds, round_offset=90
        )
        print(
            f"[PHASE 4 PASS] Scale-in {len(alive_ranks)}->2 (set_membership) capture & replay: "
            f"r0_nodes={cap2_after[0]['total_nodes']} r0_ep_kernels={cap2_after[0]['ep_kernel_nodes']} "
            f"r0_replay={rep2_after[0]}",
            flush=True,
        )
        print("ALL_CUDA_GRAPH_ELASTIC_GIN_PHASES=PASS", flush=True)

    def run_inplace_flow(self) -> None:
        """PR #6032 flow: 8-rank full init -> shrink failed ranks -> grow back."""
        rounds = self.args.rounds
        all8 = list(range(8))
        drop_ranks = sorted(
            int(r) for r in self.args.inplace_drop_ranks.split(",") if r.strip()
        )
        survivors = [r for r in all8 if r not in drop_ranks]
        if not drop_ranks or not survivors or any(r < 0 or r >= 8 for r in drop_ranks):
            raise ValueError(
                f"invalid --inplace-drop-ranks: {self.args.inplace_drop_ranks!r}"
            )

        shared_ns = self.ns("inplace")
        self.spawn(all8)
        self.command(
            all8,
            "init",
            members=all8,
            capacity=8,
            namespace=shared_ns,
            inplace_membership=True,
        )
        cap8 = self.command(
            all8, "capture", active_members=all8, tag="inplace_phase1_8ranks"
        )
        rep8 = self.command(
            all8, "replay", active_members=all8, rounds=rounds, round_offset=10
        )
        print(
            f"[INPLACE PHASE 1 PASS] 8-rank capture & replay: "
            f"r0_nodes={cap8[0]['total_nodes']} r0_ep_kernels={cap8[0]['ep_kernel_nodes']} "
            f"r0_replay={rep8[0]}",
            flush=True,
        )

        # Phase 2: Kill failed ranks -> survivors call set_membership(survivors).
        old_graph_ids = {r: cap8[r]["graph_id"] for r in survivors}
        self.kill_ranks(drop_ranks)
        self.command(
            survivors,
            "set_membership",
            target=survivors,
            drop_graph=self.args.inplace_recapture,
        )
        if self.args.inplace_recapture:
            self.command(
                survivors,
                "capture",
                active_members=survivors,
                tag="inplace_phase2_shrunk",
            )
        rep_shrunk = self.command(
            survivors,
            "replay",
            active_members=survivors,
            rounds=rounds,
            round_offset=30,
        )
        if not self.args.inplace_recapture:
            for r in survivors:
                if rep_shrunk[r]["graph_id"] != old_graph_ids[r]:
                    raise AssertionError(f"rank {r}: graph_id changed unexpectedly!")
        print(
            f"[INPLACE PHASE 2 PASS] Shrink 8->{len(survivors)} via set_membership "
            f"({'recaptured' if self.args.inplace_recapture else 'SAME old CUDA Graph replay'}): "
            f"r0_replay={rep_shrunk[survivors[0]]}",
            flush=True,
        )

        # Phase 3: Grow recovered ranks back via set_membership(all8) + create_elastic().
        self.spawn(drop_ranks)
        surv_tickets = self.send(
            survivors,
            "set_membership",
            target=all8,
            drop_graph=self.args.inplace_recapture,
        )
        join_tickets = self.send(
            drop_ranks,
            "init",
            members=all8,
            capacity=8,
            previous=survivors,
            namespace=shared_ns,
            inplace_membership=True,
        )
        self.wait(surv_tickets + join_tickets)

        to_capture = all8 if self.args.inplace_recapture else drop_ranks
        cap_join = self.command(
            to_capture,
            "capture",
            active_members=all8,
            tag="inplace_phase3_grown",
        )
        rep_grown = self.command(
            all8, "replay", active_members=all8, rounds=rounds, round_offset=50
        )
        print(
            f"[INPLACE PHASE 3 PASS] Grow {len(survivors)}->8 via set_membership: "
            f"rejoined_ep_kernels={cap_join[drop_ranks[0]]['ep_kernel_nodes']} "
            f"r0_replay={rep_grown[survivors[0]]}",
            flush=True,
        )
        print("ALL_CUDA_GRAPH_ELASTIC_GIN_PHASES=PASS", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Standalone Mooncake EP (NCCL GIN) CUDA Graph capture & elastic scaling test."
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--ident", default="", help=argparse.SUPPRESS)
    parser.add_argument("--host", default="127.0.0.1", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument(
        "--store-timeout", type=int, default=180, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--mode",
        choices=("rebuild", "inplace"),
        default="rebuild",
        help="rebuild: set_membership rebuild flow (PR #5376/#6013); inplace: PR #6032 inplace_membership=True",
    )
    parser.add_argument(
        "--test-overlap",
        action="store_true",
        help="(rebuild mode) also test foreground CUDA Graph replay overlapped with prepare_membership()",
    )
    parser.add_argument(
        "--inplace-drop-ranks",
        default="7",
        help="(inplace mode) comma-separated rank IDs to kill and recover (default: 7)",
    )
    parser.add_argument(
        "--inplace-recapture",
        action="store_true",
        help="(inplace mode) recapture survivor graphs after shrink/grow instead of reusing the old graph",
    )
    parser.add_argument("--rounds", type=int, default=5, help="Replay rounds per phase")
    parser.add_argument("--phase-timeout", type=int, default=180)
    parser.add_argument("--gpu-timeout", type=int, default=6)
    parser.add_argument("--watchdog", type=int, default=420)
    parser.add_argument(
        "--dot-dir",
        default="",
        help="Optional directory to keep CUDA Graph DOT dumps (uses a temp dir if omitted)",
    )
    args = parser.parse_args()

    if args.worker:
        return run_worker(args)

    temp_dot_dir = None
    dot_dir = args.dot_dir
    if not dot_dir:
        temp_dot_dir = tempfile.mkdtemp(prefix="mooncake-ep-cuda-graph-dots-")
        dot_dir = temp_dot_dir

    ctrl = Controller(args, dot_dir)
    try:
        if args.mode == "inplace":
            ctrl.run_inplace_flow()
        else:
            ctrl.run_rebuild_flow()
        return 0
    finally:
        ctrl.cleanup()
        if temp_dot_dir is not None:
            shutil.rmtree(temp_dot_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
