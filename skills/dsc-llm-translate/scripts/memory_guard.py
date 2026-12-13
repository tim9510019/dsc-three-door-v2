#!/usr/bin/env python3
"""Layered RAM + GPU VRAM + WSL2/WDDM Memory Guard & External Process Supervisor.

Designed for AMD 9950X3D (111 GB WSL2 RAM / 1 GB swap) + NVIDIA GTX 1080 Ti (11,264 MiB
VRAM shared with Windows WDDM).

Key safety rules:
1. NEVER use `resource.setrlimit(RLIMIT_AS, ...)` with CUDA/PyTorch because CUDA UVA maps
   >100 GB virtual address space while physical RSS is <1 GB. Guard physical `VmRSS`,
   system `MemAvailable`, and CUDA VRAM instead.
2. NEVER call `cuMemGetInfo` or `torch.cuda.synchronize()` from a background watchdog thread
   so GPU decode throughput has 0.00 ms overhead and zero CUDA lock contention.
3. Import this module BEFORE `import torch` so `PYTORCH_CUDA_ALLOC_CONF` anti-fragmentation
   is configured prior to CUDA allocator initialization.
"""

from __future__ import annotations

import argparse
import atexit
import gc
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional


def configure_cuda_alloc_env(max_split_size_mb: int = 128, gc_threshold: float = 0.75) -> str:
    """Configure PYTORCH_CUDA_ALLOC_CONF before CUDA allocator initialization."""
    val = f"max_split_size_mb:{int(max_split_size_mb)},garbage_collection_threshold:{float(gc_threshold)}"
    return os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", val)


configure_cuda_alloc_env()


class MemoryBudgetExceededError(MemoryError):
    """Raised when physical RAM or GPU VRAM remains over budget after reclamation."""


def read_process_rss_mb(pid: Optional[int] = None) -> float:
    """Read physical VmRSS in MiB from /proc/<pid>/status (or /proc/self/status)."""
    path = f"/proc/{pid}/status" if pid is not None else "/proc/self/status"
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except OSError:
        return 0.0
    return 0.0


def read_process_tree_rss_mb(root_pid: int) -> float:
    """Sum physical VmRSS in MiB across `root_pid` and all descendant processes."""
    children_map: Dict[int, List[int]] = {}
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
                    stat_str = f.read()
                rparen = stat_str.rfind(")")
                if rparen == -1:
                    continue
                after = stat_str[rparen + 2 :].split()
                if len(after) >= 2:
                    ppid = int(after[1])
                    children_map.setdefault(ppid, []).append(pid)
            except OSError:
                continue
    except OSError:
        return read_process_rss_mb(root_pid)

    total_mb = 0.0
    stack = [int(root_pid)]
    seen = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        total_mb += read_process_rss_mb(cur)
        stack.extend(children_map.get(cur, ()))
    return total_mb


def read_system_mem_gb() -> Dict[str, float]:
    """Read MemTotal, MemAvailable, SwapTotal, SwapFree in GiB from /proc/meminfo."""
    wanted = ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")
    out_kb: Dict[str, float] = {k: 0.0 for k in wanted}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                for k in wanted:
                    if line.startswith(f"{k}:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            out_kb[k] = float(parts[1])
                        break
    except OSError:
        pass
    div = 1024.0 * 1024.0
    return {
        "mem_total_gb": out_kb["MemTotal"] / div,
        "mem_avail_gb": out_kb["MemAvailable"] / div,
        "swap_total_gb": out_kb["SwapTotal"] / div,
        "swap_free_gb": out_kb["SwapFree"] / div,
    }


def _get_torch():
    return sys.modules.get("torch")


def apply_dynamic_vram_cap(
    device_idx: int = 0,
    hard_vram_limit_mb: float = 8500.0,
    wddm_headroom_mb: float = 1024.0,
    max_fraction: float = 0.78,
) -> Dict[str, float]:
    """Compute a WDDM-safe CUDA memory fraction from live free VRAM and apply it."""
    torch = _get_torch()
    if torch is None:
        import torch as _torch
        torch = _torch

    if not torch.cuda.is_available():
        return {"total_mb": 0.0, "free_at_init_mb": 0.0, "cap_mb": 0.0, "fraction": 0.0}

    free_b, total_b = torch.cuda.mem_get_info(device_idx)
    free_mb = free_b / (1024.0 * 1024.0)
    total_mb = total_b / (1024.0 * 1024.0)
    safe_budget_mb = min(float(hard_vram_limit_mb), max(2048.0, free_mb - float(wddm_headroom_mb)))
    frac = min(float(max_fraction), safe_budget_mb / max(total_mb, 1.0))
    frac = max(0.10, min(0.95, frac))
    torch.cuda.set_per_process_memory_fraction(frac, device_idx)
    return {
        "total_mb": round(total_mb, 1),
        "free_at_init_mb": round(free_mb, 1),
        "cap_mb": round(frac * total_mb, 1),
        "fraction": round(frac, 4),
    }


class MemoryGuard:
    """In-process physical RAM + GPU VRAM guard with background daemon watchdog."""

    def __init__(
        self,
        max_rss_gb: float = 32.0,
        hard_rss_gb: float = 48.0,
        min_sys_avail_gb: float = 16.0,
        hard_min_sys_avail_gb: float = 10.0,
        hard_vram_limit_mb: float = 8500.0,
        wddm_headroom_mb: float = 1024.0,
        max_vram_fraction: float = 0.78,
        soft_vram_reclaim_mb: float = 7200.0,
        min_free_vram_mb: float = 512.0,
        poll_interval_s: float = 1.0,
        enable_watchdog: bool = True,
        device_idx: int = 0,
    ) -> None:
        self.max_rss_gb = float(max_rss_gb)
        self.hard_rss_gb = float(hard_rss_gb)
        self.min_sys_avail_gb = float(min_sys_avail_gb)
        self.hard_min_sys_avail_gb = float(hard_min_sys_avail_gb)
        self.hard_vram_limit_mb = float(hard_vram_limit_mb)
        self.wddm_headroom_mb = float(wddm_headroom_mb)
        self.max_vram_fraction = float(max_vram_fraction)
        self.soft_vram_reclaim_mb = float(soft_vram_reclaim_mb)
        self.min_free_vram_mb = float(min_free_vram_mb)
        self.poll_interval_s = max(0.1, float(poll_interval_s))
        self.enable_watchdog = bool(enable_watchdog)
        self.device_idx = int(device_idx)

        self.vram_cap_info = apply_dynamic_vram_cap(
            device_idx=self.device_idx,
            hard_vram_limit_mb=self.hard_vram_limit_mb,
            wddm_headroom_mb=self.wddm_headroom_mb,
            max_fraction=self.max_vram_fraction,
        )

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._atexit_registered = False
        if self.enable_watchdog:
            self.start()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._watchdog_loop, name="MemoryGuardWatchdog", daemon=True)
        self._thread.start()
        if not self._atexit_registered:
            atexit.register(self.stop)
            self._atexit_registered = True

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)

    def __enter__(self) -> "MemoryGuard":
        if self.enable_watchdog:
            self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def _watchdog_loop(self) -> None:
        """Poll ONLY /proc and cached CUDA reserved bytes (never cuMemGetInfo / synchronize)."""
        breach_streak = 0
        while not self._stop_event.wait(self.poll_interval_s):
            rss_gb = read_process_rss_mb() / 1024.0
            sys_mem = read_system_mem_gb()
            avail_gb = sys_mem["mem_avail_gb"]

            torch = _get_torch()
            res_mb = 0.0
            if torch is not None and torch.cuda.is_initialized():
                try:
                    res_mb = torch.cuda.memory_reserved(self.device_idx) / (1024.0 * 1024.0)
                except Exception:
                    res_mb = 0.0

            hard_breach = (rss_gb > self.hard_rss_gb) or (avail_gb > 0.0 and avail_gb < self.hard_min_sys_avail_gb)
            if hard_breach:
                breach_streak += 1
                if breach_streak >= 2:
                    sys.stderr.write(
                        f"\n[MemoryGuard:EMERGENCY] Hard RAM/System limit breached for 2 consecutive polls! "
                        f"rss={rss_gb:.2f} GB (hard={self.hard_rss_gb:.2f} GB), "
                        f"sys_avail={avail_gb:.2f} GB (hard_min={self.hard_min_sys_avail_gb:.2f} GB), "
                        f"cuda_reserved={res_mb:.1f} MB. Terminating to prevent WSL2/WDDM freeze.\n"
                    )
                    sys.stderr.flush()
                    os.kill(os.getpid(), signal.SIGTERM)
                    time.sleep(0.5)
                    os._exit(137)
            else:
                breach_streak = 0

    def reclaim(self, sync_cuda: bool = True) -> None:
        """Run Python GC and empty PyTorch CUDA caching allocator."""
        gc.collect()
        torch = _get_torch()
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            if sync_cuda:
                torch.cuda.synchronize(self.device_idx)
            torch.cuda.empty_cache()

    def _snapshot(self) -> Dict[str, float]:
        rss_mb = read_process_rss_mb()
        sys_mem = read_system_mem_gb()
        alloc_mb = 0.0
        res_mb = 0.0
        free_vram_mb = 0.0
        has_cuda = False

        torch = _get_torch()
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            has_cuda = True
            alloc_mb = torch.cuda.memory_allocated(self.device_idx) / (1024.0 * 1024.0)
            res_mb = torch.cuda.memory_reserved(self.device_idx) / (1024.0 * 1024.0)
            free_b, _ = torch.cuda.mem_get_info(self.device_idx)
            free_vram_mb = free_b / (1024.0 * 1024.0)

        return {
            "rss_mb": rss_mb,
            "rss_gb": rss_mb / 1024.0,
            "sys_avail_gb": sys_mem["mem_avail_gb"],
            "sys_total_gb": sys_mem["mem_total_gb"],
            "vram_alloc_mb": alloc_mb,
            "vram_reserved_mb": res_mb,
            "vram_free_mb": free_vram_mb,
            "has_cuda": float(has_cuda),
        }

    def checkpoint(self, tag: str = "", force_reclaim: bool = False, verbose: bool = True) -> Dict[str, float]:
        """Main-thread memory checkpoint: reclaim if soft limit hit, raise if hard budget exceeded."""
        snap = self._snapshot()
        need_reclaim = force_reclaim or (
            bool(snap["has_cuda"])
            and (
                snap["vram_reserved_mb"] >= self.soft_vram_reclaim_mb
                or snap["vram_free_mb"] < self.wddm_headroom_mb
            )
        )
        if need_reclaim:
            self.reclaim(sync_cuda=True)
            snap = self._snapshot()

        if verbose:
            lbl = f":{tag}" if tag else ""
            print(
                f"[MemGuard{lbl}] VRAM alloc={snap['vram_alloc_mb']:.1f}/res={snap['vram_reserved_mb']:.1f}/"
                f"free={snap['vram_free_mb']:.1f} MB | RAM rss={snap['rss_gb']:.2f}/avail={snap['sys_avail_gb']:.2f} GB",
                flush=True,
            )

        breaches: List[str] = []
        if snap["rss_gb"] > self.max_rss_gb:
            breaches.append(f"rss_gb={snap['rss_gb']:.2f} > max_rss_gb={self.max_rss_gb:.2f}")
        if snap["sys_avail_gb"] > 0.0 and snap["sys_avail_gb"] < self.min_sys_avail_gb:
            breaches.append(f"sys_avail_gb={snap['sys_avail_gb']:.2f} < min_sys_avail_gb={self.min_sys_avail_gb:.2f}")
        if bool(snap["has_cuda"]) and snap["vram_free_mb"] < self.min_free_vram_mb:
            breaches.append(f"vram_free_mb={snap['vram_free_mb']:.1f} < min_free_vram_mb={self.min_free_vram_mb:.1f}")

        if breaches:
            raise MemoryBudgetExceededError(
                f"Memory budget exceeded at checkpoint '{tag}': {'; '.join(breaches)} | snapshot={snap}"
            )
        return snap


def install_memory_guard(
    max_rss_gb: float = 32.0,
    hard_rss_gb: float = 48.0,
    min_sys_avail_gb: float = 16.0,
    hard_min_sys_avail_gb: float = 10.0,
    hard_vram_limit_mb: float = 8500.0,
    wddm_headroom_mb: float = 1024.0,
    max_vram_fraction: float = 0.78,
    soft_vram_reclaim_mb: float = 7200.0,
    min_free_vram_mb: float = 512.0,
    poll_interval_s: float = 1.0,
    enable_watchdog: bool = True,
    device_idx: int = 0,
) -> MemoryGuard:
    """Install dynamic WDDM-safe VRAM cap + RAM/VRAM watchdog."""
    return MemoryGuard(
        max_rss_gb=max_rss_gb,
        hard_rss_gb=hard_rss_gb,
        min_sys_avail_gb=min_sys_avail_gb,
        hard_min_sys_avail_gb=hard_min_sys_avail_gb,
        hard_vram_limit_mb=hard_vram_limit_mb,
        wddm_headroom_mb=wddm_headroom_mb,
        max_vram_fraction=max_vram_fraction,
        soft_vram_reclaim_mb=soft_vram_reclaim_mb,
        min_free_vram_mb=min_free_vram_mb,
        poll_interval_s=poll_interval_s,
        enable_watchdog=enable_watchdog,
        device_idx=device_idx,
    )


def run_supervised(
    cmd: List[str],
    max_rss_gb: float = 32.0,
    min_avail_gb: float = 16.0,
    poll_s: float = 0.5,
) -> int:
    """Run `cmd` in its own process group, killing the group if RAM limits are breached."""
    proc = subprocess.Popen(cmd, start_new_session=True)
    pgid = os.getpgid(proc.pid)
    try:
        while True:
            ret = proc.poll()
            if ret is not None:
                return int(ret)
            tree_rss_gb = read_process_tree_rss_mb(proc.pid) / 1024.0
            avail_gb = read_system_mem_gb()["mem_avail_gb"]
            if (tree_rss_gb > max_rss_gb) or (avail_gb > 0.0 and avail_gb < min_avail_gb):
                sys.stderr.write(
                    f"\n[MemSupervisor] Killing pgid={pgid} (pid={proc.pid}): "
                    f"tree_rss={tree_rss_gb:.2f} GB (limit={max_rss_gb:.2f} GB), "
                    f"sys_avail={avail_gb:.2f} GB (min={min_avail_gb:.2f} GB)\n"
                )
                sys.stderr.flush()
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        return 137
                    time.sleep(0.1)
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=2.0)
                return 137
            time.sleep(poll_s)
    except KeyboardInterrupt:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        return 130


def _run_self_test() -> None:
    import torch

    print("[SelfTest] 1. Testing /proc readers...", flush=True)
    rss_mb = read_process_rss_mb()
    sys_mem = read_system_mem_gb()
    assert rss_mb > 1.0, f"Unexpected RSS: {rss_mb}"
    assert sys_mem["mem_total_gb"] > 1.0 and sys_mem["mem_avail_gb"] > 1.0, sys_mem
    print(f"  OK: rss={rss_mb:.1f} MB | avail={sys_mem['mem_avail_gb']:.2f}/{sys_mem['mem_total_gb']:.2f} GB", flush=True)

    print("[SelfTest] 2. Testing dynamic WDDM-safe VRAM cap & soft reclaim...", flush=True)
    with install_memory_guard(
        max_rss_gb=32.0,
        hard_rss_gb=48.0,
        min_sys_avail_gb=4.0,
        hard_min_sys_avail_gb=2.0,
        hard_vram_limit_mb=8500.0,
        wddm_headroom_mb=1024.0,
        soft_vram_reclaim_mb=512.0,
        enable_watchdog=True,
    ) as guard:
        cap_info = guard.vram_cap_info
        if torch.cuda.is_available():
            assert 2048.0 <= cap_info["cap_mb"] < 8600.0, cap_info
            _ = torch.empty((1024, 1024), device="cuda", dtype=torch.float32)
        snap = guard.checkpoint("self_test_soft", force_reclaim=True)
        print(f"  OK: cap={cap_info} | snap={snap}", flush=True)

    print("[SelfTest] 3. Testing MemoryBudgetExceededError on tight RSS cap...", flush=True)
    tight_guard = MemoryGuard(
        max_rss_gb=0.01,
        hard_rss_gb=999.0,
        min_sys_avail_gb=0.0,
        hard_min_sys_avail_gb=0.0,
        enable_watchdog=False,
    )
    raised = False
    try:
        tight_guard.checkpoint("tight_rss_check", verbose=False)
    except MemoryBudgetExceededError as exc:
        raised = True
        print(f"  OK: caught MemoryBudgetExceededError: {exc}", flush=True)
    assert raised, "Expected MemoryBudgetExceededError was not raised!"

    print("[SelfTest] 4. Testing external supervisor kill on runaway child...", flush=True)
    child_code = (
        "import time; "
        "buf = bytearray(160 * 1024 * 1024); "
        "buf[:] = b'x' * len(buf); "
        "time.sleep(10)"
    )
    rc = run_supervised(
        [sys.executable, "-c", child_code],
        max_rss_gb=0.08,
        min_avail_gb=1.0,
        poll_s=0.1,
    )
    assert rc != 0, f"Supervisor did not kill runaway child (rc={rc})"
    print(f"  OK: supervisor terminated runaway child with exit={rc}", flush=True)
    print("[SelfTest] ALL CHECKS PASSED.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAM + VRAM + WDDM Memory Guard & Supervisor")
    parser.add_argument("--self-test", action="store_true", help="Run internal verification suite")
    parser.add_argument("--max-rss-gb", type=float, default=32.0, help="Max process-tree RSS in GiB")
    parser.add_argument("--min-avail-gb", type=float, default=16.0, help="Min system MemAvailable in GiB")
    parser.add_argument("--poll-s", type=float, default=0.5, help="Supervisor polling interval in seconds")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to supervise (after --)")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("Provide --self-test or `-- <command...>`")
    sys.exit(run_supervised(cmd, max_rss_gb=args.max_rss_gb, min_avail_gb=args.min_avail_gb, poll_s=args.poll_s))


if __name__ == "__main__":
    main()
