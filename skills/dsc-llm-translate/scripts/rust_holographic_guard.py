#!/usr/bin/env python3
"""
Python ctypes wrapper for Module XII Native Rust C-ABI Holographic Guard (libdualgate.so).
Provides:
1. GF(P = 2^61 - 1) Cayley compactification & Mersenne arithmetic
2. BidirectionalHolographicKernel (O(dim) snapshot-free forward & rollback steps + self-healing)
3. Batched HolographicPageGuard for zero-copy C2 anchor integrity protection with 48-bit
   lossless FP16x3 -> u64 packing and Peterson-Gorenstein-Zierler t=2 bit-exact self-healing.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

MERSENNE_P = (1 << 61) - 1

_SCRIPT_DIR = Path(__file__).resolve().parent
_RUST_DIR = _SCRIPT_DIR / "rust_holographic_guard"
_RS_PATH = _RUST_DIR / "dual_gate_kernel.rs"
_SO_PATH = _RUST_DIR / "libdualgate.so"

_LIB_SINGLETON: Optional[ctypes.CDLL] = None


def _find_rustc() -> str:
    repo_root = _SCRIPT_DIR.parents[2]
    cargo_home = os.environ.get("CARGO_HOME", "")
    candidates = [
        shutil.which("rustc"),
        os.path.join(cargo_home, "bin", "rustc") if cargo_home else "",
        str(repo_root / ".venv" / "rust" / "cargo" / "bin" / "rustc"),
        "/root/.cargo/bin/rustc",
        os.path.expanduser("~/.cargo/bin/rustc"),
        "/usr/bin/rustc",
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError("rustc not found in PATH, CARGO_HOME, .venv/rust, or ~/.cargo/bin")


def compile_rust_library(force: bool = False) -> Path:
    if not force and _SO_PATH.exists():
        if not _RS_PATH.exists() or _SO_PATH.stat().st_mtime >= _RS_PATH.stat().st_mtime:
            return _SO_PATH
    rustc = _find_rustc()
    _RUST_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    repo_rust = _SCRIPT_DIR.parents[2] / ".venv" / "rust"
    if str(repo_rust) in rustc:
        env.setdefault("RUSTUP_HOME", str(repo_rust / "rustup"))
        env.setdefault("CARGO_HOME", str(repo_rust / "cargo"))
    cmd = [rustc, "-O", "--crate-type", "cdylib", str(_RS_PATH), "-o", str(_SO_PATH)]
    subprocess.check_call(cmd, env=env)
    return _SO_PATH


def load_rust_lib() -> ctypes.CDLL:
    global _LIB_SINGLETON
    if _LIB_SINGLETON is not None:
        return _LIB_SINGLETON
    so_path = compile_rust_library(force=False)
    lib = ctypes.CDLL(str(so_path))

    c_void_p = ctypes.c_void_p
    c_u64 = ctypes.c_uint64
    c_i32 = ctypes.c_int32
    c_usize = ctypes.c_size_t
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_vp_p = ctypes.POINTER(ctypes.c_void_p)

    lib.rust_cayley_compactify_u128.argtypes = [c_u64, c_u64]
    lib.rust_cayley_compactify_u128.restype = c_u64

    lib.rust_kernel_create.argtypes = [c_usize, c_u64]
    lib.rust_kernel_create.restype = c_void_p

    lib.rust_kernel_free.argtypes = [c_void_p]
    lib.rust_kernel_free.restype = None

    lib.rust_kernel_step_count.argtypes = [c_void_p]
    lib.rust_kernel_step_count.restype = c_u64

    lib.rust_kernel_execute_step.argtypes = [c_void_p, c_u64_p, c_u64_p, c_usize]
    lib.rust_kernel_execute_step.restype = c_u64

    lib.rust_kernel_rollback_step.argtypes = [c_void_p, c_u64_p, c_u64_p, c_usize]
    lib.rust_kernel_rollback_step.restype = c_u64

    lib.rust_kernel_self_heal.argtypes = [c_void_p]
    lib.rust_kernel_self_heal.restype = c_i32

    lib.rust_kernel_read_state.argtypes = [c_void_p, c_u64_p, c_u64_p, c_usize]
    lib.rust_kernel_read_state.restype = c_i32

    lib.rust_kernel_inject_fault.argtypes = [c_void_p, c_i32, c_usize, c_u64]
    lib.rust_kernel_inject_fault.restype = c_i32

    lib.rust_page_guard_create.argtypes = [c_usize]
    lib.rust_page_guard_create.restype = c_void_p

    lib.rust_page_guard_free.argtypes = [c_void_p]
    lib.rust_page_guard_free.restype = None

    lib.rust_page_guard_seal_u64.argtypes = [c_void_p, c_u64_p, c_usize]
    lib.rust_page_guard_seal_u64.restype = c_i32

    lib.rust_page_guard_verify_heal_u64.argtypes = [c_void_p, c_u64_p, c_usize]
    lib.rust_page_guard_verify_heal_u64.restype = c_i32

    lib.rust_batch_page_guard_seal_u64.argtypes = [c_vp_p, c_u64_p, c_usize, c_usize]
    lib.rust_batch_page_guard_seal_u64.restype = c_i32

    lib.rust_batch_page_guard_verify_heal_u64.argtypes = [c_vp_p, c_u64_p, c_usize, c_usize, c_i32_p]
    lib.rust_batch_page_guard_verify_heal_u64.restype = c_i32

    _LIB_SINGLETON = lib
    return lib


def pack_u16_to_u64_48bit(arr_u16: np.ndarray) -> np.ndarray:
    """Losslessly pack 3*K raw uint16 words (FP16 or BF16 bit-patterns) into K uint64 words (< 2^48 < 2^61-1)."""
    u16 = np.ascontiguousarray(arr_u16, dtype=np.uint16).reshape(-1, 3).astype(np.uint64)
    return u16[:, 0] | (u16[:, 1] << 16) | (u16[:, 2] << 32)


def unpack_u64_48bit_to_u16(words_u64: np.ndarray) -> np.ndarray:
    """Losslessly unpack K uint64 48-bit words back into 3*K uint16 words."""
    w = np.ascontiguousarray(words_u64, dtype=np.uint64).reshape(-1)
    u16 = np.empty((w.shape[0], 3), dtype=np.uint16)
    u16[:, 0] = (w & 0xFFFF).astype(np.uint16)
    u16[:, 1] = ((w >> 16) & 0xFFFF).astype(np.uint16)
    u16[:, 2] = ((w >> 32) & 0xFFFF).astype(np.uint16)
    return u16.reshape(-1)


def pack_fp16_to_u64_48bit(arr_f16: np.ndarray) -> np.ndarray:
    """Losslessly pack 3*K float16 values into K uint64 words (< 2^48 < 2^61-1)."""
    return pack_u16_to_u64_48bit(np.ascontiguousarray(arr_f16, dtype=np.float16).view(np.uint16))


def unpack_u64_48bit_to_fp16(words_u64: np.ndarray) -> np.ndarray:
    """Losslessly unpack K uint64 48-bit words back into 3*K float16 values."""
    return unpack_u64_48bit_to_u16(words_u64).view(np.float16)


class RustHolographicKernel:
    """Wrapper for BidirectionalHolographicKernel (O(dim) forward/rollback + self-heal)."""

    def __init__(self, dim: int = 8, seed: int = 0x517CC1B727220A95):
        self.lib = load_rust_lib()
        self.dim = int(dim)
        self.ptr = self.lib.rust_kernel_create(self.dim, int(seed) & 0xFFFFFFFFFFFFFFFF)
        if not self.ptr:
            raise MemoryError("Failed to allocate BidirectionalHolographicKernel")

    def __del__(self):
        ptr = getattr(self, "ptr", None)
        if ptr:
            self.lib.rust_kernel_free(ptr)
            self.ptr = None

    @property
    def step(self) -> int:
        return int(self.lib.rust_kernel_step_count(self.ptr))

    def cayley_compactify_u128(self, val: int) -> int:
        x_lo = val & 0xFFFFFFFFFFFFFFFF
        x_hi = (val >> 64) & 0xFFFFFFFFFFFFFFFF
        return int(self.lib.rust_cayley_compactify_u128(x_hi, x_lo))

    def execute_step(self, da: np.ndarray, db: np.ndarray) -> int:
        da_c = np.ascontiguousarray(da, dtype=np.uint64)
        db_c = np.ascontiguousarray(db, dtype=np.uint64)
        return int(self.lib.rust_kernel_execute_step(
            self.ptr,
            da_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            db_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            self.dim,
        ))

    def self_rollback_step(self, da: np.ndarray, db: np.ndarray) -> int:
        da_c = np.ascontiguousarray(da, dtype=np.uint64)
        db_c = np.ascontiguousarray(db, dtype=np.uint64)
        return int(self.lib.rust_kernel_rollback_step(
            self.ptr,
            da_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            db_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            self.dim,
        ))

    def bidirectional_self_heal(self) -> int:
        return int(self.lib.rust_kernel_self_heal(self.ptr))

    def read_state(self) -> Tuple[np.ndarray, np.ndarray]:
        out_a = np.empty(self.dim, dtype=np.uint64)
        out_b = np.empty(self.dim, dtype=np.uint64)
        rc = self.lib.rust_kernel_read_state(
            self.ptr,
            out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            self.dim,
        )
        if rc != 0:
            raise RuntimeError("rust_kernel_read_state failed")
        return out_a, out_b

    def inject_fault(self, channel: int, idx: int, xor_mask: int) -> None:
        rc = self.lib.rust_kernel_inject_fault(self.ptr, int(channel), int(idx), int(xor_mask))
        if rc != 0:
            raise RuntimeError(f"rust_kernel_inject_fault failed: channel={channel}, idx={idx}")


class RustC2PageGuard:
    """
    Zero-copy batched MDS guard across `num_layers` pages (`words_per_page` u64 each).
    Protects `3 * words_per_page` FP16 elements per layer with bit-exact t=2 self-healing.
    Also embeds a BidirectionalHolographicKernel for snapshot-free turn ledger & delta rollback.
    """

    def __init__(self, num_layers: int, words_per_page: int = 16, seed: int = 0x9E3779B97F4A7C15):
        assert 4 <= words_per_page <= 32, "words_per_page must be in [4, 32] so GEN^i < 2^61-1"
        self.lib = load_rust_lib()
        self.num_layers = int(num_layers)
        self.words_per_page = int(words_per_page)
        self.fp16_per_page = 3 * self.words_per_page

        self._ptrs: List[int] = []
        PtrArr = ctypes.c_void_p * self.num_layers
        self._ptr_arr = PtrArr()
        for i in range(self.num_layers):
            p = self.lib.rust_page_guard_create(self.words_per_page)
            if not p:
                raise MemoryError("rust_page_guard_create failed")
            self._ptrs.append(p)
            self._ptr_arr[i] = ctypes.c_void_p(p)

        self._status_buf = np.zeros(self.num_layers, dtype=np.int32)
        self._u64_buf = np.zeros((self.num_layers, self.words_per_page), dtype=np.uint64)
        self.turn_kernel = RustHolographicKernel(dim=8, seed=seed)
        self.sealed = False

    def __del__(self):
        lib = getattr(self, "lib", None)
        ptrs = getattr(self, "_ptrs", None)
        if lib and ptrs:
            for p in ptrs:
                if p:
                    lib.rust_page_guard_free(p)
            self._ptrs = []

    def seal_u16_pages(self, pages_u16: np.ndarray) -> None:
        """pages_u16 shape: [num_layers, 3 * words_per_page] uint16 (FP16 or BF16 raw bits)."""
        assert pages_u16.shape == (self.num_layers, self.fp16_per_page), pages_u16.shape
        u16 = np.ascontiguousarray(pages_u16, dtype=np.uint16).reshape(
            self.num_layers, self.words_per_page, 3
        ).astype(np.uint64)
        np.bitwise_or(u16[:, :, 0], np.left_shift(u16[:, :, 1], 16), out=self._u64_buf)
        np.bitwise_or(self._u64_buf, np.left_shift(u16[:, :, 2], 32), out=self._u64_buf)
        rc = self.lib.rust_batch_page_guard_seal_u64(
            self._ptr_arr,
            self._u64_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            self.num_layers,
            self.words_per_page,
        )
        if rc != 0:
            raise RuntimeError(f"rust_batch_page_guard_seal_u64 failed with {rc}")
        self.sealed = True

    def verify_and_heal_u16_pages(self, pages_u16: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
        """
        Verify and bit-exact heal pages_u16 in-place if <= 2 u64 words per page corrupted.
        Works identically for FP16 and BF16 via raw uint16 bit-patterns.
        Returns: (total_healed_count, healed_pages_u16, per_page_status)
        """
        if not self.sealed:
            return 0, pages_u16, np.zeros(self.num_layers, dtype=np.int32)
        assert pages_u16.shape == (self.num_layers, self.fp16_per_page), pages_u16.shape
        u16 = np.ascontiguousarray(pages_u16, dtype=np.uint16).reshape(
            self.num_layers, self.words_per_page, 3
        ).astype(np.uint64)
        np.bitwise_or(u16[:, :, 0], np.left_shift(u16[:, :, 1], 16), out=self._u64_buf)
        np.bitwise_or(self._u64_buf, np.left_shift(u16[:, :, 2], 32), out=self._u64_buf)
        rc = self.lib.rust_batch_page_guard_verify_heal_u64(
            self._ptr_arr,
            self._u64_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            self.num_layers,
            self.words_per_page,
            self._status_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if rc < 0:
            raise RuntimeError(f"Unrecoverable C2 corruption (>t=2 u64 words): status={self._status_buf.tolist()}")
        if rc > 0:
            out_u16 = np.empty((self.num_layers, self.words_per_page, 3), dtype=np.uint16)
            out_u16[:, :, 0] = (self._u64_buf & 0xFFFF).astype(np.uint16)
            out_u16[:, :, 1] = ((self._u64_buf >> 16) & 0xFFFF).astype(np.uint16)
            out_u16[:, :, 2] = ((self._u64_buf >> 32) & 0xFFFF).astype(np.uint16)
            healed = out_u16.reshape(self.num_layers, self.fp16_per_page)
            return int(rc), healed, self._status_buf.copy()
        return 0, pages_u16, self._status_buf.copy()

    def seal_fp16_pages(self, pages_f16: np.ndarray) -> None:
        """pages_f16 shape: [num_layers, 3 * words_per_page] float16."""
        self.seal_u16_pages(np.ascontiguousarray(pages_f16, dtype=np.float16).view(np.uint16))

    def verify_and_heal_fp16_pages(self, pages_f16: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
        """
        Verify and bit-exact heal pages_f16 in-place if <= 2 u64 words per page corrupted.
        Returns: (total_healed_count, healed_pages_f16, per_page_status)
        """
        rc, healed_u16, st = self.verify_and_heal_u16_pages(
            np.ascontiguousarray(pages_f16, dtype=np.float16).view(np.uint16)
        )
        if rc > 0:
            return rc, healed_u16.view(np.float16), st
        return 0, pages_f16, st


def run_standalone_microbenchmark(iters: int = 1000) -> dict:
    """Test 3A: 1000-iteration Rust C-ABI microbenchmark + bit-exactness verification."""
    compile_rust_library(force=False)
    kern = RustHolographicKernel(dim=8, seed=0x123456789ABCDEF0)

    # Warmup 100 iterations so CPU caches/ctypes paths reflect steady-state latency
    w_da = np.ones(8, dtype=np.uint64)
    w_db = np.ones(8, dtype=np.uint64)
    for w_i in range(100):
        _ = kern.cayley_compactify_u128((1 << 100) + w_i)
        kern.execute_step(w_da, w_db)
        assert kern.bidirectional_self_heal() == 0
    for _ in range(100):
        kern.self_rollback_step(w_da, w_db)

    # 1. cayley_compactify_u128 latency + unit circle / field check
    t0 = time.perf_counter()
    c_vals = [kern.cayley_compactify_u128((1 << 100) + i * 97) for i in range(iters)]
    t_cayley_us = (time.perf_counter() - t0) * 1e6 / iters
    assert all(0 <= v < MERSENNE_P for v in c_vals)

    # 2. execute_step + rollback exactness & timing
    rng = np.random.default_rng(42)
    deltas_a = [rng.integers(0, 1 << 40, size=8, dtype=np.uint64) for _ in range(iters)]
    deltas_b = [rng.integers(0, 1 << 40, size=8, dtype=np.uint64) for _ in range(iters)]
    init_a, init_b = kern.read_state()

    t0 = time.perf_counter()
    for i in range(iters):
        kern.execute_step(deltas_a[i], deltas_b[i])
    t_exec_us = (time.perf_counter() - t0) * 1e6 / iters

    # Fault injection + bidirectional self-heal timing & bit-exactness
    pre_heal_a, pre_heal_b = kern.read_state()
    heal_latencies_us = []
    healed_counts = []
    for rep in range(min(iters, 200)):
        i1 = (rep * 3) % 8
        i2 = (rep * 3 + 5) % 8
        kern.inject_fault(0, i1, 0xDEADBEEF1234567)
        kern.inject_fault(0, i2, 0x13579BDF2468ACE)
        kern.inject_fault(1, (i1 + 1) % 8, 0xCAFEBABE0011223)
        t_h0 = time.perf_counter()
        rc = kern.bidirectional_self_heal()
        heal_latencies_us.append((time.perf_counter() - t_h0) * 1e6)
        healed_counts.append(rc)
    post_heal_a, post_heal_b = kern.read_state()
    assert np.array_equal(pre_heal_a, post_heal_a) and np.array_equal(pre_heal_b, post_heal_b)

    # Clean heal latency
    t0 = time.perf_counter()
    for _ in range(iters):
        assert kern.bidirectional_self_heal() == 0
    t_clean_heal_us = (time.perf_counter() - t0) * 1e6 / iters

    # Rollback all `iters` steps & assert bit-exact recovery to init_a, init_b
    t0 = time.perf_counter()
    for i in range(iters - 1, -1, -1):
        kern.self_rollback_step(deltas_a[i], deltas_b[i])
    t_rollback_us = (time.perf_counter() - t0) * 1e6 / iters
    final_a, final_b = kern.read_state()
    rollback_exact = bool(np.array_equal(init_a, final_a) and np.array_equal(init_b, final_b) and kern.step == 0)
    assert rollback_exact, "Kernel rollback was not bit-exact!"

    # 3. 32-layer batched RustC2PageGuard benchmark & 48-bit FP16x3 bit-exact self-healing
    guard = RustC2PageGuard(num_layers=32, words_per_page=16)
    orig_fp16 = (rng.standard_normal((32, 48)) * 2.5).astype(np.float16)
    guard.seal_fp16_pages(orig_fp16)

    for _ in range(100):
        rc_w, _, _ = guard.verify_and_heal_fp16_pages(orig_fp16)
        assert rc_w == 0

    # Clean batch verify latency (all 32 layers)
    t0 = time.perf_counter()
    for _ in range(iters):
        rc, _, _ = guard.verify_and_heal_fp16_pages(orig_fp16)
        assert rc == 0
    t_batch_clean_us = (time.perf_counter() - t0) * 1e6 / iters

    # Corrupt 2 u64 words (up to 6 FP16 scalars) per layer across all 32 layers (64 u64 words total!)
    corrupted = orig_fp16.copy()
    corrupted[:, 0:3] = np.float16(65504.0)    # corrupts u64 word 0
    corrupted[:, 27:30] = np.float16(-65504.0) # corrupts u64 word 9
    t0 = time.perf_counter()
    rc, healed_fp16, statuses = guard.verify_and_heal_fp16_pages(corrupted)
    t_batch_heal_us = (time.perf_counter() - t0) * 1e6

    max_abs_diff = float(np.max(np.abs(orig_fp16.astype(np.float32) - healed_fp16.astype(np.float32))))
    exact_u16 = bool(np.array_equal(orig_fp16.view(np.uint16), healed_fp16.view(np.uint16)))
    assert rc == 64 and max_abs_diff == 0.0 and exact_u16, f"rc={rc}, diff={max_abs_diff}"

    return {
        "iters": iters,
        "cayley_compactify_u128_us": round(t_cayley_us, 3),
        "execute_step_us": round(t_exec_us, 3),
        "self_rollback_step_us": round(t_rollback_us, 3),
        "bidirectional_self_heal_clean_us": round(t_clean_heal_us, 3),
        "bidirectional_self_heal_3fault_us": round(float(np.mean(heal_latencies_us)), 3),
        "kernel_rollback_bit_exact": rollback_exact,
        "batch_32layer_verify_clean_us": round(t_batch_clean_us, 3),
        "batch_32layer_heal_64words_us": round(t_batch_heal_us, 3),
        "page_guard_healed_words": int(rc),
        "page_guard_max_abs_diff": max_abs_diff,
        "page_guard_u16_bit_exact": exact_u16,
    }


if __name__ == "__main__":
    import json
    res = run_standalone_microbenchmark(1000)
    print(json.dumps(res, indent=2))
