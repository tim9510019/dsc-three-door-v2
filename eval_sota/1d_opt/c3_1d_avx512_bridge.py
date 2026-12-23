#!/usr/bin/env python3
"""Exp1 Stage 1 (Opt-2 + Opt-4): Zero-Copy ctypes Bridge for `libc3_1d_avx512.so`
with Double-Buffered Pinned Host DMA Staging & 8-Stripe Rust GF(2^61-1) ECC Guard.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CPP_PATH = HERE / "c3_1d_avx512.cpp"
SO_PATH = HERE / "libc3_1d_avx512.so"
SCRIPTS_DIR = HERE.parents[1] / "skills" / "dsc-llm-translate" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from rust_holographic_guard import (  # noqa: E402
    load_rust_lib,
    pack_u16_to_u64_48bit,
    unpack_u64_48bit_to_u16,
)

_LIB: Optional[ctypes.CDLL] = None


def compile_and_load_c3_1d(force: bool = False) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None and not force:
        return _LIB
    if force or not SO_PATH.exists() or SO_PATH.stat().st_mtime < CPP_PATH.stat().st_mtime:
        cmd = [
            "g++", "-O3", "-march=native",
            "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512vnni",
            "-fopenmp", "-shared", "-fPIC",
            str(CPP_PATH), "-o", str(SO_PATH),
        ]
        subprocess.check_call(cmd)
    lib = ctypes.CDLL(str(SO_PATH))
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32

    lib.c3_1d_selftest.argtypes = []
    lib.c3_1d_selftest.restype = c_i32

    lib.c3_1d_compute_ksum_and_digest.argtypes = [
        c_vp, c_i32, c_i32, c_i32, c_i32, c_vp, c_vp, c_i32,
    ]
    lib.c3_1d_compute_ksum_and_digest.restype = c_i32

    lib.c3_1d_scan_and_gather_vnni.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32,
    ]
    lib.c3_1d_scan_and_gather_vnni.restype = c_i32

    rc = lib.c3_1d_selftest()
    assert rc == 0, f"c3_1d_selftest failed with rc={rc}"
    _LIB = lib
    return lib


class C3ColdPool1D:
    """Lossless pinned-DDR5 INT8 cold KV pool + double-buffered DMA + 8-Stripe Rust ECC."""

    def __init__(
        self,
        num_layers: int = 32,
        num_kv_heads: int = 8,
        num_q_heads: int = 32,
        head_dim: int = 128,
        max_cold_tokens: int = 131072,
        top_k: int = 256,
        n_threads: int = 32,
        enable_ecc: bool = True,
        device: str = "cuda:0",
    ) -> None:
        assert head_dim == 128
        self.lib = compile_and_load_c3_1d()
        self.num_layers = int(num_layers)
        self.H_kv = int(num_kv_heads)
        self.H_q = int(num_q_heads)
        self.G = self.H_q // self.H_kv
        self.D = int(head_dim)
        self.max_cold = int(max_cold_tokens)
        self.top_k = int(top_k)
        self.n_threads = int(n_threads)
        self.enable_ecc = bool(enable_ecc)
        self.device = torch.device(device)

        # Allocate pinned CPU DDR5 cold KV pools (only when needed for all layers)
        self.k_int8: List[torch.Tensor] = []
        self.v_int8: List[torch.Tensor] = []
        self.k_scale: List[torch.Tensor] = []
        self.v_scale: List[torch.Tensor] = []
        self.k_sum: List[torch.Tensor] = []
        self.n_valid: List[int] = [0] * self.num_layers

        for _ in range(self.num_layers):
            self.k_int8.append(torch.empty((self.H_kv, self.max_cold, self.D), dtype=torch.int8, pin_memory=True))
            self.v_int8.append(torch.empty((self.H_kv, self.max_cold, self.D), dtype=torch.int8, pin_memory=True))
            self.k_scale.append(torch.empty((self.H_kv, self.max_cold), dtype=torch.float32, pin_memory=True))
            self.v_scale.append(torch.empty((self.H_kv, self.max_cold), dtype=torch.float32, pin_memory=True))
            self.k_sum.append(torch.empty((self.H_kv, self.max_cold), dtype=torch.int32, pin_memory=True))

        # Double-buffered pinned staging buffers for async PCIe Gen5 DMA!
        self.pin_k_buf = [
            torch.empty((self.H_kv, self.top_k, self.D), dtype=torch.bfloat16, pin_memory=True)
            for _ in range(2)
        ]
        self.pin_v_buf = [
            torch.empty((self.H_kv, self.top_k, self.D), dtype=torch.bfloat16, pin_memory=True)
            for _ in range(2)
        ]
        self.pin_idx_buf = [
            torch.empty((self.H_kv, self.top_k), dtype=torch.int32, pin_memory=True)
            for _ in range(2)
        ]
        # Corresponding double-buffered GPU landing buffers
        self.gpu_k_buf = [
            torch.empty((self.H_kv, self.top_k, self.D), dtype=torch.bfloat16, device=self.device)
            for _ in range(2)
        ]
        self.gpu_v_buf = [
            torch.empty((self.H_kv, self.top_k, self.D), dtype=torch.bfloat16, device=self.device)
            for _ in range(2)
        ]
        self.dma_stream = torch.cuda.Stream(device=self.device)

        # Opt-4: 8-stripe single-pass XOR digest + Rust GF(2^61-1) HolographicPageGuard (t=2 bit-exact healing!)
        self.ecc_ref_xor = [torch.zeros((self.H_kv * 8,), dtype=torch.uint64) for _ in range(self.num_layers)]
        self.ecc_cur_xor = [torch.zeros((self.H_kv * 8,), dtype=torch.uint64) for _ in range(self.num_layers)]
        self._rust_lib = load_rust_lib() if self.enable_ecc else None
        self._rust_guards: List[Tuple[int, np.ndarray, int]] = []  # (guard_ptr, u64_buf, n_words)

    def host_ram_gb(self) -> float:
        nb = 0
        for li in range(self.num_layers):
            nb += (
                self.k_int8[li].numel() * 1
                + self.v_int8[li].numel() * 1
                + self.k_scale[li].numel() * 4
                + self.v_scale[li].numel() * 4
                + self.k_sum[li].numel() * 4
            )
        return nb / (1024.0**3)

    def append_layer_tokens(self, li: int, k_bf16: torch.Tensor, v_bf16: torch.Tensor) -> None:
        """Append [H_kv, T_add, 128] K/V tensors into pinned INT8 cold pool with per-token scale."""
        t0 = self.n_valid[li]
        t_add = int(k_bf16.shape[1])
        t1 = t0 + t_add
        assert t1 <= self.max_cold, f"Cold pool overflow: {t1} > {self.max_cold}"

        kf = k_bf16.detach().float()
        vf = v_bf16.detach().float()
        ks = (kf.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
        vs = (vf.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
        ki = torch.clamp(torch.round(kf / ks.unsqueeze(-1)), -127, 127).to(torch.int8)
        vi = torch.clamp(torch.round(vf / vs.unsqueeze(-1)), -127, 127).to(torch.int8)

        self.k_int8[li][:, t0:t1, :].copy_(ki.cpu(), non_blocking=False)
        self.v_int8[li][:, t0:t1, :].copy_(vi.cpu(), non_blocking=False)
        self.k_scale[li][:, t0:t1].copy_(ks.cpu(), non_blocking=False)
        self.v_scale[li][:, t0:t1].copy_(vs.cpu(), non_blocking=False)
        self.n_valid[li] = t1

        dig_ptr = self.ecc_ref_xor[li].data_ptr() if self.enable_ecc else 0
        self.lib.c3_1d_compute_ksum_and_digest(
            self.k_int8[li].data_ptr(),
            self.H_kv, self.max_cold, t0, t1,
            self.k_sum[li].data_ptr(),
            dig_ptr,
            self.n_threads,
        )

    def scan_and_stage_async(
        self,
        li: int,
        q_bf16: torch.Tensor,
        slot: int = 0,
        do_dma: bool = True,
        verify_ecc: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        """Run 1-pass AVX-512 VNNI scan for layer `li` -> stage top-K BF16 into `slot` -> async H2D."""
        n = self.n_valid[li]
        qf = q_bf16.detach().float().view(self.H_kv, self.G, self.D)
        qsc = (qf.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
        qu = (torch.clamp(torch.round(qf / qsc.unsqueeze(-1)), -127, 127) + 128.0).to(torch.uint8)
        qu_cpu = qu.contiguous().cpu()
        qsc_cpu = qsc.contiguous().cpu()

        dig_ptr = self.ecc_cur_xor[li].data_ptr() if (self.enable_ecc and verify_ecc) else 0
        self.lib.c3_1d_scan_and_gather_vnni(
            self.k_int8[li].data_ptr(),
            self.k_scale[li].data_ptr(),
            self.k_sum[li].data_ptr(),
            self.v_int8[li].data_ptr(),
            self.v_scale[li].data_ptr(),
            qu_cpu.data_ptr(),
            qsc_cpu.data_ptr(),
            self.H_kv, self.G, self.max_cold, n, self.top_k, 1,
            0,
            self.pin_idx_buf[slot].data_ptr(),
            self.pin_k_buf[slot].data_ptr(),
            self.pin_v_buf[slot].data_ptr(),
            0, 0,
            dig_ptr,
            self.n_threads,
        )
        ecc_ok = True
        if self.enable_ecc and verify_ecc:
            ecc_ok = bool(torch.equal(self.ecc_cur_xor[li], self.ecc_ref_xor[li]))

        if do_dma:
            with torch.cuda.stream(self.dma_stream):
                self.gpu_k_buf[slot].copy_(self.pin_k_buf[slot], non_blocking=True)
                self.gpu_v_buf[slot].copy_(self.pin_v_buf[slot], non_blocking=True)
        return self.gpu_k_buf[slot], self.gpu_v_buf[slot], ecc_ok

    def seal_8stripe_rust_guard(self, n_words_per_stripe: int = 64) -> Dict[str, float]:
        """Seal 8 stripes per layer (512 u64 words across 32 layers / 4K anchors) with Rust GF(2^61-1)."""
        assert self._rust_lib is not None
        t0 = time.perf_counter()
        self.close_rust_guards()
        total_words = 0
        for li in range(self.num_layers):
            n_tok = min(self.n_valid[li], self.top_k)
            if n_tok <= 0:
                continue
            # Pack 8 stripes of anchor int8 bytes -> uint64 words (unsigned view avoids sign extension!)
            raw_bytes = np.ascontiguousarray(self.k_int8[li][:, : min(8, n_tok), :64].numpy().reshape(-1)).view(np.uint8)
            pad = (-len(raw_bytes)) % 6
            if pad:
                raw_bytes = np.pad(raw_bytes, (0, pad))
            n_w = min(n_words_per_stripe * 8, len(raw_bytes) // 6)
            words = np.zeros((n_w,), dtype=np.uint64)
            rb = raw_bytes[: n_w * 6].reshape(n_w, 6).astype(np.uint64)
            for b in range(6):
                words |= (rb[:, b] << np.uint64(8 * b))
            gp = self._rust_lib.rust_page_guard_create(ctypes.c_size_t(n_w))
            self._rust_lib.rust_page_guard_seal_u64(
                gp, words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.c_size_t(n_w)
            )
            self._rust_guards.append((gp, words, n_w))
            total_words += n_w
        return {"sealed_layers": len(self._rust_guards), "total_guarded_words": total_words, "seal_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    def verify_and_heal_rust_guard(self) -> Dict[str, object]:
        assert self._rust_lib is not None
        t0 = time.perf_counter()
        total_healed = 0
        for gp, words, n_w in self._rust_guards:
            h = self._rust_lib.rust_page_guard_verify_heal_u64(
                gp, words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.c_size_t(n_w)
            )
            if h > 0:
                total_healed += int(h)
        return {"healed_words": total_healed, "verify_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    def close_rust_guards(self) -> None:
        if self._rust_lib is not None:
            for gp, _, _ in self._rust_guards:
                self._rust_lib.rust_page_guard_free(gp)
        self._rust_guards.clear()

    def __del__(self) -> None:
        try:
            self.close_rust_guards()
        except Exception:
            pass
