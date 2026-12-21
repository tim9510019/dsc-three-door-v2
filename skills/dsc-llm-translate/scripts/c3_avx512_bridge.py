#!/usr/bin/env python3
"""Lightweight zero-copy ctypes bridge to `libc3_avx512_ann.so` with double-buffered PinnedPool."""

from __future__ import annotations

import ctypes
import os
import subprocess
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
CPP_PATH = SCRIPTS_DIR / "c3_avx512_ann.cpp"
BUILD_DIR = SCRIPTS_DIR / "build"
SO_PATH = BUILD_DIR / "libc3_avx512_ann.so"

THREADS = int(os.environ.get("C3_AVX512_THREADS", 32))

AVAILABLE: bool = False
_LIB: Optional[ctypes.CDLL] = None
_BUILD_ERROR: Optional[str] = None


def _cpu_has_avx512_vnni() -> bool:
    try:
        txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        return "avx512_vnni" in txt
    except Exception:
        return False


def _configure_lib(lib: ctypes.CDLL) -> None:
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_f32 = ctypes.c_float

    lib.c3_selftest.argtypes = []
    lib.c3_selftest.restype = c_i32

    lib.c3_compute_kp_sum_and_centroids.argtypes = [
        c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp,
        c_i32,
    ]
    lib.c3_compute_kp_sum_and_centroids.restype = c_i32

    lib.c3_score_exact_vnni.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i32, c_i32, c_i32,
        c_f32, c_vp, c_i32, c_i32, c_i32,
        c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp,
        c_i32,
    ]
    lib.c3_score_exact_vnni.restype = c_i32

    lib.c3_coarse_tile_scores.argtypes = [
        c_vp, c_vp, c_vp,
        c_i64, c_i32, c_i32,
        c_vp, c_vp,
        c_i32, c_i32, c_i32,
        c_f32, c_vp,
        c_vp,
        c_i32,
    ]
    lib.c3_coarse_tile_scores.restype = c_i32

    lib.c3_score_ann_coarse_fine.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i32, c_i32, c_i32,
        c_vp, c_vp, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i32, c_i32, c_i32,
        c_f32, c_vp, c_i32, c_i32, c_i32,
        c_vp, c_vp,
        c_i64, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32,
    ]
    lib.c3_score_ann_coarse_fine.restype = c_i32

    lib.c3_concat_meta_to_pinned.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp,
        c_i32,
    ]
    lib.c3_concat_meta_to_pinned.restype = c_i32

    lib.c3_gather_to_pinned_bf16.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        c_vp, c_i32,
        c_vp, c_vp, c_vp,
        c_i32,
    ]
    lib.c3_gather_to_pinned_bf16.restype = c_i32

    lib.c3_score_exact_ref.argtypes = [
        c_vp, c_vp, c_i32, c_i32, c_i32,
        c_vp, c_i32,
        c_vp, c_vp, c_vp,
    ]
    lib.c3_score_exact_ref.restype = c_i32

    # --- Direction 10j C-ABI ---
    lib.c3_selftest_10j.argtypes = []
    lib.c3_selftest_10j.restype = c_i32

    lib.c3_score_exact_bf16.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i32, c_i32, c_i32,
        c_vp, c_i32, c_i32, c_i32, c_i32,
        c_f32, c_vp, c_i32, c_i32, c_i32,
        c_vp, c_vp,
        c_vp, c_vp,
        c_i32,
    ]
    lib.c3_score_exact_bf16.restype = c_i32

    lib.c3_build_unit_spans.argtypes = [
        c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32,
    ]
    lib.c3_build_unit_spans.restype = c_i32

    lib.c3_fused_aggregate_units.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i64, c_i32,
        c_vp, c_vp,
        c_vp, c_i32, c_vp,
        c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32,
    ]
    lib.c3_fused_aggregate_units.restype = c_i32

    lib.c3_fused_select_and_expand.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i64, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32,
        c_vp,
        c_i32,
    ]
    lib.c3_fused_select_and_expand.restype = c_i32

    lib.c3_fused_expand_2d3d_topk.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i64, c_i32,
        c_vp, c_vp, c_vp,
        c_vp, c_i32, c_i32,
        c_vp,
        c_i32,
    ]
    lib.c3_fused_expand_2d3d_topk.restype = c_i32

    lib.c3_score_qcluster_bf16.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i32, c_i32, c_i32,
        c_vp, c_vp,
        c_i32, c_i32, c_i32, c_i32,
        c_f32, c_vp, c_i32, c_i32, c_i32,
        c_vp, c_vp,
        c_i32, c_i32, c_f32,
        c_vp, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp,
        c_i32,
    ]
    lib.c3_score_qcluster_bf16.restype = c_i32


def ensure_built(force: bool = False) -> bool:
    global AVAILABLE, _LIB, _BUILD_ERROR
    if _LIB is not None and not force:
        return AVAILABLE
    if not _cpu_has_avx512_vnni():
        _BUILD_ERROR = "CPU does not advertise avx512_vnni"
        warnings.warn(f"[c3_avx512_bridge] {_BUILD_ERROR}; falling back to gpu_legacy")
        AVAILABLE = False
        return False

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    need_build = force or (not SO_PATH.exists()) or (CPP_PATH.stat().st_mtime > SO_PATH.stat().st_mtime)
    if need_build:
        base_flags = [
            "g++", "-O3", "-mavx512f", "-mavx512bw", "-mavx512vl",
            "-mavx512vnni", "-mavx512bf16", "-fopenmp", "-shared", "-fPIC",
            str(CPP_PATH), "-o", str(SO_PATH),
        ]
        ok = False
        err_msg = ""
        for march in ("-march=znver4", "-march=native"):
            cmd = [base_flags[0], base_flags[1], march] + base_flags[2:]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0:
                ok = True
                break
            err_msg = proc.stderr.strip()
        if not ok:
            _BUILD_ERROR = f"g++ compile failed: {err_msg}"
            warnings.warn(f"[c3_avx512_bridge] {_BUILD_ERROR}; falling back to gpu_legacy")
            AVAILABLE = False
            return False

    try:
        lib = ctypes.CDLL(str(SO_PATH))
        _configure_lib(lib)
        rc = int(lib.c3_selftest())
        if rc != 0:
            raise RuntimeError(f"c3_selftest failed with code {rc}")
        rc10j = int(lib.c3_selftest_10j())
        if rc10j != 0:
            raise RuntimeError(f"c3_selftest_10j failed with code {rc10j}")
        _LIB = lib
        AVAILABLE = True
        _BUILD_ERROR = None
        return True
    except Exception as exc:
        _BUILD_ERROR = str(exc)
        warnings.warn(f"[c3_avx512_bridge] Failed to load/verify {SO_PATH}: {exc}; falling back to gpu_legacy")
        _LIB = None
        AVAILABLE = False
        return False


class PinnedPool:
    """Module-level double-buffered pinned host memory pool synchronized via CUDA events."""

    def __init__(self) -> None:
        self._bufs: Dict[str, List[Optional[torch.Tensor]]] = {}
        self._events: Dict[str, List[Optional[object]]] = {}
        self._cursor: Dict[str, int] = {}

    def acquire(self, name: str, shape: Sequence[int], dtype: torch.dtype) -> Tuple[torch.Tensor, int]:
        if name not in self._bufs:
            self._bufs[name] = [None, None]
            has_cuda = torch.cuda.is_available()
            self._events[name] = [
                torch.cuda.Event(enable_timing=False) if has_cuda else None,
                torch.cuda.Event(enable_timing=False) if has_cuda else None,
            ]
            self._cursor[name] = 0
        slot = self._cursor[name]
        self._cursor[name] = slot ^ 1

        ev = self._events[name][slot]
        if ev is not None:
            ev.synchronize()

        numel = 1
        for s in shape:
            numel *= int(s)
        elem_sz = torch.empty((), dtype=dtype).element_size()
        nbytes = max(1, numel * elem_sz)

        cur = self._bufs[name][slot]
        if cur is None or cur.numel() < nbytes:
            alloc_bytes = int(max(nbytes, 4096))
            if torch.cuda.is_available():
                cur = torch.empty((alloc_bytes,), dtype=torch.uint8, pin_memory=True)
            else:
                cur = torch.empty((alloc_bytes,), dtype=torch.uint8)
            self._bufs[name][slot] = cur

        view = cur[:nbytes].view(dtype).reshape(tuple(int(s) for s in shape))
        return view, slot

    def record(self, name: str, slot: int) -> None:
        ev = self._events.get(name, [None, None])[slot]
        if ev is not None:
            ev.record()

    def to_gpu(self, name: str, tensor: torch.Tensor, slot: int, device: torch.device) -> torch.Tensor:
        out = tensor.to(device=device, non_blocking=True)
        self.record(name, slot)
        return out


PINNED_POOL = PinnedPool()


def _assert_cpu_contig(t: torch.Tensor, name: str) -> None:
    assert t.device.type == "cpu", f"{name} must be on CPU, got {t.device}"
    assert t.is_contiguous(), f"{name} must be contiguous"


def _ptr_array(tensors: Sequence[torch.Tensor]) -> ctypes.Array:
    arr = (ctypes.c_void_p * len(tensors))()
    for i, t in enumerate(tensors):
        _assert_cpu_contig(t, f"chunk[{i}]")
        arr[i] = ctypes.c_void_p(int(t.data_ptr()))
    return arr


def quantize_q(q_probe_f32: torch.Tensor, terms: int = 1) -> Dict[str, torch.Tensor]:
    """Quantize [n_kv, R, 128] float32 queries into 1, 2, or 3 residual uint8 terms for VNNI."""
    _assert_cpu_contig(q_probe_f32, "q_probe_f32")
    assert q_probe_f32.dtype == torch.float32 and q_probe_f32.ndim == 3 and q_probe_f32.shape[2] == 128
    assert terms in (1, 2, 3)
    n_kv, r_cnt, d = q_probe_f32.shape

    q_u8 = torch.empty((n_kv, r_cnt, terms, d), dtype=torch.uint8)
    s_q = torch.empty((n_kv, r_cnt, terms), dtype=torch.float32)
    qsum_g = torch.empty((n_kv, r_cnt, terms, 2), dtype=torch.int32)

    rem = q_probe_f32
    for qt in range(terms):
        sc = rem.abs().amax(dim=-1).clamp(min=1e-12) / 127.0
        q_i = torch.round(rem / sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int32)
        q_u8[:, :, qt, :] = (q_i + 128).to(torch.uint8)
        s_q[:, :, qt] = sc
        qsum_g[:, :, qt, 0] = q_i[:, :, :64].sum(dim=-1)
        qsum_g[:, :, qt, 1] = q_i[:, :, 64:].sum(dim=-1)
        if qt + 1 < terms:
            rem = rem - q_i.float() * sc.unsqueeze(-1)

    qu_g = q_u8.view(n_kv, r_cnt, terms, 16, 8).to(torch.int32)
    ev = qu_g[..., 0::2]
    od = qu_g[..., 1::2]
    qhi4 = (ev[..., 0] | (ev[..., 1] << 8) | (ev[..., 2] << 16) | (ev[..., 3] << 24)).contiguous()
    qlo4 = (od[..., 0] | (od[..., 1] << 8) | (od[..., 2] << 16) | (od[..., 3] << 24)).contiguous()
    return {
        "q_u8": q_u8.contiguous(),
        "s_q": s_q.contiguous(),
        "qsum_g": qsum_g.contiguous(),
        "qhi4": qhi4,
        "qlo4": qlo4,
    }


def compute_centroids(
    kp_chunks: Sequence[torch.Tensor],
    kp_sc_chunks: Sequence[torch.Tensor],
    pos_pair_chunks: Sequence[torch.Tensor],
    n_kv: int,
    head_dim: int = 128,
    compute_kp_sum: bool = False,
    n_threads: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    assert ensure_built(), f"AVX-512 bridge unavailable: {_BUILD_ERROR}"
    n_chunks = len(kp_chunks)
    chunk_np = torch.tensor([int(c.shape[2]) for c in kp_chunks], dtype=torch.int64)
    p_tot = int(chunk_np.sum().item())
    t_tot = int(((chunk_np + 15) // 16).sum().item())

    cen_i8 = torch.empty((n_kv, t_tot, head_dim), dtype=torch.int8)
    cen_sc = torch.empty((n_kv, t_tot), dtype=torch.float32)
    cen_valid = torch.empty((n_kv, t_tot), dtype=torch.uint8)
    kp_sum = torch.empty((n_kv, p_tot), dtype=torch.int32) if compute_kp_sum else None

    p_kp = _ptr_array(kp_chunks)
    p_kpsc = _ptr_array(kp_sc_chunks)
    p_pos = _ptr_array(pos_pair_chunks)

    rc = _LIB.c3_compute_kp_sum_and_centroids(
        p_kp, p_kpsc, p_pos, ctypes.c_void_p(chunk_np.data_ptr()),
        n_chunks, n_kv, head_dim,
        ctypes.c_void_p(cen_i8.data_ptr()),
        ctypes.c_void_p(cen_sc.data_ptr()),
        ctypes.c_void_p(cen_valid.data_ptr()),
        ctypes.c_void_p(kp_sum.data_ptr()) if kp_sum is not None else ctypes.c_void_p(0),
        THREADS if n_threads is None else int(n_threads),
    )
    if rc != 0:
        raise RuntimeError(f"c3_compute_kp_sum_and_centroids failed with rc={rc}")
    return cen_i8, cen_sc, cen_valid, kp_sum


def score_exact(
    kp_chunks: Sequence[torch.Tensor],
    kp_sc_chunks: Sequence[torch.Tensor],
    km_chunks: Sequence[torch.Tensor],
    km_sc_chunks: Sequence[torch.Tensor],
    pos_pair_chunks: Sequence[torch.Tensor],
    n_kv: int,
    head_dim: int,
    km_mode: int,
    km_group: int,
    q_pack: Dict[str, torch.Tensor],
    n_rep: int,
    t_eff: int,
    do_zscore: bool = True,
    col_center_beta: float = 0.0,
    w_q: Optional[torch.Tensor] = None,
    query_agg_mode: str = "amax",
    want_cov: bool = False,
    mimic_bf16: bool = True,
    pre_mu: Optional[torch.Tensor] = None,
    pre_istd: Optional[torch.Tensor] = None,
    n_threads: Optional[int] = None,
) -> Tuple[torch.Tensor, int, Optional[torch.Tensor], Optional[int]]:
    assert ensure_built(), f"AVX-512 bridge unavailable: {_BUILD_ERROR}"
    n_chunks = len(kp_chunks)
    chunk_np = torch.tensor([int(c.shape[2]) for c in kp_chunks], dtype=torch.int64)
    tok_tot = int(chunk_np.sum().item()) * 2
    r_cnt = int(q_pack["s_q"].shape[1])
    q_terms = int(q_pack["s_q"].shape[2])
    q_agg_i = 1 if query_agg_mode == "multi_token" else 0
    want_cov_b = bool(want_cov and t_eff >= 6)

    out_sc, slot_sc = PINNED_POOL.acquire("exact_sc", (1, n_kv, tok_tot), torch.float32)
    if want_cov_b:
        out_cov, slot_cov = PINNED_POOL.acquire("exact_cov", (1, n_kv, tok_tot), torch.float32)
    else:
        out_cov, slot_cov = None, None

    if w_q is not None:
        _assert_cpu_contig(w_q, "w_q")
    if pre_mu is not None:
        _assert_cpu_contig(pre_mu, "pre_mu")
    if pre_istd is not None:
        _assert_cpu_contig(pre_istd, "pre_istd")

    p_kp = _ptr_array(kp_chunks)
    p_kpsc = _ptr_array(kp_sc_chunks)
    p_km = _ptr_array(km_chunks)
    p_kmsc = _ptr_array(km_sc_chunks)
    p_pos = _ptr_array(pos_pair_chunks)

    rc = _LIB.c3_score_exact_vnni(
        p_kp, p_kpsc, p_km, p_kmsc, p_pos, ctypes.c_void_p(chunk_np.data_ptr()),
        n_chunks, n_kv, head_dim, km_mode, km_group,
        ctypes.c_void_p(q_pack["q_u8"].data_ptr()),
        ctypes.c_void_p(q_pack["s_q"].data_ptr()),
        ctypes.c_void_p(q_pack["qsum_g"].data_ptr()),
        ctypes.c_void_p(q_pack["qhi4"].data_ptr()),
        ctypes.c_void_p(q_pack["qlo4"].data_ptr()),
        r_cnt, n_rep, t_eff, q_terms,
        1 if do_zscore else 0,
        float(col_center_beta),
        ctypes.c_void_p(w_q.data_ptr()) if w_q is not None else ctypes.c_void_p(0),
        q_agg_i,
        1 if want_cov_b else 0,
        1 if mimic_bf16 else 0,
        ctypes.c_void_p(pre_mu.data_ptr()) if pre_mu is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(pre_istd.data_ptr()) if pre_istd is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(out_sc.data_ptr()),
        ctypes.c_void_p(out_cov.data_ptr()) if out_cov is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(0),
        ctypes.c_void_p(0),
        THREADS if n_threads is None else int(n_threads),
    )
    if rc != 0:
        raise RuntimeError(f"c3_score_exact_vnni failed with rc={rc}")
    return out_sc, slot_sc, out_cov, slot_cov


def coarse_tile_scores(
    cen_i8: torch.Tensor,
    cen_sc: torch.Tensor,
    cen_valid: torch.Tensor,
    q_pack: Dict[str, torch.Tensor],
    t_eff: int,
    col_center_beta: float = 0.0,
    w_q: Optional[torch.Tensor] = None,
    n_threads: Optional[int] = None,
) -> torch.Tensor:
    assert ensure_built(), f"AVX-512 bridge unavailable: {_BUILD_ERROR}"
    _assert_cpu_contig(cen_i8, "cen_i8")
    _assert_cpu_contig(cen_sc, "cen_sc")
    _assert_cpu_contig(cen_valid, "cen_valid")
    n_kv, t_tot, head_dim = cen_i8.shape
    r_cnt = int(q_pack["s_q"].shape[1])
    q_terms = int(q_pack["s_q"].shape[2])
    if w_q is not None:
        _assert_cpu_contig(w_q, "w_q")

    out = torch.empty((n_kv, t_tot), dtype=torch.float32)
    rc = _LIB.c3_coarse_tile_scores(
        ctypes.c_void_p(cen_i8.data_ptr()),
        ctypes.c_void_p(cen_sc.data_ptr()),
        ctypes.c_void_p(cen_valid.data_ptr()),
        t_tot, n_kv, head_dim,
        ctypes.c_void_p(q_pack["q_u8"].data_ptr()),
        ctypes.c_void_p(q_pack["s_q"].data_ptr()),
        r_cnt, t_eff, q_terms,
        float(col_center_beta),
        ctypes.c_void_p(w_q.data_ptr()) if w_q is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(out.data_ptr()),
        THREADS if n_threads is None else int(n_threads),
    )
    if rc != 0:
        raise RuntimeError(f"c3_coarse_tile_scores failed with rc={rc}")
    return out


def score_ann(
    kp_chunks: Sequence[torch.Tensor],
    kp_sc_chunks: Sequence[torch.Tensor],
    km_chunks: Sequence[torch.Tensor],
    km_sc_chunks: Sequence[torch.Tensor],
    pos_pair_chunks: Sequence[torch.Tensor],
    frm_pair_chunks: Sequence[torch.Tensor],
    yx_pair_chunks: Sequence[torch.Tensor],
    mod_pair_chunks: Sequence[torch.Tensor],
    n_kv: int,
    head_dim: int,
    km_mode: int,
    km_group: int,
    pair_unit: torch.Tensor,
    unit_cand: torch.Tensor,
    bg_stride: int,
    q_pack: Dict[str, torch.Tensor],
    n_rep: int,
    t_eff: int,
    do_zscore: bool = True,
    col_center_beta: float = 0.0,
    w_q: Optional[torch.Tensor] = None,
    query_agg_mode: str = "amax",
    want_cov: bool = False,
    mimic_bf16: bool = True,
    pre_mu: Optional[torch.Tensor] = None,
    pre_istd: Optional[torch.Tensor] = None,
    n_threads: Optional[int] = None,
) -> Dict[str, object]:
    assert ensure_built(), f"AVX-512 bridge unavailable: {_BUILD_ERROR}"
    _assert_cpu_contig(pair_unit, "pair_unit")
    _assert_cpu_contig(unit_cand, "unit_cand")
    n_chunks = len(kp_chunks)
    chunk_np = torch.tensor([int(c.shape[2]) for c in kp_chunks], dtype=torch.int64)
    cap = int(chunk_np.sum().item()) * 2
    r_cnt = int(q_pack["s_q"].shape[1])
    q_terms = int(q_pack["s_q"].shape[2])
    q_agg_i = 1 if query_agg_mode == "multi_token" else 0
    want_cov_b = bool(want_cov and t_eff >= 6)

    out_sc_c, sl_sc = PINNED_POOL.acquire("ann_sc", (n_kv, cap), torch.float32)
    out_raw_tok, sl_raw = PINNED_POOL.acquire("ann_raw", (n_kv, cap), torch.int64)
    out_pos_c, sl_pos = PINNED_POOL.acquire("ann_pos", (n_kv, cap), torch.int32)
    out_frm_c, sl_frm = PINNED_POOL.acquire("ann_frm", (n_kv, cap), torch.int32)
    out_yx_c, sl_yx = PINNED_POOL.acquire("ann_yx", (n_kv, cap, 2), torch.int16)
    out_mod_c, sl_mod = PINNED_POOL.acquire("ann_mod", (n_kv, cap), torch.int8)
    if want_cov_b:
        out_cov_c, sl_cov = PINNED_POOL.acquire("ann_cov", (n_kv, cap), torch.float32)
    else:
        out_cov_c, sl_cov = None, None
    out_cnt = torch.empty((n_kv,), dtype=torch.int64)

    if w_q is not None:
        _assert_cpu_contig(w_q, "w_q")
    if pre_mu is not None:
        _assert_cpu_contig(pre_mu, "pre_mu")
    if pre_istd is not None:
        _assert_cpu_contig(pre_istd, "pre_istd")

    rc = _LIB.c3_score_ann_coarse_fine(
        _ptr_array(kp_chunks), _ptr_array(kp_sc_chunks),
        _ptr_array(km_chunks), _ptr_array(km_sc_chunks),
        _ptr_array(pos_pair_chunks), _ptr_array(frm_pair_chunks),
        _ptr_array(yx_pair_chunks), _ptr_array(mod_pair_chunks),
        ctypes.c_void_p(chunk_np.data_ptr()),
        n_chunks, n_kv, head_dim, km_mode, km_group,
        ctypes.c_void_p(pair_unit.data_ptr()),
        ctypes.c_void_p(unit_cand.data_ptr()),
        int(unit_cand.numel()),
        int(bg_stride),
        ctypes.c_void_p(q_pack["q_u8"].data_ptr()),
        ctypes.c_void_p(q_pack["s_q"].data_ptr()),
        ctypes.c_void_p(q_pack["qsum_g"].data_ptr()),
        ctypes.c_void_p(q_pack["qhi4"].data_ptr()),
        ctypes.c_void_p(q_pack["qlo4"].data_ptr()),
        r_cnt, n_rep, t_eff, q_terms,
        1 if do_zscore else 0,
        float(col_center_beta),
        ctypes.c_void_p(w_q.data_ptr()) if w_q is not None else ctypes.c_void_p(0),
        q_agg_i,
        1 if want_cov_b else 0,
        1 if mimic_bf16 else 0,
        ctypes.c_void_p(pre_mu.data_ptr()) if pre_mu is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(pre_istd.data_ptr()) if pre_istd is not None else ctypes.c_void_p(0),
        cap,
        ctypes.c_void_p(out_sc_c.data_ptr()),
        ctypes.c_void_p(out_cov_c.data_ptr()) if out_cov_c is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(out_raw_tok.data_ptr()),
        ctypes.c_void_p(out_pos_c.data_ptr()),
        ctypes.c_void_p(out_frm_c.data_ptr()),
        ctypes.c_void_p(out_yx_c.data_ptr()),
        ctypes.c_void_p(out_mod_c.data_ptr()),
        ctypes.c_void_p(out_cnt.data_ptr()),
        THREADS if n_threads is None else int(n_threads),
    )
    if rc != 0:
        raise RuntimeError(f"c3_score_ann_coarse_fine failed with rc={rc}")

    return {
        "out_sc": out_sc_c, "slot_sc": sl_sc,
        "out_cov": out_cov_c, "slot_cov": sl_cov,
        "out_raw_tok": out_raw_tok, "slot_raw": sl_raw,
        "out_pos": out_pos_c, "slot_pos": sl_pos,
        "out_frm": out_frm_c, "slot_frm": sl_frm,
        "out_yx": out_yx_c, "slot_yx": sl_yx,
        "out_mod": out_mod_c, "slot_mod": sl_mod,
        "out_cnt": out_cnt,
    }


def concat_meta(
    pos_pair_chunks: Sequence[torch.Tensor],
    frm_pair_chunks: Sequence[torch.Tensor],
    yx_pair_chunks: Sequence[torch.Tensor],
    mod_pair_chunks: Sequence[torch.Tensor],
    n_kv: int,
    n_threads: Optional[int] = None,
) -> Dict[str, object]:
    assert ensure_built(), f"AVX-512 bridge unavailable: {_BUILD_ERROR}"
    n_chunks = len(pos_pair_chunks)
    chunk_np = torch.tensor([int(c.shape[2]) for c in pos_pair_chunks], dtype=torch.int64)
    tok_tot = int(chunk_np.sum().item()) * 2

    out_pos, sl_pos = PINNED_POOL.acquire("meta_pos", (1, n_kv, tok_tot), torch.int32)
    out_frm, sl_frm = PINNED_POOL.acquire("meta_frm", (1, n_kv, tok_tot), torch.int32)
    out_yx, sl_yx = PINNED_POOL.acquire("meta_yx", (1, n_kv, tok_tot, 2), torch.int16)
    out_mod, sl_mod = PINNED_POOL.acquire("meta_mod", (1, n_kv, tok_tot), torch.int8)

    rc = _LIB.c3_concat_meta_to_pinned(
        _ptr_array(pos_pair_chunks), _ptr_array(frm_pair_chunks),
        _ptr_array(yx_pair_chunks), _ptr_array(mod_pair_chunks),
        ctypes.c_void_p(chunk_np.data_ptr()),
        n_chunks, n_kv,
        ctypes.c_void_p(out_pos.data_ptr()),
        ctypes.c_void_p(out_frm.data_ptr()),
        ctypes.c_void_p(out_yx.data_ptr()),
        ctypes.c_void_p(out_mod.data_ptr()),
        THREADS if n_threads is None else int(n_threads),
    )
    if rc != 0:
        raise RuntimeError(f"c3_concat_meta_to_pinned failed with rc={rc}")
    return {
        "pos": out_pos, "slot_pos": sl_pos,
        "frm": out_frm, "slot_frm": sl_frm,
        "yx": out_yx, "slot_yx": sl_yx,
        "mod": out_mod, "slot_mod": sl_mod,
    }


def build_ptr_cache(
    kp_chunks: Sequence[torch.Tensor],
    kp_sc_chunks: Sequence[torch.Tensor],
    vp_chunks: Sequence[torch.Tensor],
    vp_sc_chunks: Sequence[torch.Tensor],
    km_chunks: Sequence[torch.Tensor],
    km_sc_chunks: Sequence[torch.Tensor],
    vm_chunks: Sequence[torch.Tensor],
    vm_sc_chunks: Sequence[torch.Tensor],
    pos_pair_chunks: Sequence[torch.Tensor],
    frm_pair_chunks: Sequence[torch.Tensor],
    yx_pair_chunks: Sequence[torch.Tensor],
    mod_pair_chunks: Sequence[torch.Tensor],
) -> Dict[str, Any]:
    """Prebuild reusable ctypes pointer arrays & chunk_np to kill per-layer Python overhead."""
    return {
        "n_chunks": len(kp_chunks),
        "chunk_np": torch.tensor([int(c.shape[2]) for c in kp_chunks], dtype=torch.int64),
        "kp_ptrs": _ptr_array(kp_chunks),
        "kp_sc_ptrs": _ptr_array(kp_sc_chunks),
        "vp_ptrs": _ptr_array(vp_chunks),
        "vp_sc_ptrs": _ptr_array(vp_sc_chunks),
        "km_ptrs": _ptr_array(km_chunks),
        "km_sc_ptrs": _ptr_array(km_sc_chunks),
        "vm_ptrs": _ptr_array(vm_chunks),
        "vm_sc_ptrs": _ptr_array(vm_sc_chunks),
        "pos_ptrs": _ptr_array(pos_pair_chunks),
        "frm_ptrs": _ptr_array(frm_pair_chunks),
        "yx_ptrs": _ptr_array(yx_pair_chunks),
        "mod_ptrs": _ptr_array(mod_pair_chunks),
    }


def gather_bf16(
    kp_chunks: Sequence[torch.Tensor],
    kp_sc_chunks: Sequence[torch.Tensor],
    vp_chunks: Sequence[torch.Tensor],
    vp_sc_chunks: Sequence[torch.Tensor],
    km_chunks: Sequence[torch.Tensor],
    km_sc_chunks: Sequence[torch.Tensor],
    vm_chunks: Sequence[torch.Tensor],
    vm_sc_chunks: Sequence[torch.Tensor],
    pos_pair_chunks: Sequence[torch.Tensor],
    n_kv: int,
    head_dim: int,
    km_mode: int,
    km_group: int,
    vm_group: int,
    raw_idx_cpu: torch.Tensor,
    device: torch.device,
    n_threads: Optional[int] = None,
    ptr_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert ensure_built(), f"AVX-512 bridge unavailable: {_BUILD_ERROR}"
    raw_c = raw_idx_cpu.to(device="cpu", dtype=torch.int64).contiguous()
    b, h_in, k_cnt = raw_c.shape
    assert b == 1 and h_in == n_kv
    if k_cnt == 0:
        return (
            torch.empty((1, n_kv, 0, head_dim), device=device, dtype=torch.bfloat16),
            torch.empty((1, n_kv, 0, head_dim), device=device, dtype=torch.bfloat16),
            torch.empty((1, n_kv, 0), device=device, dtype=torch.int32),
        )

    if ptr_cache is not None:
        n_chunks = int(ptr_cache["n_chunks"])
        chunk_np = ptr_cache["chunk_np"]
        kp_p, kp_sp = ptr_cache["kp_ptrs"], ptr_cache["kp_sc_ptrs"]
        vp_p, vp_sp = ptr_cache["vp_ptrs"], ptr_cache["vp_sc_ptrs"]
        km_p, km_sp = ptr_cache["km_ptrs"], ptr_cache["km_sc_ptrs"]
        vm_p, vm_sp = ptr_cache["vm_ptrs"], ptr_cache["vm_sc_ptrs"]
        pos_p = ptr_cache["pos_ptrs"]
    else:
        n_chunks = len(kp_chunks)
        chunk_np = torch.tensor([int(c.shape[2]) for c in kp_chunks], dtype=torch.int64)
        kp_p, kp_sp = _ptr_array(kp_chunks), _ptr_array(kp_sc_chunks)
        vp_p, vp_sp = _ptr_array(vp_chunks), _ptr_array(vp_sc_chunks)
        km_p, km_sp = _ptr_array(km_chunks), _ptr_array(km_sc_chunks)
        vm_p, vm_sp = _ptr_array(vm_chunks), _ptr_array(vm_sc_chunks)
        pos_p = _ptr_array(pos_pair_chunks)

    rk_pin, sl_k = PINNED_POOL.acquire("gather_rk", (1, n_kv, k_cnt, head_dim), torch.bfloat16)
    rv_pin, sl_v = PINNED_POOL.acquire("gather_rv", (1, n_kv, k_cnt, head_dim), torch.bfloat16)
    rp_pin, sl_p = PINNED_POOL.acquire("gather_rp", (1, n_kv, k_cnt), torch.int32)

    rc = _LIB.c3_gather_to_pinned_bf16(
        kp_p, kp_sp,
        vp_p, vp_sp,
        km_p, km_sp,
        vm_p, vm_sp,
        pos_p,
        ctypes.c_void_p(chunk_np.data_ptr()),
        n_chunks, n_kv, head_dim, km_mode, km_group, vm_group,
        ctypes.c_void_p(raw_c.data_ptr()),
        int(k_cnt),
        ctypes.c_void_p(rk_pin.data_ptr()),
        ctypes.c_void_p(rv_pin.data_ptr()),
        ctypes.c_void_p(rp_pin.data_ptr()),
        THREADS if n_threads is None else int(n_threads),
    )
    if rc != 0:
        raise RuntimeError(f"c3_gather_to_pinned_bf16 failed with rc={rc}")

    rk = PINNED_POOL.to_gpu("gather_rk", rk_pin, sl_k, device)
    rv = PINNED_POOL.to_gpu("gather_rv", rv_pin, sl_v, device)
    rp = PINNED_POOL.to_gpu("gather_rp", rp_pin, sl_p, device)
    return rk, rv, rp


# ---------------------------------------------------------------------------
# Direction 10j reusable CPU scratch pool & wrappers (zero per-layer heap churn)
# ---------------------------------------------------------------------------
_CPU_SCRATCH: Dict[str, torch.Tensor] = {}


def _get_cpu_scratch(name: str, shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
    numel = 1
    for s in shape:
        numel *= int(s)
    elem_sz = torch.empty((), dtype=dtype).element_size()
    nbytes = max(1, numel * elem_sz)
    buf = _CPU_SCRATCH.get(name)
    if buf is None or buf.numel() < nbytes:
        buf = torch.empty((max(nbytes, 4096),), dtype=torch.uint8)
        _CPU_SCRATCH[name] = buf
    return buf[:nbytes].view(dtype).reshape(tuple(int(s) for s in shape))


def score_exact_bf16(
    kp_chunks: Sequence[torch.Tensor],
    kp_sc_chunks: Sequence[torch.Tensor],
    km_chunks: Sequence[torch.Tensor],
    km_sc_chunks: Sequence[torch.Tensor],
    pos_pair_chunks: Sequence[torch.Tensor],
    n_kv: int,
    head_dim: int,
    km_mode: int,
    km_group: int,
    q_bf16_cpu: torch.Tensor,
    n_rep: int,
    t_eff: int,
    do_zscore: bool = True,
    col_center_beta: float = 0.0,
    w_q: Optional[torch.Tensor] = None,
    query_agg_mode: str = "amax",
    want_cov: bool = False,
    mimic_bf16_spsm: bool = True,
    pre_mu: Optional[torch.Tensor] = None,
    pre_istd: Optional[torch.Tensor] = None,
    use_cpu_scratch: bool = True,
    n_threads: Optional[int] = None,
    ptr_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, Optional[int], Optional[torch.Tensor], Optional[int]]:
    assert ensure_built(), f"AVX-512 bridge unavailable: {_BUILD_ERROR}"
    _assert_cpu_contig(q_bf16_cpu, "q_bf16_cpu")
    assert q_bf16_cpu.dtype == torch.bfloat16 and q_bf16_cpu.ndim == 3 and q_bf16_cpu.shape[2] == 128
    if ptr_cache is not None:
        n_chunks = int(ptr_cache["n_chunks"])
        chunk_np = ptr_cache["chunk_np"]
        kp_p, kp_sp = ptr_cache["kp_ptrs"], ptr_cache["kp_sc_ptrs"]
        km_p, km_sp = ptr_cache["km_ptrs"], ptr_cache["km_sc_ptrs"]
        pos_p = ptr_cache["pos_ptrs"]
    else:
        n_chunks = len(kp_chunks)
        chunk_np = torch.tensor([int(c.shape[2]) for c in kp_chunks], dtype=torch.int64)
        kp_p, kp_sp = _ptr_array(kp_chunks), _ptr_array(kp_sc_chunks)
        km_p, km_sp = _ptr_array(km_chunks), _ptr_array(km_sc_chunks)
        pos_p = _ptr_array(pos_pair_chunks)
    tok_tot = int(chunk_np.sum().item()) * 2
    r_cnt = int(q_bf16_cpu.shape[1])
    q_agg_i = 1 if query_agg_mode == "multi_token" else 0
    want_cov_b = bool(want_cov and t_eff >= 6)

    if use_cpu_scratch:
        out_sc = _get_cpu_scratch("j10_sc", (1, n_kv, tok_tot), torch.float32)
        slot_sc = None
        out_cov = _get_cpu_scratch("j10_cov", (1, n_kv, tok_tot), torch.float32) if want_cov_b else None
        slot_cov = None
    else:
        out_sc, slot_sc = PINNED_POOL.acquire("exact_sc", (1, n_kv, tok_tot), torch.float32)
        out_cov, slot_cov = PINNED_POOL.acquire("exact_cov", (1, n_kv, tok_tot), torch.float32) if want_cov_b else (None, None)

    if w_q is not None:
        _assert_cpu_contig(w_q, "w_q")
    if pre_mu is not None:
        _assert_cpu_contig(pre_mu, "pre_mu")
    if pre_istd is not None:
        _assert_cpu_contig(pre_istd, "pre_istd")

    rc = _LIB.c3_score_exact_bf16(
        kp_p, kp_sp,
        km_p, km_sp,
        pos_p, ctypes.c_void_p(chunk_np.data_ptr()),
        n_chunks, n_kv, head_dim, km_mode, km_group,
        ctypes.c_void_p(q_bf16_cpu.data_ptr()),
        r_cnt, n_rep, t_eff,
        1 if do_zscore else 0,
        float(col_center_beta),
        ctypes.c_void_p(w_q.data_ptr()) if w_q is not None else ctypes.c_void_p(0),
        q_agg_i,
        1 if want_cov_b else 0,
        1 if mimic_bf16_spsm else 0,
        ctypes.c_void_p(pre_mu.data_ptr()) if pre_mu is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(pre_istd.data_ptr()) if pre_istd is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(out_sc.data_ptr()),
        ctypes.c_void_p(out_cov.data_ptr()) if out_cov is not None else ctypes.c_void_p(0),
        THREADS if n_threads is None else int(n_threads),
    )
    if rc != 0:
        raise RuntimeError(f"c3_score_exact_bf16 failed with rc={rc}")
    return out_sc, slot_sc, out_cov, slot_cov


def score_qcluster_bf16(
    kp_chunks: Sequence[torch.Tensor],
    kp_sc_chunks: Sequence[torch.Tensor],
    km_chunks: Sequence[torch.Tensor],
    km_sc_chunks: Sequence[torch.Tensor],
    pos_pair_chunks: Sequence[torch.Tensor],
    n_kv: int,
    head_dim: int,
    km_mode: int,
    km_group: int,
    k_norm_pair: torch.Tensor,
    q_bf16_cpu: torch.Tensor,
    n_rep: int,
    t_eff: int,
    do_zscore: bool = True,
    col_center_beta: float = 0.0,
    w_q: Optional[torch.Tensor] = None,
    query_agg_mode: str = "amax",
    want_cov: bool = False,
    mimic_bf16_spsm: bool = True,
    pre_mu: Optional[torch.Tensor] = None,
    pre_istd: Optional[torch.Tensor] = None,
    k_q: int = 32,
    top_m: int = 8192,
    alpha: float = 1.0,
    mu_k: Optional[torch.Tensor] = None,
    bg_sample: int = 1024,
    n_outliers: int = 4,
    n_threads: Optional[int] = None,
    ptr_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Tuple[float, float, float]]:
    assert ensure_built(), f"AVX-512 bridge unavailable: {_BUILD_ERROR}"
    _assert_cpu_contig(q_bf16_cpu, "q_bf16_cpu")
    _assert_cpu_contig(k_norm_pair, "k_norm_pair")
    if ptr_cache is not None:
        n_chunks = int(ptr_cache["n_chunks"])
        chunk_np = ptr_cache["chunk_np"]
        kp_p, kp_sp = ptr_cache["kp_ptrs"], ptr_cache["kp_sc_ptrs"]
        km_p, km_sp = ptr_cache["km_ptrs"], ptr_cache["km_sc_ptrs"]
        pos_p = ptr_cache["pos_ptrs"]
    else:
        n_chunks = len(kp_chunks)
        chunk_np = torch.tensor([int(c.shape[2]) for c in kp_chunks], dtype=torch.int64)
        kp_p, kp_sp = _ptr_array(kp_chunks), _ptr_array(kp_sc_chunks)
        km_p, km_sp = _ptr_array(km_chunks), _ptr_array(km_sc_chunks)
        pos_p = _ptr_array(pos_pair_chunks)
    tok_tot = int(chunk_np.sum().item()) * 2
    r_cnt = int(q_bf16_cpu.shape[1])
    q_agg_i = 1 if query_agg_mode == "multi_token" else 0
    want_cov_b = bool(want_cov and t_eff >= 6)

    out_sc = _get_cpu_scratch("j10_sc", (1, n_kv, tok_tot), torch.float32)
    out_cov = _get_cpu_scratch("j10_cov", (1, n_kv, tok_tot), torch.float32) if want_cov_b else None
    ub_buf = _get_cpu_scratch("j10_ub", (n_kv, tok_tot), torch.float32)
    stage_ms = (ctypes.c_double * 3)(0.0, 0.0, 0.0)

    if w_q is not None:
        _assert_cpu_contig(w_q, "w_q")
    if pre_mu is not None:
        _assert_cpu_contig(pre_mu, "pre_mu")
    if pre_istd is not None:
        _assert_cpu_contig(pre_istd, "pre_istd")
    if mu_k is not None:
        _assert_cpu_contig(mu_k, "mu_k")

    rc = _LIB.c3_score_qcluster_bf16(
        kp_p, kp_sp,
        km_p, km_sp,
        pos_p, ctypes.c_void_p(chunk_np.data_ptr()),
        n_chunks, n_kv, head_dim, km_mode, km_group,
        ctypes.c_void_p(k_norm_pair.data_ptr()),
        ctypes.c_void_p(q_bf16_cpu.data_ptr()),
        r_cnt, n_rep, t_eff,
        1 if do_zscore else 0,
        float(col_center_beta),
        ctypes.c_void_p(w_q.data_ptr()) if w_q is not None else ctypes.c_void_p(0),
        q_agg_i,
        1 if want_cov_b else 0,
        1 if mimic_bf16_spsm else 0,
        ctypes.c_void_p(pre_mu.data_ptr()) if pre_mu is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(pre_istd.data_ptr()) if pre_istd is not None else ctypes.c_void_p(0),
        int(k_q), int(top_m), float(alpha),
        ctypes.c_void_p(mu_k.data_ptr()) if mu_k is not None else ctypes.c_void_p(0),
        int(bg_sample), int(n_outliers),
        ctypes.c_void_p(out_sc.data_ptr()),
        ctypes.c_void_p(out_cov.data_ptr()) if out_cov is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(ub_buf.data_ptr()),
        stage_ms,
        THREADS if n_threads is None else int(n_threads),
    )
    if rc != 0:
        raise RuntimeError(f"c3_score_qcluster_bf16 failed with rc={rc}")
    return out_sc, out_cov, ub_buf, (float(stage_ms[0]), float(stage_ms[1]), float(stage_ms[2]))


def build_unit_spans(
    pos_pair_chunks: Sequence[torch.Tensor],
    frm_pair_chunks: Sequence[torch.Tensor],
    n_kv: int,
    max_units: int = 32768,
    n_threads: Optional[int] = None,
) -> Dict[str, Any]:
    assert ensure_built(), f"AVX-512 bridge unavailable: {_BUILD_ERROR}"
    n_chunks = len(pos_pair_chunks)
    chunk_np = torch.tensor([int(c.shape[2]) for c in pos_pair_chunks], dtype=torch.int64)
    tok_tot = int(chunk_np.sum().item()) * 2

    sorted_to_raw = torch.empty((n_kv, tok_tot), dtype=torch.int32)
    uniq_u_tmp = torch.empty((max_units,), dtype=torch.int64)
    num_u_t = torch.zeros((1,), dtype=torch.int32)
    span_start_tmp = torch.empty((n_kv, max_units), dtype=torch.int32)
    span_end_tmp = torch.empty((n_kv, max_units), dtype=torch.int32)
    is_contig_t = torch.zeros((1,), dtype=torch.int32)

    rc = _LIB.c3_build_unit_spans(
        _ptr_array(pos_pair_chunks), _ptr_array(frm_pair_chunks),
        ctypes.c_void_p(chunk_np.data_ptr()),
        n_chunks, n_kv, int(max_units),
        ctypes.c_void_p(sorted_to_raw.data_ptr()),
        ctypes.c_void_p(uniq_u_tmp.data_ptr()),
        ctypes.c_void_p(num_u_t.data_ptr()),
        ctypes.c_void_p(span_start_tmp.data_ptr()),
        ctypes.c_void_p(span_end_tmp.data_ptr()),
        ctypes.c_void_p(is_contig_t.data_ptr()),
        THREADS if n_threads is None else int(n_threads),
    )
    if rc != 0:
        raise RuntimeError(f"c3_build_unit_spans failed with rc={rc}")
    num_u = int(num_u_t.item())
    is_contig = bool(int(is_contig_t.item()) == 1 and 0 < num_u <= max_units)
    if is_contig:
        uniq_u = uniq_u_tmp[:num_u].clone().contiguous()
        span_start = span_start_tmp.view(-1)[: n_kv * num_u].reshape(n_kv, num_u).clone().contiguous()
        span_end = span_end_tmp.view(-1)[: n_kv * num_u].reshape(n_kv, num_u).clone().contiguous()
    else:
        uniq_u = torch.empty((0,), dtype=torch.int64)
        span_start = torch.empty((n_kv, 0), dtype=torch.int32)
        span_end = torch.empty((n_kv, 0), dtype=torch.int32)
    return {
        "sorted_to_raw": sorted_to_raw,
        "uniq_u": uniq_u,
        "num_u": num_u,
        "span_start": span_start,
        "span_end": span_end,
        "is_contiguous": is_contig,
        "chunk_np": chunk_np,
    }


def fused_aggregate_units(
    sc_raw: torch.Tensor,
    cov_raw: Optional[torch.Tensor],
    sorted_to_raw: torch.Tensor,
    pos_pair_chunks: Sequence[torch.Tensor],
    chunk_np: torch.Tensor,
    n_kv: int,
    tok_tot: int,
    num_u: int,
    span_start: torch.Tensor,
    span_end: torch.Tensor,
    excl_pos_sorted: Optional[torch.Tensor] = None,
    excl_u_bitmap: Optional[torch.Tensor] = None,
    top_m: int = 8,
    min_u_cnt: int = 4,
    need_z_norm_out: bool = True,
    n_threads: Optional[int] = None,
    ptr_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    assert ensure_built(), f"AVX-512 bridge unavailable: {_BUILD_ERROR}"
    if ptr_cache is not None:
        n_chunks = int(ptr_cache["n_chunks"])
        pos_p = ptr_cache["pos_ptrs"]
    else:
        n_chunks = len(pos_pair_chunks)
        pos_p = _ptr_array(pos_pair_chunks)
    want_cov = cov_raw is not None
    z_norm = _get_cpu_scratch("j10_zn", (n_kv, tok_tot), torch.float32)
    z_cov = _get_cpu_scratch("j10_zc", (n_kv, tok_tot), torch.float32) if want_cov else None
    inv_mask = _get_cpu_scratch("j10_inv", (n_kv, tok_tot), torch.uint8)
    cnt_hu = _get_cpu_scratch("j10_cnt_hu", (n_kv, num_u), torch.int32)
    e_local_z = torch.empty((num_u,), dtype=torch.float32)
    e_cov_z = torch.empty((num_u,), dtype=torch.float32) if want_cov else None
    valid_cnt_t = torch.zeros((1,), dtype=torch.int32)

    ex_len = int(excl_pos_sorted.shape[-1]) if (excl_pos_sorted is not None and excl_pos_sorted.numel() > 0) else 0
    ex_ptr = ctypes.c_void_p(excl_pos_sorted.data_ptr()) if ex_len > 0 else ctypes.c_void_p(0)
    eu_ptr = ctypes.c_void_p(excl_u_bitmap.data_ptr()) if (excl_u_bitmap is not None and excl_u_bitmap.numel() == num_u) else ctypes.c_void_p(0)

    rc = _LIB.c3_fused_aggregate_units(
        ctypes.c_void_p(sc_raw.data_ptr()),
        ctypes.c_void_p(cov_raw.data_ptr()) if want_cov else ctypes.c_void_p(0),
        ctypes.c_void_p(sorted_to_raw.data_ptr()),
        pos_p,
        ctypes.c_void_p(chunk_np.data_ptr()),
        n_chunks, n_kv, int(tok_tot), int(num_u),
        ctypes.c_void_p(span_start.data_ptr()),
        ctypes.c_void_p(span_end.data_ptr()),
        ex_ptr, ex_len, eu_ptr,
        int(top_m), int(min_u_cnt),
        ctypes.c_void_p(z_norm.data_ptr()),
        ctypes.c_void_p(z_cov.data_ptr()) if z_cov is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(inv_mask.data_ptr()),
        ctypes.c_void_p(cnt_hu.data_ptr()),
        ctypes.c_void_p(valid_cnt_t.data_ptr()),
        ctypes.c_void_p(e_local_z.data_ptr()),
        ctypes.c_void_p(e_cov_z.data_ptr()) if e_cov_z is not None else ctypes.c_void_p(0),
        1 if need_z_norm_out else 0,
        THREADS if n_threads is None else int(n_threads),
    )
    if rc != 0:
        raise RuntimeError(f"c3_fused_aggregate_units failed with rc={rc}")
    return {
        "z_norm": z_norm,
        "inv_mask": inv_mask,
        "cnt_hu": cnt_hu,
        "valid_cnt": int(valid_cnt_t.item()),
        "e_local_z": e_local_z,
        "e_cov_z": e_cov_z,
    }


def fused_select_and_expand(
    z_norm: torch.Tensor,
    inv_mask: torch.Tensor,
    sorted_to_raw: torch.Tensor,
    pos_pair_chunks: Sequence[torch.Tensor],
    frm_pair_chunks: Sequence[torch.Tensor],
    yx_pair_chunks: Sequence[torch.Tensor],
    mod_pair_chunks: Sequence[torch.Tensor],
    chunk_np: torch.Tensor,
    n_kv: int,
    tok_tot: int,
    uniq_u: torch.Tensor,
    span_start: torch.Tensor,
    span_end: torch.Tensor,
    cnt_hu: torch.Tensor,
    budget_per_u: Optional[torch.Tensor],
    partial_u_flag: Optional[torch.Tensor],
    k_shared: int,
    k_eff: int,
    n_threads: Optional[int] = None,
    ptr_cache: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    assert ensure_built(), f"AVX-512 bridge unavailable: {_BUILD_ERROR}"
    num_u = int(uniq_u.numel())
    if ptr_cache is not None:
        n_chunks = int(ptr_cache["n_chunks"])
        pos_p, frm_p = ptr_cache["pos_ptrs"], ptr_cache["frm_ptrs"]
        yx_p, mod_p = ptr_cache["yx_ptrs"], ptr_cache["mod_ptrs"]
    else:
        n_chunks = len(pos_pair_chunks)
        pos_p, frm_p = _ptr_array(pos_pair_chunks), _ptr_array(frm_pair_chunks)
        yx_p, mod_p = _ptr_array(yx_pair_chunks), _ptr_array(mod_pair_chunks)
    sel_mask_buf = _get_cpu_scratch("j10_sel_mask", (n_kv, tok_tot), torch.uint8)
    out_raw = torch.empty((1, n_kv, int(k_eff)), dtype=torch.int64)
    rc = _LIB.c3_fused_select_and_expand(
        ctypes.c_void_p(z_norm.data_ptr()),
        ctypes.c_void_p(inv_mask.data_ptr()),
        ctypes.c_void_p(sel_mask_buf.data_ptr()),
        ctypes.c_void_p(sorted_to_raw.data_ptr()),
        pos_p, frm_p,
        yx_p, mod_p,
        ctypes.c_void_p(chunk_np.data_ptr()),
        n_chunks, n_kv, int(tok_tot), num_u,
        ctypes.c_void_p(uniq_u.data_ptr()),
        ctypes.c_void_p(span_start.data_ptr()),
        ctypes.c_void_p(span_end.data_ptr()),
        ctypes.c_void_p(cnt_hu.data_ptr()),
        ctypes.c_void_p(budget_per_u.data_ptr()) if budget_per_u is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(partial_u_flag.data_ptr()) if partial_u_flag is not None else ctypes.c_void_p(0),
        int(k_shared), int(k_eff),
        ctypes.c_void_p(out_raw.data_ptr()),
        THREADS if n_threads is None else int(n_threads),
    )
    if rc != 0:
        raise RuntimeError(f"c3_fused_select_and_expand failed with rc={rc}")
    return out_raw


def fused_expand_2d3d_topk(
    sc_raw: torch.Tensor,
    sorted_to_raw: torch.Tensor,
    pos_pair_chunks: Sequence[torch.Tensor],
    frm_pair_chunks: Sequence[torch.Tensor],
    yx_pair_chunks: Sequence[torch.Tensor],
    mod_pair_chunks: Sequence[torch.Tensor],
    chunk_np: torch.Tensor,
    n_kv: int,
    tok_tot: int,
    uniq_u: torch.Tensor,
    span_start: torch.Tensor,
    span_end: torch.Tensor,
    excl_pos_sorted: Optional[torch.Tensor],
    k_take: int,
    n_threads: Optional[int] = None,
) -> torch.Tensor:
    assert ensure_built(), f"AVX-512 bridge unavailable: {_BUILD_ERROR}"
    num_u = int(uniq_u.numel())
    n_chunks = len(pos_pair_chunks)
    ex_len = int(excl_pos_sorted.shape[-1]) if (excl_pos_sorted is not None and excl_pos_sorted.numel() > 0) else 0
    ex_ptr = ctypes.c_void_p(excl_pos_sorted.data_ptr()) if ex_len > 0 else ctypes.c_void_p(0)
    out_raw = torch.empty((1, n_kv, int(k_take)), dtype=torch.int64)
    rc = _LIB.c3_fused_expand_2d3d_topk(
        ctypes.c_void_p(sc_raw.data_ptr()),
        ctypes.c_void_p(sorted_to_raw.data_ptr()),
        _ptr_array(pos_pair_chunks), _ptr_array(frm_pair_chunks),
        _ptr_array(yx_pair_chunks), _ptr_array(mod_pair_chunks),
        ctypes.c_void_p(chunk_np.data_ptr()),
        n_chunks, n_kv, int(tok_tot), num_u,
        ctypes.c_void_p(uniq_u.data_ptr()),
        ctypes.c_void_p(span_start.data_ptr()),
        ctypes.c_void_p(span_end.data_ptr()),
        ex_ptr, ex_len, int(k_take),
        ctypes.c_void_p(out_raw.data_ptr()),
        THREADS if n_threads is None else int(n_threads),
    )
    if rc != 0:
        raise RuntimeError(f"c3_fused_expand_2d3d_topk failed with rc={rc}")
    return out_raw


ensure_built()
