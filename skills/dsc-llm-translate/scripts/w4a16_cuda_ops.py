#!/usr/bin/env python3
"""Python loader and wrappers for SM 6.1 W4A16 Fused GEMV & Door 3 C2 CUDA kernels."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sysconfig
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_KERNEL_DIR = Path(__file__).resolve().parent / "w4a16_cuda_kernels"
_CU_PATH = _KERNEL_DIR / "w4a16_gemv_sm61.cu"
_CPP_PATH = _KERNEL_DIR / "w4a16_driver_ext.cpp"
_CUBIN_PATH = _KERNEL_DIR / "w4a16_gemv_sm61.cubin"
_NVCC = "/usr/local/cuda-11.8/bin/nvcc"

_EXT = None


def get_w4a16_ext():
    """Compile SM 6.1 cubin & direct g++ pybind11 C++ Driver extension (no setuptools needed)."""
    global _EXT
    if _EXT is not None:
        return _EXT

    if (not _CUBIN_PATH.exists()) or (_CU_PATH.stat().st_mtime > _CUBIN_PATH.stat().st_mtime):
        subprocess.run(
            [
                _NVCC,
                "-O3",
                "--use_fast_math",
                "-arch=sm_61",
                "-cubin",
                str(_CU_PATH),
                "-o",
                str(_CUBIN_PATH),
            ],
            check=True,
        )

    build_dir = _KERNEL_DIR / "_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    mod_name = "w4a16_driver_sm61_ext"
    so_path = build_dir / f"{mod_name}{ext_suffix}"

    if (not so_path.exists()) or (_CPP_PATH.stat().st_mtime > so_path.stat().st_mtime):
        torch_dir = Path(torch.__file__).resolve().parent
        torch_inc = torch_dir / "include"
        torch_api_inc = torch_inc / "torch" / "csrc" / "api" / "include"
        torch_lib = torch_dir / "lib"
        py_inc = sysconfig.get_paths()["include"]
        cxx11_abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", False))

        libcuda_dir = "/usr/lib/x86_64-linux-gnu"
        if not os.path.exists(os.path.join(libcuda_dir, "libcuda.so.1")):
            libcuda_dir = "/usr/lib/wsl/lib"

        cmd = [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-DTORCH_EXTENSION_NAME={mod_name}",
            f"-D_GLIBCXX_USE_CXX11_ABI={cxx11_abi}",
            f"-I{py_inc}",
            f"-I{torch_inc}",
            f"-I{torch_api_inc}",
            "-I/usr/local/cuda-11.8/include",
            str(_CPP_PATH),
            "-o",
            str(so_path),
            f"-L{torch_lib}",
            "-lc10",
            "-ltorch",
            "-ltorch_cpu",
            "-ltorch_python",
            f"-Wl,-rpath,{torch_lib}",
            f"-L{libcuda_dir}",
            "-l:libcuda.so.1",
        ]
        subprocess.run(cmd, check=True)

    spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
    assert spec is not None and spec.loader is not None
    _EXT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_EXT)

    # Ensure CUDA primary context is active before cuModuleLoadData
    torch.cuda.init()
    _ = torch.empty(1, device="cuda")
    _EXT.init_module(str(_CUBIN_PATH))
    return _EXT


def w4a16_gemv_f16(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    col_scale: Optional[torch.Tensor] = None,
    variant: int = -1,
) -> torch.Tensor:
    ext = get_w4a16_ext()
    out = torch.empty((*x.shape[:-1], qweight.shape[0]), device=x.device, dtype=torch.float16)
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    ext.gemv_f16(
        x.contiguous(),
        col_scale.contiguous() if col_scale is not None else None,
        qweight,
        scales,
        biases,
        out,
        variant,
        stream_ptr,
    )
    return out


def w4a16_gemv_f32(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    col_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    ext = get_w4a16_ext()
    out = torch.empty((*x.shape[:-1], qweight.shape[0]), device=x.device, dtype=torch.float32)
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    ext.gemv_f32(
        x.contiguous(),
        col_scale.contiguous() if col_scale is not None else None,
        qweight,
        scales,
        biases,
        out,
        stream_ptr,
    )
    return out


def w4a16_dequant_f16(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
) -> torch.Tensor:
    ext = get_w4a16_ext()
    m = qweight.shape[0]
    k = qweight.shape[1] * 64
    w_out = torch.empty((m, k), device=qweight.device, dtype=torch.float16)
    stream_ptr = torch.cuda.current_stream(qweight.device).cuda_stream
    ext.dequant_f16(qweight, scales, biases, w_out, stream_ptr)
    return w_out


def door3_c2_readout_t1(
    q_f16: torch.Tensor,
    c2_k_f16: torch.Tensor,
    c2_v_f16: torch.Tensor,
    c2_sal: Optional[torch.Tensor] = None,
    krein_theta: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(attn_c2 [1, H, 1, 128] FP32, lse_c2 [1, H, 1, 1] FP32)` for single-token decode."""
    ext = get_w4a16_ext()
    h = q_f16.shape[1]
    d = q_f16.shape[3]
    attn_out = torch.empty((1, h, 1, d), device=q_f16.device, dtype=torch.float32)
    lse_out = torch.empty((1, h, 1, 1), device=q_f16.device, dtype=torch.float32)
    stream_ptr = torch.cuda.current_stream(q_f16.device).cuda_stream
    ext.door3_c2_readout_t1(
        q_f16.contiguous(),
        c2_k_f16.contiguous(),
        c2_v_f16.contiguous(),
        c2_sal.float().contiguous() if c2_sal is not None else None,
        krein_theta.float().contiguous() if krein_theta is not None else None,
        attn_out,
        lse_out,
        stream_ptr,
    )
    return attn_out, lse_out


def _transfer_layer_state(
    st_src: Dict[str, Optional[object]],
    target_device: torch.device,
    clone: bool = True,
) -> Dict[str, Optional[object]]:
    """Clone or move a layer state dict while preserving zero-copy SSB vacuum views."""
    st_out: Dict[str, Optional[object]] = {}
    for k, v in st_src.items():
        if k in ("c2_vac_vis", "c2_vac_holo"):
            continue
        if isinstance(v, torch.Tensor):
            t = v.detach()
            if k in ("c2_ku_i8", "c2_syn_i8") and st_src.get("c2_exact_mode", False):
                t = t.cpu() if t.device.type != "cpu" else (t.clone() if clone else t)
            elif k in ("c2_k", "c2_v") and target_device.type == "cuda":
                t = t.to(device=target_device, dtype=torch.float16).contiguous()
            elif t.device != target_device:
                t = t.to(device=target_device).contiguous()
            elif clone:
                t = t.clone()
            st_out[k] = t
        elif k in ("c2_ku_chunks", "c2_syn_chunks"):
            st_out[k] = list(v) if isinstance(v, list) else v
        elif hasattr(v, "shallow_copy"):
            st_out[k] = v.shallow_copy()
        else:
            st_out[k] = v

    vac_vis_src = st_src.get("c2_vac_vis")
    vac_holo_src = st_src.get("c2_vac_holo")
    if isinstance(vac_vis_src, dict):
        vac_vis_out: Dict[str, torch.Tensor] = {}
        vac_holo_out: Optional[Dict[str, torch.Tensor]] = {} if isinstance(vac_holo_src, dict) else None
        n_vis = int(vac_vis_src["k"].shape[2]) if "k" in vac_vis_src else 0

        for kk in ("k", "v", "sc", "sal", "ku", "ku_i8", "syn_i8", "pos"):
            backing = st_out.get(f"c2_{kk}")
            if isinstance(backing, torch.Tensor):
                if vac_holo_out is not None:
                    vac_vis_out[kk] = backing[:, :, :n_vis]
                    vac_holo_out[kk] = backing[:, :, n_vis:]
                else:
                    vac_vis_out[kk] = backing

        for mk in ("syn_u", "sc_m"):
            if mk in vac_vis_src and isinstance(vac_vis_src[mk], torch.Tensor):
                su = vac_vis_src[mk].detach()
                vac_vis_out[mk] = (
                    su.to(device=target_device).contiguous()
                    if su.device != target_device
                    else (su.clone() if clone else su)
                )
        if vac_holo_out is not None and isinstance(vac_holo_src, dict):
            for mk in ("syn_u", "sc_m"):
                if mk in vac_holo_src and isinstance(vac_holo_src[mk], torch.Tensor):
                    su_h = vac_holo_src[mk].detach()
                    vac_holo_out[mk] = (
                        su_h.to(device=target_device).contiguous()
                        if su_h.device != target_device
                        else (su_h.clone() if clone else su_h)
                    )

        st_out["c2_vac_vis"] = vac_vis_out
        st_out["c2_vac_holo"] = vac_holo_out
    else:
        st_out["c2_vac_vis"] = None
        st_out["c2_vac_holo"] = None

    return st_out


class ThreeDoorFastDecodeSession:
    """Zero-sync C++/CUDA T=1 decode session with amortized Door 2 batch flush.

    Executes all N transformer layers + final RMSNorm + lm_head in a single C++ Driver API
    entrypoint (`ThreeDoorCppRunner.step_t1`) using pre-allocated workspace and fixed window
    buffers, amortizing `_door2_evict_into_c2` to once every `flush_stride` (default 64) tokens.
    """

    def __init__(
        self,
        model,
        base_states=None,
        pos_start: int = 0,
        flush_stride: int = 64,
        enable_door1_guard: bool = True,
        enable_holographic_guard: bool = False,
        guard_words_per_page: int = 16,
        take_ownership: bool = False,
        guard_verify_stride: int = 1,
        guard_rolling_stripes: int = 1,
        guard_async: bool = False,
    ):
        assert model.mode == "three_door", "ThreeDoorFastDecodeSession requires mode='three_door'"
        assert model.tcfg.door3_exact_passthrough, (
            "ThreeDoorFastDecodeSession supports Zero-Awakening exact passthrough mode"
        )
        self.model = model
        self.tcfg = model.tcfg
        self.device = model.embed_tokens.qweight.device
        assert self.device.type == "cuda", "ThreeDoorFastDecodeSession requires CUDA model"

        self.win = int(self.tcfg.window_size)
        self.sink_cap = int(self.tcfg.sink_size)
        self.flush_stride = max(1, int(flush_stride))
        self.max_win = self.win + self.flush_stride
        assert self.max_win + self.sink_cap <= 1028, (
            f"max_win ({self.max_win}) + sink_cap ({self.sink_cap}) exceeds fused_local_gqa_t1 sm_scores[1028]"
        )
        self.use_imp = 1 if self.tcfg.door2_imp_weight > 0.0 else 0
        self.enable_door1_guard = bool(enable_door1_guard)
        self.enable_holographic_guard = bool(enable_holographic_guard)
        self.guard_words_per_page = int(guard_words_per_page)
        self.guard_verify_stride = max(1, int(guard_verify_stride))
        self.guard_rolling_stripes = max(1, int(guard_rolling_stripes))
        self.guard_async = bool(guard_async)
        self._guard_step_idx = 0
        self._guard_inflight_stripe: Optional[int] = None
        self._guard_stream = torch.cuda.Stream(device=self.device) if self.guard_async else None
        self._ev_main_ready = torch.cuda.Event() if self.guard_async else None
        self._ev_d2h_done = torch.cuda.Event() if self.guard_async else None
        self.door1_median = max(float(model.door1_median_norm.item()), 1e-4)
        self.door1_thresh = self.door1_median * float(self.tcfg.door1_sigma_mult)
        self.door1_cayley_mode = 1 if getattr(self.tcfg, "door1_mode", "cayley_xi") == "cayley_xi" else 0
        self.holo_guard = None
        self._holo_guards: List = []
        self._holo_anchor_slots: List[int] = [0] * len(model.layers)
        self._stripe_specs: List[Tuple[List[int], List[int], List[int]]] = []
        self._turn_mark: Optional[Dict] = None
        self.guard_stats: Dict[str, float] = {
            "verify_calls": 0,
            "healed_words_total": 0,
            "seal_calls": 0,
            "rollbacks": 0,
            "last_verify_us": 0.0,
        }

        l0 = model.layers[0]
        self.num_heads = int(l0.num_heads)
        self.num_kv = int(l0.num_kv_heads)
        self.head_dim = int(l0.head_dim)
        self.hidden_size = int(model.hidden_size)
        self.inter = int(l0.f3_gate.out_features)
        self.vocab_size = int(model.vocab_size)
        assert self.head_dim == 128, f"SM 6.1 fused attention kernels require head_dim=128, got {self.head_dim}"

        ext = get_w4a16_ext()
        lm = model.lm_head
        self.runner = ext.ThreeDoorCppRunner(
            self.hidden_size,
            self.num_heads,
            self.num_kv,
            self.head_dim,
            self.inter,
            self.vocab_size,
            self.win,
            self.sink_cap,
            self.max_win,
            self.use_imp,
            float(model.rms_eps),
            model.inv_freq.to(self.device),
            lm.qweight,
            lm.scales,
            lm.biases,
            lm.absorbed_col_scale,
        )

        self.pos = int(pos_start)
        self.n_win = 0
        self.pos_win_0 = 0
        self.win_bufs = []
        self.layer_states = []

        for li, layer in enumerate(model.layers):
            st_src = base_states[li] if (base_states is not None and base_states[li] is not None) else layer._init_state()
            st = _transfer_layer_state(st_src, self.device, clone=(not take_ownership))

            if self.sink_cap > 0:
                k_sink = torch.zeros((1, self.num_kv, self.sink_cap, 128), device=self.device, dtype=torch.float16)
                v_sink = torch.zeros((1, self.num_kv, self.sink_cap, 128), device=self.device, dtype=torch.float16)
                if st["k_sink"] is not None and st["k_sink"].shape[2] > 0:
                    n_s = min(self.sink_cap, int(st["k_sink"].shape[2]))
                    k_sink[:, :, :n_s, :].copy_(st["k_sink"][:, :, :n_s, :].to(torch.float16))
                    v_sink[:, :, :n_s, :].copy_(st["v_sink"][:, :, :n_s, :].to(torch.float16))
            else:
                k_sink, v_sink = None, None

            k_win = torch.empty((1, self.num_kv, self.max_win, 128), device=self.device, dtype=torch.float16)
            kp_win = torch.empty((1, self.num_kv, self.max_win, 128), device=self.device, dtype=torch.float16)
            v_win = torch.empty((1, self.num_kv, self.max_win, 128), device=self.device, dtype=torch.float16)
            imp_win = (
                torch.zeros((1, self.num_kv, self.max_win), device=self.device, dtype=torch.float32)
                if self.use_imp
                else None
            )

            n0 = int(st["k_win"].shape[2]) if st["k_win"] is not None else 0
            assert n0 <= self.win, f"Initial state window {n0} exceeds window_size {self.win}"
            if n0 > 0:
                k_win[:, :, :n0, :].copy_(st["k_win"].to(torch.float16))
                kp_win[:, :, :n0, :].copy_(st["kp_win"].to(torch.float16))
                v_win[:, :, :n0, :].copy_(st["v_win"].to(torch.float16))
                if imp_win is not None and st["imp_win"] is not None:
                    imp_win[:, :, :n0].copy_(st["imp_win"].to(torch.float32))
                if li == 0:
                    self.n_win = n0
                    self.pos_win_0 = int(st["pos_win"][0].item())

            self.win_bufs.append({
                "k_sink": k_sink,
                "v_sink": v_sink,
                "k_win": k_win,
                "kp_win": kp_win,
                "v_win": v_win,
                "imp_win": imp_win,
            })
            self.layer_states.append(st)

            c2_k_run = st["c2_k_eff"] if st.get("c2_k_eff") is not None else st["c2_k"]
            c2_v_run = st["c2_v_eff"] if st.get("c2_v_eff") is not None else st["c2_v"]
            self.runner.add_layer(
                layer.q_proj.qweight, layer.q_proj.scales, layer.q_proj.biases, layer.q_proj.absorbed_col_scale,
                layer.k_proj.qweight, layer.k_proj.scales, layer.k_proj.biases, layer.k_proj.absorbed_col_scale,
                layer.v_proj.qweight, layer.v_proj.scales, layer.v_proj.biases, layer.v_proj.absorbed_col_scale,
                layer.o_proj.qweight, layer.o_proj.scales, layer.o_proj.biases, layer.o_proj.absorbed_col_scale,
                layer.f3_gate.qweight, layer.f3_gate.scales, layer.f3_gate.biases, layer.f3_gate.absorbed_col_scale,
                layer.f3_up.qweight, layer.f3_up.scales, layer.f3_up.biases, layer.f3_up.absorbed_col_scale,
                layer.f3_down.qweight, layer.f3_down.scales, layer.f3_down.biases, layer.f3_down.absorbed_col_scale,
                k_sink, v_sink, k_win, kp_win, v_win, imp_win,
                c2_k_run, c2_v_run,
            )

        self.tok_buf = torch.empty((1, 1), device=self.device, dtype=torch.long)
        self.logits_out = torch.empty((1, 1, self.vocab_size), device=self.device, dtype=torch.float16)

        if self.enable_holographic_guard:
            self._init_holographic_guard()
            self._seal_c2_anchors()

    def _init_holographic_guard(self) -> None:
        from rust_holographic_guard import RustC2PageGuard

        n_layers = len(self.model.layers)
        self._holo_guards = [
            RustC2PageGuard(
                num_layers=n_layers,
                words_per_page=self.guard_words_per_page,
                seed=0x9E3779B97F4A7C15 + si * 0x1000003,
            )
            for si in range(self.guard_rolling_stripes)
        ]
        self.holo_guard = self._holo_guards[0]
        n_fp16 = 3 * self.guard_words_per_page
        self._guard_cpu_pins = [
            torch.empty((n_layers, n_fp16), device="cpu", dtype=torch.float16, pin_memory=True)
            for _ in range(self.guard_rolling_stripes)
        ]
        self._guard_cpu_pin = self._guard_cpu_pins[0]
        self._guard_da = np.zeros(8, dtype=np.uint64)
        self._guard_db = np.zeros(8, dtype=np.uint64)

    def _select_anchor_slots(self) -> None:
        n_layers = len(self.layer_states)
        base_slots = [0] * n_layers
        sal_idx_pos, sal_tensors = [], []
        for li, st in enumerate(self.layer_states):
            c2_k = st.get("c2_k_eff") if st.get("c2_k_eff") is not None else st.get("c2_k")
            if c2_k is None or c2_k.shape[2] == 0:
                continue
            sal = st.get("c2_sal")
            if sal is not None and sal.shape[2] == c2_k.shape[2]:
                sal_idx_pos.append(li)
                sal_tensors.append(torch.argmax(sal.mean(dim=(0, 1))))
        if sal_tensors:
            vals = torch.stack(sal_tensors).tolist()
            for li, v in zip(sal_idx_pos, vals):
                base_slots[li] = int(v)
        self._holo_anchor_slots = base_slots

        self._stripe_specs = []
        for si in range(self.guard_rolling_stripes):
            slots_s = [(base_slots[li] + si) for li in range(n_layers)]
            heads_s = [(si % self.num_kv) for _ in range(n_layers)]
            offs_s = [((si * 12) % 104) for _ in range(n_layers)]
            self._stripe_specs.append((slots_s, heads_s, offs_s))

    def _extract_anchor_pages(self, stripe_idx: int = 0, sync: bool = True) -> Tuple[bool, np.ndarray]:
        if stripe_idx == 0 and self.guard_rolling_stripes == 1 and sync:
            stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
            has_any = self.runner.extract_c2_anchors_f16(
                self._holo_anchor_slots,
                self._guard_cpu_pin,
                stream_ptr,
            )
            return bool(has_any), self._guard_cpu_pin.numpy()
        slots_s, heads_s, offs_s = self._stripe_specs[stripe_idx]
        pin_buf = self._guard_cpu_pins[stripe_idx]
        if self.guard_async and not sync and self._guard_stream is not None:
            self._ev_main_ready.record(torch.cuda.current_stream(self.device))
            self._guard_stream.wait_event(self._ev_main_ready)
            has_any = self.runner.extract_c2_stripe_f16(
                slots_s, heads_s, offs_s, pin_buf, self._guard_stream.cuda_stream, False
            )
            self._ev_d2h_done.record(self._guard_stream)
            return bool(has_any), pin_buf.numpy()
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        has_any = self.runner.extract_c2_stripe_f16(
            slots_s, heads_s, offs_s, pin_buf, stream_ptr, sync
        )
        return bool(has_any), pin_buf.numpy()

    def _write_back_healed_pages(self, healed_np: np.ndarray, status: np.ndarray, stripe_idx: int = 0) -> None:
        healed_t = torch.from_numpy(np.ascontiguousarray(healed_np)).to(device=self.device, dtype=torch.float16)
        slots_s, heads_s, offs_s = self._stripe_specs[stripe_idx]
        for li, rc in enumerate(status):
            if rc <= 0:
                continue
            st = self.layer_states[li]
            c2_k = st.get("c2_k_eff") if st.get("c2_k_eff") is not None else st.get("c2_k")
            c2_v = st.get("c2_v_eff") if st.get("c2_v_eff") is not None else st.get("c2_v")
            if c2_k is None or c2_k.shape[2] == 0:
                continue
            m = slots_s[li] % int(c2_k.shape[2])
            kv_h = heads_s[li] % self.num_kv
            d_off = offs_s[li]
            c2_k[0, kv_h, m, d_off : d_off + 24].copy_(healed_t[li, :24])
            c2_v[0, kv_h, m, d_off : d_off + 24].copy_(healed_t[li, 24:48])
            self.runner.update_layer_c2(li, c2_k, c2_v)

    @torch.no_grad()
    def _seal_c2_anchors(self) -> None:
        if not self.enable_holographic_guard or not self._holo_guards:
            return
        self._guard_inflight_stripe = None
        self._select_anchor_slots()
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        extracted = []
        for si, g in enumerate(self._holo_guards):
            slots_s, heads_s, offs_s = self._stripe_specs[si]
            pin_buf = self._guard_cpu_pins[si]
            has_any = self.runner.extract_c2_stripe_f16(slots_s, heads_s, offs_s, pin_buf, stream_ptr, False)
            if has_any:
                extracted.append((si, g, pin_buf))
        if extracted:
            torch.cuda.current_stream(self.device).synchronize()
            for _, g, pin_buf in extracted:
                g.seal_fp16_pages(pin_buf.numpy())
                self.guard_stats["seal_calls"] += 1

    def _verify_stripe_sync(self, stripe_idx: int) -> int:
        g = self._holo_guards[stripe_idx]
        if not g.sealed:
            return 0
        import time as _time
        t0 = _time.perf_counter()
        has_any, pages_np = self._extract_anchor_pages(stripe_idx=stripe_idx, sync=True)
        if not has_any:
            return 0
        healed_cnt, healed_np, status = g.verify_and_heal_fp16_pages(pages_np)
        if healed_cnt > 0:
            self._write_back_healed_pages(healed_np, status, stripe_idx=stripe_idx)
            self.guard_stats["healed_words_total"] += int(healed_cnt)
        self.guard_stats["verify_calls"] += 1
        self.guard_stats["last_verify_us"] = (_time.perf_counter() - t0) * 1e6
        return int(healed_cnt)

    def _finish_inflight_async_verify(self) -> int:
        if self._guard_inflight_stripe is None:
            return 0
        si = self._guard_inflight_stripe
        self._guard_inflight_stripe = None
        g = self._holo_guards[si]
        if not g.sealed:
            return 0
        self._ev_d2h_done.synchronize()
        pages_np = self._guard_cpu_pins[si].numpy()
        healed_cnt, healed_np, status = g.verify_and_heal_fp16_pages(pages_np)
        if healed_cnt > 0:
            self._write_back_healed_pages(healed_np, status, stripe_idx=si)
            self.guard_stats["healed_words_total"] += int(healed_cnt)
        self.guard_stats["verify_calls"] += 1
        return int(healed_cnt)

    @torch.no_grad()
    def verify_and_heal_c2(self) -> int:
        """Verify live C2 anchor pages on GPU via Rust C-ABI; bit-exact heal if corrupted."""
        if not self.enable_holographic_guard or not self._holo_guards:
            return 0
        si = (self._guard_step_idx // self.guard_verify_stride) % self.guard_rolling_stripes
        if not self.guard_async:
            return self._verify_stripe_sync(si)
        healed = self._finish_inflight_async_verify()
        if self._holo_guards[si].sealed:
            has_any, _ = self._extract_anchor_pages(stripe_idx=si, sync=False)
            if has_any:
                self._guard_inflight_stripe = si
        return healed

    @torch.no_grad()
    def verify_and_heal_all_stripes(self) -> int:
        """Synchronously verify and bit-exact heal ALL rolling stripes across all KV heads."""
        if not self.enable_holographic_guard or not self._holo_guards:
            return 0
        total = self._finish_inflight_async_verify()
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        queued = []
        for si, g in enumerate(self._holo_guards):
            if not g.sealed:
                continue
            slots_s, heads_s, offs_s = self._stripe_specs[si]
            pin_buf = self._guard_cpu_pins[si]
            has_any = self.runner.extract_c2_stripe_f16(slots_s, heads_s, offs_s, pin_buf, stream_ptr, False)
            if has_any:
                queued.append((si, g, pin_buf))
        if queued:
            import time as _time
            t0 = _time.perf_counter()
            torch.cuda.current_stream(self.device).synchronize()
            for si, g, pin_buf in queued:
                healed_cnt, healed_np, status = g.verify_and_heal_fp16_pages(pin_buf.numpy())
                if healed_cnt > 0:
                    self._write_back_healed_pages(healed_np, status, stripe_idx=si)
                    self.guard_stats["healed_words_total"] += int(healed_cnt)
                    total += int(healed_cnt)
                self.guard_stats["verify_calls"] += 1
            self.guard_stats["last_verify_us"] = (_time.perf_counter() - t0) * 1e6
        return int(total)

    @torch.no_grad()
    def inject_c2_multihead_tamper_for_test(self, corrupt_val: float = 65504.0, layers: Optional[List[int]] = None) -> int:
        """Corrupt 3 scalars in EVERY rolling stripe (spanning all 8 KV heads & all 32 layers)."""
        n_corrupted = 0
        layer_ids = layers if layers is not None else list(range(len(self.layer_states)))
        val_t = torch.full((3,), corrupt_val, device=self.device, dtype=torch.float16)
        for si in range(self.guard_rolling_stripes):
            slots_s, heads_s, offs_s = self._stripe_specs[si]
            for li in layer_ids:
                st = self.layer_states[li]
                c2_k = st.get("c2_k_eff") if st.get("c2_k_eff") is not None else st.get("c2_k")
                c2_v = st.get("c2_v_eff") if st.get("c2_v_eff") is not None else st.get("c2_v")
                if c2_k is None or c2_k.shape[2] == 0:
                    continue
                m = slots_s[li] % int(c2_k.shape[2])
                kv_h = heads_s[li] % self.num_kv
                d_off = offs_s[li]
                c2_k[0, kv_h, m, d_off : d_off + 3].copy_(val_t)
                c2_v[0, kv_h, m, d_off : d_off + 3].copy_(val_t)
                n_corrupted += 6
        return n_corrupted

    @torch.no_grad()
    def recall_from_c3_for_query(self, q_ids: torch.Tensor) -> int:
        """Run on-demand CPU C3 Cold Archive recall for query tokens and update C++ runner pointers."""
        if not getattr(self.tcfg, "enable_c3_archive", False):
            return 0
        from three_door_dsc_engine import apply_rope, compute_rope_cos_sin, rms_norm_param_free
        ids_t = q_ids.to(self.device)
        x = self.model.embed_tokens(ids_t, dtype=torch.float16)
        cos, sin = compute_rope_cos_sin(self.model.inv_freq.to(self.device), self.pos, ids_t.shape[1], torch.float16)
        recalled_layers = 0
        for li, layer in enumerate(self.model.layers):
            st = self.layer_states[li]
            c3 = st.get("c3_archive")
            if c3 is not None and c3.total_tokens > 0 and st.get("c2_k") is not None:
                normed = rms_norm_param_free(x, self.tcfg.rms_eps)
                q_pre = layer.q_proj(normed).view(1, ids_t.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
                k_pre = layer.k_proj(normed).view(1, ids_t.shape[1], self.num_kv, self.head_dim).transpose(1, 2)
                q, _ = apply_rope(q_pre, k_pre, cos, sin)
                rk, rv, rp = c3.recall_topk(
                    q,
                    top_k=int(getattr(self.tcfg, "c3_recall_slots", 256)),
                    span_left=16,
                    span_right=4,
                    exclude_pos=st.get("c2_pos"),
                )
                if rk is not None:
                    st["c2_recall_k"], st["c2_recall_v"], st["c2_recall_pos"] = rk, rv, rp
                    st["c2_k_eff"] = torch.cat([st["c2_k"], rk], dim=2).contiguous()
                    st["c2_v_eff"] = torch.cat([st["c2_v"], rv], dim=2).contiguous()
                    st["c2_pos_eff"] = torch.cat([st["c2_pos"], rp], dim=2).contiguous()
                    self.runner.update_layer_c2(li, st["c2_k_eff"], st["c2_v_eff"])
                    recalled_layers += 1
        return recalled_layers

    @torch.no_grad()
    def inject_c2_tamper_for_test(self, corrupt_val: float = 65504.0, layers: Optional[List[int]] = None) -> int:
        """Inject simulated dual-word memory corruption into C2 anchor head-0 k & v slices."""
        n_corrupted = 0
        layer_ids = layers if layers is not None else list(range(len(self.layer_states)))
        val_t = torch.full((3,), corrupt_val, device=self.device, dtype=torch.float16)
        for li in layer_ids:
            st = self.layer_states[li]
            c2_k = st.get("c2_k")
            c2_v = st.get("c2_v")
            if c2_k is None or c2_k.shape[2] == 0:
                continue
            m = self._holo_anchor_slots[li] % int(c2_k.shape[2])
            c2_k[0, 0, m, :3].copy_(val_t)
            c2_v[0, 0, m, :3].copy_(val_t)
            n_corrupted += 6
        return n_corrupted

    @torch.no_grad()
    def mark_turn(self) -> None:
        """Start a snapshot-free branching conversation checkpoint (Rust Module XII rollback)."""
        imp_snap = [
            (wb["imp_win"][:, :, :self.n_win].clone() if (wb["imp_win"] is not None and self.n_win > 0) else None)
            for wb in self.win_bufs
        ]
        self._turn_mark = {
            "pos": self.pos,
            "n_win": self.n_win,
            "pos_win_0": self.pos_win_0,
            "imp_snap": imp_snap,
            "turn_deltas": [],
            "flush_backup": None,
        }

    def _capture_lazy_flush_backup(self) -> None:
        """Capture pre-flush window/C2 state once in CPU RAM if a >64-token branch forces eviction."""
        if self._turn_mark is None or self._turn_mark["flush_backup"] is not None:
            return
        cpu_dev = torch.device("cpu")
        win_snap = [
            {
                "k_win": wb["k_win"][:, :, :self.n_win, :].detach().to(cpu_dev).clone(),
                "kp_win": wb["kp_win"][:, :, :self.n_win, :].detach().to(cpu_dev).clone(),
                "v_win": wb["v_win"][:, :, :self.n_win, :].detach().to(cpu_dev).clone(),
                "imp_win": wb["imp_win"][:, :, :self.n_win].detach().to(cpu_dev).clone()
                if wb["imp_win"] is not None
                else None,
            }
            for wb in self.win_bufs
        ]
        st_snap = [_transfer_layer_state(st, cpu_dev, clone=True) for st in self.layer_states]
        self._turn_mark["flush_backup"] = {
            "n_win": self.n_win,
            "pos_win_0": self.pos_win_0,
            "win_snap": win_snap,
            "st_snap": st_snap,
        }

    @torch.no_grad()
    def rollback_to_mark(self) -> int:
        """Reverse all turn steps O(1) via Rust BidirectionalHolographicKernel & rewind P/C2 pointers."""
        if self._turn_mark is None:
            return 0
        mark = self._turn_mark
        n_rewound = len(mark["turn_deltas"])
        if self.holo_guard is not None:
            for da, db in reversed(mark["turn_deltas"]):
                self.holo_guard.turn_kernel.self_rollback_step(da, db)
            rc = self.holo_guard.turn_kernel.bidirectional_self_heal()
            if rc < 0:
                raise RuntimeError("Rust kernel bidirectional_self_heal failed after rollback")

        fb = mark.get("flush_backup")
        if fb is not None:
            n_fb = fb["n_win"]
            for li, wb in enumerate(self.win_bufs):
                ws = fb["win_snap"][li]
                wb["k_win"][:, :, :n_fb, :].copy_(ws["k_win"].to(self.device))
                wb["kp_win"][:, :, :n_fb, :].copy_(ws["kp_win"].to(self.device))
                wb["v_win"][:, :, :n_fb, :].copy_(ws["v_win"].to(self.device))
                if wb["imp_win"] is not None:
                    wb["imp_win"].zero_()
                    if ws["imp_win"] is not None:
                        wb["imp_win"][:, :, :n_fb].copy_(ws["imp_win"].to(self.device))
                self.layer_states[li] = _transfer_layer_state(fb["st_snap"][li], self.device, clone=False)
                self.runner.update_layer_c2(li, self.layer_states[li]["c2_k"], self.layer_states[li]["c2_v"])

        self.pos = mark["pos"]
        self.n_win = mark["n_win"]
        self.pos_win_0 = mark["pos_win_0"]
        for li, wb in enumerate(self.win_bufs):
            if wb["imp_win"] is not None:
                wb["imp_win"].zero_()
                snap_i = mark["imp_snap"][li]
                if snap_i is not None:
                    wb["imp_win"][:, :, :self.n_win].copy_(snap_i)

        if self.enable_holographic_guard:
            if fb is not None:
                self._seal_c2_anchors()
            else:
                self.verify_and_heal_all_stripes()

        self._turn_mark = None
        self.guard_stats["rollbacks"] += 1
        return n_rewound

    def _record_turn_step(self, token_id: int) -> None:
        if self._turn_mark is None:
            return
        if self.holo_guard is not None:
            da = np.empty(8, dtype=np.uint64)
            db = np.empty(8, dtype=np.uint64)
            base_a = (int(token_id) & 0xFFFFFFFF) + 1
            base_b = (int(self.pos) & 0xFFFFFFFF) + 1
            for j in range(8):
                da[j] = (base_a * (j + 1)) & 0xFFFFFFFFFFFF
                db[j] = (base_b * (j + 3)) & 0xFFFFFFFFFFFF
            self.holo_guard.turn_kernel.execute_step(da, db)
            self._turn_mark["turn_deltas"].append((da, db))
        else:
            self._turn_mark["turn_deltas"].append((None, None))

    def _flush_oldest_to_c2(self) -> None:
        flush_n = self.n_win - self.win
        if flush_n <= 0:
            return
        if self._turn_mark is not None:
            self._capture_lazy_flush_backup()
        if self.enable_holographic_guard and self.holo_guard is not None and self.holo_guard.sealed:
            self.verify_and_heal_all_stripes()
        pos_ev = torch.arange(self.pos_win_0, self.pos_win_0 + flush_n, device=self.device, dtype=torch.long)
        for li, layer in enumerate(self.model.layers):
            wb = self.win_bufs[li]
            st = self.layer_states[li]
            imp_ev = wb["imp_win"][:, :, :flush_n] if wb["imp_win"] is not None else None
            layer._door2_evict_into_c2(
                wb["k_win"][:, :, :flush_n, :],
                wb["kp_win"][:, :, :flush_n, :],
                wb["v_win"][:, :, :flush_n, :],
                pos_ev,
                st,
                imp_evict=imp_ev,
            )
            # Clone slice before copying to avoid overlapping CUDA memory race
            wb["k_win"][:, :, :self.win, :].copy_(wb["k_win"][:, :, flush_n:self.n_win, :].clone())
            wb["kp_win"][:, :, :self.win, :].copy_(wb["kp_win"][:, :, flush_n:self.n_win, :].clone())
            wb["v_win"][:, :, :self.win, :].copy_(wb["v_win"][:, :, flush_n:self.n_win, :].clone())
            if wb["imp_win"] is not None:
                wb["imp_win"][:, :, :self.win].copy_(wb["imp_win"][:, :, flush_n:self.n_win].clone())
            if st["c2_k"] is not None:
                st["c2_k"] = st["c2_k"].contiguous()
                st["c2_v"] = st["c2_v"].contiguous()
            self.runner.update_layer_c2(li, st["c2_k"], st["c2_v"])
        self.n_win = self.win
        self.pos_win_0 += flush_n
        if self.enable_holographic_guard:
            self._seal_c2_anchors()

    def close(self) -> None:
        """Release all GPU/CPU state references deterministically."""
        self._turn_mark = None
        if hasattr(self, "layer_states"):
            self.layer_states.clear()
        if hasattr(self, "win_bufs"):
            self.win_bufs.clear()
        self.runner = None
        self.holo_guard = None
        if hasattr(self, "_holo_guards"):
            self._holo_guards.clear()
        if hasattr(self, "_guard_cpu_pins"):
            self._guard_cpu_pins.clear()
        if hasattr(self, "_guard_cpu_pin"):
            self._guard_cpu_pin = None

    @torch.no_grad()
    def step(self, token_id: int) -> torch.Tensor:
        if self.enable_holographic_guard and self.holo_guard is not None and self.holo_guard.sealed:
            if (self._guard_step_idx % self.guard_verify_stride) == 0:
                self.verify_and_heal_c2()
            self._guard_step_idx += 1
        self.tok_buf.fill_(int(token_id))
        x_emb = self.model.embed_tokens(self.tok_buf, dtype=torch.float16)
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        self.runner.step_t1(
            x_emb,
            self.logits_out,
            self.pos,
            self.n_win,
            self.pos_win_0,
            self.enable_door1_guard,
            self.door1_thresh,
            self.door1_median,
            self.door1_cayley_mode,
            stream_ptr,
        )
        self._record_turn_step(token_id)
        self.n_win += 1
        self.pos += 1
        if self.n_win == self.max_win:
            self._flush_oldest_to_c2()
        return self.logits_out

    @torch.no_grad()
    def step_profiled(self, token_id: int) -> Tuple[torch.Tensor, dict]:
        guard_ms = 0.0
        if self.enable_holographic_guard and self.holo_guard is not None and self.holo_guard.sealed:
            if (self._guard_step_idx % self.guard_verify_stride) == 0:
                import time as _time
                tg0 = _time.perf_counter()
                self.verify_and_heal_c2()
                guard_ms = (_time.perf_counter() - tg0) * 1000.0
            self._guard_step_idx += 1
        self.tok_buf.fill_(int(token_id))
        x_emb = self.model.embed_tokens(self.tok_buf, dtype=torch.float16)
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        gemv_ms, loc_ms, d3_ms, fused_ms = self.runner.step_t1_profiled(
            x_emb,
            self.logits_out,
            self.pos,
            self.n_win,
            self.pos_win_0,
            self.enable_door1_guard,
            self.door1_thresh,
            self.door1_median,
            self.door1_cayley_mode,
            stream_ptr,
        )
        self._record_turn_step(token_id)
        self.n_win += 1
        self.pos += 1
        door2_flush_ms = 0.0
        if self.n_win == self.max_win:
            torch.cuda.synchronize(self.device)
            import time as _time
            t0 = _time.perf_counter()
            self._flush_oldest_to_c2()
            torch.cuda.synchronize(self.device)
            door2_flush_ms = (_time.perf_counter() - t0) * 1000.0
        return self.logits_out, {
            "gemv_ms": float(gemv_ms),
            "local_attn_ms": float(loc_ms),
            "door3_c2_ms": float(d3_ms),
            "fused_micro_ms": float(fused_ms),
            "door2_flush_ms": float(door2_flush_ms),
            "holo_guard_ms": float(guard_ms),
        }
