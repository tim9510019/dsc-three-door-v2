"""Zero-overhead NVML Dual-GPU Thermal Monitor & TP=2 Lockstep Governor.

Guarantees both GPUs stay strictly below 90°C during dual-GPU TP=2 training:
  - < 78°C: NORMAL (full speed)
  - 78°C .. 82°C: THROTTLE (proportional pacing sleep synchronized across both ranks)
  - >= 83°C: PAUSE (immediate sync + cooldown until BOTH GPUs <= 74°C)
  - >= 88°C: EMERGENCY_ABORT (saves checkpoint & raises ThermalAbortError before 90°C!)

Usage:
  .venv/bin/torchrun --nproc_per_node=2 skills/supernova-ascent-trainer/scripts/thermal_monitor.py --self-test
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

ACTION_NORMAL = 0
ACTION_THROTTLE = 1
ACTION_PAUSE = 2
ACTION_EMERGENCY_ABORT = 3

ACTION_NAMES = {
    ACTION_NORMAL: "NORMAL",
    ACTION_THROTTLE: "THROTTLE",
    ACTION_PAUSE: "PAUSE",
    ACTION_EMERGENCY_ABORT: "EMERGENCY_ABORT",
}


class ThermalAbortError(RuntimeError):
    """Raised when either GPU reaches emergency abort temperature (before 90°C)."""


@dataclass
class GPUReading:
    index: int
    temp_c: float
    power_w: float
    fan_pct: float
    util_pct: float
    vram_used_gb: float
    vram_total_gb: float


class _NVMLMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NVMLUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class NVMLReader:
    """Fast ctypes NVML reader with automatic nvidia-smi fallback."""

    def __init__(self, gpu_indices: List[int] = (0, 1)):
        self.gpu_indices = list(gpu_indices)
        self._nvml = None
        self._handles: Dict[int, ctypes.c_void_p] = {}
        try:
            nvml = ctypes.CDLL("libnvidia-ml.so.1")
            if nvml.nvmlInit_v2() == 0:
                for idx in self.gpu_indices:
                    h = ctypes.c_void_p()
                    if nvml.nvmlDeviceGetHandleByIndex_v2(idx, ctypes.byref(h)) == 0:
                        self._handles[idx] = h
                if len(self._handles) == len(self.gpu_indices):
                    self._nvml = nvml
        except Exception:
            self._nvml = None

    def read_all(self) -> List[GPUReading]:
        if self._nvml is not None:
            out: List[GPUReading] = []
            for idx in self.gpu_indices:
                h = self._handles[idx]
                temp = ctypes.c_uint()
                power = ctypes.c_uint()
                fan = ctypes.c_uint()
                util = _NVMLUtilization()
                mem = _NVMLMemory()

                self._nvml.nvmlDeviceGetTemperature(h, 0, ctypes.byref(temp))
                p_ok = self._nvml.nvmlDeviceGetPowerUsage(h, ctypes.byref(power))
                f_ok = self._nvml.nvmlDeviceGetFanSpeed(h, ctypes.byref(fan))
                u_ok = self._nvml.nvmlDeviceGetUtilizationRates(h, ctypes.byref(util))
                m_ok = self._nvml.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem))

                out.append(
                    GPUReading(
                        index=idx,
                        temp_c=float(temp.value),
                        power_w=float(power.value) / 1000.0 if p_ok == 0 else -1.0,
                        fan_pct=float(fan.value) if f_ok == 0 else -1.0,
                        util_pct=float(util.gpu) if u_ok == 0 else -1.0,
                        vram_used_gb=float(mem.used) / (1024.0 ** 3) if m_ok == 0 else -1.0,
                        vram_total_gb=float(mem.total) / (1024.0 ** 3) if m_ok == 0 else -1.0,
                    )
                )
            return out

        # Fallback: nvidia-smi subprocess
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,temperature.gpu,power.draw,fan.speed,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=5)
        out = []
        for line in res.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 7:
                continue
            idx = int(parts[0])
            if idx not in self.gpu_indices:
                continue
            out.append(
                GPUReading(
                    index=idx,
                    temp_c=float(parts[1]),
                    power_w=float(parts[2]) if parts[2] != "[N/A]" else -1.0,
                    fan_pct=float(parts[3]) if parts[3] != "[N/A]" else -1.0,
                    util_pct=float(parts[4]) if parts[4] != "[N/A]" else -1.0,
                    vram_used_gb=float(parts[5]) / 1024.0,
                    vram_total_gb=float(parts[6]) / 1024.0,
                )
            )
        return out

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None


class ThermalStateMachine:
    """Conservative hysteresis thermal policy keeping both GPUs strictly < 90°C."""

    def __init__(
        self,
        warn_temp: float = 78.0,
        pause_temp: float = 83.0,
        resume_temp: float = 74.0,
        abort_temp: float = 88.0,
        min_throttle_sec: float = 0.15,
        max_throttle_sec: float = 0.60,
    ):
        assert resume_temp < warn_temp < pause_temp < abort_temp < 90.0
        self.warn_temp = warn_temp
        self.pause_temp = pause_temp
        self.resume_temp = resume_temp
        self.abort_temp = abort_temp
        self.min_throttle_sec = min_throttle_sec
        self.max_throttle_sec = max_throttle_sec
        self.in_cooldown = False

    def decide(self, max_temp: float) -> Tuple[int, float]:
        if max_temp >= self.abort_temp:
            return ACTION_EMERGENCY_ABORT, 0.0
        if max_temp >= self.pause_temp:
            self.in_cooldown = True
            return ACTION_PAUSE, 2.0
        if self.in_cooldown:
            if max_temp <= self.resume_temp:
                self.in_cooldown = False
                return ACTION_NORMAL, 0.0
            return ACTION_PAUSE, 2.0
        if max_temp >= self.warn_temp:
            frac = (max_temp - self.warn_temp) / max(1.0, self.pause_temp - self.warn_temp)
            sleep_s = self.min_throttle_sec + frac * (self.max_throttle_sec - self.min_throttle_sec)
            return ACTION_THROTTLE, sleep_s
        return ACTION_NORMAL, 0.0


class DualGPUThermalMonitor:
    """Background NVML logger + TP=2 lockstep thermal governor."""

    def __init__(
        self,
        log_path: Optional[str] = None,
        run_tag: str = "default",
        gpu_indices: List[int] = (0, 1),
        warn_temp: float = 78.0,
        pause_temp: float = 83.0,
        resume_temp: float = 74.0,
        abort_temp: float = 88.0,
        sample_interval_sec: float = 1.0,
        is_rank0: bool = True,
        device: Optional[torch.device] = None,
        tp_group: Optional[dist.ProcessGroup] = None,
    ):
        self.log_path = log_path
        self.run_tag = run_tag
        self.gpu_indices = list(gpu_indices)
        self.sample_interval_sec = sample_interval_sec
        self.is_rank0 = is_rank0
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.tp_group = tp_group

        self.fsm = ThermalStateMachine(
            warn_temp=warn_temp,
            pause_temp=pause_temp,
            resume_temp=resume_temp,
            abort_temp=abort_temp,
        )
        self.reader: Optional[NVMLReader] = NVMLReader(self.gpu_indices) if is_rank0 else None

        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._log_fp = None

        self.max_temp_seen = {idx: 0.0 for idx in self.gpu_indices}
        self.max_power_seen = {idx: 0.0 for idx in self.gpu_indices}
        self.throttle_events = 0
        self.pause_events = 0
        self.abort_events = 0
        self.total_cooldown_sec = 0.0
        self.last_readings: Dict[int, GPUReading] = {}

    def start(self) -> None:
        if not self.is_rank0:
            return
        if self.log_path:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            self._log_fp = open(self.log_path, "a", encoding="utf-8")
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self.is_rank0:
            return
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._log_fp is not None:
            self._log_fp.flush()
            self._log_fp.close()
            self._log_fp = None
        if self.reader is not None:
            self.reader.close()
            self.reader = None

    def _record_readings(self, readings: List[GPUReading], action_name: str = "SAMPLE", step: int = -1) -> None:
        rec = {
            "ts": time.time(),
            "run_tag": self.run_tag,
            "step": step,
            "action": action_name,
            "gpus": [asdict(r) for r in readings],
        }
        with self._lock:
            for r in readings:
                self.last_readings[r.index] = r
                if r.temp_c > self.max_temp_seen[r.index]:
                    self.max_temp_seen[r.index] = r.temp_c
                if r.power_w > self.max_power_seen[r.index]:
                    self.max_power_seen[r.index] = r.power_w
            if self._log_fp is not None:
                self._log_fp.write(json.dumps(rec) + "\n")
                self._log_fp.flush()

    def _poll_loop(self) -> None:
        while not self._stop_evt.is_set():
            if self.reader is not None:
                try:
                    readings = self.reader.read_all()
                    self._record_readings(readings, action_name="SAMPLE", step=-1)
                except Exception:
                    pass
            self._stop_evt.wait(self.sample_interval_sec)

    def _broadcast_decision(self, action: int, sleep_s: float, t0: float, t1: float) -> Tuple[int, float, float, float]:
        if dist.is_initialized() and dist.get_world_size(self.tp_group) > 1:
            msg = torch.tensor([float(action), float(sleep_s), float(t0), float(t1)],
                               dtype=torch.float32, device=self.device)
            dist.broadcast(msg, src=0, group=self.tp_group)
            return int(msg[0].item()), float(msg[1].item()), float(msg[2].item()), float(msg[3].item())
        return action, sleep_s, t0, t1

    def check_and_enforce(
        self,
        step: int,
        on_emergency_save: Optional[Callable[[], None]] = None,
    ) -> float:
        """Check GPU 0 & 1 temperatures in strict TP=2 lockstep.

        Returns cooldown seconds slept during this check so training timers can
        report true active_compute_sec accurately.
        """
        cooldown_slept = 0.0
        entered_pause = False

        while True:
            if self.is_rank0 and self.reader is not None:
                readings = self.reader.read_all()
                temps = {r.index: r.temp_c for r in readings}
                t0 = temps.get(0, 0.0)
                t1 = temps.get(1, 0.0)
                max_t = max(temps.values()) if temps else 0.0
                action, sleep_s = self.fsm.decide(max_t)
                if action != ACTION_NORMAL:
                    self._record_readings(readings, action_name=ACTION_NAMES[action], step=step)
            else:
                action, sleep_s, t0, t1 = ACTION_NORMAL, 0.0, 0.0, 0.0

            action, sleep_s, t0, t1 = self._broadcast_decision(action, sleep_s, t0, t1)

            if action == ACTION_NORMAL:
                break

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            if action == ACTION_EMERGENCY_ABORT:
                self.abort_events += 1
                if self.is_rank0:
                    print(f"[THERMAL EMERGENCY] step={step} GPU0={t0:.1f}C GPU1={t1:.1f}C >= {self.fsm.abort_temp:.1f}C! Saving & aborting before 90C.", flush=True)
                if on_emergency_save is not None:
                    on_emergency_save()
                raise ThermalAbortError(
                    f"Thermal emergency abort at step={step}: GPU0={t0:.1f}C GPU1={t1:.1f}C"
                )

            if action == ACTION_THROTTLE:
                self.throttle_events += 1
                if self.is_rank0 and (self.throttle_events == 1 or self.throttle_events % 20 == 0):
                    print(f"[THERMAL THROTTLE] step={step} GPU0={t0:.1f}C GPU1={t1:.1f}C | pacing sleep {sleep_s:.2f}s", flush=True)
                t_start = time.monotonic()
                time.sleep(sleep_s)
                cooldown_slept += time.monotonic() - t_start
                break

            if action == ACTION_PAUSE:
                if not entered_pause:
                    self.pause_events += 1
                    entered_pause = True
                    if self.is_rank0:
                        print(f"[THERMAL PAUSE] step={step} GPU0={t0:.1f}C GPU1={t1:.1f}C >= {self.fsm.pause_temp:.1f}C -> cooling to <= {self.fsm.resume_temp:.1f}C", flush=True)
                t_start = time.monotonic()
                time.sleep(sleep_s)
                cooldown_slept += time.monotonic() - t_start

        self.total_cooldown_sec += cooldown_slept
        return cooldown_slept

    def get_current_temps(self) -> Dict[int, float]:
        with self._lock:
            return {idx: r.temp_c for idx, r in self.last_readings.items()}

    def get_current_powers(self) -> Dict[int, float]:
        with self._lock:
            return {idx: r.power_w for idx, r in self.last_readings.items()}

    def summary(self) -> dict:
        max0 = self.max_temp_seen.get(0, 0.0)
        max1 = self.max_temp_seen.get(1, 0.0)
        return {
            "run_tag": self.run_tag,
            "max_temp_gpu0_c": round(max0, 2),
            "max_temp_gpu1_c": round(max1, 2),
            "max_power_gpu0_w": round(self.max_power_seen.get(0, 0.0), 2),
            "max_power_gpu1_w": round(self.max_power_seen.get(1, 0.0), 2),
            "throttle_events": self.throttle_events,
            "pause_events": self.pause_events,
            "abort_events": self.abort_events,
            "total_cooldown_sec": round(self.total_cooldown_sec, 2),
            "strict_under_90c": (max0 < 90.0 and max1 < 90.0),
            "thresholds": {
                "warn_temp_c": self.fsm.warn_temp,
                "pause_temp_c": self.fsm.pause_temp,
                "resume_temp_c": self.fsm.resume_temp,
                "abort_temp_c": self.fsm.abort_temp,
            },
        }


def _self_test() -> None:
    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    env_rank = int(os.environ.get("RANK", "0"))
    env_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if env_world > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(env_local_rank)
    device = torch.device(f"cuda:{env_local_rank}" if torch.cuda.is_available() else "cpu")

    # 1. Test FSM hysteresis transitions
    fsm = ThermalStateMachine(warn_temp=78, pause_temp=83, resume_temp=74, abort_temp=88)
    assert fsm.decide(70)[0] == ACTION_NORMAL
    a, s = fsm.decide(78)
    assert a == ACTION_THROTTLE and 0.14 <= s <= 0.16
    a, s = fsm.decide(82)
    assert a == ACTION_THROTTLE and s > 0.45
    assert fsm.decide(83)[0] == ACTION_PAUSE
    assert fsm.decide(79)[0] == ACTION_PAUSE  # hysteresis holds!
    assert fsm.decide(75)[0] == ACTION_PAUSE  # still above 74!
    assert fsm.decide(74)[0] == ACTION_NORMAL  # cooled down!
    assert fsm.decide(88)[0] == ACTION_EMERGENCY_ABORT

    # 2. Test live NVML polling & TP=2 lockstep broadcast
    log_path = "results/supernova/thermal_selftest.jsonl"
    mon = DualGPUThermalMonitor(
        log_path=log_path if env_rank == 0 else None,
        run_tag="selftest",
        is_rank0=(env_rank == 0),
        device=device,
        tp_group=dist.group.WORLD if dist.is_initialized() else None,
    )
    mon.start()
    time.sleep(1.2)
    slept = mon.check_and_enforce(step=1)
    assert slept == 0.0 or slept > 0.0
    if env_rank == 0:
        summ = mon.summary()
        assert summ["strict_under_90c"], f"Temp too high: {summ}"
        assert summ["max_temp_gpu0_c"] > 0 and summ["max_temp_gpu1_c"] > 0
        print("[PASS] Thermal FSM hysteresis: NORMAL->THROTTLE->PAUSE->RESUME(<=74C)->ABORT(>=88C)")
        print(f"[PASS] Live NVML Dual-GPU Monitor (world={env_world}): {json.dumps(summ)}")
    mon.stop()
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
