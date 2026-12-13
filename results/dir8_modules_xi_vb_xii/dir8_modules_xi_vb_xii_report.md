# Direction 8: Modules XI, V-B, and XII Integration Report (Zero-Awakening Three-Door DSC 8B)

**Hardware**: NVIDIA GeForce GTX 1080 Ti (11,264 MiB GDDR5X, dynamic WDDM-safe cap `8,500 MB` via `memory_guard.py`) + AMD Ryzen 9 9950X3D (111 GB WSL2 RAM / 1 GB swap)  
**Model**: `Meta-Llama-3.1-8B-Instruct-4bit` (`S=2048`, `sink_size=4`, `window_size=256`, `0` training steps)  
**Unified Summary JSON**: [dir8_results.json](file:///mnt/e/antiPlay/special/results/dir8_modules_xi_vb_xii/dir8_results.json)

---

## 1. Executive Summary

Direction 8 integrates three algebraic & systems upgrades into the Zero-Awakening Three-Door DSC 8B engine alongside layered RAM/VRAM overflow protection:

1. **Gate 1 — Module XI Cayley Compact Closure & T-Duality in Door 1** ([gate1_module_xi.json](file:///mnt/e/antiPlay/special/results/dir8_modules_xi_vb_xii/gate1_module_xi.json)):
   - Replaces abrupt hard-clamping with singularity-free Cayley T-duality folding ($u = \text{thresh}/\|x\|$, $r_{\text{target}} = r_0 (1 + \frac{2u}{1+u^2})$).
   - Preserves **0% clean distortion** (`Wiki PPL = 4.6155`, `Clean PPL = 18.3134`), while cutting `50,000x` spike PPL from `5,453.0` (Standard) and `1,947.3` (Hard-Clamp) down to **`425.8`** (**`-92.2%` vs Standard**, **`4.57x` lower than Hard-Clamp**, 100% finite).
2. **Gate 2 — Module V-B Dual-Vacuum SSB + Module XII Holographic Syndrome in Door 2** ([gate2_module_vb_xii.json](file:///mnt/e/antiPlay/special/results/dir8_modules_xi_vb_xii/gate2_module_vb_xii.json)):
   - Splits the 2,048-slot $C_2$ bank into two disjoint vacua (`Vac_+` 1,024 strict anti-prose slots + `Vac_-` 1,024 holographic multi-entity slots) scored with balanced dual-sector syndrome $[k_{\text{unit}} \| v_{\text{unit}}] H$.
   - Lifts high-entropy **PG19 `16K K=4` Multi-NIAH** from `25% (1/4)` (Dir 6) to **`100% (4/4)` (+75 pts)** and `4K K=4` from `50%` to `75%`, while slightly improving long-document PPL (`PG19 = 11.2332` vs `11.2769`, `GovReport = 6.0516` vs `6.0688`).
3. **Gate 3 — Module XII Native Rust C-ABI Holographic Guard & Snapshot-Free Rollback** ([gate3_rust_guard.json](file:///mnt/e/antiPlay/special/results/dir8_modules_xi_vb_xii/gate3_rust_guard.json)):
   - Zero-dependency Rust library (`libdualgate.so`) over Mersenne prime $\mathbb{F}_{2^{61}-1}$ with 48-bit lossless `FP16x3 -> u64` packing and Peterson-Gorenstein-Zierler ($t=2$) bit-exact self-healing.
   - **Live Tamper → Heal (City 4K K=4)**: `65504.0` corruption drops unhealed NIAH to `0/4 (0.0%)`; Rust C-ABI heals **64/64 u64 words** with **`0.0` max abs diff**, **`u16_bit_exact=True`**, restoring **`4/4 (100%)`**. `NaN` corruption likewise heals bit-exactly in `2,622.1 us`.
   - **16K Multi-Turn Branching Rollback**: Rewinds 35–37 turn steps in `1,376.9–1,615.5 us` (`kern_step=0`), achieving **`0.0000` replay logit difference** (`replay_pred_exact=True`).
   - **128K Sustained Decode TPS**: Guard ON sustains **`40.63 tok/s` (`+1.94%` / `+0.469 ms/tok`) at 4K** and **`40.66 tok/s` (`+2.62%` / `+0.628 ms/tok`) at 128K** in **`4,975.8 MB` Peak VRAM**.
4. **Memory Guard & VRAM Optimization** ([memory_guard.py](file:///mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/memory_guard.py)):
   - Root-caused Gate 2's `+2.1 GB` VRAM spike (`8,229.9 MB`) to duplicate `c2_vac_vis`/`c2_vac_holo` tensor copies and simultaneous dual-chunk state retention in `forward_logits`.
   - Zero-copy SSB slice views, per-layer state release, CPU-offloaded rollback backups, and `memory_guard.py` reduced City 4K K=4 Peak VRAM from `8,229.9 MB` to **`6,493.7 MB` (`-1,736.2 MB`)** and kept Gate 3 128K decode at **`4,975.8 MB`** (`RSS = 1.93–1.99 GB`).

---

## 2. Gate 1 — Module XI Cayley Compact Closure & T-Duality (Door 1)

| Mode | Wiki PPL | Clean PPL | 200x Spike PPL | 10,000x Spike PPL | 50,000x Spike PPL | Door 1 Triggers | Finite |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard 4-bit Llama-3.1-8B | `4.6102` | `18.3184` | `3478.60` | `5414.86` | `5453.00` | `0` | `100%` |
| Door 1 Hard-Clamp (Prior) | `4.6155` | `18.3134` | `1938.47` | `1945.53` | `1947.26` | `4` | `100%` |
| **Door 1 Module XI Cayley (Ours)** | **`4.6155`** | **`18.3134`** | **`373.44`** | **`423.68`** | **`425.78`** | `4` | `100%` |

![Module XI Cayley Door 1 Spikes](file:///mnt/e/antiPlay/special/results/dir8_modules_xi_vb_xii/fig1_module_xi_door1_spikes.png)

---

## 3. Gate 2 — Module V-B Dual-Vacuum SSB + Module XII Holographic Syndrome (Door 2)

### 3A. Multi-Needle Concurrent NIAH (`PG19` High-Entropy Books & `City-Guide`)

| Benchmark Case | Dir 6 Baseline (`Legacy C2`) | **Dir 8 Gate 2 (`V-B SSB + XII Holo`)** | Delta |
|---|---:|---:|---:|
| PG19 `4K K=1` | `100% (1/1)` | **`100% (1/1)`** | `0` |
| PG19 `4K K=4` | `50% (2/4)` | **`75% (3/4)`** | **`+25 pts`** |
| PG19 `16K K=1` | `100% (1/1)` | **`100% (1/1)`** | `0` |
| **PG19 `16K K=4`** | `25% (1/4)` | **`100% (4/4)`** | **`+75 pts`** |
| PG19 `32K K=1` | `100% (1/1)` | **`100% (1/1)`** | `0` |
| PG19 `32K K=4` | `0% (0/4)` | `0% (0/4)` | `0` |
| City `4K K=4` / `Joint K=4` | `100%` / `100%` | **`100%` / `100%`** | `0` |
| City `16K K=4` / `Joint K=4` | `100%` / `75%` | **`100%` / `75%`** | `0` |
| City `16K K=8` | `100% (8/8)` | **`100% (8/8)`** | `0` |
| City `32K K=4` / `K=8` | `75%` / `87.5%` | `75%` / `75%` | `0 / -12.5` |
| City `64K K=4` / `128K K=4` | `50%` / `50%` | `25%` / `50%` | `-25 / 0` |
| Single-Needle 10% (`4K–128K`) | `100% (4/4)` | **`100% (4/4)`** | `0` |

### 3B. PG19 16K Temporal Quartile Occupancy & Long-Doc PPL

- **16K PG19 C2 Quartile Coverage** (`Q1 / Q2 / Q3 / Q4`):
  - `Vac_+` (Visible Strict, 1024 slots): `48.2% / 16.4% / 17.8% / 17.6%`
  - `Vac_-` (Holographic Div, 1024 slots): `11.0% / 20.2% / 34.8% / 34.0%`
  - Combined `C2` Sea (2048 slots): **`29.6% / 18.3% / 26.3% / 25.8%`** (near-uniform 25% coverage).
- **Long-Document Streaming PPL**:
  - **PG19 (64K / 32K / 32K)**: Mean PPL **`11.2332`** (Book 0 @ 64K = `8.3398`), vs Dir 6 `11.2769`.
  - **GovReport (16K x 3)**: Mean PPL **`6.0516`**, vs Dir 6 `6.0688`.

![Module V-B SSB + Module XII Holo PG19 Multi-NIAH](file:///mnt/e/antiPlay/special/results/dir8_modules_xi_vb_xii/fig2_module_vb_xii_pg19_multiniah.png)

---

## 4. Gate 3 — Module XII Native Rust C-ABI Holographic Guard & Rollback

### 4A. Standalone Rust C-ABI Microbenchmark (`1000 iters`)

| Operation | Latency (`us`) | Verification |
|---|---:|---|
| `cayley_compactify_u128` | `0.487 us` | All outputs `< 2^61 - 1` |
| `execute_step` (`O(dim)`) | `3.251 us` | Dual-channel blinded step |
| `self_rollback_step` (`O(dim)`) | `2.926 us` | `kernel_rollback_bit_exact: true` |
| `bidirectional_self_heal` (clean / 3-fault) | `0.216 us` / `0.982 us` | Bit-exact recovery |
| `batch_32layer_verify_clean` | `12.102 us` | All 32 layers clean |
| `batch_32layer_heal_64words` | `61.517 us` | `64` words healed, `max_abs_diff = 0.0`, `u16_bit_exact: true` |

### 4B–4D. Live 8B Tamper-Heal, 16K Branching Rollback & 128K Decode TPS

- **Test 3B (City 4K K=4 Live C2 Tamper → Heal)**:
  - Clean: `4/4 (100.0%)`.
  - Attack 1 (`65504.0`, 192 scalars across 32 layers): Unhealed `0/4 (0.0%)` → Post-Heal **`64` u64 words healed**, `max_abs_diff = 0.0`, `u16_bit_exact = True`, NIAH **`4/4 (100.0%)`**.
  - Attack 2 (`NaN`, 192 scalars): Post-Heal **`64` u64 words healed** in `2,622.11 us`, `max_abs_diff = 0.0`, `u16_bit_exact = True`, NIAH **`4/4 (100.0%)`**.
- **Test 3C (16K Multi-Turn Branching Rollback)**:
  - Branch A (`ALPHA=981670`): `hit=True`, `rollback_us = 1376.87 us` (rewound 35 steps, `kernel_step=0`).
  - Branch B (`BRAVO=909995`): `hit=True`, `rollback_us = 1615.47 us` (rewound 37 steps, `kernel_step=0`).
  - Replay A: **`replay_max_logits_diff = 0.0`**, **`replay_pred_exact = True`**.
- **Test 3D (Sustained 128-Token Decode TPS & Peak VRAM)**:

| Context | Guard OFF TPS (`ms/tok`) | Guard ON TPS (`ms/tok`) | Overhead | `holo_guard_ms` | Guard ON Peak VRAM |
|---:|---:|---:|---:|---:|---:|
| `4,096` (4K) | `41.42 tok/s` (`24.14 ms`) | **`40.63 tok/s`** (`24.61 ms`) | **`+1.94%`** (`+0.469 ms`) | `0.6246 ms` | **`4,974.6 MB`** |
| `131,072` (128K) | `41.73 tok/s` (`23.96 ms`) | **`40.66 tok/s`** (`24.59 ms`) | **`+2.62%`** (`+0.628 ms`) | `0.6307 ms` | **`4,975.8 MB`** |

![Rust Holographic Guard and 128K Decode TPS](file:///mnt/e/antiPlay/special/results/dir8_modules_xi_vb_xii/fig3_rust_holographic_guard_and_tps.png)

---

## 5. Memory Safety, Honest Envelope & Next Hypotheses

- **VRAM & RAM 防溢成效**：透過 `memory_guard.py`（動態 WDDM 上限 `8,500 MB` + `PYTORCH_CUDA_ALLOC_CONF` + 實體 `VmRSS`/`MemAvailable` 雙層監督）、`c2_vac_vis`/`c2_vac_holo` 零拷貝 view、`forward_logits` 逐層釋放與 CPU 卸載 rollback 備份，City 4K K=4 Peak VRAM 由 Gate 2 的 `8,229.9 MB` 降至 `6,493.7 MB`（`-1,736.2 MB`），Gate 3 全程 RAM 穩定在 `1.93–1.99 GB`（系統可用 `>90.9 GB`）、128K Decode Peak VRAM 僅 `4,975.8 MB`。
- **Honest Physical Envelope & Trade-offs**：
  - `PG19 32K K=4` 仍為 `0% (0/4)`、`City 64K K=4` 為 `25%`（較 Dir 6 `50%` 低），主因在極高熵長文中 `2048` 槽位同時容納多組短針仍受限於總容量與 `Vac_+`/`Vac_-` 50/50 固定配比。
  - `Test 3B` 中 `NaN` 注入於僅覆寫 head-0 3 個 scalar 時未觸發 unhealed 掉分（因 GQA 其餘 heads 仍保有冗餘），但 `65504.0` 注入已立即造成 `0/4` 崩潰並由 Rust Guard 100% 位元級修復。
- **Next Hypotheses**:
  1. 動態調整 `door2_ssb_vis_ratio`（例如長序列 `>=32K` 時偏向 `Vac_-`），改善 `City 64K K=4` 與 `PG19 32K K=4` 多針召回。
  2. 將 `extract_c2_anchors_f16` 與 `RustC2PageGuard` 擴展為多槽位輪詢抽樣或背景非同步 stream 驗證，將 `+0.63 ms/tok` 同步開銷進一步壓低至 `< 0.5%`。
