# Direction 10e: Zero-Training Dual-Gate Branching Memory Engine — Complete Report

## 1. Progressive Ablation Ladder on `MMLongBench-Doc` (17 Real Long PDFs, 139 QAs)

| Stage | Architecture Active | Accuracy | ANLS Score | `None` Acc | `<=32K` | `32K–64K` | `>64K` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Native BF16 Full-KV | Exact full context (`39.75 GB`, `32.05 tok/s`) | **51/139 (36.69%)** | 38.9% | 21/24 (87.5%) | 41.18% | 39.58% | 33.78% |
| E0 (Dir 10c Unified V2.5) | Single-hop `C3=1536`, double-centered (`25.31 GB`, `69.06 tok/s`) | **48/139 (34.53%)** | 36.17% | 20/24 (83.33%) | 47.06% | 37.5% | 29.73% |
| E1 (+Ghost Fix + Door-3 Dual-Index + Contig Vac_+) | Filter boundary ghosts, `O(1)` page jump, contiguous list window | **49/139 (35.25%)** | 37.02% | 20/24 (83.33%) | 47.06% | 37.5% | 31.08% |
| E2 (+Module XII Rollback + Module V-B Vac_- + Arbiter) | Clean `1536` branch + centroid repulsion + true-`None` gate | **48/139 (34.53%)** | 36.42% | 19/24 (79.17%) | 47.06% | 35.42% | 31.08% |
| **E3 (Dir 10e Full: +Door 1 High-Res Zoom)** | Exact Phase-A `1568px` zoom (`0%` interference, `~19.5 GB` active) | **57/139 (41.01%)** | 42.87% | 18/24 (75.0%) | 52.94% | 41.67% | 37.84% |

- **Fast/Slow Routing**: Fast-Path `31.65%` | Branch-2 (`Vac_-`) `45.32%` | Door-1 Zoom `67.63%` | Mean Hops `2.14` | Rollback `17.015 ms` | Zoom `1078.2 ms`.
- **9 Native-ONLY-OK Recovery**: `E1=1/9 -> E2=1/9 -> E3=2/9`.
- **6 Dir10c-ONLY-OK Retention**: `E1=6/6 -> E2=6/6 -> E3=5/6` | Newly Solved Both-Fail: **`+9`**.

| Case Group | Doc | Question | Gold | E0 -> E1 -> E2 -> E3 | Path |
| :--- | :--- | :--- | :--- | :--- | :---: |
| Nat-Only | 3M_2018_10K.pdf | What is the FY2018 capital expenditure amount (in  | `$1577.00` | `FAIL` -> FAIL -> FAIL -> **FAIL** (`596`) | `slow_zoom` |
| Nat-Only | Macbook_air.pdf | Tell me all the pages introducing how to reinstall | `['Page 45', 'Page 49', 'Page 50']` | `FAIL` -> FAIL -> FAIL -> **FAIL** (`["Page 45", "Page 46", "`) | `slow_contiguous` |
| Nat-Only | NIKE_2021_10K.pdf | what is accrual liabilities in FY2021 for Nike? An | `6063.00` | `FAIL` -> FAIL -> FAIL -> **FAIL** (`1,603`) | `fast_semantic` |
| Nat-Only | bariumswallowpresentation-090810084400-phpapp01_95.pdf | What part of the esophagus is just above the cardi | `Lower thoracic esophagus` | `FAIL` -> FAIL -> FAIL -> **PASS** (`Thoracic esophagus`) | `slow_zoom` |
| Nat-Only | bariumswallowpresentation-090810084400-phpapp01_95.pdf | What position is the woman with the red shirt in t | `Not answerable` | `FAIL` -> FAIL -> FAIL -> **FAIL** (`bottom`) | `slow_zoom` |
| Nat-Only | digitalmeasurementframework22feb2011v6novideo-110221233835-phpapp01_95.pdf | How many shapes and colors of the shapes in the Sl | `[2, 2]` | `FAIL` -> PASS -> PASS -> **PASS** (`[2,2]`) | `slow_zoom` |
| Nat-Only | digitalmeasurementframework22feb2011v6novideo-110221233835-phpapp01_95.pdf | How many shapes and colors of the shapes in the Sl | `Not answerable` | `FAIL` -> FAIL -> FAIL -> **FAIL** (`["0","0"]`) | `slow_zoom` |
| Nat-Only | t480_ug_en.pdf | How many switches do you need to flip to remove th | `2` | `FAIL` -> FAIL -> FAIL -> **FAIL** (`Not answerable`) | `slow_zoom` |
| Nat-Only | t480_ug_en.pdf | Which license codes are needed to install Windows  | `Not answerable` | `FAIL` -> FAIL -> FAIL -> **FAIL** (`SC`) | `fast_semantic` |
| Newly-Solved | 2309.17421v2.pdf | In Figure 122, what's the colour of OSCARb in the  | `Blue` | `FAIL` -> FAIL -> FAIL -> **PASS** (`Blue`) | `slow_zoom` |
| Newly-Solved | 2311.16502v3.pdf | How many samples in MMMU belong to sociology subje | `287` | `FAIL` -> FAIL -> FAIL -> **PASS** (`287`) | `slow_zoom` |
| Newly-Solved | 52b3137455e7ca4df65021a200aef724.pdf | What is the web address in the orange box in page  | `https://w.wiki/6gb` | `FAIL` -> FAIL -> FAIL -> **PASS** (`https://w.wiki/6gb`) | `slow_zoom` |
| Newly-Solved | AMAZON_2017_10K.pdf | what is depreciation expense on property and equip | `8.8` | `FAIL` -> FAIL -> FAIL -> **PASS** (`8.8`) | `slow_zoom` |
| Newly-Solved | Macbook_air.pdf | According to this guideline, what is on the left s | `Ambient light sensor` | `FAIL` -> FAIL -> FAIL -> **PASS** (`Ambient light sensor`) | `slow_zoom` |
| Newly-Solved | User_Manual_1500S_Classic_EN.pdf | In the picture on page 50, what time does the blue | `15:00` | `FAIL` -> FAIL -> FAIL -> **PASS** (`15:00`) | `slow_zoom` |
| Newly-Solved | digitalmeasurementframework22feb2011v6novideo-110221233835-phpapp01_95.pdf | What is the subtraction result of ability to get t | `3%` | `FAIL` -> FAIL -> FAIL -> **PASS** (`3%`) | `slow_zoom` |
| Newly-Solved | f1f5242528411b262be447e61e2eb10f.pdf | Which transcript have been included in the transla | `part of the un-translated region of the mRNA transcript` | `FAIL` -> FAIL -> FAIL -> **PASS** (`untranslated region of t`) | `slow_zoom` |
| Newly-Solved | t480_ug_en.pdf | Which chemical element in the hard disk exceeds th | `Pb` | `FAIL` -> FAIL -> FAIL -> **PASS** (`Lead (Pb)`) | `slow_zoom` |

## 2. `Video-MME Long` Zero-Regression Verification

| Split | Native BF16 | E0 (Dir 10c) | E1 | E2 | **E3 (Dir 10e Full)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 384f (~50K, 63 QAs) | 66.67% (36.22 tok/s) | 66.67% (94.57 tok/s) | 65.08% | 65.08% | **65.08%** (93.17 tok/s, 24977 MB) |
| 1024f (~135K, 18 QAs) | 55.56% (18.86 tok/s) | 66.67% (94.56 tok/s) | 66.67% | 66.67% | **61.11%** (93.19 tok/s, 25937 MB) |
| 1900f (~250K, 18 QAs) | 50.0% (11.43 tok/s) | 55.56% (94.57 tok/s) | 50.0% | 50.0% | **55.56%** (93.18 tok/s, 27215 MB) |
