# Direction 10d: Controlled C3 Capacity Ablation (Fixed 4096 vs Adaptive max 4096)

## 1. MMLongBench-Doc (17 Real Long PDFs, 139 QA Pairs)

| System | Overall Acc | ANLS Score | None Acc | <=32K | 32K-64K | >64K | Mean k_eff | Mean TPS | Max VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Native BF16 Full-KV | 51/139 (36.69%) | 38.9% | 21/24 (87.5%) | 41.18% | 39.58% | 33.78% | 0.0 | 32.05 tok/s | 39755.0 MB |
| Dir 10c Unified V2.5 (C3=1536) | 48/139 (34.53%) | 36.17% | 20/24 (83.33%) | 47.06% | 37.5% | 29.73% | 1536.0 | 69.06 tok/s | 25308.2 MB |
| Arm A: Fixed C3=4096 | 49/139 (35.25%) | 37.44% | 21/24 (87.5%) | 41.18% | 41.67% | 29.73% | 4096.0 | 66.86 tok/s | 25729.0 MB |
| Arm B: Adaptive C3_max=4096 | 48/139 (34.53%) | 36.72% | 21/24 (87.5%) | 41.18% | 41.67% | 28.38% | 3591.8 | 76.54 tok/s | 25528.8 MB |

- **9 Native-ONLY-OK Recovery**: Fixed C3=4096 recovered `3/9`, Adaptive C3_max=4096 recovered `2/9`.
- **6 Dir10c-ONLY-OK Retention**: Fixed C3=4096 retained `3/6`, Adaptive C3_max=4096 retained `3/6`.

| Doc | Question (Truncated) | Gold | Arm A Fixed-4096 | Arm B Adapt-4096 (k_eff) |
| :--- | :--- | :--- | :---: | :---: |
| 3M_2018_10K.pdf | What is the FY2018 capital expenditure amount (in USD millio | `$1577.00` | PASS (`1,586`) | PASS (`1,586`, k=3817) |
| Macbook_air.pdf | Tell me all the pages introducing how to reinstall the softw | `['Page 45', 'Page 49', 'Page 50']` | FAIL (`["Page 45", "Page 46", "Page`) | FAIL (`["Page 45", "Page 46", "Page`, k=4027) |
| NIKE_2021_10K.pdf | what is accrual liabilities in FY2021 for Nike? Answer in mi | `6063.00` | FAIL (`1,137`) | FAIL (`1,603`, k=3970) |
| bariumswallowpresentation-090810084400-phpapp01_95.pdf | What part of the esophagus is just above the cardioesophagea | `Lower thoracic esophagus` | PASS (`Lower thoracic esophagus`) | FAIL (`Not answerable`, k=3526) |
| bariumswallowpresentation-090810084400-phpapp01_95.pdf | What position is the woman with the red shirt in the figure  | `Not answerable` | FAIL (`bottom`) | PASS (`Not answerable`, k=3488) |
| digitalmeasurementframework22feb2011v6novideo-110221233835-phpapp01_95.pdf | How many shapes and colors of the shapes in the Slide 9? Ple | `[2, 2]` | FAIL (`[4, 3]`) | FAIL (`[3, 3]`, k=2824) |
| digitalmeasurementframework22feb2011v6novideo-110221233835-phpapp01_95.pdf | How many shapes and colors of the shapes in the Slide 5? Ple | `Not answerable` | FAIL (`["3", "3"]`) | FAIL (`["3", "3"]`, k=2852) |
| t480_ug_en.pdf | How many switches do you need to flip to remove the battery? | `2` | FAIL (`Not answerable`) | FAIL (`Not answerable`, k=2786) |
| t480_ug_en.pdf | Which license codes are needed to install Windows 10 in Main | `Not answerable` | PASS (`Not answerable`) | FAIL (`SC`, k=3451) |

## 2. Video-MME Long (21 Vids @ 384f, 6 Vids @ 1024f/1900f)

| Bucket | Native BF16 | Dir 10c (C3=1536) | Arm A: Fixed C3=4096 | Arm B: Adaptive C3_max=4096 |
| :--- | :---: | :---: | :---: | :---: |
| 384f (~50K, 63 QAs) | 66.67% (36.22 tok/s) | 66.67% (94.57 tok/s) | 68.25% (k=4096.0, 91.25 tok/s, 25607 MB) | 65.08% (k=1569.5, 93.09 tok/s, 25484 MB) |
| 1024f (~135K, 18 QAs) | 55.56% (18.86 tok/s) | 66.67% (94.56 tok/s) | 66.67% (k=4096.0, 91.26 tok/s, 26623 MB) | 66.67% (k=1740.0, 92.85 tok/s, 26269 MB) |
| 1900f (~250K, 18 QAs) | 50.0% (11.43 tok/s) | 55.56% (94.57 tok/s) | 55.56% (k=4096.0, 91.26 tok/s, 27907 MB) | 55.56% (k=1961.9, 92.75 tok/s, 27333 MB) |

## 3. Blackwell SM 12.0 TPS & VRAM Envelope (4K -> 256K, Guard ON)

| Context | Native BF16 | Dir 10c (C3=1536) | Arm A: Fixed C3=4096 (k_eff) | Arm B: Adaptive C3_max=4096 (k_eff) |
| :--- | :---: | :---: | :---: | :---: |
| 4K (3,708) | 62.45 tok/s | 88.54 tok/s | 88.62 tok/s (k=0, 19751 MB, oh=-0.09%) | 88.41 tok/s (k=0, 20305 MB, oh=+0.17%) |
| 32K (31,692) | 46.28 tok/s | 80.33 tok/s | 79.03 tok/s (k=4096, 25618 MB, oh=-0.11%) | 80.28 tok/s (k=1561, 26273 MB, oh=-0.98%) |
| 64K (65,612) | 31.26 tok/s | 79.82 tok/s | 78.7 tok/s (k=4096, 26988 MB, oh=-0.29%) | 80.23 tok/s (k=1611, 26341 MB, oh=-0.16%) |
| 128K (131,332) | 19.32 tok/s | 79.86 tok/s | 78.47 tok/s (k=4096, 27070 MB, oh=-0.70%) | 79.85 tok/s (k=1855, 26509 MB, oh=-0.43%) |
| 256K (251,642) | OOM | 79.78 tok/s | 78.34 tok/s (k=4096, 27110 MB, oh=-1.79%) | 79.55 tok/s (k=2049, 26586 MB, oh=-0.05%) |

## 4. Synthetic Multi-NIAH Spot Check (K=4)

- `doc_2d_128k` (127,227 tok): Fixed C3=4096 = `4/4` (100.0%) | Adaptive C3_max=4096 = `4/4` (100.0%, k_eff=4096)
- `video_3d_256k` (251,633 tok): Fixed C3=4096 = `4/4` (100.0%) | Adaptive C3_max=4096 = `4/4` (100.0%, k_eff=1702)
