# SUPERNOVA 5-Domain Corpus & Unified BPB Protocol

## Domain Mix (40 / 25 / 10 / 15 / 10)

| Domain | Share | Source | UTF-8 FSM? |
| :--- | ---: | :--- | :---: |
| `zhtw_nl` | 40% | `erhwenkuo/wikipedia-zhtw` + `erhwenkuo/wikinews-zhtw` | Yes |
| `code_math` | 25% | `Nan-Do/code-search-net-python` + `internlm/Lean-Workbook` + `math-ai/AutoMathText` | Yes |
| `classical_4byte` | 10% | `gujilab/chinese-classical-corpus` + genuine 4-byte CJK Ext B–F (`U+20000..U+2CEAF`) | Yes |
| `financial_blackswan` | 15% | Multi-regime GARCH + Merton Jump-Diffusion quantized `0..255` (100x spikes in `245..255`) | **No** |
| `niah` | 10% | Real zh-tw/code haystacks (1K–16K) with disjoint `TRN`/`VAL`/`TST` key namespaces | Yes |

## Unified Bits Per Byte (BPB)

$$\text{BPB} = \frac{\sum -\ln P(\text{text})}{\text{Total Raw UTF-8 Bytes} \times \ln 2}$$

All Arm 0 (32K BPE) and Arm 1/2 (0..255 byte) comparisons use **identical raw byte spans** and evaluate strictly on held-out `val/` and `test/` splits with zero SHA-256 document hash overlap.

## Specialized Evaluation Suites (`data/supernova_corpus/eval_suites/`)

1. `test_4byte_oov.jsonl` (500 rare 4-byte CJK Ext B–F sentences)
2. `test_same_prefix.jsonl` (100 minimal pairs incl. 台灣杉二號/三號 & 第一原理)
3. `test_niah_grid.jsonl` (1K / 4K / 16K × 7 depths × 5 reps = 105 tasks)
4. `test_ood_refusal.jsonl` (200 ID vs 200 OOD prompts)
5. `test_cross_modal.bin` + `test_cross_modal_meta.json` (Text + Code + 8-bit PCM Audio + 2D Grayscale Image)
