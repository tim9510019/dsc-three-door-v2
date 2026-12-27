---
name: supernova-corpus-pipeline
description: >-
  Use this skill to download, deduplicate, strictly split (90/5/5 zero-leakage),
  tokenize (32K ByteLevel BPE trained strictly on Train), and serve the real
  5-domain SUPERNOVA heterogeneous corpus with semantic-window-aligned BPB
  evaluation and specialized OOV / NIAH / Same-Prefix / OOD / Cross-Modal suites.
---

# SUPERNOVA 5-Domain Corpus & Aligned BPB Pipeline

## Core Reference

Read [corpus_and_bpb_protocol.md](./references/corpus_and_bpb_protocol.md) for exact domain sources, proportions, anti-leakage rules, and unified BPB formula.

## Key Scripts

- [build_supernova_corpus.py](./scripts/build_supernova_corpus.py): Builds `data/supernova_corpus/` with SHA-256 document-level deduplication, disjoint `90/5/5` Train/Val/Test splits, `bpe_32k.json`, and 5 specialized evaluation suites in `eval_suites/`.
- [aligned_dataloader.py](./scripts/aligned_dataloader.py): Deterministic memory-mapped sampler yielding identical 1,024-byte raw windows for Arm 1/2 and matching BPE tokenizations for Arm 0, plus exact `evaluate_bpb()`.

## Usage & Verification

```bash
.venv/bin/python skills/supernova-corpus-pipeline/scripts/build_supernova_corpus.py --out-dir data/supernova_corpus --target-mb 280
.venv/bin/python skills/supernova-corpus-pipeline/scripts/aligned_dataloader.py --self-test --corpus-dir data/supernova_corpus
```
