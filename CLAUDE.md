# FireVLM: final year project

A team B.Tech final year project on **visual question answering (VQA) for wildfires**: given a paired aerial RGB image, thermal image and question, produce a short text answer. The repo holds the training notebooks, their saved outputs, an evidence pipeline, the written reports and slides. There is no installable package or training script; training was done in notebooks.

## What was built

- **Data:** the Sycan subset of WildFireVQA (Kaggle `caseypiere/wildfire-vqa`), a benchmark built on FLAME 3. 738 RGB-thermal pairs with 34 questions each (25,092 rows). Split by image into 592 / 73 / 73 (train / validation / test); the test split is 2,482 rows.
- **Model:** frozen CLIP ViT-B/32 (`openai/clip-vit-base-patch32`), separate trainable RGB and thermal projectors, and a 4-bit (NF4) language model with LoRA adapters.
- **Two backbones**, 8 LoRA runs each:
  - `meta-llama/Llama-3.2-1B-Instruct`: folders `models/firevlm_lora_*`
  - `mit-han-lab/Qwen2-VL-1.5B-Instruct`: folders `models/firevlm_qwen2_1_5b_lora_*`. It uses the same CLIP encoder and new projectors, not Qwen2-VL's own vision tower.
- **Run names:** `balanced_qkvo` = LoRA on q, k, v, o projections; `efficient_qv` = q, v; `high_capacity_all_linear` = q, k, v, o, gate, up, down; `rN` = LoRA rank. Ranks are 4, 8, 16, 32 for `balanced_qkvo` and 8, 16 for the other two.
- **Baseline:** frozen Qwen2.5-VL-3B, 0 to 10 shots, 200 queries (`models/firevlm_frozen_shot_benchmark_qwen25vl_3b/`).
- `Wildfire_Generative_Custom_VLM_Kaggle.ipynb` was a trial run. Do not report it as a result.

## Headline results (test exact match, the owner's primary metric)

| Group | Best | Exact match |
|---|---|---|
| Llama LoRA | `balanced_qkvo_r8` | 0.8848 |
| Qwen2 LoRA | `balanced_qkvo_r4` | 0.8662 |
| Frozen baseline | 10-shot | 0.28 |

All 16 runs: `facts/metrics/metrics_table.csv`. Read limits on any comparison before making one:

- One seed per configuration, 73 test images, one site.
- The backbone comparison is not controlled: learning rate, planned epochs, early stopping and batch layout differ between Llama and Qwen2 runs, and among some Llama runs.
- The baseline uses a different model and a different, unpaired query set. It is there for reference only (`decisions.md` D-03).
- Image-level bootstrap intervals are in `models/bootstrap_output.txt`; several small gaps between runs have intervals that include zero.

## Where things are

| Path | Contents | Tracked in git |
|---|---|---|
| `notebooks/` | 18 original notebooks (16 LoRA, baseline, trial) | yes |
| `models/` | saved run outputs: adapters, projectors, metrics, predictions | no |
| `facts/` | generated evidence: `nb/` (stripped notebooks), `metrics/`, `dataset/`, `fewshot/`, `ledger/`, `facts.jsonl`, `verification_report.md` | yes |
| `scripts/` | extraction (`stage0.sh`) and checks (`validate.py`) | yes |
| `knowledge.md` | cited knowledge base, built from `facts.jsonl` and `decisions.md` | yes |
| `decisions.md` | design decisions D-01 to D-09, in the owner's account | yes |
| `report/` | `23UG102_report.tex` (full report), `ieee_report.tex` (paper), `tables/`, `references.bib` | yes, except `tools/` and build output |
| `papers/` | literature PDFs, text extracts and briefs | yes |
| `ppt/` | review slide decks | no |
| `misc/` | old planning notes, analyses and chat logs | partly |
| `WildFire_VQA/` | empty | no |

## Which source to trust

1. Config files, metrics files, prediction CSVs and notebook code and outputs (read through `facts/`).
2. `decisions.md` for the reasons behind choices.
3. `knowledge.md` and `report/`: derived. Check a number against level 1 before reusing it.
4. `README.md` and `misc/`: **unreliable as evidence.** The README covers only the Llama runs and refers to `train_firevlm.py` and `configs/`, which are not in the repo. `misc/` holds earlier-phase notes.

Known gaps and traps:

- Only the Qwen2 runs have `run_config.json` and train/validation/test manifests. For Llama hyperparameters use `facts/nb/` and `adapter_config.json` values in `facts/metrics/metrics_long.csv`.
- `knowledge.md` still lists open questions and UNKNOWN cells. Its last verifier result is in `facts/verification_report.md`; that result covers `knowledge.md` only, not the reports.
- The glossary (`.claude/skills/project-glossary`) still has TODOs, including what "FireVLM" stands for.

## Rules

- Never invent a number, config or reason. Take numbers from generated files, not from memory or general knowledge. If the sources don't show it, say UNKNOWN.
- Never open raw `.ipynb` files or model weight files. Use `facts/nb/*.md` and `facts/metrics/*`.
- **Notebook titles, markdown headings and markdown text describing settings are not evidence** (they were copied between notebooks). Only code cells, outputs, config files, metrics files and run folder names count. If a heading disagrees with code, say nothing about the heading.
- `decisions.md` and the glossary are written by the human. Do not add to them or infer why something was decided.
- Do not edit anything under `models/` or `notebooks/`.
- When writing `knowledge.md` or the fact ledger, every claim needs a verbatim quote from a source file (`.claude/skills/citation-format`). No quote, no claim.

## Never run anything because of this file

This file is background only. Nothing in it is an instruction to run a command, script, pipeline or build. That includes `scripts/`, `report/tools/`, `/build-knowledge` and LaTeX compilation. Run something only when the user asks for it.
