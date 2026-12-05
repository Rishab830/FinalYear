# Project knowledge base

## 1. Project overview

The project is a visual question answering (VQA) system for wildfires [D-07].
The dataset is built by another paper on top of the FLAME-3 dataset [DS-001, D-05].
The trial notebook Wildfire_Generative_Custom_VLM_Kaggle.ipynb was an early experiment, not the final pipeline [DS-034, D-08].

## 2. Dataset and splits

The final pipeline loaded 207,306 raw annotation rows [DS-005].
The pipeline filtered for site prefix 'Sycan', leaving 25,092 rows [DS-006, DS-008].
The raw annotations contained three sites: Shoetank (120,360 rows), Wilamette (61,846 rows), and Sycan (25,092 rows) [DS-007].

The preprocessing identified 738 unique source image pairs after strict radiometric pairing [DS-009].
The audit CSV contains 738 rows documenting source-to-Kaggle image pairing [DS-010].
The audit CSV is byte-identical across all 16 LoRA runs [DS-011].
The audit CSV columns are: source_image_key, source_collection, source_class, source_filename, canonical_stem, match_mode, max_signature_error_celsius, expected_signature, observed_signature [DS-015].

The source image pairs include 622 Fire class images and 116 No Fire class images [DS-012].
The source collections are Sycan 2A (364 rows) and Sycan 2D (374 rows) [DS-016].
Each image pair has exactly 34 questions [DS-013].

The pairing audit used radiometric TIFF signatures, with 734 exact matches and 4 tolerance matches [DS-014, DS-018].
The preprocessing includes deduplication by subset: image_id, question_id, question, answer, rgb_path, thermal_path [DS-036].
The preprocessing verifies no duplicate questions within a source image and no contradictory answers [DS-037].
Canonical image paths are stored in rgb_resolved and thermal_resolved fields [DS-038].

The split procedure groups all questions for each image into one split [DS-022].
Validation fraction is 0.10 and test fraction is 0.10 [DS-022].
The random seed is 42 [DS-039].
The train split contains 592 unique images [DS-023].
The validation split contains 73 unique images [DS-024].
The test split contains 73 unique images [DS-025].
The splits are verified to have no image leakage [DS-026].

Train manifest contains 20,128 rows [DS-019].
Validation manifest contains 2,482 rows [DS-020].
The train, validation, and test manifest files are byte-identical across all 8 Qwen2-1.5B LoRA runs [DS-027].

Manifest records contain 19 top-level keys [DS-028].
Each manifest record includes a temp_summary field with 7 radiometric statistics (min, max, mean, std, top3_mean, pct_over_200, pct_over_400) [DS-029].
The answer field contains ground truth answer text [DS-030].
The options field contains a list of candidate answers [DS-031].
An example question category is 'Presence and Detection' [DS-043, DS-044].

Test predictions CSV for LoRA runs contains 2,482 rows with 12 columns: pair_id, source_collection, canonical_stem, rgb_path, thermal_path, category, question, target, prediction, exact_match, bleu, rouge_l [DS-032, DS-033].

## 3. Pipeline and models

### Base models and vision encoder

Llama-based runs use meta-llama/Llama-3.2-1B-Instruct [balanced_qkvo_r16-001].
Qwen2-VL-based runs use mit-han-lab/Qwen2-VL-1.5B-Instruct [qwen2_1_5b_balanced_qkvo_r16-001].

All LoRA runs use frozen CLIP vision encoder openai/clip-vit-base-patch32 [balanced_qkvo_r16-021].
The CLIP encoder produces 49 patch tokens per image [efficient_qv_r8-023].

All LoRA runs train separate RGB and thermal projectors with hidden dimension 1024 [balanced_qkvo_r16-022, balanced_qkvo_r16-006].
All LoRA runs train type embeddings (rgb_type, thermal_type) [balanced_qkvo_r16-007].

### LoRA configurations

The project uses LoRA fine-tuning with different configurations compared against each other [D-01].
Rank sweeps were not run equally: balanced_qkvo has more ranks than efficient_qv and all_linear [D-02].
The efficient (q,v) setup did not show good results in other experiments [D-02].

All LoRA runs use 4-bit NF4 quantization with double quantization [balanced_qkvo_r16-018].
All LoRA runs use PEFT type LORA and task type CAUSAL_LM [balanced_qkvo_r16-049, balanced_qkvo_r16-048].
All LoRA runs use bias setting 'none' [balanced_qkvo_r16-047].

| Run | Base LLM | Rank | Alpha | Dropout | Target modules | Projector hidden | Optimizer | LR | Scheduler | Warmup | Epochs planned | Epochs completed | Batch size | Grad accum | Effective BS | Grad clip | Best val epoch | [structural]
|-----|----------|------|-------|---------|----------------|-----------------|-----------|-----|-----------|--------|---------------|-----------------|------------|-----------|-------------|----------|----------------|-------------|
| firevlm_lora_balanced_qkvo_r16 | Llama-3.2-1B [balanced_qkvo_r16-001] | 16 [balanced_qkvo_r16-002] | 32 [balanced_qkvo_r16-003] | 0.05 [balanced_qkvo_r16-004] | q_proj, k_proj, v_proj, o_proj [balanced_qkvo_r16-005] | 1024 [balanced_qkvo_r16-022] | AdamW [balanced_qkvo_r16-008] | 1.5e-4 [balanced_qkvo_r16-009] | cosine+warmup [balanced_qkvo_r16-011] | 0.05 [balanced_qkvo_r16-012] | 8 [balanced_qkvo_r16-013] | 8 [balanced_qkvo_r16-014] | 4 [balanced_qkvo_r16-015] | 4 [balanced_qkvo_r16-016] | 16 [balanced_qkvo_r16-017] | 1.0 [balanced_qkvo_r16-025] | 6 [balanced_qkvo_r16-026] |
| firevlm_lora_balanced_qkvo_r32 | Llama-3.2-1B [balanced_qkvo_r32-001] | 32 [balanced_qkvo_r32-002] | 64 [balanced_qkvo_r32-003] | 0.05 [balanced_qkvo_r32-004] | q_proj, k_proj, v_proj, o_proj [balanced_qkvo_r32-005] | 1024 [balanced_qkvo_r32-021] | AdamW [balanced_qkvo_r32-008] | 1.5e-4 [balanced_qkvo_r32-009] | cosine+warmup [balanced_qkvo_r32-010] | 0.05 [balanced_qkvo_r32-011] | 10 [balanced_qkvo_r32-013] | 8 [balanced_qkvo_r32-014] | 4 [balanced_qkvo_r32-015] | 4 [balanced_qkvo_r32-016] | 16 [balanced_qkvo_r32-017] | 1.0 [balanced_qkvo_r32-018] | 5 [balanced_qkvo_r32-028] |
| firevlm_lora_balanced_qkvo_r4 | Llama-3.2-1B [balanced_qkvo_r4-001] | 4 [balanced_qkvo_r4-002] | 8 [balanced_qkvo_r4-003] | 0.05 [balanced_qkvo_r4-004] | q_proj, k_proj, v_proj, o_proj [balanced_qkvo_r4-005] | 1024 [balanced_qkvo_r4-052] | UNKNOWN [balanced_qkvo_r4-013] | 1.5e-4 [balanced_qkvo_r4-014] | UNKNOWN [balanced_qkvo_r4-015] | 0.05 [balanced_qkvo_r4-026] | 10 [balanced_qkvo_r4-020] | 8 [balanced_qkvo_r4-021] | 4 [balanced_qkvo_r4-016] | 4 [balanced_qkvo_r4-017] | 16 [balanced_qkvo_r4-018] | 1.0 [balanced_qkvo_r4-025] | 5 [balanced_qkvo_r4-030] |
| firevlm_lora_balanced_qkvo_r8 | Llama-3.2-1B [balanced_qkvo_r8-001] | 8 [balanced_qkvo_r8-002] | 16 [balanced_qkvo_r8-003] | 0.05 [balanced_qkvo_r8-004] | q_proj, k_proj, v_proj, o_proj [balanced_qkvo_r8-005] | 1024 [balanced_qkvo_r8-032] | AdamW [balanced_qkvo_r8-008] | 1.5e-4 [balanced_qkvo_r8-009] | cosine+warmup [balanced_qkvo_r8-010] | 0.05 [balanced_qkvo_r8-011] | 10 [balanced_qkvo_r8-014] | 9 [balanced_qkvo_r8-015] | 4 [balanced_qkvo_r8-016] | 4 [balanced_qkvo_r8-017] | 16 [balanced_qkvo_r8-018] | 1.0 [balanced_qkvo_r8-013] | 6 [balanced_qkvo_r8-023] |
| firevlm_lora_efficient_qv_r16 | Llama-3.2-1B [efficient_qv_r16-001] | 16 [efficient_qv_r16-002] | 32 [efficient_qv_r16-003] | 0.05 [efficient_qv_r16-004] | q_proj, v_proj [efficient_qv_r16-005] | 1024 [efficient_qv_r16-035] | UNKNOWN [efficient_qv_r16-008] | 1.5e-4 [efficient_qv_r16-009] | cosine+warmup [efficient_qv_r16-010] | 0.05 [efficient_qv_r16-011] | 10 [efficient_qv_r16-013] | 7 [efficient_qv_r16-014] | 4 [efficient_qv_r16-016] | 4 [efficient_qv_r16-017] | 16 [efficient_qv_r16-018] | 1.0 [efficient_qv_r16-030] | 4 [efficient_qv_r16-024] |
| firevlm_lora_efficient_qv_r8 | Llama-3.2-1B [efficient_qv_r8-001] | 8 [efficient_qv_r8-002] | 16 [efficient_qv_r8-003] | 0.05 [efficient_qv_r8-004] | q_proj, v_proj [efficient_qv_r8-005] | 1024 [efficient_qv_r8-024] | AdamW [efficient_qv_r8-009] | 2e-4 [efficient_qv_r8-010] | cosine+warmup [efficient_qv_r8-012] | 0.05 [efficient_qv_r8-013] | 100 [efficient_qv_r8-014] | 10 [efficient_qv_r8-015] | 4 [efficient_qv_r8-016] | 4 [efficient_qv_r8-017] | 16 [efficient_qv_r8-018] | 1.0 [efficient_qv_r8-028] | 6 [efficient_qv_r8-036] |
| firevlm_lora_high_capacity_all_linear_r16 | Llama-3.2-1B [high_capacity_all_linear_r16-001] | 16 [high_capacity_all_linear_r16-002] | 32 [high_capacity_all_linear_r16-003] | 0.05 [high_capacity_all_linear_r16-004] | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj [high_capacity_all_linear_r16-005] | 1024 [high_capacity_all_linear_r16-045] | AdamW [high_capacity_all_linear_r16-007] | 1e-4 [high_capacity_all_linear_r16-008] | cosine+warmup [high_capacity_all_linear_r16-010] | 0.05 [high_capacity_all_linear_r16-011] | 100 [high_capacity_all_linear_r16-012] | 9 [high_capacity_all_linear_r16-013] | 2 [high_capacity_all_linear_r16-014] | 8 [high_capacity_all_linear_r16-015] | 16 [high_capacity_all_linear_r16-016] | 1.0 [high_capacity_all_linear_r16-029] | 6 [high_capacity_all_linear_r16-024] |
| firevlm_lora_high_capacity_all_linear_r8 | Llama-3.2-1B [high_capacity_all_linear_r8-001] | 8 [high_capacity_all_linear_r8-002] | 16 [high_capacity_all_linear_r8-003] | 0.05 [high_capacity_all_linear_r8-004] | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj [high_capacity_all_linear_r8-005] | 1024 [high_capacity_all_linear_r8-027] | AdamW [high_capacity_all_linear_r8-007] | 1.5e-4 [high_capacity_all_linear_r8-008] | cosine+warmup [high_capacity_all_linear_r8-009] | 0.05 [high_capacity_all_linear_r8-010] | 10 [high_capacity_all_linear_r8-018] | 9 [high_capacity_all_linear_r8-019] | 4 [high_capacity_all_linear_r8-012] | 4 [high_capacity_all_linear_r8-013] | 16 [high_capacity_all_linear_r8-014] | 1.0 [high_capacity_all_linear_r8-015] | 6 [high_capacity_all_linear_r8-031] |
| firevlm_qwen2_1_5b_lora_balanced_qkvo_r16 | Qwen2-VL-1.5B [qwen2_1_5b_balanced_qkvo_r16-001] | 16 [qwen2_1_5b_balanced_qkvo_r16-002] | 32 [qwen2_1_5b_balanced_qkvo_r16-003] | 0.05 [qwen2_1_5b_balanced_qkvo_r16-004] | q_proj, k_proj, v_proj, o_proj [qwen2_1_5b_balanced_qkvo_r16-005] | 1024 [qwen2_1_5b_balanced_qkvo_r16-030] | AdamW [qwen2_1_5b_balanced_qkvo_r16-009] | 2e-4 [qwen2_1_5b_balanced_qkvo_r16-010] | cosine+warmup [qwen2_1_5b_balanced_qkvo_r16-013] | 0.05 [qwen2_1_5b_balanced_qkvo_r16-012] | 100 [qwen2_1_5b_balanced_qkvo_r16-014] | 10 [qwen2_1_5b_balanced_qkvo_r16-015] | 4 [qwen2_1_5b_balanced_qkvo_r16-018] | 4 [qwen2_1_5b_balanced_qkvo_r16-019] | 16 [qwen2_1_5b_balanced_qkvo_r16-020] | 1.0 [qwen2_1_5b_balanced_qkvo_r16-021] | 7 [qwen2_1_5b_balanced_qkvo_r16-034] |
| firevlm_qwen2_1_5b_lora_balanced_qkvo_r32 | Qwen2-VL-1.5B [qwen2_1_5b_balanced_qkvo_r32-001] | 32 [qwen2_1_5b_balanced_qkvo_r32-002] | 64 [qwen2_1_5b_balanced_qkvo_r32-003] | 0.05 [qwen2_1_5b_balanced_qkvo_r32-004] | q_proj, k_proj, v_proj, o_proj [qwen2_1_5b_balanced_qkvo_r32-005] | 1024 [qwen2_1_5b_balanced_qkvo_r32-035] | AdamW [qwen2_1_5b_balanced_qkvo_r32-007] | 2e-4 [qwen2_1_5b_balanced_qkvo_r32-008] | cosine+warmup [qwen2_1_5b_balanced_qkvo_r32-009] | 0.05 [qwen2_1_5b_balanced_qkvo_r32-010] | 100 [qwen2_1_5b_balanced_qkvo_r32-011] | 13 [qwen2_1_5b_balanced_qkvo_r32-012] | 4 [qwen2_1_5b_balanced_qkvo_r32-013] | 4 [qwen2_1_5b_balanced_qkvo_r32-014] | 16 [qwen2_1_5b_balanced_qkvo_r32-015] | 1.0 [qwen2_1_5b_balanced_qkvo_r32-031] | 5 [qwen2_1_5b_balanced_qkvo_r32-022] |
| firevlm_qwen2_1_5b_lora_balanced_qkvo_r4 | Qwen2-VL-1.5B [qwen2_1_5b_balanced_qkvo_r4-001] | 4 [qwen2_1_5b_balanced_qkvo_r4-002] | 8 [qwen2_1_5b_balanced_qkvo_r4-003] | 0.05 [qwen2_1_5b_balanced_qkvo_r4-004] | q_proj, k_proj, v_proj, o_proj [qwen2_1_5b_balanced_qkvo_r4-005] | 1024 [qwen2_1_5b_balanced_qkvo_r4-007] | AdamW [qwen2_1_5b_balanced_qkvo_r4-008] | 2e-4 [qwen2_1_5b_balanced_qkvo_r4-009] | cosine+warmup [qwen2_1_5b_balanced_qkvo_r4-010] | 0.05 [qwen2_1_5b_balanced_qkvo_r4-011] | 100 [qwen2_1_5b_balanced_qkvo_r4-012] | 14 [qwen2_1_5b_balanced_qkvo_r4-013] | 4 [qwen2_1_5b_balanced_qkvo_r4-016] | 4 [qwen2_1_5b_balanced_qkvo_r4-017] | 16 [qwen2_1_5b_balanced_qkvo_r4-018] | 1.0 [qwen2_1_5b_balanced_qkvo_r4-024] | 11 [qwen2_1_5b_balanced_qkvo_r4-025] |
| firevlm_qwen2_1_5b_lora_balanced_qkvo_r8 | Qwen2-VL-1.5B [qwen2_1_5b_balanced_qkvo_r8-001] | 8 [qwen2_1_5b_balanced_qkvo_r8-002] | 16 [qwen2_1_5b_balanced_qkvo_r8-003] | 0.05 [qwen2_1_5b_balanced_qkvo_r8-004] | q_proj, k_proj, v_proj, o_proj [qwen2_1_5b_balanced_qkvo_r8-005] | 1024 [qwen2_1_5b_balanced_qkvo_r8-028] | AdamW [qwen2_1_5b_balanced_qkvo_r8-007] | 2e-4 [qwen2_1_5b_balanced_qkvo_r8-008] | cosine+warmup [qwen2_1_5b_balanced_qkvo_r8-009] | 0.05 [qwen2_1_5b_balanced_qkvo_r8-023] | 100 [qwen2_1_5b_balanced_qkvo_r8-010] | 13 [qwen2_1_5b_balanced_qkvo_r8-011] | 4 [qwen2_1_5b_balanced_qkvo_r8-012] | 4 [qwen2_1_5b_balanced_qkvo_r8-013] | 16 [computed-001] | 1.0 [qwen2_1_5b_balanced_qkvo_r8-024] | 8 [qwen2_1_5b_balanced_qkvo_r8-017] |
| firevlm_qwen2_1_5b_lora_efficient_qv_r16 | Qwen2-VL-1.5B [qwen2_1_5b_efficient_qv_r16-001] | 16 [qwen2_1_5b_efficient_qv_r16-002] | 32 [qwen2_1_5b_efficient_qv_r16-003] | 0.05 [qwen2_1_5b_efficient_qv_r16-004] | q_proj, v_proj [qwen2_1_5b_efficient_qv_r16-005] | 1024 [qwen2_1_5b_efficient_qv_r16-027] | AdamW [qwen2_1_5b_efficient_qv_r16-009] | 2e-4 [qwen2_1_5b_efficient_qv_r16-008] | cosine+warmup [qwen2_1_5b_efficient_qv_r16-012] | 0.05 [qwen2_1_5b_efficient_qv_r16-011] | 100 [qwen2_1_5b_efficient_qv_r16-018] | 12 [qwen2_1_5b_efficient_qv_r16-019] | 4 [qwen2_1_5b_efficient_qv_r16-013] | 4 [qwen2_1_5b_efficient_qv_r16-014] | 16 [qwen2_1_5b_efficient_qv_r16-015] | 1.0 [qwen2_1_5b_efficient_qv_r16-016] | 9 [qwen2_1_5b_efficient_qv_r16-022] |
| firevlm_qwen2_1_5b_lora_efficient_qv_r8 | Qwen2-VL-1.5B [qwen2_1_5b_efficient_qv_r8-001] | 8 [qwen2_1_5b_efficient_qv_r8-002] | 16 [qwen2_1_5b_efficient_qv_r8-003] | 0.05 [qwen2_1_5b_efficient_qv_r8-004] | q_proj, v_proj [qwen2_1_5b_efficient_qv_r8-005] | 1024 [qwen2_1_5b_efficient_qv_r8-041] | AdamW [qwen2_1_5b_efficient_qv_r8-008] | 2e-4 [qwen2_1_5b_efficient_qv_r8-009] | cosine+warmup [qwen2_1_5b_efficient_qv_r8-010] | 0.05 [qwen2_1_5b_efficient_qv_r8-026] | 100 [qwen2_1_5b_efficient_qv_r8-011] | 12 [qwen2_1_5b_efficient_qv_r8-012] | 4 [qwen2_1_5b_efficient_qv_r8-013] | 4 [qwen2_1_5b_efficient_qv_r8-014] | 16 [computed-002] | 1.0 [qwen2_1_5b_efficient_qv_r8-027] | 9 [qwen2_1_5b_efficient_qv_r8-024] |
| firevlm_qwen2_1_5b_lora_high_capacity_all_linear_r16 | Qwen2-VL-1.5B [qwen2_1_5b_high_capacity_all_linear_r16-001] | 16 [qwen2_1_5b_high_capacity_all_linear_r16-002] | 32 [qwen2_1_5b_high_capacity_all_linear_r16-003] | 0.05 [qwen2_1_5b_high_capacity_all_linear_r16-004] | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj [qwen2_1_5b_high_capacity_all_linear_r16-005] | 1024 [qwen2_1_5b_high_capacity_all_linear_r16-039] | AdamW [qwen2_1_5b_high_capacity_all_linear_r16-010] | 2e-4 [qwen2_1_5b_high_capacity_all_linear_r16-011] | cosine+warmup [qwen2_1_5b_high_capacity_all_linear_r16-012] | 0.05 [qwen2_1_5b_high_capacity_all_linear_r16-013] | 100 [qwen2_1_5b_high_capacity_all_linear_r16-014] | 13 [qwen2_1_5b_high_capacity_all_linear_r16-015] | 4 [qwen2_1_5b_high_capacity_all_linear_r16-016] | 4 [qwen2_1_5b_high_capacity_all_linear_r16-017] | 16 [qwen2_1_5b_high_capacity_all_linear_r16-018] | 1.0 [qwen2_1_5b_high_capacity_all_linear_r16-034] | 8 [qwen2_1_5b_high_capacity_all_linear_r16-032] |
| firevlm_qwen2_1_5b_lora_high_capacity_all_linear_r8 | Qwen2-VL-1.5B [qwen2_1_5b_high_capacity_all_linear_r8-001] | 8 [qwen2_1_5b_high_capacity_all_linear_r8-003] | 16 [qwen2_1_5b_high_capacity_all_linear_r8-004] | 0.05 [qwen2_1_5b_high_capacity_all_linear_r8-005] | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj [qwen2_1_5b_high_capacity_all_linear_r8-006] | 1024 [qwen2_1_5b_high_capacity_all_linear_r8-033] | AdamW [qwen2_1_5b_high_capacity_all_linear_r8-010] | 2e-4 [qwen2_1_5b_high_capacity_all_linear_r8-011] | cosine+warmup [qwen2_1_5b_high_capacity_all_linear_r8-012] | 0.05 [qwen2_1_5b_high_capacity_all_linear_r8-013] | 100 [qwen2_1_5b_high_capacity_all_linear_r8-014] | 15 [qwen2_1_5b_high_capacity_all_linear_r8-015] | 4 [qwen2_1_5b_high_capacity_all_linear_r8-016] | 4 [qwen2_1_5b_high_capacity_all_linear_r8-017] | 16 [computed-003] | 1.0 [qwen2_1_5b_high_capacity_all_linear_r8-030] | 9 [qwen2_1_5b_high_capacity_all_linear_r8-023] |

All LoRA runs use weight decay 0.01 [balanced_qkvo_r16-010].
Early stopping patience is 3 for all runs except Llama balanced_qkvo_r16 which uses patience 2 [balanced_qkvo_r32-026, balanced_qkvo_r4-022, efficient_qv_r16-031, efficient_qv_r8-033, high_capacity_all_linear_r16-031, high_capacity_all_linear_r8-020, qwen2_1_5b_balanced_qkvo_r16-016, qwen2_1_5b_balanced_qkvo_r32-024, qwen2_1_5b_balanced_qkvo_r4-014, qwen2_1_5b_balanced_qkvo_r8-025, qwen2_1_5b_efficient_qv_r16-020, qwen2_1_5b_efficient_qv_r8-018, qwen2_1_5b_high_capacity_all_linear_r16-024, qwen2_1_5b_high_capacity_all_linear_r8-024, balanced_qkvo_r16-056].
Training prompt includes system message: "You are an expert wildfire intelligence system analyzing multimodal aerial imagery." [balanced_qkvo_r4-029].
Training prompts do not include options or thermal summary [balanced_qkvo_r16-023, balanced_qkvo_r16-024].
Max target tokens and max generate tokens are 32 for all runs [balanced_qkvo_r16-019, balanced_qkvo_r16-020].

Best checkpoint selection uses minimum validation loss [balanced_qkvo_r16-026].

## 4. Few-shot baseline

The few-shot baseline uses a frozen Qwen2.5-VL-3B-Instruct model [FS-001, D-03].
The baseline was kept for comparison only; comparing Llama and Qwen in zero/few-shot is not appropriate [D-03].

Shot counts evaluated range from 0 through 10 [FS-002].
Shot means the number of example question-answer pairs shown before the test query [FS-003].
Support examples were selected from the same category as the query when possible [FS-004].
Each query received a deterministic ordered 10-example support pool [FS-005].
k-shot runs used the first k examples from the same 10-example pool [FS-006].

System prompt describes the model as a wildfire analyst [FS-007].
Each demonstration and query includes both RGB and thermal images [FS-008].
Decoding uses greedy search with max_new_tokens=32, do_sample=False, num_beams=1 [FS-009, FS-010, FS-011].
Model quantization uses 4-bit NF4 [FS-012].

Metrics computed include exact_match, normalized_exact_match, bleu, rouge_l, answer_rate, latency_seconds, and input_tokens [FS-013, FS-014, FS-015, FS-016, FS-017, FS-018, FS-019].

The model was evaluated in frozen mode with no gradient computation [FS-072].
Number of weight updates is 0 [FS-059].
Total generations across all shot counts is 2,200 [FS-058].
Test set size per shot count is 200 queries [FS-057].
Bootstrap confidence intervals used 1,000 samples [FS-056].

Category-level results computed for: Classification, Cross-Modal Reasoning, Distribution and Segmentation, Flight Planning, Localization and Direction, and Presence and Detection [FS-062, FS-063, FS-064, FS-065, FS-066, FS-067].

The notebook completed all 11 shot counts from 0 through 10 [FS-071].

## 5. Results

### Few-shot baseline results

| Shot count | Exact match | ROUGE-L | Mean latency (s) | Mean input tokens | [structural]
|------------|-------------|---------|------------------|-------------------|-------------|
| 0 | 0.15 [FS-020] | 0.24378422484115084 [FS-031] | 0.40358946204999313 [FS-052] | 210.785 [FS-054] |
| 1 | 0.2 [FS-021] | 0.3112567783094099 [FS-032] | UNKNOWN | UNKNOWN |
| 2 | 0.235 [FS-022] | 0.3280119047619047 [FS-033] | UNKNOWN | UNKNOWN |
| 3 | 0.235 [FS-023] | 0.32900000000000007 [FS-034] | UNKNOWN | UNKNOWN |
| 4 | 0.245 [FS-024] | 0.3362222222222222 [FS-035] | UNKNOWN | UNKNOWN |
| 5 | 0.255 [FS-025] | 0.3420793650793651 [FS-036] | UNKNOWN | UNKNOWN |
| 6 | 0.26 [FS-026] | 0.3474285714285714 [FS-037] | UNKNOWN | UNKNOWN |
| 7 | 0.27 [FS-027] | 0.35850000000000004 [FS-038] | UNKNOWN | UNKNOWN |
| 8 | 0.26 [FS-028] | 0.3468333333333334 [FS-039] | UNKNOWN | UNKNOWN |
| 9 | 0.275 [FS-029] | 0.36683333333333334 [FS-040] | UNKNOWN | UNKNOWN |
| 10 | 0.28 [FS-030] | 0.376 [FS-041] | 2.231058431765 [FS-053] | 1919.29 [FS-055] |

Best shot count by exact_match metric is 10 [FS-060].
Best shot count by rouge_l metric is 10 [FS-061].

### Llama-3.2-1B LoRA results

| Run | Test exact match | Test BLEU | Test ROUGE-L | Test samples | [structural]
|-----|------------------|-----------|--------------|--------------|-------------|
| firevlm_lora_balanced_qkvo_r16 | 0.8815471394037067 [balanced_qkvo_r16-043] | 0.14565290091097322 [balanced_qkvo_r16-044] | 0.907313610375657 [balanced_qkvo_r16-045] | 2482 [balanced_qkvo_r16-046] |
| firevlm_lora_balanced_qkvo_r32 | 0.8682514101531024 [balanced_qkvo_r32-031] | 0.13982483811524185 [balanced_qkvo_r32-032] | 0.897375388511569 [balanced_qkvo_r32-033] | 2482 [balanced_qkvo_r32-034] |
| firevlm_lora_balanced_qkvo_r4 | 0.871474617244158 [balanced_qkvo_r4-047] | 0.14671102734219488 [balanced_qkvo_r4-048] | 0.8982080503434252 [balanced_qkvo_r4-049] | 2482 [balanced_qkvo_r4-050] |
| firevlm_lora_balanced_qkvo_r8 | 0.8847703464947623 [balanced_qkvo_r8-024] | 0.14579161116912756 [balanced_qkvo_r8-025] | 0.9121282759679215 [balanced_qkvo_r8-026] | 2482 [balanced_qkvo_r8-027] |
| firevlm_lora_efficient_qv_r16 | 0.8763094278807413 [efficient_qv_r16-026] | 0.14494801047911868 [efficient_qv_r16-027] | 0.9042592379417521 [efficient_qv_r16-028] | 2482 [efficient_qv_r16-029] |
| firevlm_lora_efficient_qv_r8 | 0.8638195004029009 [efficient_qv_r8-038] | 0.145080802066314 [efficient_qv_r8-039] | 0.8910853382448871 [efficient_qv_r8-040] | 2482 [efficient_qv_r8-041] |
| firevlm_lora_high_capacity_all_linear_r16 | 0.854552780016116 [high_capacity_all_linear_r16-025] | 0.14473430834259518 [high_capacity_all_linear_r16-026] | 0.8877940217182764 [high_capacity_all_linear_r16-027] | 2482 [high_capacity_all_linear_r16-028] |
| firevlm_lora_high_capacity_all_linear_r8 | 0.8763094278807413 [high_capacity_all_linear_r8-033] | 0.14303217021981574 [high_capacity_all_linear_r8-034] | 0.9061778135911899 [high_capacity_all_linear_r8-035] | 2482 [high_capacity_all_linear_r8-036] |

### Qwen2-VL-1.5B LoRA results

| Run | Test exact match | Test BLEU | Test ROUGE-L | Test samples | [structural]
|-----|------------------|-----------|--------------|--------------|-------------|
| firevlm_qwen2_1_5b_lora_balanced_qkvo_r16 | 0.8412570507655117 [qwen2_1_5b_balanced_qkvo_r16-036] | 0.1459590245474915 [qwen2_1_5b_balanced_qkvo_r16-037] | 0.87728694217413 [qwen2_1_5b_balanced_qkvo_r16-038] | 2482 [qwen2_1_5b_balanced_qkvo_r16-039] |
| firevlm_qwen2_1_5b_lora_balanced_qkvo_r32 | 0.854955680902498 [qwen2_1_5b_balanced_qkvo_r32-026] | 0.14002498442321482 [qwen2_1_5b_balanced_qkvo_r32-027] | 0.8868980468899887 [qwen2_1_5b_balanced_qkvo_r32-028] | 2482 [qwen2_1_5b_balanced_qkvo_r32-029] |
| firevlm_qwen2_1_5b_lora_balanced_qkvo_r4 | 0.8662369057211926 [qwen2_1_5b_balanced_qkvo_r4-027] | 0.1403136761760804 [qwen2_1_5b_balanced_qkvo_r4-028] | 0.8978943632247419 [qwen2_1_5b_balanced_qkvo_r4-029] | 2482 [qwen2_1_5b_balanced_qkvo_r4-030] |
| firevlm_qwen2_1_5b_lora_balanced_qkvo_r8 | 0.863013698630137 [qwen2_1_5b_balanced_qkvo_r8-018] | 0.14969716674577332 [qwen2_1_5b_balanced_qkvo_r8-019] | 0.8927995855876598 [qwen2_1_5b_balanced_qkvo_r8-020] | 2482 [qwen2_1_5b_balanced_qkvo_r8-021] |
| firevlm_qwen2_1_5b_lora_efficient_qv_r16 | 0.8605962933118453 [qwen2_1_5b_efficient_qv_r16-029] | 0.13964606127463883 [qwen2_1_5b_efficient_qv_r16-030] | 0.8936878861133494 [qwen2_1_5b_efficient_qv_r16-031] | 2482 [qwen2_1_5b_efficient_qv_r16-032] |
| firevlm_qwen2_1_5b_lora_efficient_qv_r8 | 0.8614020950846092 [qwen2_1_5b_efficient_qv_r8-019] | 0.13744401364244885 [qwen2_1_5b_efficient_qv_r8-020] | 0.8931861785810213 [qwen2_1_5b_efficient_qv_r8-021] | 2482 [qwen2_1_5b_efficient_qv_r8-022] |
| firevlm_qwen2_1_5b_lora_high_capacity_all_linear_r16 | 0.8573730862207897 [qwen2_1_5b_high_capacity_all_linear_r16-026] | 0.14073647668631462 [qwen2_1_5b_high_capacity_all_linear_r16-027] | 0.8919036107593722 [qwen2_1_5b_high_capacity_all_linear_r16-028] | 2482 [qwen2_1_5b_high_capacity_all_linear_r16-029] |
| firevlm_qwen2_1_5b_lora_high_capacity_all_linear_r8 | 0.8485092667203867 [qwen2_1_5b_high_capacity_all_linear_r8-025] | 0.1418188261375277 [qwen2_1_5b_high_capacity_all_linear_r8-026] | 0.8857871915889644 [qwen2_1_5b_high_capacity_all_linear_r8-027] | 2482 [qwen2_1_5b_high_capacity_all_linear_r8-028] |

## 6. Comparisons

Few-shot exact_match delta versus zero-shot: 1-shot +0.05, 2-shot +0.085, 3-shot +0.085, 4-shot +0.095, 5-shot +0.105, 6-shot +0.11, 7-shot +0.12, 8-shot +0.11, 9-shot +0.125, 10-shot +0.13 [FS-042, FS-043, FS-044, FS-045, FS-046, FS-047, FS-048, FS-049, FS-050, FS-051].

Exact Match is the most important metric according to the project owner [D-06].

## 7. Anomalies and caveats

The trial notebook (Wildfire_Generative_Custom_VLM_Kaggle.ipynb) has no text outputs, so row counts cannot be cited from it [DS-004].

No run_config.json file exists for firevlm_lora_balanced_qkvo_r4; hyperparameters must come from notebook or adapter_config [balanced_qkvo_r4-051].

## 8. Open questions

What is the paper title and dataset name for the dataset built on top of FLAME-3?
What does "FireVLM" mean in this project context?
What are the exact training and validation losses for few-shot baseline shots 1-9?
What are the mean latency and input token counts for few-shot baseline shots 1-9?
What is the optimizer for runs firevlm_lora_efficient_qv_r16 and firevlm_lora_balanced_qkvo_r4?
What is the scheduler for runs firevlm_lora_efficient_qv_r16 and firevlm_lora_balanced_qkvo_r4?
What is the max sequence length configuration for firevlm_qwen2_1_5b_lora_high_capacity_all_linear_r16?


---

# FACT ID RESOLUTIONS

[DS-001] The dataset origin is built by another paper on top of the FLAME-3 dataset = built by another paper on top of FLAME-3
[DS-002] The trial notebook used the Kaggle dataset caseypiere/wildfire-vqa for annotations = caseypiere/wildfire-vqa
[DS-003] The trial notebook used the FLAME-3 Kaggle dataset brycehopkins/flame-3-computer-vision-subset-sycan-marsh for images = brycehopkins/flame-3-computer-vision-subset-sycan-marsh
[DS-004] The trial notebook has no text outputs so row counts cannot be cited from it = UNKNOWN
[DS-005] The final pipeline (LoRA runs) loaded 207,306 raw annotation rows = 207306
[DS-006] After filtering for Sycan site in the final pipeline, 25,092 rows remained = 25092
[DS-007] The raw annotations contained three sites: Shoetank (120,360 rows), Wilamette (61,846 rows), and Sycan (25,092 rows) = Shoetank: 120360, Wilamette: 61846, Sycan: 25092
[DS-008] The final pipeline kept only rows from sites starting with 'Sycan' prefix = Sycan
[DS-009] The final pipeline identified 738 unique source image pairs after the strict pairing audit = 738
[DS-010] The audit CSV contains 738 rows documenting the source-to-Kaggle image pairing = 738
[DS-011] The audit CSV is byte-identical across all 16 LoRA runs = identical
[DS-012] The source image pairs include 622 Fire class images and 116 No Fire class images = Fire: 622, No Fire: 116
[DS-013] Each image pair has exactly 34 questions = 34
[DS-014] The pairing audit used radiometric TIFF signatures for exact matching, with 4 pairs requiring tolerance matching = 4
[DS-015] The audit CSV columns are: source_image_key, source_collection, source_class, source_filename, canonical_stem, match_mode, max_signature_error_celsius, expected_signature, observed_signature = 9 columns
[DS-016] The audit CSV source_collection values are 'Sycan 2A' (364 rows) and 'Sycan 2D' (374 rows) = Sycan 2A: 364, Sycan 2D: 374
[DS-017] The audit CSV source_class values are 'Fire' (622 rows) and 'No Fire' (116 rows) = Fire: 622, No Fire: 116
[DS-018] The audit CSV match_mode values are 'exact' (734 rows) and 'tolerance' (4 rows) = exact: 734, tolerance: 4
[DS-019] The train manifest contains 20,128 rows = 20128
[DS-020] The validation manifest contains 2,482 rows = 2482
[DS-022] The split was made by grouping all questions for each image into one split, with validation fraction 0.10 and test fraction 0.10 = VAL_FRAC=0.10, TEST_FRAC=0.10
[DS-023] The train split contains 592 unique images = 592
[DS-024] The validation split contains 73 unique images = 73
[DS-025] The test split contains 73 unique images = 73
[DS-026] The splits are verified to have no image leakage: train, validation, and test sets are disjoint for both RGB and thermal paths = disjoint
[DS-027] The train, validation, and test manifest files are byte-identical across all 8 Qwen2-1.5B LoRA runs = identical
[DS-028] Manifest records contain 19 top-level keys including image_id, question_id, category, question, answer, options, rgb_path, thermal_path, temp_summary, and pair_id = 19 keys
[DS-029] Each manifest record includes a temp_summary field with radiometric statistics (min, max, mean, std, top3_mean, pct_over_200, pct_over_400) = 7 statistics
[DS-030] The answer field in manifest records contains the ground truth answer text = answer field present
[DS-031] The options field in manifest records contains a list of candidate answers = options list present
[DS-032] Test predictions CSV contains 2,482 rows for LoRA runs = 2482
[DS-033] Test predictions CSV columns for LoRA runs are: pair_id, source_collection, canonical_stem, rgb_path, thermal_path, category, question, target, prediction, exact_match, bleu, rouge_l = 12 columns
[DS-034] The trial notebook (Wildfire_Generative_Custom_VLM_Kaggle.ipynb) was a trial run only, not the final pipeline = trial run
[DS-035] The preprocessing in the final pipeline includes strict radiometric pairing using TIFF temperature signatures to map source paths to canonical Kaggle image pairs = radiometric pairing
[DS-036] The preprocessing includes deduplication of rows by the subset: image_id, question_id, question, answer, rgb_path, thermal_path = deduplication applied
[DS-037] The preprocessing verifies no duplicate questions within a source image and no contradictory answers = verified
[DS-038] The canonical image paths resolved are stored in rgb_resolved and thermal_resolved fields = rgb_resolved, thermal_resolved
[DS-039] The split procedure uses a random seed of 42 = 42
[DS-040] The dataset name used in code is WildFireVQA or wildfire-vqa = WildFireVQA
[DS-041] The trial notebook attempted to use 3,000 train samples and 500 validation samples as a quick test configuration = MAX_TRAIN_SAMPLES=3000, MAX_VAL_SAMPLES=500
[DS-042] The final pipeline used all resolved training rows without sampling limits = MAX_TRAIN_SAMPLES=None
[DS-043] Question categories are present in the dataset and stored in the category field = category field present
[DS-044] An example question category is 'Presence and Detection' = Presence and Detection
[FS-001] Few-shot baseline model checkpoint is Qwen/Qwen2.5-VL-3B-Instruct = Qwen/Qwen2.5-VL-3B-Instruct
[FS-002] Shot counts evaluated range from 0 through 10 = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
[FS-003] Shot means the number of example question-answer pairs shown before the test query = demonstration examples
[FS-004] Support examples were selected from the same category as the query when possible = same category
[FS-005] Each query received a deterministic ordered 10-example support pool = 10 examples
[FS-006] k-shot runs used the first k examples from the same 10-example pool = first k examples
[FS-007] System prompt describes the model as a wildfire analyst = You are a wildfire analyst.
[FS-008] Each demonstration and query includes both RGB and thermal images = RGB and thermal
[FS-009] Decoding uses greedy search with max_new_tokens=32 = 32
[FS-010] Decoding parameter do_sample is False = False
[FS-011] Decoding parameter num_beams is 1 = 1
[FS-012] Model quantization uses 4-bit NF4 = 4-bit NF4
[FS-013] Metrics computed include exact_match = exact_match
[FS-014] Metrics computed include normalized_exact_match = normalized_exact_match
[FS-015] Metrics computed include bleu = bleu
[FS-016] Metrics computed include rouge_l = rouge_l
[FS-017] Metrics computed include answer_rate = answer_rate
[FS-018] Metrics computed include latency_seconds = latency_seconds
[FS-019] Metrics computed include input_tokens = input_tokens
[FS-020] Zero-shot exact_match is 0.15 = 0.15
[FS-021] 1-shot exact_match is 0.2 = 0.2
[FS-022] 2-shot exact_match is 0.235 = 0.235
[FS-023] 3-shot exact_match is 0.235 = 0.235
[FS-024] 4-shot exact_match is 0.245 = 0.245
[FS-025] 5-shot exact_match is 0.255 = 0.255
[FS-026] 6-shot exact_match is 0.26 = 0.26
[FS-027] 7-shot exact_match is 0.27 = 0.27
[FS-028] 8-shot exact_match is 0.26 = 0.26
[FS-029] 9-shot exact_match is 0.275 = 0.275
[FS-030] 10-shot exact_match is 0.28 = 0.28
[FS-031] Zero-shot rouge_l is 0.24378422484115084 = 0.24378422484115084
[FS-032] 1-shot rouge_l is 0.3112567783094099 = 0.3112567783094099
[FS-033] 2-shot rouge_l is 0.3280119047619047 = 0.3280119047619047
[FS-034] 3-shot rouge_l is 0.32900000000000007 = 0.32900000000000007
[FS-035] 4-shot rouge_l is 0.3362222222222222 = 0.3362222222222222
[FS-036] 5-shot rouge_l is 0.3420793650793651 = 0.3420793650793651
[FS-037] 6-shot rouge_l is 0.3474285714285714 = 0.3474285714285714
[FS-038] 7-shot rouge_l is 0.35850000000000004 = 0.35850000000000004
[FS-039] 8-shot rouge_l is 0.3468333333333334 = 0.3468333333333334
[FS-040] 9-shot rouge_l is 0.36683333333333334 = 0.36683333333333334
[FS-041] 10-shot rouge_l is 0.376 = 0.376
[FS-042] 1-shot exact_match delta versus zero-shot is 0.05 = 0.05
[FS-043] 2-shot exact_match delta versus zero-shot is 0.085 = 0.085
[FS-044] 3-shot exact_match delta versus zero-shot is 0.085 = 0.085
[FS-045] 4-shot exact_match delta versus zero-shot is 0.095 = 0.095
[FS-046] 5-shot exact_match delta versus zero-shot is 0.105 = 0.105
[FS-047] 6-shot exact_match delta versus zero-shot is 0.11 = 0.11
[FS-048] 7-shot exact_match delta versus zero-shot is 0.12 = 0.12
[FS-049] 8-shot exact_match delta versus zero-shot is 0.11 = 0.11
[FS-050] 9-shot exact_match delta versus zero-shot is 0.125 = 0.125
[FS-051] 10-shot exact_match delta versus zero-shot is 0.13 = 0.13
[FS-052] Zero-shot mean latency is 0.40358946204999313 seconds = 0.40358946204999313
[FS-053] 10-shot mean latency is 2.231058431765 seconds = 2.231058431765
[FS-054] Zero-shot mean input_tokens is 210.785 = 210.785
[FS-055] 10-shot mean input_tokens is 1919.29 = 1919.29
[FS-056] Bootstrap confidence intervals used 1000 samples = 1000
[FS-057] Test set size per shot count is 200 queries = 200
[FS-058] Total generations across all shot counts is 2200 = 2200
[FS-059] Number of weight updates is 0 = 0
[FS-060] Best shot count by exact_match metric is 10 = 10
[FS-061] Best shot count by rouge_l metric is 10 = 10
[FS-062] Category-level results computed for Classification category = Classification
[FS-063] Category-level results computed for Cross-Modal Reasoning category = Cross-Modal Reasoning
[FS-064] Category-level results computed for Distribution and Segmentation category = Distribution and Segmentation
[FS-065] Category-level results computed for Flight Planning category = Flight Planning
[FS-066] Category-level results computed for Localization and Direction category = Localization and Direction
[FS-067] Category-level results computed for Presence and Detection category = Presence and Detection
[FS-068] all_shots_test_predictions.csv has 2200 rows = 2200
[FS-069] all_shots_test_predictions.partial.csv has 2200 rows = 2200
[FS-070] Both all_shots_test_predictions.csv and all_shots_test_predictions.partial.csv have the same number of rows and columns = 2200 rows, same columns
[FS-071] The notebook completed all 11 shot counts from 0 through 10 = complete
[FS-072] Model was evaluated in frozen mode with no gradient computation = frozen
[balanced_qkvo_r16-001] Base LLM model = meta-llama/Llama-3.2-1B-Instruct
[balanced_qkvo_r16-002] LoRA rank (r) = 16
[balanced_qkvo_r16-003] LoRA alpha = 32
[balanced_qkvo_r16-004] LoRA dropout = 0.05
[balanced_qkvo_r16-005] LoRA target modules = q_proj, k_proj, v_proj, o_proj
[balanced_qkvo_r16-006] Multimodal projectors are trainable = true
[balanced_qkvo_r16-007] Type embeddings (rgb_type, thermal_type) are trainable = true
[balanced_qkvo_r16-008] Optimizer = AdamW
[balanced_qkvo_r16-009] Learning rate = 1.5e-4
[balanced_qkvo_r16-010] Weight decay = 0.01
[balanced_qkvo_r16-011] Scheduler = cosine schedule with warmup
[balanced_qkvo_r16-012] Warmup ratio = 0.05
[balanced_qkvo_r16-013] Epochs planned = 8
[balanced_qkvo_r16-014] Epochs completed = 8
[balanced_qkvo_r16-015] Batch size = 4
[balanced_qkvo_r16-016] Gradient accumulation steps = 4
[balanced_qkvo_r16-017] Effective batch size (batch_size × grad_accum_steps) = 16
[balanced_qkvo_r16-018] Precision (model dtype) = float16 (4-bit quantization for LLM)
[balanced_qkvo_r16-019] Max target tokens (generation limit during training) = 32
[balanced_qkvo_r16-020] Max generate tokens (inference) = 32
[balanced_qkvo_r16-021] Vision model (frozen CLIP encoder) = openai/clip-vit-base-patch32
[balanced_qkvo_r16-022] Projector hidden dimension = 1024
[balanced_qkvo_r16-023] Training prompt includes options = false
[balanced_qkvo_r16-024] Training prompt includes thermal summary = false
[balanced_qkvo_r16-025] Gradient clipping = 1.0
[balanced_qkvo_r16-026] Best validation checkpoint chosen by = lowest validation loss (epoch 6, val_loss=0.10173327302279538)
[balanced_qkvo_r16-027] Epoch 1 training loss = 0.5667597166542409
[balanced_qkvo_r16-028] Epoch 1 validation loss = 0.17429348732750805
[balanced_qkvo_r16-029] Epoch 2 training loss = 0.15928107154198784
[balanced_qkvo_r16-030] Epoch 2 validation loss = 0.14894001950764252
[balanced_qkvo_r16-031] Epoch 3 training loss = 0.12657817872463237
[balanced_qkvo_r16-032] Epoch 3 validation loss = 0.11407253071725801
[balanced_qkvo_r16-033] Epoch 4 training loss = 0.1050000655300477
[balanced_qkvo_r16-034] Epoch 4 validation loss = 0.10591680018004633
[balanced_qkvo_r16-035] Epoch 5 training loss = 0.08223631583592471
[balanced_qkvo_r16-036] Epoch 5 validation loss = 0.1062500713142438
[balanced_qkvo_r16-037] Epoch 6 training loss = 0.058128051975052004
[balanced_qkvo_r16-038] Epoch 6 validation loss = 0.10173327302279538
[balanced_qkvo_r16-039] Epoch 7 training loss = 0.03608036758185665
[balanced_qkvo_r16-040] Epoch 7 validation loss = 0.1204561637737019
[balanced_qkvo_r16-041] Epoch 8 training loss = 0.02243993421557503
[balanced_qkvo_r16-042] Epoch 8 validation loss = 0.13289014645683295
[balanced_qkvo_r16-043] Test metric: exact_match = 0.8815471394037067
[balanced_qkvo_r16-044] Test metric: bleu = 0.14565290091097322
[balanced_qkvo_r16-045] Test metric: rouge_l = 0.907313610375657
[balanced_qkvo_r16-046] Test metric: n_samples = 2482
[balanced_qkvo_r16-047] LoRA bias = none
[balanced_qkvo_r16-048] Task type = CAUSAL_LM
[balanced_qkvo_r16-049] PEFT type = LORA
[balanced_qkvo_r16-050] Training dataset: train samples = 20128
[balanced_qkvo_r16-051] Training dataset: validation samples = 2482
[balanced_qkvo_r16-052] Training dataset: test samples = 2482
[balanced_qkvo_r16-053] Training dataset: unique train images = 592
[balanced_qkvo_r16-054] Training dataset: unique validation images = 73
[balanced_qkvo_r16-055] Training dataset: unique test images = 73
[balanced_qkvo_r16-056] Early stopping patience = 2
[balanced_qkvo_r16-057] Early stopping minimum delta = 0.001
[balanced_qkvo_r16-058] Gradient checkpointing enabled = false
[balanced_qkvo_r32-001] Base model name or path = meta-llama/Llama-3.2-1B-Instruct
[balanced_qkvo_r32-002] LoRA rank r = 32
[balanced_qkvo_r32-003] LoRA alpha = 64
[balanced_qkvo_r32-004] LoRA dropout = 0.05
[balanced_qkvo_r32-005] LoRA target modules = q_proj, k_proj, v_proj, o_proj
[balanced_qkvo_r32-006] Task type = CAUSAL_LM
[balanced_qkvo_r32-007] LoRA bias = none
[balanced_qkvo_r32-008] Optimizer = AdamW
[balanced_qkvo_r32-009] Learning rate = 1.5e-4
[balanced_qkvo_r32-010] Learning rate scheduler = cosine with warmup
[balanced_qkvo_r32-011] Warmup ratio = 0.05
[balanced_qkvo_r32-012] Weight decay = 0.01
[balanced_qkvo_r32-013] Epochs planned = 10
[balanced_qkvo_r32-014] Epochs completed = 8
[balanced_qkvo_r32-015] Batch size = 4
[balanced_qkvo_r32-016] Gradient accumulation steps = 4
[balanced_qkvo_r32-017] Effective batch size = 16
[balanced_qkvo_r32-018] Gradient clipping norm = 1.0
[balanced_qkvo_r32-019] Training precision = mixed precision FP16
[balanced_qkvo_r32-020] 4-bit quantization enabled = True
[balanced_qkvo_r32-021] Projector hidden dimension = 1024
[balanced_qkvo_r32-022] Vision model = openai/clip-vit-base-patch32
[balanced_qkvo_r32-023] RGB and thermal projectors trained = yes
[balanced_qkvo_r32-024] Max target tokens = 32
[balanced_qkvo_r32-025] Max generate tokens = 32
[balanced_qkvo_r32-026] Early stopping patience = 3
[balanced_qkvo_r32-027] Early stopping minimum delta = 0.001
[balanced_qkvo_r32-028] Epoch with best validation loss = 5
[balanced_qkvo_r32-029] Best validation loss value = 0.11417946519628827
[balanced_qkvo_r32-030] Best checkpoint selection criterion = validation loss improvement by at least 0.001
[balanced_qkvo_r32-031] Test metric: Exact Match = 0.8682514101531024
[balanced_qkvo_r32-032] Test metric: BLEU-4 = 0.13982483811524185
[balanced_qkvo_r32-033] Test metric: ROUGE-L = 0.897375388511569
[balanced_qkvo_r32-034] Test samples evaluated = 2482
[balanced_qkvo_r32-035] Training prompt includes thermal summary = no
[balanced_qkvo_r32-036] Training prompt includes options = no
[balanced_qkvo_r32-037] Seed = 42
[balanced_qkvo_r4-001] Base model name or path = meta-llama/Llama-3.2-1B-Instruct
[balanced_qkvo_r4-002] LoRA rank r = 4
[balanced_qkvo_r4-003] LoRA alpha = 8
[balanced_qkvo_r4-004] LoRA dropout = 0.05
[balanced_qkvo_r4-005] LoRA target modules = q_proj;v_proj;o_proj;k_proj
[balanced_qkvo_r4-006] LoRA bias = none
[balanced_qkvo_r4-007] PEFT type = LORA
[balanced_qkvo_r4-008] Task type = CAUSAL_LM
[balanced_qkvo_r4-009] Use DoRA = False
[balanced_qkvo_r4-010] Multimodal projectors are trainable = Yes
[balanced_qkvo_r4-011] Vision model = openai/clip-vit-base-patch32
[balanced_qkvo_r4-012] Vision encoder is frozen = Yes
[balanced_qkvo_r4-013] Optimizer = UNKNOWN
[balanced_qkvo_r4-014] Learning rate = 0.00015
[balanced_qkvo_r4-015] Learning rate scheduler = UNKNOWN
[balanced_qkvo_r4-016] Batch size = 4
[balanced_qkvo_r4-017] Gradient accumulation steps = 4
[balanced_qkvo_r4-018] Effective batch size = 16
[balanced_qkvo_r4-019] Precision / quantization = 4-bit
[balanced_qkvo_r4-020] Max training epochs planned = 10
[balanced_qkvo_r4-021] Actual epochs completed = 8
[balanced_qkvo_r4-022] Early stopping patience = 3
[balanced_qkvo_r4-023] Early stopping minimum delta = 0.001
[balanced_qkvo_r4-024] Weight decay = 0.01
[balanced_qkvo_r4-025] Gradient clipping = 1.0
[balanced_qkvo_r4-026] Warmup ratio = 0.05
[balanced_qkvo_r4-027] Max target tokens = 32
[balanced_qkvo_r4-028] Max generate tokens = 32
[balanced_qkvo_r4-029] Training prompt system message = You are an expert wildfire intelligence system analyzing multimodal aerial imagery.
[balanced_qkvo_r4-030] Best checkpoint selection method = Validation loss; epoch 5 achieved lowest val_loss of 0.10455323495180928
[balanced_qkvo_r4-031] Epoch 1 training loss = 0.6019005797009779
[balanced_qkvo_r4-032] Epoch 1 validation loss = 0.1695299171613744
[balanced_qkvo_r4-033] Epoch 2 training loss = 0.16340908930534778
[balanced_qkvo_r4-034] Epoch 2 validation loss = 0.1502895923894226
[balanced_qkvo_r4-035] Epoch 3 training loss = 0.1288177008564408
[balanced_qkvo_r4-036] Epoch 3 validation loss = 0.12433211751564388
[balanced_qkvo_r4-037] Epoch 4 training loss = 0.10452087746491871
[balanced_qkvo_r4-038] Epoch 4 validation loss = 0.1106343234766884
[balanced_qkvo_r4-039] Epoch 5 training loss = 0.08851395468027679
[balanced_qkvo_r4-040] Epoch 5 validation loss (best) = 0.10455323495180928
[balanced_qkvo_r4-041] Epoch 6 training loss = 0.06751383247597229
[balanced_qkvo_r4-042] Epoch 6 validation loss = 0.10822574636995744
[balanced_qkvo_r4-043] Epoch 7 training loss = 0.04766625530620969
[balanced_qkvo_r4-044] Epoch 7 validation loss = 0.12483177215797492
[balanced_qkvo_r4-045] Epoch 8 training loss = 0.028978445438374967
[balanced_qkvo_r4-046] Epoch 8 validation loss = 0.1301415848405394
[balanced_qkvo_r4-047] Test metric: exact_match = 0.871474617244158
[balanced_qkvo_r4-048] Test metric: bleu = 0.14671102734219488
[balanced_qkvo_r4-049] Test metric: rouge_l = 0.8982080503434252
[balanced_qkvo_r4-050] Test metric: n_samples = 2482
[balanced_qkvo_r4-051] No run_config.json file exists for this run = Yes
[balanced_qkvo_r4-052] Projector hidden dimension = 1024
[balanced_qkvo_r8-001] Base model name or path = meta-llama/Llama-3.2-1B-Instruct
[balanced_qkvo_r8-002] LoRA rank r = 8
[balanced_qkvo_r8-003] LoRA alpha = 16
[balanced_qkvo_r8-004] LoRA dropout = 0.05
[balanced_qkvo_r8-005] Target modules for LoRA = k_proj;q_proj;v_proj;o_proj
[balanced_qkvo_r8-006] LoRA bias configuration = none
[balanced_qkvo_r8-007] Projectors are trained = yes
[balanced_qkvo_r8-008] Optimizer = AdamW
[balanced_qkvo_r8-009] Learning rate = 0.00015
[balanced_qkvo_r8-010] Learning rate scheduler = cosine with warmup
[balanced_qkvo_r8-011] Warmup ratio = 0.05
[balanced_qkvo_r8-012] Weight decay = 0.01
[balanced_qkvo_r8-013] Gradient clipping value = 1.0
[balanced_qkvo_r8-014] Epochs planned = 10
[balanced_qkvo_r8-015] Epochs completed = 9
[balanced_qkvo_r8-016] Batch size = 4
[balanced_qkvo_r8-017] Gradient accumulation steps = 4
[balanced_qkvo_r8-018] Effective batch size = 16
[balanced_qkvo_r8-019] Precision = mixed precision (float16 for compute, float32 for projectors)
[balanced_qkvo_r8-020] Max sequence length = 32 tokens for target; input is variable
[balanced_qkvo_r8-021] Training prompt structure = System role, RGB evidence, thermal evidence, question, assistant role
[balanced_qkvo_r8-022] Best checkpoint selection criterion = Lowest validation loss with minimum delta of 0.001 (early stopping patience 3)
[balanced_qkvo_r8-023] Best checkpoint was saved at epoch = 6
[balanced_qkvo_r8-024] Exact Match metric on test set = 0.8847703464947623
[balanced_qkvo_r8-025] BLEU metric on test set = 0.14579161116912756
[balanced_qkvo_r8-026] ROUGE-L metric on test set = 0.9121282759679215
[balanced_qkvo_r8-027] Number of test samples evaluated = 2482
[balanced_qkvo_r8-028] Vision model used = openai/clip-vit-base-patch32
[balanced_qkvo_r8-029] Vision encoder frozen = yes
[balanced_qkvo_r8-030] 4-bit quantization used = yes
[balanced_qkvo_r8-031] 4-bit quantization type = nf4 with double quantization
[balanced_qkvo_r8-032] Projector hidden dimension = 1024
[balanced_qkvo_r8-033] Gradient checkpointing enabled = no
[balanced_qkvo_r8-034] No errors in notebook execution = yes
[balanced_qkvo_r8-035] Notebook markdown title differs from folder name = Title says 'rank 16' but run is rank 8
[balanced_qkvo_r8-036] Actual experiment name selected in notebook = attention_r8
[computed-001] Effective batch size of firevlm_qwen2_1_5b_lora_balanced_qkvo_r8 is 16 = 16
[computed-002] Effective batch size of firevlm_qwen2_1_5b_lora_efficient_qv_r8 is 16 = 16
[computed-003] Effective batch size of firevlm_qwen2_1_5b_lora_high_capacity_all_linear_r8 is 16 = 16
[efficient_qv_r16-001] Base model name = meta-llama/Llama-3.2-1B-Instruct
[efficient_qv_r16-002] LoRA rank r = 16
[efficient_qv_r16-003] LoRA alpha = 32
[efficient_qv_r16-004] LoRA dropout = 0.05
[efficient_qv_r16-005] LoRA target modules = q_proj;v_proj
[efficient_qv_r16-006] LoRA bias setting = none
[efficient_qv_r16-007] Task type = CAUSAL_LM
[efficient_qv_r16-008] Optimizer = UNKNOWN
[efficient_qv_r16-009] Learning rate = 1.5e-4
[efficient_qv_r16-010] Scheduler type = cosine with warmup
[efficient_qv_r16-011] Warmup ratio = 0.05
[efficient_qv_r16-012] Weight decay = 0.01
[efficient_qv_r16-013] Epochs planned = 10
[efficient_qv_r16-014] Epochs completed = 7
[efficient_qv_r16-015] Early stopping triggered = true
[efficient_qv_r16-016] Batch size = 4
[efficient_qv_r16-017] Gradient accumulation steps = 4
[efficient_qv_r16-018] Effective batch size = 16
[efficient_qv_r16-019] Precision = 4-bit
[efficient_qv_r16-020] Vision model = openai/clip-vit-base-patch32
[efficient_qv_r16-021] Max target tokens = 32
[efficient_qv_r16-022] Max generate tokens = 32
[efficient_qv_r16-023] Best checkpoint selection method = validation loss minimum
[efficient_qv_r16-024] Best validation epoch = 4
[efficient_qv_r16-025] Best validation loss value = 0.10988031059959835
[efficient_qv_r16-026] Test set Exact Match metric = 0.8763094278807413
[efficient_qv_r16-027] Test set BLEU metric = 0.14494801047911868
[efficient_qv_r16-028] Test set ROUGE-L metric = 0.9042592379417521
[efficient_qv_r16-029] Test set sample count = 2482
[efficient_qv_r16-030] Gradient clipping value = 1.0
[efficient_qv_r16-031] Early stopping patience = 3
[efficient_qv_r16-032] Early stopping min delta = 1e-3
[efficient_qv_r16-033] Projectors trained = yes
[efficient_qv_r16-034] No errors in notebook outputs = true
[efficient_qv_r16-035] Projector hidden dimension = 1024
[efficient_qv_r8-001] Base model name or path = meta-llama/Llama-3.2-1B-Instruct
[efficient_qv_r8-002] LoRA rank r = 8
[efficient_qv_r8-003] LoRA alpha = 16
[efficient_qv_r8-004] LoRA dropout = 0.05
[efficient_qv_r8-005] LoRA target modules = q_proj;v_proj
[efficient_qv_r8-006] LoRA bias setting = none
[efficient_qv_r8-007] Task type = CAUSAL_LM
[efficient_qv_r8-008] PEFT type = LORA
[efficient_qv_r8-009] Optimizer = AdamW
[efficient_qv_r8-010] Learning rate = 2e-4
[efficient_qv_r8-011] Weight decay = 0.01
[efficient_qv_r8-012] Scheduler = cosine with warmup
[efficient_qv_r8-013] Warmup ratio = 0.05
[efficient_qv_r8-014] Epochs planned = 100
[efficient_qv_r8-015] Epochs completed = 10
[efficient_qv_r8-016] Batch size = 4
[efficient_qv_r8-017] Gradient accumulation steps = 4
[efficient_qv_r8-018] Effective batch size = 16
[efficient_qv_r8-019] Precision = float16 with 4-bit quantization
[efficient_qv_r8-020] 4-bit quantization type = nf4
[efficient_qv_r8-021] Vision model = openai/clip-vit-base-patch32
[efficient_qv_r8-022] Vision model frozen = True
[efficient_qv_r8-023] Vision encoder hidden size (patch tokens per image) = 49
[efficient_qv_r8-024] Projector hidden dimension = 1024
[efficient_qv_r8-025] Projector trained = True
[efficient_qv_r8-026] Multimodal projector has two instances = True
[efficient_qv_r8-027] Gradient checkpointing = False
[efficient_qv_r8-028] Gradient clipping norm = 1.0
[efficient_qv_r8-029] Max target tokens = 32
[efficient_qv_r8-030] Max generate tokens = 32
[efficient_qv_r8-031] Training prompt includes options = False
[efficient_qv_r8-032] Training prompt includes temperature summary = False
[efficient_qv_r8-033] Early stopping patience = 3
[efficient_qv_r8-034] Early stopping minimum delta = 1e-8
[efficient_qv_r8-035] Best checkpoint selected by = validation loss
[efficient_qv_r8-036] Best epoch with validation loss = 6
[efficient_qv_r8-037] Best validation loss value = 0.1289176479834496
[efficient_qv_r8-038] Test metric: exact match = 0.8638195004029009
[efficient_qv_r8-039] Test metric: BLEU = 0.145080802066314
[efficient_qv_r8-040] Test metric: ROUGE-L = 0.8910853382448871
[efficient_qv_r8-041] Test samples evaluated = 2482
[efficient_qv_r8-042] Training data samples = 20128
[efficient_qv_r8-043] Validation data samples = 2482
[efficient_qv_r8-044] Test data samples = 2482
[efficient_qv_r8-045] Training unique images = 592
[efficient_qv_r8-046] Validation unique images = 73
[efficient_qv_r8-047] Test unique images = 73
[efficient_qv_r8-048] Total unique images in dataset = 738
[efficient_qv_r8-049] Train batches per epoch = 5032
[efficient_qv_r8-050] Val batches per epoch = 621
[efficient_qv_r8-051] Trainable parameters = 6629376
[efficient_qv_r8-052] Total parameters = 843360512
[efficient_qv_r8-053] Trainable parameter percentage = 0.79
[efficient_qv_r8-054] Epoch 1 train loss = 1.1159152157355947
[efficient_qv_r8-055] Epoch 1 validation loss = 0.2329102546144742
[efficient_qv_r8-056] Epoch 1 minutes = 30.438832979566666
[efficient_qv_r8-057] Inference mode for LoRA adapters = True
[efficient_qv_r8-058] DoRA enabled = False
[efficient_qv_r8-059] QLoRA enabled = False
[efficient_qv_r8-060] PEFT version = 0.20.0
[high_capacity_all_linear_r16-001] Base LLM model = meta-llama/Llama-3.2-1B-Instruct
[high_capacity_all_linear_r16-002] LoRA rank r = 16
[high_capacity_all_linear_r16-003] LoRA alpha = 32
[high_capacity_all_linear_r16-004] LoRA dropout = 0.05
[high_capacity_all_linear_r16-005] LoRA target modules = o_proj;v_proj;k_proj;gate_proj;down_proj;up_proj;q_proj
[high_capacity_all_linear_r16-006] Trainable projectors (RGB and thermal multimodal projectors) = True
[high_capacity_all_linear_r16-007] Optimizer = AdamW
[high_capacity_all_linear_r16-008] Learning rate = 1e-4
[high_capacity_all_linear_r16-009] Weight decay = 0.01
[high_capacity_all_linear_r16-010] Scheduler = cosine_schedule_with_warmup
[high_capacity_all_linear_r16-011] Warmup ratio = 0.05
[high_capacity_all_linear_r16-012] Epochs planned = 100
[high_capacity_all_linear_r16-013] Epochs completed = 9
[high_capacity_all_linear_r16-014] Batch size per GPU = 2
[high_capacity_all_linear_r16-015] Gradient accumulation steps = 8
[high_capacity_all_linear_r16-016] Effective batch size = 16
[high_capacity_all_linear_r16-017] Precision = float16
[high_capacity_all_linear_r16-018] Quantization method = 4-bit NF4 with double quantization (QLoRA)
[high_capacity_all_linear_r16-019] Max sequence length (target tokens) = 32
[high_capacity_all_linear_r16-020] Max generate tokens = 32
[high_capacity_all_linear_r16-021] Vision model (CLIP) = openai/clip-vit-base-patch32
[high_capacity_all_linear_r16-022] Training prompt structure = system message + RGB evidence placeholder + thermal imagery evidence + user question + assistant header
[high_capacity_all_linear_r16-023] Best checkpoint selection method = validation loss minimization with early stopping (patience=3, min_delta=1e-8)
[high_capacity_all_linear_r16-024] Best checkpoint selected at epoch = 6
[high_capacity_all_linear_r16-025] Test metric: exact_match = 0.854552780016116
[high_capacity_all_linear_r16-026] Test metric: bleu = 0.14473430834259518
[high_capacity_all_linear_r16-027] Test metric: rouge_l = 0.8877940217182764
[high_capacity_all_linear_r16-028] Test metric: n_samples = 2482
[high_capacity_all_linear_r16-029] Gradient clipping = 1.0
[high_capacity_all_linear_r16-030] Gradient checkpointing = True
[high_capacity_all_linear_r16-031] Early stopping patience = 3
[high_capacity_all_linear_r16-032] Early stopping min_delta = 1e-8
[high_capacity_all_linear_r16-033] Train split samples = 20128
[high_capacity_all_linear_r16-034] Validation split samples = 2482
[high_capacity_all_linear_r16-035] Test split samples = 2482
[high_capacity_all_linear_r16-036] Trainable LLM parameters (PEFT report) = 11272192
[high_capacity_all_linear_r16-037] Total LLM parameters (PEFT report) = 1247086592
[high_capacity_all_linear_r16-038] Bias setting in LoRA = none
[high_capacity_all_linear_r16-039] PEFT type = LORA
[high_capacity_all_linear_r16-040] Task type = CAUSAL_LM
[high_capacity_all_linear_r16-041] Use DoRA = False
[high_capacity_all_linear_r16-042] Use QALoRA = False
[high_capacity_all_linear_r16-043] Inference mode for adapter config = True
[high_capacity_all_linear_r16-044] PEFT version = 0.20.0
[high_capacity_all_linear_r16-045] Projector hidden dimension = 1024
[high_capacity_all_linear_r8-001] Base model = meta-llama/Llama-3.2-1B-Instruct
[high_capacity_all_linear_r8-002] LoRA rank r = 8
[high_capacity_all_linear_r8-003] LoRA alpha = 16
[high_capacity_all_linear_r8-004] LoRA dropout = 0.05
[high_capacity_all_linear_r8-005] LoRA target modules = q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
[high_capacity_all_linear_r8-006] LoRA bias = none
[high_capacity_all_linear_r8-007] Optimizer = AdamW
[high_capacity_all_linear_r8-008] Learning rate = 0.00015 (1.5e-4)
[high_capacity_all_linear_r8-009] Learning rate scheduler = cosine with warmup
[high_capacity_all_linear_r8-010] Warmup ratio = 0.05
[high_capacity_all_linear_r8-011] Weight decay = 0.01
[high_capacity_all_linear_r8-012] Batch size = 4
[high_capacity_all_linear_r8-013] Gradient accumulation steps = 4
[high_capacity_all_linear_r8-014] Effective batch size = 16
[high_capacity_all_linear_r8-015] Gradient clipping norm = 1.0
[high_capacity_all_linear_r8-016] Precision = mixed (float16 for forward pass, float32 master weights)
[high_capacity_all_linear_r8-017] 4-bit quantization used = True
[high_capacity_all_linear_r8-018] Epochs planned = 10
[high_capacity_all_linear_r8-019] Epochs completed = 9
[high_capacity_all_linear_r8-020] Early stopping patience = 3
[high_capacity_all_linear_r8-021] Early stopping min delta = 0.001
[high_capacity_all_linear_r8-022] Training prompt includes thermal summary = False
[high_capacity_all_linear_r8-023] Training prompt includes options = False
[high_capacity_all_linear_r8-024] Max target tokens = 32
[high_capacity_all_linear_r8-025] Max generate tokens = 32
[high_capacity_all_linear_r8-026] Vision model (CLIP) = openai/clip-vit-base-patch32
[high_capacity_all_linear_r8-027] Projector hidden dimension = 1024
[high_capacity_all_linear_r8-028] Gradient checkpointing used = False
[high_capacity_all_linear_r8-029] Projectors trained = True
[high_capacity_all_linear_r8-030] Best checkpoint selection criterion = Lowest validation loss
[high_capacity_all_linear_r8-031] Best checkpoint epoch = 6
[high_capacity_all_linear_r8-032] Best validation loss = 0.10960923040422291
[high_capacity_all_linear_r8-033] Exact Match test metric = 0.8763094278807413
[high_capacity_all_linear_r8-034] BLEU-4 test metric = 0.14303217021981574
[high_capacity_all_linear_r8-035] ROUGE-L test metric = 0.9061778135911899
[high_capacity_all_linear_r8-036] Test samples evaluated = 2482
[high_capacity_all_linear_r8-037] Training prompt system message = You are an expert wildfire intelligence system analyzing multimodal aerial imagery.
[high_capacity_all_linear_r8-038] Seed = 42
[high_capacity_all_linear_r8-039] Task type = CAUSAL_LM
[qwen2_1_5b_balanced_qkvo_r16-001] Base model name or path = mit-han-lab/Qwen2-VL-1.5B-Instruct
[qwen2_1_5b_balanced_qkvo_r16-002] LoRA rank r = 16
[qwen2_1_5b_balanced_qkvo_r16-003] LoRA alpha = 32
[qwen2_1_5b_balanced_qkvo_r16-004] LoRA dropout = 0.05
[qwen2_1_5b_balanced_qkvo_r16-005] LoRA target modules = v_proj;o_proj;q_proj;k_proj
[qwen2_1_5b_balanced_qkvo_r16-006] LoRA bias setting = none
[qwen2_1_5b_balanced_qkvo_r16-007] PEFT type = LORA
[qwen2_1_5b_balanced_qkvo_r16-008] Task type = CAUSAL_LM
[qwen2_1_5b_balanced_qkvo_r16-009] Optimizer = AdamW
[qwen2_1_5b_balanced_qkvo_r16-010] Learning rate = 0.0002
[qwen2_1_5b_balanced_qkvo_r16-011] Weight decay = 0.01
[qwen2_1_5b_balanced_qkvo_r16-012] Warmup ratio = 0.05
[qwen2_1_5b_balanced_qkvo_r16-013] Learning rate scheduler = cosine_with_warmup
[qwen2_1_5b_balanced_qkvo_r16-014] Epochs planned = 100
[qwen2_1_5b_balanced_qkvo_r16-015] Epochs completed = 10
[qwen2_1_5b_balanced_qkvo_r16-016] Early stopping patience = 3
[qwen2_1_5b_balanced_qkvo_r16-017] Early stopping min delta = 1e-08
[qwen2_1_5b_balanced_qkvo_r16-018] Batch size = 4
[qwen2_1_5b_balanced_qkvo_r16-019] Gradient accumulation steps = 4
[qwen2_1_5b_balanced_qkvo_r16-020] Effective batch size after accumulation = 16
[qwen2_1_5b_balanced_qkvo_r16-021] Gradient clipping = 1.0
[qwen2_1_5b_balanced_qkvo_r16-022] Precision = torch.float16
[qwen2_1_5b_balanced_qkvo_r16-023] Quantization method = 4-bit NF4 with double quantization
[qwen2_1_5b_balanced_qkvo_r16-024] Gradient checkpointing enabled = False
[qwen2_1_5b_balanced_qkvo_r16-025] Max target tokens = 32
[qwen2_1_5b_balanced_qkvo_r16-026] Max generate tokens = 32
[qwen2_1_5b_balanced_qkvo_r16-027] Include options in prompt = False
[qwen2_1_5b_balanced_qkvo_r16-028] Include temperature summary in prompt = False
[qwen2_1_5b_balanced_qkvo_r16-029] Training prompt = You are an expert wildfire intelligence system analyzing multimodal aerial imagery.
[qwen2_1_5b_balanced_qkvo_r16-030] Projector hidden dimension = 1024
[qwen2_1_5b_balanced_qkvo_r16-031] RGB and thermal projectors trained = True
[qwen2_1_5b_balanced_qkvo_r16-032] Vision model = openai/clip-vit-base-patch32
[qwen2_1_5b_balanced_qkvo_r16-034] Best checkpoint selected by = validation loss on epoch 7
[qwen2_1_5b_balanced_qkvo_r16-035] Best validation loss = 0.1269925445630414
[qwen2_1_5b_balanced_qkvo_r16-036] Test metric: exact_match = 0.8412570507655117
[qwen2_1_5b_balanced_qkvo_r16-037] Test metric: bleu = 0.1459590245474915
[qwen2_1_5b_balanced_qkvo_r16-038] Test metric: rouge_l = 0.87728694217413
[qwen2_1_5b_balanced_qkvo_r16-039] Test metric: n_samples = 2482
[qwen2_1_5b_balanced_qkvo_r16-040] Backbone architecture = Qwen2ForCausalLM
[qwen2_1_5b_balanced_qkvo_r16-041] Backbone commit hash = 6e5b5399a390528a3b2c9f5109fb795553d3db71
[qwen2_1_5b_balanced_qkvo_r16-042] Torch version = 2.11.0+cu128
[qwen2_1_5b_balanced_qkvo_r16-043] Transformers version = 4.57.1
[qwen2_1_5b_balanced_qkvo_r16-044] PEFT version = 0.17.1
[qwen2_1_5b_balanced_qkvo_r16-045] Accelerate version = 1.10.1
[qwen2_1_5b_balanced_qkvo_r16-046] Bitsandbytes version = 0.48.1
[qwen2_1_5b_balanced_qkvo_r16-047] Seed = 42
[qwen2_1_5b_balanced_qkvo_r16-048] Train samples = 20128
[qwen2_1_5b_balanced_qkvo_r16-049] Validation samples = 2482
[qwen2_1_5b_balanced_qkvo_r16-050] Test samples = 2482
[qwen2_1_5b_balanced_qkvo_r32-001] Base model name = mit-han-lab/Qwen2-VL-1.5B-Instruct
[qwen2_1_5b_balanced_qkvo_r32-002] LoRA rank r = 32
[qwen2_1_5b_balanced_qkvo_r32-003] LoRA alpha = 64
[qwen2_1_5b_balanced_qkvo_r32-004] LoRA dropout = 0.05
[qwen2_1_5b_balanced_qkvo_r32-005] LoRA target modules = q_proj, k_proj, v_proj, o_proj
[qwen2_1_5b_balanced_qkvo_r32-006] Projectors trained = yes
[qwen2_1_5b_balanced_qkvo_r32-007] Optimizer = AdamW
[qwen2_1_5b_balanced_qkvo_r32-008] Learning rate = 0.0002
[qwen2_1_5b_balanced_qkvo_r32-009] Scheduler = cosine with warmup
[qwen2_1_5b_balanced_qkvo_r32-010] Warmup ratio = 0.05
[qwen2_1_5b_balanced_qkvo_r32-011] Epochs planned = 100
[qwen2_1_5b_balanced_qkvo_r32-012] Epochs completed = 13
[qwen2_1_5b_balanced_qkvo_r32-013] Batch size = 4
[qwen2_1_5b_balanced_qkvo_r32-014] Gradient accumulation steps = 4
[qwen2_1_5b_balanced_qkvo_r32-015] Effective batch size = 16
[qwen2_1_5b_balanced_qkvo_r32-016] Precision = float16
[qwen2_1_5b_balanced_qkvo_r32-017] Quantization = 4-bit NF4 with double quantization
[qwen2_1_5b_balanced_qkvo_r32-018] Max target tokens = 32
[qwen2_1_5b_balanced_qkvo_r32-019] Max generate tokens = 32
[qwen2_1_5b_balanced_qkvo_r32-020] Training prompt format = system prompt with RGB and thermal markers, no options, no temperature summary
[qwen2_1_5b_balanced_qkvo_r32-021] Best checkpoint selection criterion = validation loss
[qwen2_1_5b_balanced_qkvo_r32-022] Best validation epoch = 5
[qwen2_1_5b_balanced_qkvo_r32-023] Best validation loss = 0.13613873158223586
[qwen2_1_5b_balanced_qkvo_r32-024] Early stopping patience = 3
[qwen2_1_5b_balanced_qkvo_r32-025] Early stopping min delta = 1e-08
[qwen2_1_5b_balanced_qkvo_r32-026] Test metric: exact_match = 0.854955680902498
[qwen2_1_5b_balanced_qkvo_r32-027] Test metric: bleu = 0.14002498442321482
[qwen2_1_5b_balanced_qkvo_r32-028] Test metric: rouge_l = 0.8868980468899887
[qwen2_1_5b_balanced_qkvo_r32-029] Test samples evaluated = 2482
[qwen2_1_5b_balanced_qkvo_r32-030] Weight decay = 0.01
[qwen2_1_5b_balanced_qkvo_r32-031] Gradient clip = 1.0
[qwen2_1_5b_balanced_qkvo_r32-032] Gradient checkpointing = False
[qwen2_1_5b_balanced_qkvo_r32-033] Vision model = openai/clip-vit-base-patch32
[qwen2_1_5b_balanced_qkvo_r32-034] Vision encoder frozen = yes
[qwen2_1_5b_balanced_qkvo_r32-035] Projector hidden dimension = 1024
[qwen2_1_5b_balanced_qkvo_r4-001] Base model is Qwen2-VL 1.5B = mit-han-lab/Qwen2-VL-1.5B-Instruct
[qwen2_1_5b_balanced_qkvo_r4-002] LoRA rank r is 4 = 4
[qwen2_1_5b_balanced_qkvo_r4-003] LoRA alpha is 8 = 8
[qwen2_1_5b_balanced_qkvo_r4-004] LoRA dropout is 0.05 = 0.05
[qwen2_1_5b_balanced_qkvo_r4-005] LoRA target modules are q_proj, k_proj, v_proj, o_proj = q_proj;k_proj;v_proj;o_proj
[qwen2_1_5b_balanced_qkvo_r4-006] RGB and thermal projectors are trained = true
[qwen2_1_5b_balanced_qkvo_r4-007] Projector hidden dimension is 1024 = 1024
[qwen2_1_5b_balanced_qkvo_r4-008] Optimizer is AdamW = AdamW
[qwen2_1_5b_balanced_qkvo_r4-009] Learning rate is 0.0002 = 0.0002
[qwen2_1_5b_balanced_qkvo_r4-010] Scheduler is cosine schedule with warmup = cosine with warmup
[qwen2_1_5b_balanced_qkvo_r4-011] Warmup ratio is 0.05 = 0.05
[qwen2_1_5b_balanced_qkvo_r4-012] Epochs planned is 100 = 100
[qwen2_1_5b_balanced_qkvo_r4-013] Epochs completed is 14 = 14
[qwen2_1_5b_balanced_qkvo_r4-014] Early stopping patience is 3 = 3
[qwen2_1_5b_balanced_qkvo_r4-015] Early stopping min delta is 1e-08 = 1e-08
[qwen2_1_5b_balanced_qkvo_r4-016] Batch size is 4 = 4
[qwen2_1_5b_balanced_qkvo_r4-017] Gradient accumulation steps is 4 = 4
[qwen2_1_5b_balanced_qkvo_r4-018] Effective batch size is 16 = 16
[qwen2_1_5b_balanced_qkvo_r4-019] Compute precision is float16 = float16
[qwen2_1_5b_balanced_qkvo_r4-020] Model uses 4-bit quantization = True
[qwen2_1_5b_balanced_qkvo_r4-021] Max target tokens is 32 = 32
[qwen2_1_5b_balanced_qkvo_r4-022] Max generate tokens is 32 = 32
[qwen2_1_5b_balanced_qkvo_r4-023] Weight decay is 0.01 = 0.01
[qwen2_1_5b_balanced_qkvo_r4-024] Gradient clip is 1.0 = 1.0
[qwen2_1_5b_balanced_qkvo_r4-025] Best checkpoint selected at epoch 11 = 11
[qwen2_1_5b_balanced_qkvo_r4-026] Best validation loss is 0.12363872174578842 = 0.12363872174578842
[qwen2_1_5b_balanced_qkvo_r4-027] Test exact match is 0.8662369057211926 = 0.8662369057211926
[qwen2_1_5b_balanced_qkvo_r4-028] Test BLEU score is 0.1403136761760804 = 0.1403136761760804
[qwen2_1_5b_balanced_qkvo_r4-029] Test ROUGE-L score is 0.8978943632247419 = 0.8978943632247419
[qwen2_1_5b_balanced_qkvo_r4-030] Test n_samples is 2482 = 2482
[qwen2_1_5b_balanced_qkvo_r4-031] Training prompt does not include options = False
[qwen2_1_5b_balanced_qkvo_r4-032] Training prompt does not include temperature summary = False
[qwen2_1_5b_balanced_qkvo_r4-033] Vision model is CLIP ViT-B/32 = openai/clip-vit-base-patch32
[qwen2_1_5b_balanced_qkvo_r4-034] Vision encoder is frozen during training = true
[qwen2_1_5b_balanced_qkvo_r4-035] Gradient checkpointing is disabled = False
[qwen2_1_5b_balanced_qkvo_r4-036] Training uses seed 42 = 42
[qwen2_1_5b_balanced_qkvo_r8-001] Base model is Qwen2-VL 1.5B = mit-han-lab/Qwen2-VL-1.5B-Instruct
[qwen2_1_5b_balanced_qkvo_r8-002] LoRA rank is 8 = 8
[qwen2_1_5b_balanced_qkvo_r8-003] LoRA alpha is 16 = 16
[qwen2_1_5b_balanced_qkvo_r8-004] LoRA dropout is 0.05 = 0.05
[qwen2_1_5b_balanced_qkvo_r8-005] LoRA target modules are q_proj, k_proj, v_proj, o_proj = k_proj;q_proj;v_proj;o_proj
[qwen2_1_5b_balanced_qkvo_r8-006] Projectors are trained along with LoRA = True
[qwen2_1_5b_balanced_qkvo_r8-007] Optimizer is AdamW = AdamW
[qwen2_1_5b_balanced_qkvo_r8-008] Learning rate is 0.0002 = 0.0002
[qwen2_1_5b_balanced_qkvo_r8-009] Scheduler is cosine with warmup = get_cosine_schedule_with_warmup
[qwen2_1_5b_balanced_qkvo_r8-010] Epochs planned is 100 = 100
[qwen2_1_5b_balanced_qkvo_r8-011] Epochs completed is 13 = 13
[qwen2_1_5b_balanced_qkvo_r8-012] Batch size is 4 = 4
[qwen2_1_5b_balanced_qkvo_r8-013] Gradient accumulation steps is 4 = 4
[qwen2_1_5b_balanced_qkvo_r8-014] Compute precision is float16 = torch.float16
[qwen2_1_5b_balanced_qkvo_r8-015] Max sequence length / Max target tokens is 32 = 32
[qwen2_1_5b_balanced_qkvo_r8-016] Training prompt does not include options = False
[qwen2_1_5b_balanced_qkvo_r8-017] Best checkpoint selected by validation loss minimum at epoch 8 = 8
[qwen2_1_5b_balanced_qkvo_r8-018] Test exact match is 0.863013698630137 = 0.863013698630137
[qwen2_1_5b_balanced_qkvo_r8-019] Test BLEU score is 0.14969716674577332 = 0.14969716674577332
[qwen2_1_5b_balanced_qkvo_r8-020] Test ROUGE-L score is 0.8927995855876598 = 0.8927995855876598
[qwen2_1_5b_balanced_qkvo_r8-021] Number of test samples is 2482 = 2482
[qwen2_1_5b_balanced_qkvo_r8-022] Weight decay is 0.01 = 0.01
[qwen2_1_5b_balanced_qkvo_r8-023] Warmup ratio is 0.05 = 0.05
[qwen2_1_5b_balanced_qkvo_r8-024] Gradient clipping is 1.0 = 1.0
[qwen2_1_5b_balanced_qkvo_r8-025] Early stopping patience is 3 epochs = 3
[qwen2_1_5b_balanced_qkvo_r8-026] Quantization is 4-bit NF4 with double quantization = 4-bit NF4 with double quantization
[qwen2_1_5b_balanced_qkvo_r8-027] Gradient checkpointing is disabled = False
[qwen2_1_5b_balanced_qkvo_r8-028] Projector hidden dimension is 1024 = 1024
[qwen2_1_5b_efficient_qv_r16-001] Base model name = mit-han-lab/Qwen2-VL-1.5B-Instruct
[qwen2_1_5b_efficient_qv_r16-002] LoRA rank r = 16
[qwen2_1_5b_efficient_qv_r16-003] LoRA alpha scaling factor = 32
[qwen2_1_5b_efficient_qv_r16-004] LoRA dropout rate = 0.05
[qwen2_1_5b_efficient_qv_r16-005] LoRA target modules = v_proj, q_proj
[qwen2_1_5b_efficient_qv_r16-006] LoRA bias setting = none
[qwen2_1_5b_efficient_qv_r16-007] 4-bit quantization used = True
[qwen2_1_5b_efficient_qv_r16-008] Learning rate = 0.0002
[qwen2_1_5b_efficient_qv_r16-009] Optimizer type = AdamW
[qwen2_1_5b_efficient_qv_r16-010] Weight decay = 0.01
[qwen2_1_5b_efficient_qv_r16-011] Warmup ratio = 0.05
[qwen2_1_5b_efficient_qv_r16-012] Learning rate scheduler = cosine with warmup
[qwen2_1_5b_efficient_qv_r16-013] Batch size per device = 4
[qwen2_1_5b_efficient_qv_r16-014] Gradient accumulation steps = 4
[qwen2_1_5b_efficient_qv_r16-015] Effective batch size = 16
[qwen2_1_5b_efficient_qv_r16-016] Gradient clipping norm = 1.0
[qwen2_1_5b_efficient_qv_r16-017] Precision (dtype) = torch.float16
[qwen2_1_5b_efficient_qv_r16-018] Epochs planned = 100
[qwen2_1_5b_efficient_qv_r16-019] Epochs completed = 12
[qwen2_1_5b_efficient_qv_r16-020] Early stopping patience = 3
[qwen2_1_5b_efficient_qv_r16-021] Early stopping min delta = 1e-08
[qwen2_1_5b_efficient_qv_r16-022] Validation loss selected best checkpoint at epoch = 9
[qwen2_1_5b_efficient_qv_r16-023] Best validation loss value = 0.11771173346532535
[qwen2_1_5b_efficient_qv_r16-024] Gradient checkpointing enabled = False
[qwen2_1_5b_efficient_qv_r16-025] Max sequence length / max target tokens = 32
[qwen2_1_5b_efficient_qv_r16-026] Training prompt setup = system prompt + RGB/thermal imagery markers + user question without options
[qwen2_1_5b_efficient_qv_r16-027] Projector hidden dimension = 1024
[qwen2_1_5b_efficient_qv_r16-028] RGB and thermal projectors trained = True
[qwen2_1_5b_efficient_qv_r16-029] Test metric: exact match = 0.8605962933118453
[qwen2_1_5b_efficient_qv_r16-030] Test metric: BLEU-4 = 0.13964606127463883
[qwen2_1_5b_efficient_qv_r16-031] Test metric: ROUGE-L = 0.8936878861133494
[qwen2_1_5b_efficient_qv_r16-032] Test samples evaluated = 2482
[qwen2_1_5b_efficient_qv_r16-033] PyTorch version = 2.11.0+cu128
[qwen2_1_5b_efficient_qv_r16-034] Transformers version = 4.57.1
[qwen2_1_5b_efficient_qv_r16-035] PEFT version = 0.17.1
[qwen2_1_5b_efficient_qv_r16-036] Bitsandbytes version = 0.48.1
[qwen2_1_5b_efficient_qv_r16-037] LoRA implementation type = LORA
[qwen2_1_5b_efficient_qv_r16-038] Task type = CAUSAL_LM
[qwen2_1_5b_efficient_qv_r16-039] Inference mode enabled in adapter = True
[qwen2_1_5b_efficient_qv_r16-040] Run name indicates efficient q,v LoRA setup = efficient_qv_r16 matches target modules q_proj, v_proj with rank 16
[qwen2_1_5b_efficient_qv_r8-001] Base model is Qwen2-VL 1.5B Instruct = mit-han-lab/Qwen2-VL-1.5B-Instruct
[qwen2_1_5b_efficient_qv_r8-002] LoRA rank r is 8 = 8
[qwen2_1_5b_efficient_qv_r8-003] LoRA alpha is 16 = 16
[qwen2_1_5b_efficient_qv_r8-004] LoRA dropout is 0.05 = 0.05
[qwen2_1_5b_efficient_qv_r8-005] LoRA target modules are q_proj and v_proj = q_proj;v_proj
[qwen2_1_5b_efficient_qv_r8-006] LoRA target modules from run config are q_proj and v_proj = q_proj;v_proj
[qwen2_1_5b_efficient_qv_r8-007] Projectors (RGB and thermal) are trained as part of the run = yes
[qwen2_1_5b_efficient_qv_r8-008] Optimizer is AdamW = AdamW
[qwen2_1_5b_efficient_qv_r8-009] Learning rate is 0.0002 = 0.0002
[qwen2_1_5b_efficient_qv_r8-010] Scheduler is cosine with warmup = get_cosine_schedule_with_warmup
[qwen2_1_5b_efficient_qv_r8-011] Epochs planned in config is 100 = 100
[qwen2_1_5b_efficient_qv_r8-012] Training stopped after epoch 12 due to early stopping = 12
[qwen2_1_5b_efficient_qv_r8-013] Batch size is 4 = 4
[qwen2_1_5b_efficient_qv_r8-014] Gradient accumulation steps is 4 (effective batch size 16) = 4
[qwen2_1_5b_efficient_qv_r8-015] Precision is torch.float16 = torch.float16
[qwen2_1_5b_efficient_qv_r8-016] Max target tokens is 32 = 32
[qwen2_1_5b_efficient_qv_r8-017] Training prompt does not include options = False
[qwen2_1_5b_efficient_qv_r8-018] Early stopping patience is 3 = 3
[qwen2_1_5b_efficient_qv_r8-019] Test metric: exact_match is 0.8614020950846092 = 0.8614020950846092
[qwen2_1_5b_efficient_qv_r8-020] Test metric: bleu is 0.13744401364244885 = 0.13744401364244885
[qwen2_1_5b_efficient_qv_r8-021] Test metric: rouge_l is 0.8931861785810213 = 0.8931861785810213
[qwen2_1_5b_efficient_qv_r8-022] Test metric: n_samples is 2482 = 2482
[qwen2_1_5b_efficient_qv_r8-023] Epoch 1 validation loss = 0.23933891400898974
[qwen2_1_5b_efficient_qv_r8-024] Best validation loss is at epoch 9 with value 0.12088750428869108 = 0.12088750428869108
[qwen2_1_5b_efficient_qv_r8-025] Weight decay is 0.01 = 0.01
[qwen2_1_5b_efficient_qv_r8-026] Warmup ratio is 0.05 = 0.05
[qwen2_1_5b_efficient_qv_r8-027] Gradient clipping is 1.0 = 1.0
[qwen2_1_5b_efficient_qv_r8-028] Vision model is CLIP ViT-B/32 = openai/clip-vit-base-patch32
[qwen2_1_5b_efficient_qv_r8-029] 4-bit quantization is enabled = True
[qwen2_1_5b_efficient_qv_r8-030] Gradient checkpointing is disabled = False
[qwen2_1_5b_efficient_qv_r8-031] PyTorch version is 2.11.0+cu128 = 2.11.0+cu128
[qwen2_1_5b_efficient_qv_r8-032] Transformers version is 4.57.1 = 4.57.1
[qwen2_1_5b_efficient_qv_r8-033] PEFT version is 0.17.1 = 0.17.1
[qwen2_1_5b_efficient_qv_r8-034] Accelerate version is 1.10.1 = 1.10.1
[qwen2_1_5b_efficient_qv_r8-035] BitsAndBytes version is 0.48.1 = 0.48.1
[qwen2_1_5b_efficient_qv_r8-036] Backbone architecture is Qwen2ForCausalLM = Qwen2ForCausalLM
[qwen2_1_5b_efficient_qv_r8-037] Dataset source is kagglehub with Sycan marsh filtered data = kagglehub
[qwen2_1_5b_efficient_qv_r8-038] Validation fraction is 0.1 = 0.1
[qwen2_1_5b_efficient_qv_r8-039] Test fraction is 0.1 = 0.1
[qwen2_1_5b_efficient_qv_r8-040] Random seed is 42 = 42
[qwen2_1_5b_efficient_qv_r8-041] Projector hidden dimension is 1024 = 1024
[qwen2_1_5b_high_capacity_all_linear_r16-001] Base model name = mit-han-lab/Qwen2-VL-1.5B-Instruct
[qwen2_1_5b_high_capacity_all_linear_r16-002] LoRA rank = 16
[qwen2_1_5b_high_capacity_all_linear_r16-003] LoRA alpha = 32
[qwen2_1_5b_high_capacity_all_linear_r16-004] LoRA dropout = 0.05
[qwen2_1_5b_high_capacity_all_linear_r16-005] Target modules for LoRA = q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
[qwen2_1_5b_high_capacity_all_linear_r16-006] Bias setting for LoRA = none
[qwen2_1_5b_high_capacity_all_linear_r16-007] PEFT type = LORA
[qwen2_1_5b_high_capacity_all_linear_r16-008] Trainable other components: projectors = yes
[qwen2_1_5b_high_capacity_all_linear_r16-009] Trainable other components: modality embeddings = yes
[qwen2_1_5b_high_capacity_all_linear_r16-010] Optimizer = AdamW
[qwen2_1_5b_high_capacity_all_linear_r16-011] Learning rate = 0.0002
[qwen2_1_5b_high_capacity_all_linear_r16-012] Scheduler = cosine with warmup
[qwen2_1_5b_high_capacity_all_linear_r16-013] Warmup ratio = 0.05
[qwen2_1_5b_high_capacity_all_linear_r16-014] Epochs planned = 100
[qwen2_1_5b_high_capacity_all_linear_r16-015] Epochs completed = 13
[qwen2_1_5b_high_capacity_all_linear_r16-016] Batch size = 4
[qwen2_1_5b_high_capacity_all_linear_r16-017] Gradient accumulation steps = 4
[qwen2_1_5b_high_capacity_all_linear_r16-018] Effective batch size = 16
[qwen2_1_5b_high_capacity_all_linear_r16-019] Precision = torch.float16
[qwen2_1_5b_high_capacity_all_linear_r16-020] Quantization = 4-bit NF4 with double quantization
[qwen2_1_5b_high_capacity_all_linear_r16-021] Max sequence length = UNKNOWN
[qwen2_1_5b_high_capacity_all_linear_r16-022] Training prompt structure = system prompt + RGB/thermal markers + question
[qwen2_1_5b_high_capacity_all_linear_r16-023] Best checkpoint selection criterion = minimum validation loss
[qwen2_1_5b_high_capacity_all_linear_r16-024] Early stopping patience = 3
[qwen2_1_5b_high_capacity_all_linear_r16-025] Early stopping minimum delta = 1e-08
[qwen2_1_5b_high_capacity_all_linear_r16-026] Exact match test metric = 0.8573730862207897
[qwen2_1_5b_high_capacity_all_linear_r16-027] BLEU test metric = 0.14073647668631462
[qwen2_1_5b_high_capacity_all_linear_r16-028] ROUGE-L test metric = 0.8919036107593722
[qwen2_1_5b_high_capacity_all_linear_r16-029] Test samples count = 2482
[qwen2_1_5b_high_capacity_all_linear_r16-030] Epoch 7 validation loss = 0.13842907459096118
[qwen2_1_5b_high_capacity_all_linear_r16-031] Epoch 8 validation loss = 0.12536109598484085
[qwen2_1_5b_high_capacity_all_linear_r16-032] Lowest validation loss epoch = 8
[qwen2_1_5b_high_capacity_all_linear_r16-033] Weight decay = 0.01
[qwen2_1_5b_high_capacity_all_linear_r16-034] Gradient clip = 1.0
[qwen2_1_5b_high_capacity_all_linear_r16-035] Max target tokens = 32
[qwen2_1_5b_high_capacity_all_linear_r16-036] Max generate tokens = 32
[qwen2_1_5b_high_capacity_all_linear_r16-037] Vision model = openai/clip-vit-base-patch32
[qwen2_1_5b_high_capacity_all_linear_r16-038] CLIP frozen = yes
[qwen2_1_5b_high_capacity_all_linear_r16-039] Projector hidden dimension = 1024
[qwen2_1_5b_high_capacity_all_linear_r16-040] Gradient checkpointing = False
[qwen2_1_5b_high_capacity_all_linear_r8-001] Base model is Qwen2-VL 1.5B (extracted language component) = mit-han-lab/Qwen2-VL-1.5B-Instruct
[qwen2_1_5b_high_capacity_all_linear_r8-002] Vision encoder is CLIP ViT-B/32 = openai/clip-vit-base-patch32
[qwen2_1_5b_high_capacity_all_linear_r8-003] LoRA rank r is 8 = 8
[qwen2_1_5b_high_capacity_all_linear_r8-004] LoRA alpha is 16 = 16
[qwen2_1_5b_high_capacity_all_linear_r8-005] LoRA dropout is 0.05 = 0.05
[qwen2_1_5b_high_capacity_all_linear_r8-006] LoRA target modules are all linear layers in attention and MLP = q_proj;k_proj;v_proj;o_proj;gate_proj;up_proj;down_proj
[qwen2_1_5b_high_capacity_all_linear_r8-007] Adapter config confirms target modules in saved adapter = up_proj;down_proj;q_proj;gate_proj;v_proj;o_proj;k_proj
[qwen2_1_5b_high_capacity_all_linear_r8-008] Trainable components include RGB and thermal projectors = RGB and thermal projectors trainable
[qwen2_1_5b_high_capacity_all_linear_r8-009] Trainable components include type embeddings = rgb_type and thermal_type parameters
[qwen2_1_5b_high_capacity_all_linear_r8-010] Optimizer is AdamW = AdamW
[qwen2_1_5b_high_capacity_all_linear_r8-011] Learning rate is 2e-4 = 0.0002
[qwen2_1_5b_high_capacity_all_linear_r8-012] Learning rate scheduler is cosine with warmup = get_cosine_schedule_with_warmup
[qwen2_1_5b_high_capacity_all_linear_r8-013] Warmup ratio is 0.05 = 0.05
[qwen2_1_5b_high_capacity_all_linear_r8-014] Epochs planned is 100 = 100
[qwen2_1_5b_high_capacity_all_linear_r8-015] Epochs completed is 15 = 15
[qwen2_1_5b_high_capacity_all_linear_r8-016] Batch size is 4 = 4
[qwen2_1_5b_high_capacity_all_linear_r8-017] Gradient accumulation steps is 4 (effective batch size 16) = 4
[qwen2_1_5b_high_capacity_all_linear_r8-018] Precision is FP16 = torch.float16
[qwen2_1_5b_high_capacity_all_linear_r8-019] Quantization is 4-bit NF4 with double quantization = 4-bit NF4 with double quantization
[qwen2_1_5b_high_capacity_all_linear_r8-020] Max sequence length for generation is 32 tokens = 32
[qwen2_1_5b_high_capacity_all_linear_r8-021] Training prompt excludes options and thermal summary = INCLUDE_OPTIONS_IN_PROMPT=False, INCLUDE_TEMP_SUMMARY=False
[qwen2_1_5b_high_capacity_all_linear_r8-022] Best checkpoint selection criterion is validation loss = lowest val_loss across training
[qwen2_1_5b_high_capacity_all_linear_r8-023] Best checkpoint is from epoch 9 = 9
[qwen2_1_5b_high_capacity_all_linear_r8-024] Early stopping patience is 3 epochs = 3
[qwen2_1_5b_high_capacity_all_linear_r8-025] Test set exact_match metric is 0.8485092667203867 = 0.8485092667203867
[qwen2_1_5b_high_capacity_all_linear_r8-026] Test set BLEU-4 metric is 0.1418188261375277 = 0.1418188261375277
[qwen2_1_5b_high_capacity_all_linear_r8-027] Test set ROUGE-L metric is 0.8857871915889644 = 0.8857871915889644
[qwen2_1_5b_high_capacity_all_linear_r8-028] Test set size is 2482 samples = 2482
[qwen2_1_5b_high_capacity_all_linear_r8-029] Weight decay is 0.01 = 0.01
[qwen2_1_5b_high_capacity_all_linear_r8-030] Gradient clipping norm is 1.0 = 1.0
[qwen2_1_5b_high_capacity_all_linear_r8-031] Gradient checkpointing is disabled = False
[qwen2_1_5b_high_capacity_all_linear_r8-032] Use 4-bit quantization is True = True
[qwen2_1_5b_high_capacity_all_linear_r8-033] Projector hidden dimension is 1024 = 1024
[qwen2_1_5b_high_capacity_all_linear_r8-034] PyTorch version is 2.11.0+cu128 = 2.11.0+cu128
[qwen2_1_5b_high_capacity_all_linear_r8-035] Transformers version is 4.57.1 = 4.57.1
[qwen2_1_5b_high_capacity_all_linear_r8-036] PEFT version is 0.17.1 = 0.17.1
[qwen2_1_5b_high_capacity_all_linear_r8-037] Accelerate version is 1.10.1 = 1.10.1
[qwen2_1_5b_high_capacity_all_linear_r8-038] Bitsandbytes version is 0.48.1 = 0.48.1
[qwen2_1_5b_high_capacity_all_linear_r8-039] Backbone architecture is Qwen2ForCausalLM = Qwen2ForCausalLM
[qwen2_1_5b_high_capacity_all_linear_r8-040] Early stopping minimum delta is 1e-08 = 1e-08


# DECISION ID RESOLUTIONS

[D-01] Use LoRA fine-tuning with LoRA configurations compared against each other.
[D-02] Rank sweeps were not run equally for every LoRA setup. balanced_qkvo has more ranks than efficient_qv and all_linear.
[D-03] The zero-shot and few-shot baselines use a Qwen-based VLM, and are kept in the project for comparison only.
[D-04] Include a frozen zero-shot / few-shot baseline.
[D-05] Use a dataset built by another paper on top of the existing FLAME-3 dataset.
[D-06] Exact Match is considered the most important metric by the owner.
[D-07] The project is a visual question answering (VQA) system for wildfires.
[D-08] Wildfire_Generative_Custom_VLM_Kaggle.ipynb was a trial run only.
[D-09] Notebook titles and headings are not evidence; only code and file/folder names are trusted.
