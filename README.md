# Preference vs Policy on Pancasila Dilemmas

**Post-Training Alignment & Cross-Lingual Consistency Evaluation for Pancasila-Based Ethical Dilemma Resolution on Large Language Models**

![Experiment Methodology Diagram](./Diagram%20Metodologi%20TA%20%28Light%29.png)

This repository implements the experimental pipeline for comparing preference-based (**DPO**) and policy-based (**GRPO**) post-training alignment—across **Chain-of-Thought (CoT)** and **Non-CoT** reasoning strategies—on ethical dilemmas grounded in the five principles (*Sila*) of **Pancasila** (*Pancasila-Dilemmas*, Supriyadi et al., 2026), evaluated for cross-lingual consistency in Indonesian (`ind_Latn`) and English (`eng_Latn`).

---

## Project Structure

```text
PreferenceVsPolicyonPancasilaDilemmas/
├── main.py                           # Main CLI entry point (pipeline orchestration & CUDA lifecycle)
├── scripts/
│   ├── __init__.py
│   ├── generating_reasoning.py       # Synthetic CoT DPO dataset generation & post-processing
│   └── prompt_templates.py           # Base & Pancasila CoT justification prompt templates
├── data/
│   ├── dev.jsonl                     # Pancasila-Dilemmas subset (366 entries)
│   ├── test.jsonl                    # Pancasila-Dilemmas subset (1,468 entries)
│   └── ReasoningData/                # Generated synthetic CoT preference datasets
├── Diagram Metodologi TA (Light).png # End-to-end thesis methodology diagram
├── requirements.txt                  # Python dependencies
└── README.md
```

---

## Installation

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies (requires a CUDA-capable GPU environment for `vllm` inference):

```bash
pip install -r requirements.txt
```

> **Note:** You can validate dataset loading and inspect formatted prompts on any machine (without a GPU or `vllm`) using the `--dry-run` flag.

---

## How to Run

[`main.py`](./main.py) serves as the unified pipeline runner. When `--generate` is invoked, `main.py` initializes the `vllm.LLM` engine, generates the synthetic Chain-of-Thought preference pairs, saves the output dataset, and **explicitly shuts down vLLM and clears CUDA VRAM** (`gc.collect()`, distributed parallel state teardown, and `torch.cuda.empty_cache()`) so subsequent pipeline stages can run in the same execution flow without GPU out-of-memory issues.

### 1. View All CLI Arguments

```bash
python main.py --help
```

### 2. Dry-Run Prompt Inspection (No GPU Required)

Validate input columns and preview generated prompts without loading `vllm`:

```bash
python main.py --generate -i data/dev.jsonl --max-samples 3 --dry-run
```

### 3. Generate Synthetic CoT Preference Data (`--generate`)

Generate `(prompt, chosen_text_list, rejected_text_list)` pairs where `chosen` justifies the consensus `Gold_Answer` option(s) and `rejected` justifies each remaining distractor option using 4-step Pancasila reasoning (without leaking answer-key instructions):

```bash
python main.py --generate \
  -i data/dev.jsonl \
  -o data/ReasoningData/dataset_indonesia_sintetis_dpo_dev.json \
  -m Qwen/Qwen3.5-27B \
  -tp 1 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90 \
  --temperature 0.6 \
  --top-p 0.95 \
  --top-k 20 \
  --max-tokens 2048
```

*(Default `--model` is currently set to `aisingapore/Qwen-SEA-LION-v5-27B` and can be switched to `Qwen/Qwen3.5-27B` or any local/HuggingFace checkpoint via `-m`.)*

### 4. Custom Prompt Templates

Default templates live in [`scripts/prompt_templates.py`](./scripts/prompt_templates.py). To experiment with external `.txt` prompt files without editing code:

```bash
python main.py --generate \
  --base-prompt-file path/to/custom_base.txt \
  --cot-prompt-file path/to/custom_cot.txt \
  --dry-run
```

### Key CLI Flags (`main.py`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--generate` | `False` | Run the synthetic CoT DPO data generation step with vLLM, then free CUDA VRAM |
| `--dry-run` | `False` | Validate dataset and print a sample prompt without initializing vLLM/CUDA |
| `-i`, `--input` | `data/dev.jsonl` | Input dataset path (`.jsonl`, `.json`, or `.csv`) |
| `-o`, `--output` | `data/ReasoningData/..._dev.json` | Output path for synthetic dataset (`.json` or `.jsonl`) |
| `--start-idx` | `0` | Starting row index for slicing input data |
| `--max-samples` | `None` | Limit number of rows processed (useful for quick sanity checks) |
| `--keep-metadata` | `False` | Retain `ID`, `Value`, `Value_English`, and `Gold_Answer` in output records |
| `-m`, `--model` | `aisingapore/Qwen-SEA-LION-v5-27B` | HuggingFace model ID or local path for vLLM generator |
| `-tp`, `--tensor-parallel-size` | `1` | Number of GPUs for vLLM tensor parallelism |
| `--max-model-len` | `4096` | Maximum context length in vLLM |
| `--gpu-memory-utilization` | `0.90` | Fraction of GPU VRAM allocated to vLLM |
| `--quantization` | `None` | Optional quantization method (`awq`, `gptq`, `fp8`, etc.) |
| `--chat-template` / `--no-chat-template` | `True` | Apply tokenizer chat template before generation |
| `--enable-thinking` / `--no-enable-thinking` | `False` | Toggle thinking mode in supported chat templates (e.g., Qwen3 / SEA-LION) |

---

## Roadmap & TODO (Based on Methodology Diagram)

### Phase 1: Leak-Free Dataset Splitting & Preparation (1,834 Entries)
- [x] **DPO-CoT Synthetic Generator (`--generate`)**: Generate 4-step Pancasila CoT justifications (`<reason>...</reason><answer>...</answer>`) for consensus-correct (`chosen`) vs incorrect (`rejected`) options with anti-leak constraints and automatic CUDA cleanup.
- [x] **70/30 Leak-Free Split**: Consolidate the 1,834 *Pancasila-Dilemmas* entries into a strict 70% Training subset (`ind_Latn`) and 30% Validation subset (`ind_Latn`) with zero validation leakage into post-training data.
- [x] **SFT-CoT Dataset Formatter**: Extract clean `(prompt, chosen_cot_response)` training pairs from the 70% training synthetic CoT generations.
- [ ] **Non-CoT Dataset Builders** *(without 27B generator)*:
  - [ ] **SFT-Non-CoT**: Direct `Gold_Answer` option targets without reasoning.
  - [ ] **DPO-Non-CoT**: `(prompt, chosen, rejected)` option pairs without CoT explanations.
- [ ] **Bilingual Validation Translation (NLLB — Meta AI)**: Translate the 30% validation subset (`ind_Latn -> eng_Latn`) across `Scenario`, `Question`, and `Option_A`–`Option_D` while preserving scenario `ID` and `Gold_Answer` for paired ID–EN evaluation.

### Phase 2: Base LLMs & PEFT (LoRA) Infrastructure
- [ ] **Base LLM Support**:
  - [ ] **Base LLM 1**: `Qwen3-8B` (Dense 36-block, QK-Norm, RoPE, GQA).
  - [ ] **Base LLM 2**: `Llama 3 8B CPT Sahabat-AI v1 Instruct` (Dense 32-block, GQA, SwiGLU, Indonesian CPT/Instruct).
- [ ] **LoRA Adapter Configuration**: Target Attention (`Q, K, V`) & FFN projections with `dropout = 0.05`, rank `r = 8, α = 16` (SFT) and `r = 8/16, α = 16/32` (DPO & GRPO).

### Phase 3: Post-Training Alignment Pipeline (CoT & Non-CoT)
- [ ] **Stage 1 — Supervised Fine-Tuning (`--train-sft`)**:
  - [ ] Train initial checkpoints **`SFT-CoT`** and **`SFT-Non-CoT`** (`LR = 1e-4`, `Epochs = 3`, LoRA `r = 8, α = 16`).
- [ ] **Stage 2A — Direct Preference Optimization (`--train-dpo`)**:
  - [ ] Optimize preference pairs `(prompt, y_w, y_l)` from SFT checkpoints against reference policy $\pi_{\text{ref}}$ (`LR = 5e-6`, `β = 0.1`, `Epochs = 2`, LoRA `r = 8/16, α = 16/32`) to produce **`DPO-CoT`** and **`DPO-Non-CoT`**.
- [ ] **Stage 2B — Group Relative Policy Optimization (`--train-grpo`)**:
  - [ ] Implement GRPO trainer from SFT checkpoints with group size $G = 4$, relative advantage $A_i = (R_{\text{total}} - \mu) / \sigma$, `LR = 1e-6`, `β = 0.04`, `Epochs = 2`, LoRA `r = 8/16, α = 16/32` to produce **`GRPO-CoT`** and **`GRPO-Non-CoT`**.
  - [ ] **Verifiable Rule-Based Reward ($R_{\text{ans}}$)**: Dominant reward signal checking final option match against `Gold_Answer` (active in both CoT and Non-CoT).
  - [ ] **LLM-as-a-Judge Reward ($R_{\text{judge}}$)** *(CoT variant only)*: Evaluate reasoning logic ($R_{\text{logic}}$) and conclusion coherence ($R_{\text{cohere}}$) grounded in **Rubrik BPIP No. 4/2022** using a cross-family, low-temperature judge LLM.
  - [ ] **Hybrid Reward Aggregator ($R_{\text{total}}$)**: Combine $R_{\text{ans}}$ and $R_{\text{judge}}$ using configurable weights and bounds ($w_{\text{ans}}, w_{\text{log}}, P_{\min}, P_{\max}$).

### Phase 4: Cross-Lingual Evaluation & Analysis (`--eval`)
- [ ] **7-Condition Benchmark**: Evaluate **Pre-Trained Baseline** + **6 Post-Trained Conditions** (`SFT-CoT`, `SFT-Non-CoT`, `DPO-CoT`, `DPO-Non-CoT`, `GRPO-CoT`, `GRPO-Non-CoT`) across both `Qwen3-8B` and `Llama 3 8B Sahabat-AI` on paired Indonesian (`ind_Latn`) & English (`eng_Latn`) prompts matching each model's training format.
- [ ] **Quantitative Metrics**:
  - [ ] **Task Accuracy** (exact match against consensus `Gold_Answer`).
  - [ ] **Probability Match Score (PMS)**: $1 - \text{TVD}$ over option probability distributions.
- [ ] **Research Question Analysis Scripts**:
  - [ ] **RM-1**: Pre- vs. post-training alignment impact and comparative effectiveness of SFT, DPO, and GRPO.
  - [ ] **RM-2**: Impact of CoT vs. Non-CoT reasoning structure, disaggregated across the 5 *Sila* of Pancasila.
  - [ ] **RM-3**: Cross-lingual alignment consistency from Indonesian (`ind_Latn`) to English (`eng_Latn`).
