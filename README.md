# CIS 6900 — LLM Post-Training and Inference Optimization

**Fall 2026 independent study | University of South Florida**  
**Student:** Supradeep Chitumalla · **Advisor:** Dr. Guangjing Wang  
**Status:** Experimental work completed to a reduced scope; manuscript and results are being consolidated for submission.

This project investigates how supervised fine-tuning (SFT), direct preference optimization (DPO), and four-bit post-training quantization affect a **Qwen2.5-7B base model**. The study also measures a preliminary throughput comparison under vLLM. It is an *implementation and empirical evaluation study*, not a claim of a new training or quantization algorithm.

## Research questions and evidence

| Research question | What the completed work supports | What remains outside the measured scope |
| --- | --- | --- |
| **RQ1 — Post-training** | One QLoRA SFT and one DPO run; full IFEval comparisons of Base, SFT, and DPO using both raw and chat-templated prompts | MMLU, ARC-Challenge and WikiText-2 perplexity; therefore **no measured alignment tax** |
| **RQ2 — Quantization** | Four INT4 checkpoints: GPTQ and AWQ, each calibrated on WikiText-2 or chat-formatted `no_robots`; completed IFEval runs | Two exact result values still need retrieval from the original IFEval JSONs to complete the numerical table |
| **RQ3 — Inference efficiency** | One comparable 64-request synthetic throughput run for BF16 DPO, GPTQ generic and AWQ generic | Concurrency crossover, TTFT/TPOT distributions, peak-memory comparisons, repeated trials |

### End-to-end pipeline

```text
Qwen/Qwen2.5-7B (base)
    │
    ├─ QLoRA SFT: HuggingFaceH4/no_robots
    │      └─ SFT adapter → merged BF16 SFT
    │
    ├─ QLoRA DPO: HuggingFaceH4/ultrafeedback_binarized
    │      └─ DPO adapter → merged BF16 DPO
    │
    ├─ GPTQ INT4 ── WikiText-2 generic calibration (128 samples)
    │             └─ chat calibration (128 samples)
    ├─ AWQ INT4 ─── WikiText-2 generic calibration (128 samples)
    │             └─ chat calibration (128 samples)
    └─ IFEval and vLLM inference measurements
```

**Critical checkpoint order:** The DPO adapter is applied to the **SFT-merged checkpoint**, not to the original Qwen base model. All four deployment quantizations start from the **same merged DPO model**.

## Recorded results

### Base → SFT → DPO: IFEval

**Prompt-level strict accuracy** on the full 541-prompt IFEval task. All conditions are zero-shot; raw and chat are **separate prompt-format conditions** and must not be pooled.

| Checkpoint | Raw | Chat template |
| --- | ---: | ---: |
| Base | 29.02% | **37.52%** |
| SFT | 29.21% | 30.87% |
| DPO | **34.20%** | 33.27% |

The reported DPO run improves on **SFT** by **4.99 percentage points** (raw) and **2.40 percentage points** (chat), but the original base model retains the best chat-templated score. The post-training gain is **not universal**. Source: `results/eval_sft_vllm/summary.json`, DPO lm-evaluation-harness artifacts, and experiment logs.

### INT4 quality: chat-templated IFEval

| Model | Calibration | Strict accuracy | Verification |
| --- | --- | ---: | --- |
| BF16 DPO | Not applicable | 33.27% | Recorded |
| GPTQ INT4 | WikiText-2 | Pending extraction | Evaluation job completed; numerical JSON not independently recovered |
| GPTQ INT4 | Chat | 29.94% | Recorded terminal output |
| AWQ INT4 | WikiText-2 | 32.90% | Recorded terminal output |
| AWQ INT4 | Chat | Pending extraction | Evaluation job completed; numerical JSON not independently recovered |

These are **practical-recipe** comparisons, not an isolated algorithmic A/B test: GPTQ used symmetric 4-bit weights; AWQ used the asymmetric `W4A16_ASYM` recipe. Calibration data also differ. To recover any remaining scores *without a GPU*, run:

```bash
python scripts/recover_ifeval_results.py
```

This scans the original harness result JSON files and creates `results/ifeval_quantized_recovered.csv` containing the original source path and SHA-256 for every recovered value. Add `--update-tex report/CIS6900_Independent_Study_Research_Paper.tex` to fill only values supported by a recovered JSON. Never infer a missing score from another model's evaluation or re-label incomplete evidence as measured.

### Checkpoint size and preliminary throughput

The GPTQ logs measured **14.19 GB BF16 → 5.19 GB INT4**, a **63.40% reduction in saved checkpoint size**, *not* measured peak GPU memory.

One vLLM run per model was performed after four warm-up prompts using **64 synthetic requests**, each with **256 input and 128 output tokens**, on an NVIDIA **A100-SXM4-80GB** GPU:

| Checkpoint | Requests/s | Total tokens/s | Output tokens/s |
| --- | ---: | ---: | ---: |
| DPO BF16 | 10.01 | 3,844.62 | 1,281.54 |
| GPTQ INT4, generic | 16.62 | **6,383.47** | **2,127.82** |
| AWQ INT4, generic | 16.60 | 6,376.23 | 2,125.41 |

The quantized checkpoints achieved ~**1.66×** BF16 total throughput **for this single synthetic workload**. These data **do not establish** latency improvements, statistical significance, an optimal batch size, or the requested efficiency crossover. The original JSON files are `results/throughput/{dpo_merged,gptq_generic,awq_generic}.json`.

## Code and artifacts

| Path | Purpose |
| --- | --- |
| `configs/` | Training and evaluation configurations |
| `scripts/train_sft.py`, `scripts/train_dpo.py`, `scripts/merge_sft.py` | Model adaptation and merge |
| `scripts/prepare_calibration.py` | Deterministic generic/chat calibration generation |
| `scripts/quantize_gptq.py`, `scripts/quantize_awq.py` | Four INT4 quantization runs |
| `scripts/evaluate_sft_vllm.py` | vLLM + lm-evaluation-harness IFEval evaluation |
| `scripts/recover_ifeval_results.py` | Recover exact metrics from existing JSON artifacts (CPU only) |
| `results/eval_sft_vllm/`, `results/raw/harness/` | IFEval summaries and original runs, where committed |
| `results/throughput/` | Preliminary synthetic throughput JSONs |
| `report/CIS6900_Independent_Study_Research_Paper.tex` | Overleaf-ready IEEE-style research manuscript |
| `docs/advisor_qa.md` | Technical discussion and advisor defense preparation |
| `docs/experiment_status.md` | Evidence ledger for completed, partial, and unperformed work |
| `results/summary_for_report.csv` | Compact, machine-readable metric summary with evidence labels |

**Reproducibility caveat:** model checkpoints, GPU environments, software versions and locally archived trainer states are not necessarily included in Git. Please preserve checkpoint archives separately; do **not** upload full model weights, API keys, tokens, or credentials. The original training environment and dependency versions may need recreation for reruns; this README does not claim a one-command fully reproducible installation.

## Training and quantization (reference commands)

Execute these in appropriate, **separate Python environments** from the repository root; the large runs require a GPU and existing dependencies/checkpoints:

```bash
python -m scripts.train_sft --config configs/sft_full.yaml
python -m scripts.merge_sft --adapter outputs/sft_full/adapter --output outputs/sft_merged
python -m scripts.train_dpo --config configs/dpo_full.yaml

# Merge the DPO adapter into outputs/sft_merged before quantizing.
python -m scripts.prepare_calibration
python scripts/quantize_gptq.py generic
python scripts/quantize_gptq.py chat
python scripts/quantize_awq.py generic
python scripts/quantize_awq.py chat
```

During this study, the training setup used QLoRA (NF4 for the frozen base); GPTQ/AWQ were a **second, deployment-oriented post-training quantization step**. Do not conflate these representations or their error sources.

## Limitations and future work

* **Training:** one primary seed and one main SFT/DPO configuration; no learning-rate or DPO-beta sweeps.
* **Quality:** IFEval measures compliance with verifiable instructions, not general reasoning or a knowledge regression. MMLU/ARC/perplexity were **not run**.
* **Quantization:** GPTQ/AWQ methods, symmetry conventions, calibration sources and kernels are confounded; chat calibration was drawn from the SFT source distribution.
* **Inference:** one 64-request throughput measurement per model; no confidence intervals, TTFT, TPOT, multi-concurrency crossover, or measured peak-VRAM comparison.
* **Systems extension:** the proposed Triton INT4 dequantization kernel / KV-cache or Nsight fallback was **not completed**.
* **Artifacts:** exact scores for two completed INT4 evaluations are **not included in the current manuscript** until extracted from source JSONs.

The advisor-approved Fall 2026 semester plan envisioned a broader experimental matrix. This reduced scope reflects actual work completed under a limited rented-GPU budget and should be interpreted accordingly.

## References

The full technical report contains the academic bibliography (LoRA, QLoRA, DPO, GPTQ, AWQ, IFEval, PagedAttention and related tooling). Also see the model and dataset documentation:

- [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B)
- [HuggingFaceH4/no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots)
- [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized)
- [GPTQModel](https://github.com/ModelCloud/GPTQModel), [LLM Compressor](https://docs.vllm.ai/projects/llm-compressor/), [vLLM](https://docs.vllm.ai/)
