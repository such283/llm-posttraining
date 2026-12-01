# Experiment coverage and evidence ledger

**Scope:** Revised CIS 6900 Fall 2026 plan. These status labels describe the *actual recorded work*, not whether the original paper's target matrix was fully completed.

| Component | Status | Evidence | What not to claim |
| --- | --- | --- | --- |
| Full QLoRA SFT | Completed | 579 steps, training/eval logs and saved adapter | Multiple-seed robustness or optimal hyperparameters |
| DPO from merged SFT | Completed | 598 steps, preference evaluation, adapter | Universally improved alignment or best DPO beta |
| IFEval Base/SFT/DPO raw + chat | Completed | Full 541-prompt scores, separate formatting | That every checkpoint has higher chat scores after tuning |
| GPTQ generic/chat INT4 | Completed | Two saved quantization jobs and configurations | That the model is 75% smaller exactly or that this is a VRAM measurement |
| AWQ generic/chat INT4 | Completed | Two saved jobs and configurations | That method differences isolate algorithm alone |
| Four INT4 IFEval runs | Jobs completed; reporting partly verified | GPTQ chat and AWQ generic scores recorded; two other score JSONs not recovered into paper | Numeric accuracy for GPTQ generic or AWQ chat until verified |
| BF16 vs GPTQ vs AWQ vLLM throughput | Preliminary, completed three single runs | Three `results/throughput/*.json` files, one run each | Statistical significance, TTFT, TPOT, or concurrency crossover |
| MMLU / ARC-Challenge / WikiText-2 perplexity | Not run | No benchmark result | An estimated alignment tax |
| Serving concurrency matrix 1/4/16/64 | Not run | No run logs | Crossover batch size |
| GPU peak VRAM / latency distributions | Not run | No corresponding results | Memory saving inferred from checkpoint size |
| Triton INT4 dequantization / Nsight fallback | Not run | No code or profiler results | Systems kernel contribution |

## Primary artifact sources

- `results/eval_sft_vllm/summary.json`: Base/SFT IFEval conditions (raw and chat).
- DPO and INT4 IFEval: `results/raw/harness/`, if original run JSONs survived. Certain results were captured only in supplied terminal logs.
- `results/throughput/{dpo_merged,gptq_generic,awq_generic}.json`: 64-request runs; numbers are **not** averaged across seeds.
- `results/summary_for_report.csv`: tabular summary with a value **and an explicit evidence label** for every entry. Blank values mean missing verification, not zero.
- `results/training/`, `configs/`, `results/quantization/`: trainer states, training configs and quantization metadata when available.

## Recover missing scores (without a GPU)

From the repository root, with the raw harness JSON directory restored:

```bash
python scripts/recover_ifeval_results.py \
  --root results/raw/harness/quantized \
  --update-tex report/CIS6900_Independent_Study_Research_Paper.tex
```

The recovery script writes `results/ifeval_quantized_recovered.csv`, including full source path and SHA-256 of each measured result file. It updates only the LaTeX placeholders for scores successfully found. If the original result JSONs are not present in the repository, restore the saved evaluation-results archive first. Do **not** rerun paid GPU evaluations simply to fill a formatting placeholder.

## Reduced-scope justification

The limited rented-GPU budget prioritized successful model creation, a comparable IFEval evaluation protocol and preservation of core checkpoints. The proposed full knowledge, serving latency, concurrency and systems experiments were not feasible within that budget. This is a constraint on the claims, and the report separates it from confounding factors in experiments actually completed.
