# Applying this independent-study update

This bundle contains **new/updated lightweight repository files**, not large model weights.

1. Download the `CIS6900_repository_update.zip` archive and place it in your local `llm-posttraining` repository folder.
2. Extract the archive at the repository root. The `README.md` at the root intentionally replaces the old scaffold README.
3. Check the staged changes and commit/push:

```bash
cd /path/to/llm-posttraining
unzip -o /path/to/CIS6900_repository_update.zip

git status --short
git add README.md docs/ report/ scripts/recover_ifeval_results.py results/summary_for_report.csv
git diff --cached --stat
git commit -m "Document completed CIS 6900 experiments and research scope"
git push origin HEAD
```

Only stage additional research JSONs after checking for private keys, secret tokens or large model files. The zip does **not** delete any existing project files.

## Recover exact missing scores

If the original files live only in a saved RunPod results archive, extract that archive into the repository's root so it restores `results/raw/harness/quantized/...`, then run:

```bash
python scripts/recover_ifeval_results.py \
  --root results/raw/harness/quantized \
  --update-tex report/CIS6900_Independent_Study_Research_Paper.tex
```

This requires only the standard Python library, **no GPU**. The script writes the machine-readable `results/ifeval_quantized_recovered.csv` with SHA-256 source hashes. It fills LaTeX placeholders **only** for exact values found in actual result JSONs. If the source files are unavailable, leave the scores as missing.

After recovery, recompile the `.tex` in Overleaf and commit the changed `.tex` plus the recovered CSV. Update the matching README table only after validating the exact raw value.

## Before submitting to the advisor

- Verify the repository README status is no longer the old scaffold description.
- Confirm all quoted throughput values against `results/throughput/*.json`.
- Keep the paper's unperformed MMLU/ARC/perplexity, full concurrency, TTFT/TPOT and systems experiments labeled **not run**.
- Use `docs/advisor_qa.md` to prepare for the project discussion, particularly the DPO prompt-format result and the limits of single-run throughput data.
- Keep checkpoint archives on separate storage; never commit 5--15 GB weights or credentials.
