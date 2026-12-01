"""Recover IFEval scores from EXISTING lm-evaluation-harness results (no GPU).

Usage:
    python scripts/recover_ifeval_results.py
    python scripts/recover_ifeval_results.py --root results/raw/harness/quantized

Output: results/ifeval_quantized_recovered.csv (only measured values).
Does not estimate, replace, or fabricate missing scores.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

CONDITIONS = ("gptq_generic", "gptq_chat", "awq_generic", "awq_chat")
METRICS = {
    "prompt_level_strict_acc": "prompt_level_strict_acc,none",
    "prompt_level_loose_acc": "prompt_level_loose_acc,none",
    "inst_level_strict_acc": "inst_level_strict_acc,none",
    "inst_level_loose_acc": "inst_level_loose_acc,none",
}


def get_metric(data, key):
    # Standard harness output: {"results": {"ifeval": {"prompt_level_strict_acc,none": ...}}}
    if isinstance(data, dict):
        for obj in (data.get("results", {}), data.get("ifeval", {}), data):
            if not isinstance(obj, dict):
                continue
            candidate = obj.get("ifeval", obj)
            if not isinstance(candidate, dict):
                continue
            if key in candidate and isinstance(candidate[key], (int, float)):
                return float(candidate[key])
    return None


def extract(path):
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    strict = get_metric(data, METRICS["prompt_level_strict_acc"])
    if strict is None:
        return None
    row = {
        "source_file": path.as_posix(),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
    }
    for label, key in METRICS.items():
        val = get_metric(data, key)
        row[label] = "" if val is None else f"{val:.12f}"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results/raw/harness/quantized"))
    ap.add_argument("--output", type=Path, default=Path("results/ifeval_quantized_recovered.csv"))
    ap.add_argument("--update-tex", type=Path, default=None,
                    help="Optional .tex file whose two empty metric macros can be filled from original JSONs")
    args = ap.parse_args()
    rows = []
    for condition in CONDITIONS:
        folder = args.root / condition / "chat"
        # lm-eval usually writes results_YYYY-MM-DDTHH-MM-SS.json below --output_path.
        candidates = sorted(folder.rglob("*.json")) if folder.exists() else []
        found = []
        for path in candidates:
            if path.name.startswith("samples_"):
                continue
            record = extract(path)
            if record is not None:
                found.append(record)
        if not found:
            print(f"{condition:14} MISSING: no readable IFEval summary in {folder}")
            continue
        # If multiple exports exist, use the lexically latest result filename.
        found.sort(key=lambda r: r["source_file"])
        record = found[-1]
        record = {"model": condition, "prompt_format": "chat", **record}
        rows.append(record)
        print(f"{condition:14} strict={100*float(record['prompt_level_strict_acc']):.2f}%  {record['source_file']}")
    if not rows:
        print("No original quantized IFEval JSONs found. Nothing written; do not guess values.")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ("model", "prompt_format", *METRICS.keys(), "source_file", "source_sha256")
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)}/4 supported rows to {args.output}")
    missing = set(CONDITIONS) - {r["model"] for r in rows}
    if missing:
        print("Still missing:", ", ".join(sorted(missing)))
    if args.update_tex is not None:
        # Only replace two explicitly empty macros. Never overwrite a previously
        # populated metric or invent a value for an unverified condition.
        macros = {
            "gptq_generic": r"\newcommand{\GPTQGenericStrict}{---}",
            "awq_chat": r"\newcommand{\AWQChatStrict}{---}",
        }
        if not args.update_tex.exists():
            raise SystemExit(f"Missing LaTeX file: {args.update_tex}")
        tex = args.update_tex.read_text(encoding="utf-8")
        updates = 0
        for row in rows:
            if row["model"] not in macros:
                continue
            marker = macros[row["model"]]
            if marker not in tex:
                print(f"LaTeX macro not empty or not present for {row['model']}; leaving unchanged")
                continue
            percent = 100 * float(row["prompt_level_strict_acc"])
            replacement = marker.replace("{---}", "{" + f"{percent:.2f}" + r"\pct{}" + "}")
            tex = tex.replace(marker, replacement, 1)
            print(f"Filled verified LaTeX macro: {row['model']} = {percent:.2f}%")
            updates += 1
        if updates:
            args.update_tex.write_text(tex, encoding="utf-8")
        else:
            print("LaTeX file unchanged (no new verified missing scores).")


if __name__ == "__main__":
    main()
