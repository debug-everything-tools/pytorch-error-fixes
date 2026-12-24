#!/usr/bin/env python3
import argparse
import json
import os
import platform
import re
import sys

LOG_TAG = "[PT-RECOMPILE-AUDIT]"
OUTPUT_FIELD = "guard_churn_triggers"

def _parse_logs(text):
    hits = []
    if not text:
        return hits
    patterns = [
        r"recompile_limit",
        r"cache_size_limit",
        r"tensor .* size mismatch",
        r"stride mismatch",
        r"guard failure",
        r"expected .* actual",
        r"shape",
        r"stride",
    ]
    for line in text.splitlines():
        low = line.strip().lower()
        if any(re.search(p, low) for p in patterns):
            hits.append(line.strip())
    return hits[:20]

def main():
    ap = argparse.ArgumentParser(
        description="Read-only PyTorch compile/recompile audit that emits a JSON report."
    )
    ap.add_argument("--log-file", default="", help="Optional TORCH_LOGS output file to inspect")
    args = ap.parse_args()

    report = {
        "tool": "pt010_recompile_guard_audit",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_present": False,
        "torch_version": None,
        "cuda_available": None,
        "device_count": None,
        "env": {
            "TORCH_LOGS": os.environ.get("TORCH_LOGS", ""),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        },
        OUTPUT_FIELD: {
            "limit_signal": [],
            "likely_categories": [],
            "log_excerpt": [],
            "next_step": "Enable TORCH_LOGS='recompiles' for one run, inspect the first recurring guard failure, then choose fixed shapes, torch.compile(dynamic=True), or only finally raise cache/recompile limits."
        }
    }

    try:
        import torch  # type: ignore
        report["torch_present"] = True
        report["torch_version"] = getattr(torch, "__version__", None)
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["device_count"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception as e:
        report["import_error"] = str(e)

    text = ""
    if args.log_file:
        try:
            with open(args.log_file, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except Exception as e:
            report[OUTPUT_FIELD]["log_excerpt"] = [f"{LOG_TAG} failed_to_read_log: {e}"]

    excerpt = _parse_logs(text)
    cats = set()
    joined = "\n".join(excerpt).lower()
    if "recompile_limit" in joined:
        report[OUTPUT_FIELD]["limit_signal"].append("recompile_limit")
    if "cache_size_limit" in joined:
        report[OUTPUT_FIELD]["limit_signal"].append("cache_size_limit")
    if "shape" in joined or "size mismatch" in joined:
        cats.add("shape_variation")
    if "stride" in joined:
        cats.add("stride_variation")
    if "guard failure" in joined or "expected" in joined:
        cats.add("python_guard_or_branch_change")
    if not cats and excerpt:
        cats.add("inspect_first_repeating_guard")
    report[OUTPUT_FIELD]["likely_categories"] = sorted(cats)
    report[OUTPUT_FIELD]["log_excerpt"] = excerpt

    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
