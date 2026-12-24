#!/usr/bin/env python3
import argparse
import json
import os
import platform
import re
import sys

TARGETS = (".item(", ".tolist(", ".nonzero(", "mark_unbacked", "torch.cond(", "torch.compiler.disable(")


def scan_text(text):
    hits = []
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        for t in TARGETS:
            if t in line:
                hits.append({"line": i, "token": t, "snippet": s[:160]})
    return hits


def torch_info():
    try:
        import torch
        return {
            "installed": True,
            "version": getattr(torch, "__version__", None),
            "cuda_built": getattr(torch.version, "cuda", None),
            "cuda_available": bool(torch.cuda.is_available()) if hasattr(torch, "cuda") else False,
            "device_count": int(torch.cuda.device_count()) if hasattr(torch, "cuda") and torch.cuda.is_available() else 0,
        }
    except Exception as e:
        return {"installed": False, "error": repr(e)}


def main():
    ap = argparse.ArgumentParser(description="Audit likely data-dependent ops behind GuardOnDataDependentSymNode without changing the environment.")
    ap.add_argument("path", nargs="?", default=".", help="Python file or directory to scan, default: current directory")
    args = ap.parse_args()

    report = {
        "error_signature": "torch.fx.experimental.symbolic_shapes.GuardOnDataDependentSymNode: Could not guard on data-dependent expression",
        "script": os.path.basename(__file__),
        "target_path": os.path.abspath(args.path),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch_info(),
        "data_dependent_ops": [],
        "summary": {"files_scanned": 0, "matches": 0},
    }

    paths = []
    if os.path.isfile(args.path):
        paths = [args.path]
    else:
        for root, _, files in os.walk(args.path):
            for name in files:
                if name.endswith(".py"):
                    paths.append(os.path.join(root, name))

    for p in sorted(paths):
        report["summary"]["files_scanned"] += 1
        try:
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            hits = scan_text(text)
            if hits:
                report["data_dependent_ops"].append({"file": os.path.abspath(p), "hits": hits})
                report["summary"]["matches"] += len(hits)
        except Exception as e:
            report["data_dependent_ops"].append({"file": os.path.abspath(p), "error": repr(e), "hits": []})

    env_keys = [
        "TORCH_LOGS",
        "TORCHDYNAMO_EXTENDED_DEBUG_CREATE_SYMBOL",
        "TORCHDYNAMO_EXTENDED_DEBUG_CPP",
    ]
    report["debug_env_present"] = {k: os.environ.get(k) for k in env_keys if k in os.environ}
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
