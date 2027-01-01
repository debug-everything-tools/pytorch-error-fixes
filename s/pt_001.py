#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys


def main():
    p = argparse.ArgumentParser(
        description="Read-only PyTorch checkpoint safety audit for pt_001."
    )
    p.add_argument("path", nargs="?", help="Optional checkpoint path to inspect")
    args = p.parse_args()

    report = {
        "case_id": "pt_001",
        "error_signature": "WeightsUnpickler error: Unsupported global: GLOBAL numpy._core.multiarray._reconstruct was not an allowed global by default.",
        "method": "Scope-Audit-Strip",
        "script": "pt001_scope_strip_audit.py",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "path": args.path,
        "path_exists": bool(args.path and os.path.exists(args.path)),
        "torch_present": False,
        "torch_version": None,
        "torch_cuda": None,
        "weights_only_default_hint": "PyTorch 2.6+ defaults torch.load to safer weights-only behavior in common paths.",
        "load_probe": {
            "attempted": False,
            "weights_only_true": None,
            "weights_only_false": None,
            "error_excerpt": None
        },
        "recommended_action": [
            "Keep remote or third-party checkpoints on the weights-only path by default.",
            "If the file is fully trusted and must be migrated, load once in a trusted environment, extract pure state_dict/tensors, and re-save a tensor-only checkpoint.",
            "Use narrow safe_globals only for short-term compatibility when file structure cannot be changed."
        ],
        "dynamic_dtype_gaps": []
    }

    try:
        import torch  # type: ignore
        report["torch_present"] = True
        report["torch_version"] = getattr(torch, "__version__", None)
        report["torch_cuda"] = getattr(torch.version, "cuda", None)
        if args.path and os.path.isfile(args.path):
            report["load_probe"]["attempted"] = True
            try:
                torch.load(args.path, map_location="cpu", weights_only=True)
                report["load_probe"]["weights_only_true"] = "ok"
            except Exception as e:  # read-only probe
                msg = str(e)
                report["load_probe"]["weights_only_true"] = "error"
                report["load_probe"]["error_excerpt"] = msg[:500]
                probes = [
                    "numpy._core.multiarray._reconstruct",
                    "numpy.ndarray",
                    "numpy.dtype",
                    "argparse.Namespace"
                ]
                report["dynamic_dtype_gaps"] = [x for x in probes if x in msg]
            try:
                torch.load(args.path, map_location="cpu", weights_only=False)
                report["load_probe"]["weights_only_false"] = "ok"
            except Exception:
                report["load_probe"]["weights_only_false"] = "error"
    except Exception as e:
        report["import_error"] = str(e)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
