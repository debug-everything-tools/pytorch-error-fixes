#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys


def _find_spec_origin(name):
    try:
        import importlib.util
        spec = importlib.util.find_spec(name)
        return None if spec is None else spec.origin
    except Exception as e:
        return f"<spec-error:{e}>"


def main():
    ap = argparse.ArgumentParser(
        description="Audit torch/torchvision import path and ABI-style version alignment for torchvision::nms issues."
    )
    ap.add_argument("--pretty", action="store_true", help="Kept for CLI compatibility; output is always pretty JSON.")
    args = ap.parse_args()

    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "executable": sys.executable,
        "cwd": os.getcwd(),
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "argv": sys.argv,
        "torch_vision_abi_delta": {
            "status": "unknown",
            "summary": "torch not inspected yet"
        }
    }

    torch_origin = _find_spec_origin("torch")
    tv_origin = _find_spec_origin("torchvision")
    report["module_spec"] = {"torch": torch_origin, "torchvision": tv_origin}

    try:
        import torch
        report["torch"] = {
            "version": getattr(torch, "__version__", None),
            "cuda": getattr(getattr(torch, "version", None), "cuda", None),
            "file": getattr(torch, "__file__", None),
        }
    except Exception as e:
        report["torch_import_error"] = repr(e)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    try:
        import torchvision
        report["torchvision"] = {
            "version": getattr(torchvision, "__version__", None),
            "file": getattr(torchvision, "__file__", None),
        }
        nms_attr = hasattr(getattr(torch.ops, "torchvision", object()), "nms")
        ops_import_ok = True
        try:
            from torchvision.ops import nms as _nms  # noqa: F401
        except Exception as e:
            ops_import_ok = False
            report["torchvision_ops_import_error"] = repr(e)

        cwd = os.path.abspath(os.getcwd())
        suspect_shadow = any(
            isinstance(p, str) and p and os.path.abspath(p).startswith(cwd)
            for p in [torch_origin, tv_origin, report["torch"]["file"], report["torchvision"]["file"]]
            if p and not str(p).startswith("<")
        )
        report["torch_vision_abi_delta"] = {
            "status": "ok" if nms_attr and ops_import_ok else "mismatch_or_missing_registration",
            "torch_version": report["torch"]["version"],
            "torchvision_version": report["torchvision"]["version"],
            "torch_cuda": report["torch"]["cuda"],
            "torchvision_nms_registered": bool(nms_attr),
            "torchvision_ops_import_ok": bool(ops_import_ok),
            "possible_source_tree_shadowing": bool(suspect_shadow),
            "summary": (
                "Check official torch/torchvision compatibility and install matching wheels from one source"
                if (not nms_attr or not ops_import_ok) else
                "torchvision::nms appears registered"
            )
        }
    except Exception as e:
        report["torchvision_import_error"] = repr(e)
        report["torch_vision_abi_delta"] = {
            "status": "torchvision_import_failed",
            "torch_version": report.get("torch", {}).get("version"),
            "torch_cuda": report.get("torch", {}).get("cuda"),
            "summary": "torchvision failed to import; inspect import path shadowing and wheel compatibility"
        }

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
