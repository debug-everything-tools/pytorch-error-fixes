#!/usr/bin/env python3
import argparse
import json
import os
import sys


def main():
    p = argparse.ArgumentParser(
        description="Audit a PyTorch checkpoint for weights-only loading diagnostics."
    )
    p.add_argument("path", nargs="?", help="Checkpoint path to inspect")
    args = p.parse_args()

    report = {
        "ok": False,
        "path": args.path,
        "exists": False,
        "torch_available": False,
        "torch_version": None,
        "unsafe_pickle_symbols": [],
        "notes": [],
    }

    if not args.path:
        report["notes"].append("No checkpoint path provided. Pass a file path to inspect.")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    report["exists"] = os.path.exists(args.path)
    if not report["exists"]:
        report["notes"].append("Target path does not exist.")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 1

    try:
        import torch  # type: ignore

        report["torch_available"] = True
        report["torch_version"] = getattr(torch, "__version__", None)
    except Exception as e:
        report["notes"].append(f"PyTorch import failed: {type(e).__name__}: {e}")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    ser = getattr(torch, "serialization", None)
    getter = getattr(ser, "get_unsafe_globals_in_checkpoint", None) if ser else None
    if callable(getter):
        try:
            symbols = getter(args.path)
            report["unsafe_pickle_symbols"] = list(symbols) if symbols is not None else []
            report["ok"] = True
            if report["unsafe_pickle_symbols"]:
                report["notes"].append(
                    "Review these symbols before any allowlisting; keep weights_only=True by default."
                )
            else:
                report["notes"].append(
                    "No additional unsafe globals reported by the checkpoint scanner."
                )
        except Exception as e:
            report["notes"].append(
                f"Checkpoint scan failed: {type(e).__name__}: {e}"
            )
    else:
        report["notes"].append(
            "torch.serialization.get_unsafe_globals_in_checkpoint is unavailable in this PyTorch build."
        )
        report["notes"].append(
            "Upgrade to a build that provides this API, or inspect the checkpoint in a trusted environment."
        )

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
