#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys


def main() -> int:
    p = argparse.ArgumentParser(
        description="Audit BatchNorm risk patterns for the error: Expected more than 1 value per channel when training."
    )
    p.add_argument("--shape", default="1,256,1,1", help="Input shape as comma-separated ints, e.g. 1,256,1,1")
    p.add_argument("--training", choices=["true", "false"], default="true", help="Whether the failing path is training mode")
    args = p.parse_args()

    try:
        shape = [int(x.strip()) for x in args.shape.split(",") if x.strip()]
    except ValueError:
        shape = []

    report = {
        "error_signature": "ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 256, 1, 1])",
        "input_shape": shape,
        "training_mode": args.training == "true",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "torch": None,
        "per_channel_elements": None,
        "bn_single_sample_risks": {
            "status": "unknown",
            "risk_level": "unknown",
            "reason": "insufficient shape information"
        }
    }

    if shape and len(shape) >= 2:
        spatial = 1
        for v in shape[2:]:
            spatial *= v
        per_channel = shape[0] * spatial
        report["per_channel_elements"] = per_channel
        training = args.training == "true"
        risk = {
            "status": "ok",
            "risk_level": "low",
            "reason": "BatchNorm usually has enough values per channel for training statistics",
            "recommended_actions": []
        }
        if training and per_channel <= 1:
            risk = {
                "status": "at_risk",
                "risk_level": "high",
                "reason": "training-time BatchNorm sees <=1 value per channel at the failing layer",
                "recommended_actions": [
                    "increase effective per-channel elements at the failing BatchNorm layer",
                    "check DataLoader tail batches and consider drop_last=True during training",
                    "if memory or architecture prevents this, replace the failing BatchNorm with GroupNorm",
                    "use model.eval() only for real inference or validation paths"
                ]
            }
        elif not training:
            risk["recommended_actions"] = [
                "if this is true inference, ensure model.eval() is set before forward",
                "do not use eval() as a fix for a training path that still needs backward"
            ]
        report["bn_single_sample_risks"] = risk

    try:
        import torch  # type: ignore
        report["torch"] = {
            "version": getattr(torch, "__version__", "unknown"),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": getattr(torch.version, "cuda", None)
        }
    except Exception as e:
        report["torch"] = {"import_error": str(e)}

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
