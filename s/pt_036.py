#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys


def build_report() -> dict:
    report = {
        "script": os.path.basename(__file__),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_importable": False,
        "torch_version": None,
        "cuda_available": None,
        "cuda_version": None,
        "device_count": None,
        "detached_loss_chain": {
            "status": "unknown",
            "checks": [],
            "summary": "torch not importable"
        }
    }
    try:
        import torch
    except Exception as e:
        report["import_error"] = f"{type(e).__name__}: {e}"
        return report

    report["torch_importable"] = True
    report["torch_version"] = getattr(torch, "__version__", None)
    report["cuda_available"] = bool(torch.cuda.is_available())
    report["cuda_version"] = getattr(torch.version, "cuda", None)
    report["device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0

    x = torch.randn(8, requires_grad=True)
    loss_ok = (x.square().mean())
    loss_bad = torch.tensor(loss_ok.item())

    checks = [
        {
            "name": "healthy_loss",
            "requires_grad": bool(loss_ok.requires_grad),
            "has_grad_fn": loss_ok.grad_fn is not None,
            "repr_grad_fn": type(loss_ok.grad_fn).__name__ if loss_ok.grad_fn is not None else None,
        },
        {
            "name": "repacked_loss_via_item_tensor",
            "requires_grad": bool(loss_bad.requires_grad),
            "has_grad_fn": loss_bad.grad_fn is not None,
            "repr_grad_fn": type(loss_bad.grad_fn).__name__ if loss_bad.grad_fn is not None else None,
        },
    ]

    status = "graph_connected" if checks[0]["has_grad_fn"] and not checks[1]["has_grad_fn"] else "review_needed"
    report["detached_loss_chain"] = {
        "status": status,
        "checks": checks,
        "summary": "A valid training loss should usually be a differentiable scalar with grad_fn; repacking via item() + torch.tensor(...) breaks history.",
        "common_breakers": [
            "detach()",
            "item() / float() / Python scalar conversion",
            "numpy() round-trip",
            "torch.tensor(existing_tensor)",
            "torch.no_grad() / inference_mode()",
            "in-place writes that invalidate backward state"
        ]
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit whether a loss tensor keeps an autograd connection and emit a JSON report."
    )
    parser.parse_args()
    print(json.dumps(build_report(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
