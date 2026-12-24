#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys


def audit_torch():
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "torch_importable": False,
        "cuda_available": False,
        "fp16_param_violations": [],
    }
    try:
        import torch
    except Exception as e:
        report["torch_error"] = repr(e)
        return report

    report["torch_importable"] = True
    report["torch_version"] = getattr(torch, "__version__", "unknown")
    report["cuda_available"] = bool(torch.cuda.is_available())
    if report["cuda_available"]:
        report["cuda_device_count"] = torch.cuda.device_count()
        try:
            report["cuda_device_name"] = torch.cuda.get_device_name(0)
        except Exception as e:
            report["cuda_device_name_error"] = repr(e)

    class Demo(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.good = torch.nn.Linear(8, 4)
            self.bad = torch.nn.Linear(4, 2).half()
            self.bad.weight.requires_grad_(True)
            self.bad.bias.requires_grad_(True)
            self.frozen = torch.nn.Linear(2, 2).half()
            for p in self.frozen.parameters():
                p.requires_grad_(False)

    model = Demo()
    violations = []
    for name, param in model.named_parameters():
        if param.requires_grad and str(param.dtype) in {"torch.float16", "torch.half"}:
            violations.append(
                {
                    "name": name,
                    "dtype": str(param.dtype),
                    "device": str(param.device),
                    "shape": list(param.shape),
                }
            )
    report["fp16_param_violations"] = violations
    report["summary"] = {
        "trainable_param_count": sum(1 for p in model.parameters() if p.requires_grad),
        "trainable_fp16_count": len(violations),
        "diagnosis": "trainable FP16 params can trigger AMP unscale errors when a scaler expects FP32 master grads",
    }
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Read-only AMP audit for trainable FP16 parameters that often correlate with 'Attempting to unscale FP16 gradients.'"
    )
    parser.parse_args()
    print(json.dumps(audit_torch(), indent=2))


if __name__ == "__main__":
    main()
