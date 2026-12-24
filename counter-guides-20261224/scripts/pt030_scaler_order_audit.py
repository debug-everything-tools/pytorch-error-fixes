#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys

def detect_torch():
    info = {"available": False}
    try:
        import torch  # noqa: F401
        info["available"] = True
        info["version"] = getattr(torch, "__version__", None)
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        info["device_count"] = torch.cuda.device_count() if info["cuda_available"] else 0
        if info["cuda_available"]:
            try:
                info["device_name"] = torch.cuda.get_device_name(0)
            except Exception as e:
                info["device_name_error"] = str(e)
        try:
            amp_mod = getattr(torch, "amp", None)
            info["has_torch_amp_gradscaler"] = bool(amp_mod and hasattr(amp_mod, "GradScaler"))
            cuda_amp_mod = getattr(torch.cuda, "amp", None)
            info["has_torch_cuda_amp_gradscaler"] = bool(cuda_amp_mod and hasattr(cuda_amp_mod, "GradScaler"))
        except Exception as e:
            info["amp_probe_error"] = str(e)
    except Exception as e:
        info["import_error"] = str(e)
    return info


def build_report():
    torch_info = detect_torch()
    hints = [
        "Call scale(loss).backward() on every micro-batch.",
        "Call unscale_(optimizer) at most once per real optimizer update.",
        "If no clipping or raw-gradient inspection is needed, prefer scaler.step(optimizer) without manual unscale_.",
        "With gradient accumulation, only unscale/clip/step on the final micro-batch of the update window.",
    ]
    report = {
        "error_signature": "RuntimeError: unscale_() has already been called on this optimizer since the last update().",
        "script_name": os.path.basename(__file__),
        "scaler_step_sequence_ok": None,
        "likely_cause": "Repeated scaler.unscale_(optimizer) inside one update cycle, often via clipping wrappers, callbacks, accumulation branches, or framework internals.",
        "recommended_method": "Unscale-Once-PerStep",
        "checks": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch_info,
        },
        "safe_hints": hints,
        "how_to_read": "This script is a read-only environment audit. It does not execute training steps or mutate optimizer/scaler state.",
    }
    if torch_info.get("available"):
        report["scaler_step_sequence_ok"] = "unknown_without_runtime_trace"
    else:
        report["scaler_step_sequence_ok"] = "torch_not_installed"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Read-only audit for AMP GradScaler ordering issues around unscale_/step/update."
    )
    parser.add_argument("--pretty", action="store_true", help="Accepted for compatibility; JSON is always indented.")
    args = parser.parse_args(argv)
    _ = args.pretty
    print(json.dumps(build_report(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
