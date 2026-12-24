#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys


def detect_torch():
    info = {
        "installed": False,
        "version": None,
        "cuda_version": None,
        "cuda_available": False,
        "cudnn_available": None,
        "deterministic_algorithms_enabled": None,
        "warn_only": None,
        "import_error": None,
    }
    try:
        import torch  # type: ignore
        info["installed"] = True
        info["version"] = getattr(torch, "__version__", None)
        info["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cudnn_available"] = bool(torch.backends.cudnn.is_available())
        if hasattr(torch, "are_deterministic_algorithms_enabled"):
            info["deterministic_algorithms_enabled"] = bool(torch.are_deterministic_algorithms_enabled())
        if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled"):
            info["warn_only"] = bool(torch.is_deterministic_algorithms_warn_only_enabled())
    except Exception as e:
        info["import_error"] = f"{type(e).__name__}: {e}"
    return info


def main():
    parser = argparse.ArgumentParser(
        description="Audit CuBLAS determinism prerequisites for PyTorch without modifying the environment."
    )
    parser.add_argument("--expect", default=":4096:8", help="Expected CUBLAS_WORKSPACE_CONFIG value")
    args = parser.parse_args()

    env_value = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    torch_info = detect_torch()
    valid_values = [":4096:8", ":16:8"]

    if env_value is None:
        status = "missing"
    elif env_value not in valid_values:
        status = "set_but_unrecognized"
    elif env_value == args.expect:
        status = "matches_expected"
    else:
        status = "valid_but_not_expected"

    report = {
        "cublas_workspace_status": status,
        "checked_env": "CUBLAS_WORKSPACE_CONFIG",
        "env_value": env_value,
        "expected_value": args.expect,
        "valid_values": valid_values,
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "torch": torch_info,
        "notes": [
            "This script is read-only and does not change environment variables.",
            "CuBLAS determinism env vars must be present before CUDA/cuBLAS context creation to be effective.",
            "torch.use_deterministic_algorithms alone does not guarantee full reproducibility across all ops, versions, or platforms.",
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
