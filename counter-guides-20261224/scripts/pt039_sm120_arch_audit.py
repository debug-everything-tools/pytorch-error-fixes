#!/usr/bin/env python3
import argparse
import json
import os
import platform
import re
import sys


def parse_arch_list(text):
    if not text:
        return []
    return [x.strip() for x in re.split(r"[;,\s]+", str(text)) if x.strip()]


def main():
    p = argparse.ArgumentParser(
        description="Audit whether the current PyTorch build/runtime likely covers RTX 5090 sm_120 without modifying the environment."
    )
    p.add_argument("--verbose", action="store_true", help="include extra diagnostic notes")
    args = p.parse_args()

    report = {
        "script": os.path.basename(__file__),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_imported": False,
        "compiled_arch_sm120_present": False,
    }

    try:
        import torch  # type: ignore
        report["torch_imported"] = True
        report["torch_version"] = getattr(torch, "__version__", None)
        report["torch_cuda_version"] = getattr(torch.version, "cuda", None)
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["device_count"] = int(torch.cuda.device_count()) if hasattr(torch.cuda, "device_count") else None

        get_arch_list = getattr(torch.cuda, "get_arch_list", None)
        arch_list = get_arch_list() if callable(get_arch_list) else []
        report["torch_cuda_arch_list"] = arch_list
        report["compiled_arch_sm120_present"] = any(str(x).lower() in {"sm_120", "compute_120"} for x in arch_list)

        env_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        report["env_torch_cuda_arch_list"] = parse_arch_list(env_arch)

        if report["device_count"]:
            try:
                idx = torch.cuda.current_device()
            except Exception:
                idx = 0
            props = torch.cuda.get_device_properties(idx)
            report["device_name"] = getattr(props, "name", None)
            major = getattr(props, "major", None)
            minor = getattr(props, "minor", None)
            report["device_capability"] = f"sm_{major}{minor}0" if major is not None and minor is not None else None
            report["device_capability_tuple"] = [major, minor]
            report["driver_sanity_note"] = "Runtime sees the GPU; kernel support still depends on compiled arch coverage of torch and extensions."

        if args.verbose:
            report["notes"] = [
                "cu128 wheel tag alone does not guarantee sm_120 kernels are embedded.",
                "Third-party CUDA extensions can still fail with no kernel image even when torch itself imports.",
                "For production, verify the arch list first, then rebuild torch and local CUDA extensions for 12.0 if needed.",
            ]
    except Exception as e:
        report["torch_error"] = f"{type(e).__name__}: {e}"

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
