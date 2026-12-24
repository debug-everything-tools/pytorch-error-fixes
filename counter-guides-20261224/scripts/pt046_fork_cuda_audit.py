#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys


def main():
    p = argparse.ArgumentParser(
        description="Audit whether the parent process already touched CUDA before multiprocessing/fork usage."
    )
    p.add_argument("--probe-device-count", action="store_true",
                   help="Also try torch.cuda.device_count() and record the result or exception.")
    args = p.parse_args()

    report = {
        "script": "pt046_fork_cuda_audit.py",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "torch_imported": False,
        "torch_version": None,
        "cuda_available": None,
        "cuda_version": None,
        "multiprocessing_start_method": None,
        "parent_cuda_init_state": "torch_not_imported",
        "probe_device_count": None,
        "notes": [
            "This script is read-only and does not change multiprocessing start methods.",
            "If parent_cuda_init_state is already_initialized, avoid forking after parent CUDA use.",
            "For DataLoader/pool preprocessing, keep workers CPU-only and move batches to GPU in the main process."
        ]
    }

    try:
        import multiprocessing as mp
        report["multiprocessing_start_method"] = mp.get_start_method(allow_none=True)
    except Exception as e:
        report["multiprocessing_start_method"] = f"error: {type(e).__name__}: {e}"

    try:
        import torch
        report["torch_imported"] = True
        report["torch_version"] = getattr(torch, "__version__", None)
        report["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
        report["cuda_available"] = bool(torch.cuda.is_available())
        try:
            initialized = bool(torch.cuda.is_initialized())
            report["parent_cuda_init_state"] = "already_initialized" if initialized else "not_initialized"
        except Exception as e:
            report["parent_cuda_init_state"] = f"state_check_failed: {type(e).__name__}: {e}"
        if args.probe_device_count:
            try:
                report["probe_device_count"] = torch.cuda.device_count()
            except Exception as e:
                report["probe_device_count"] = f"error: {type(e).__name__}: {e}"
    except Exception as e:
        report["import_error"] = f"{type(e).__name__}: {e}"

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
