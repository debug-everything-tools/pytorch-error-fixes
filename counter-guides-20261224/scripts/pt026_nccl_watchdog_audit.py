#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys


def collect_report():
    report = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "torch_present": False,
        "torch_version": None,
        "cuda_available": None,
        "cuda_version": None,
        "device_count": None,
        "distributed_available": None,
        "distributed_initialized": None,
        "nccl_available": None,
        "env": {},
        "nccl_flight_env_flags": {},
        "notes": []
    }
    keys = [
        "RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
        "CUDA_VISIBLE_DEVICES", "NCCL_DEBUG", "TORCH_DISTRIBUTED_DEBUG",
        "TORCH_NCCL_TRACE_BUFFER_SIZE", "TORCH_NCCL_DUMP_ON_TIMEOUT",
        "NCCL_ASYNC_ERROR_HANDLING", "TORCH_CPP_LOG_LEVEL"
    ]
    for k in keys:
        v = os.environ.get(k)
        report["env"][k] = v
    flight_keys = [
        "NCCL_DEBUG", "TORCH_DISTRIBUTED_DEBUG",
        "TORCH_NCCL_TRACE_BUFFER_SIZE", "TORCH_NCCL_DUMP_ON_TIMEOUT"
    ]
    for k in flight_keys:
        report["nccl_flight_env_flags"][k] = os.environ.get(k)

    try:
        import torch  # type: ignore
        report["torch_present"] = True
        report["torch_version"] = getattr(torch, "__version__", None)
        report["cuda_available"] = torch.cuda.is_available()
        report["cuda_version"] = getattr(torch.version, "cuda", None)
        report["device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
        report["distributed_available"] = torch.distributed.is_available()
        report["distributed_initialized"] = (
            torch.distributed.is_initialized() if torch.distributed.is_available() else False
        )
        nccl_ok = None
        if torch.distributed.is_available() and hasattr(torch.distributed, "is_nccl_available"):
            nccl_ok = torch.distributed.is_nccl_available()
        report["nccl_available"] = nccl_ok
    except Exception as e:
        report["notes"].append(f"torch import failed: {type(e).__name__}: {e}")

    if not report["env"].get("NCCL_DEBUG"):
        report["notes"].append("NCCL_DEBUG is unset; INFO is commonly used for first-pass evidence collection.")
    if not report["env"].get("TORCH_DISTRIBUTED_DEBUG"):
        report["notes"].append("TORCH_DISTRIBUTED_DEBUG is unset; INFO can help correlate rank progress.")
    if not report["env"].get("TORCH_NCCL_TRACE_BUFFER_SIZE"):
        report["notes"].append("TORCH_NCCL_TRACE_BUFFER_SIZE is unset; Flight Recorder dumps require it to be configured.")
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Read-only audit for NCCL watchdog timeout diagnostics and Flight Recorder related env flags."
    )
    parser.add_argument("--pretty", action="store_true", help="Accepted for CLI compatibility; JSON is always indented.")
    args = parser.parse_args()
    _ = args.pretty
    print(json.dumps(collect_report(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
