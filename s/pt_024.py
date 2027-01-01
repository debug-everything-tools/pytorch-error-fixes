#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys


def collect_torch_report():
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "ddp_unused_bucket_ids": [],
    }
    try:
        import torch  # type: ignore
    except Exception as e:
        report.update({
            "torch_available": False,
            "torch_import_error": repr(e),
            "hint": "Install/import PyTorch first, then rerun to inspect DDP-related state.",
        })
        return report

    report.update({
        "torch_available": True,
        "torch_version": getattr(torch, "__version__", "unknown"),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "distributed_available": bool(torch.distributed.is_available()),
        "distributed_initialized": bool(torch.distributed.is_available() and torch.distributed.is_initialized()),
    })
    if torch.cuda.is_available():
        try:
            report["cuda_device_name"] = torch.cuda.get_device_name(torch.cuda.current_device())
        except Exception as e:
            report["cuda_device_name_error"] = repr(e)

    env_keys = [
        "RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
        "NCCL_DEBUG", "TORCH_DISTRIBUTED_DEBUG", "CUDA_VISIBLE_DEVICES",
    ]
    report["env"] = {k: os.environ[k] for k in env_keys if k in os.environ}

    if report["distributed_initialized"]:
        try:
            report["rank"] = int(torch.distributed.get_rank())
            report["world_size"] = int(torch.distributed.get_world_size())
        except Exception as e:
            report["dist_query_error"] = repr(e)
    else:
        report["hint"] = (
            "This script is a safe read-only environment audit. "
            "For this error, inspect whether every trainable parameter stably contributes to loss, "
            "whether non-trainable state should be register_buffer, and whether static_graph=True fits a fixed graph."
        )
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Read-only PyTorch/DDP environment audit for the reduction-before-new-iteration error."
    )
    parser.add_argument("--pretty", action="store_true", help="Accepted for compatibility; output is always indented JSON.")
    args = parser.parse_args()
    _ = args.pretty
    print(json.dumps(collect_torch_report(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
