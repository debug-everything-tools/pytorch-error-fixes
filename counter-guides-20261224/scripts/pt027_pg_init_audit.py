#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys


def env_pick(name):
    v = os.environ.get(name)
    return None if v in (None, "") else v


def main():
    p = argparse.ArgumentParser(
        description="Audit whether the current process looks like a valid torch.distributed launch context."
    )
    p.add_argument("--include-env", action="store_true", help="include key distributed env vars")
    args = p.parse_args()

    report = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_present": False,
        "torch_version": None,
        "cuda_available": None,
        "cuda_device_count": None,
        "distributed_available": None,
        "distributed_initialized": None,
        "env": {},
        "dist_env_init_status": "unknown"
    }

    keys = ["RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "CUDA_VISIBLE_DEVICES"]
    if args.include_env:
        report["env"] = {k: env_pick(k) for k in keys}

    try:
        import torch  # type: ignore
        report["torch_present"] = True
        report["torch_version"] = getattr(torch, "__version__", None)
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["cuda_device_count"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0

        dist = getattr(torch, "distributed", None)
        if dist is not None and hasattr(dist, "is_available"):
            report["distributed_available"] = bool(dist.is_available())
            report["distributed_initialized"] = bool(dist.is_initialized()) if dist.is_available() else False
        else:
            report["distributed_available"] = False
            report["distributed_initialized"] = False
    except Exception as e:
        report["import_error"] = f"{type(e).__name__}: {e}"

    rank = env_pick("RANK")
    local_rank = env_pick("LOCAL_RANK")
    world_size = env_pick("WORLD_SIZE")
    initialized = report.get("distributed_initialized")

    if report["torch_present"] is False:
        report["dist_env_init_status"] = "torch_not_importable"
    elif initialized:
        report["dist_env_init_status"] = "initialized"
    elif any(v is not None for v in (rank, local_rank, world_size)):
        if world_size in (None, "1"):
            report["dist_env_init_status"] = "launcher_env_present_but_not_initialized_single_process"
        else:
            report["dist_env_init_status"] = "launcher_env_present_but_not_initialized_multi_process"
    else:
        report["dist_env_init_status"] = "no_distributed_launch_context_detected"

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
