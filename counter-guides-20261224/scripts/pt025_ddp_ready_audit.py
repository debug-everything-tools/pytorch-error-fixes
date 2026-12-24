#!/usr/bin/env python3
import argparse, json, os, platform, sys

def detect():
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "env": {
            "TORCH_DISTRIBUTED_DEBUG": os.environ.get("TORCH_DISTRIBUTED_DEBUG"),
            "RANK": os.environ.get("RANK"),
            "WORLD_SIZE": os.environ.get("WORLD_SIZE"),
            "LOCAL_RANK": os.environ.get("LOCAL_RANK"),
        },
        "torch": None,
        "ddp_context": {},
        "double_ready_hook_risks": [],
        "notes": [],
    }
    try:
        import torch
        report["torch"] = {
            "version": getattr(torch, "__version__", None),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "distributed_available": torch.distributed.is_available(),
        }
        if torch.cuda.is_available():
            try:
                report["torch"]["cuda_name_0"] = torch.cuda.get_device_name(0)
            except Exception as e:
                report["notes"].append(f"cuda_name_probe_failed: {e}")
        if torch.distributed.is_available():
            init = torch.distributed.is_initialized()
            report["ddp_context"]["initialized"] = init
            if init:
                report["ddp_context"]["backend"] = torch.distributed.get_backend()
                report["ddp_context"]["rank"] = torch.distributed.get_rank()
                report["ddp_context"]["world_size"] = torch.distributed.get_world_size()
            else:
                report["double_ready_hook_risks"].append("torch.distributed is available but not initialized; DDP-only debug logs will be limited")
        report["double_ready_hook_risks"].extend([
            "Check whether the same parameter participates in multiple reentrant backward paths, often from nested checkpoint or repeated loss.backward(retain_graph=True)",
            "Check whether parameters are used outside forward(), such as auxiliary losses, regularizers, or direct ddp_model.module.weight reads in the training step",
            "If graph structure and used-parameter set are stable across iterations, prefer DDP(static_graph=True) and avoid unnecessary find_unused_parameters=True overhead",
            "If a branch legitimately leaves some parameters unused under DDP, test find_unused_parameters=True only for that case rather than as a blanket fix",
            "TORCH_DISTRIBUTED_DEBUG=DETAIL helps naming and bucket traces but does not change reducer or autograd behavior",
        ])
    except Exception as e:
        report["notes"].append(f"torch_import_failed: {e}")
        report["double_ready_hook_risks"].append("PyTorch import failed; cannot inspect DDP runtime state, but repeated-ready root causes are usually graph design issues rather than logging configuration")
    return report


def main():
    p = argparse.ArgumentParser(description="Audit likely causes of DDP double-ready errors without modifying the environment.")
    p.add_argument("--pretty", action="store_true", help="Print indented JSON output (default on).")
    args = p.parse_args()
    data = detect()
    print(json.dumps(data, indent=2 if args.pretty or True else None, sort_keys=False))


if __name__ == "__main__":
    main()
