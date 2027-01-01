#!/usr/bin/env python3
import argparse, json, os, platform, sys

def build_report():
    report = {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "env": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "LOCAL_RANK": os.environ.get("LOCAL_RANK"),
            "RANK": os.environ.get("RANK"),
            "WORLD_SIZE": os.environ.get("WORLD_SIZE"),
        },
        "torch_imported": False,
        "nccl_backend_capability": {
            "summary": "torch not installed or import failed",
            "recommended_backend": None,
            "nccl_expected_for_cuda_ddp": None,
            "root_cause_hint": None,
        },
    }
    try:
        import torch
        import torch.distributed as dist
        report["torch_imported"] = True
        cuda_built = getattr(torch.version, "cuda", None)
        cuda_available = bool(torch.cuda.is_available())
        gpu_count = int(torch.cuda.device_count()) if cuda_available else 0
        nccl_available = bool(dist.is_available() and hasattr(dist, "is_nccl_available") and dist.is_nccl_available())
        gloo_available = bool(dist.is_available() and hasattr(dist, "is_gloo_available") and dist.is_gloo_available())
        if nccl_available and cuda_available:
            recommended = "nccl"
            summary = "CUDA and NCCL are available in this interpreter"
            hint = "Use backend='nccl' for NVIDIA GPU distributed training"
        elif platform.system() == "Windows":
            recommended = "gloo"
            summary = "Windows PyTorch does not provide NCCL; use WSL2 Linux for CUDA+NCCL workflows"
            hint = "Do not treat gloo as a performance-equivalent NCCL replacement for multi-GPU CUDA training"
        elif cuda_built is None:
            recommended = "gloo" if gloo_available else None
            summary = "Current torch build looks CPU-only (torch.version.cuda is None)"
            hint = "Install a CUDA-enabled Linux PyTorch build if your target is NCCL-based GPU DDP"
        else:
            recommended = "gloo" if gloo_available else None
            summary = "Torch has no usable NCCL in this runtime"
            hint = "Verify the actual job environment, wheel/conda package, and NCCL-capable Linux CUDA build"
        report.update({
            "torch_version": getattr(torch, "__version__", None),
            "torch_cuda_version": cuda_built,
            "torch_cuda_is_available": cuda_available,
            "torch_gpu_count": gpu_count,
            "torch_distributed_available": bool(dist.is_available()),
            "torch_nccl_available": nccl_available,
            "torch_gloo_available": gloo_available,
        })
        report["nccl_backend_capability"] = {
            "summary": summary,
            "recommended_backend": recommended,
            "nccl_expected_for_cuda_ddp": bool(cuda_available and platform.system() != "Windows"),
            "root_cause_hint": hint,
        }
    except Exception as e:
        report["torch_error"] = repr(e)
    return report


def main():
    parser = argparse.ArgumentParser(description="Audit PyTorch CUDA/NCCL backend capability for distributed training.")
    parser.parse_args()
    print(json.dumps(build_report(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
