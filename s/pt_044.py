#!/usr/bin/env python3
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys


def run(cmd):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=8)
        return {"ok": p.returncode == 0, "returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser(description="Audit likely causes behind PyTorch cuDNN internal errors without changing the environment.")
    ap.add_argument("--device-query", action="store_true", help="Try nvidia-smi queries when available")
    args = ap.parse_args()

    report = {
        "error_signature": "RuntimeError: cuDNN error: CUDNN_STATUS_INTERNAL_ERROR",
        "script": os.path.basename(__file__),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "env": {k: os.environ.get(k) for k in ["CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "CONDA_PREFIX", "VIRTUAL_ENV"] if os.environ.get(k)},
        "torch": {"installed": False},
        "nvidia_smi": {"found": shutil.which("nvidia-smi") is not None},
        "cudnn_abi_numeric_flags": {}
    }

    if report["nvidia_smi"]["found"] and args.device_query:
        report["nvidia_smi"]["summary"] = run(["nvidia-smi"])
        report["nvidia_smi"]["memory"] = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"])
        report["nvidia_smi"]["processes"] = run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])

    try:
        import torch
        report["torch"]["installed"] = True
        report["torch"].update({
            "version": torch.__version__,
            "cuda_compiled": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cudnn_available": torch.backends.cudnn.is_available(),
            "cudnn_version": torch.backends.cudnn.version(),
            "cudnn_enabled": torch.backends.cudnn.enabled,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        })
        flags = report["cudnn_abi_numeric_flags"]
        flags["cuda_unavailable"] = not torch.cuda.is_available()
        flags["cudnn_unavailable"] = not torch.backends.cudnn.is_available()
        flags["benchmark_enabled"] = bool(torch.backends.cudnn.benchmark)
        flags["deterministic_disabled"] = not bool(torch.backends.cudnn.deterministic)
        flags["compiled_without_cuda_tag"] = torch.version.cuda is None
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info()
            report["torch"]["device_0"] = {
                "name": props.name,
                "capability": f"{props.major}.{props.minor}",
                "total_memory_mb": round(props.total_memory / 1024**2, 2),
                "mem_get_info_free_mb": round(free_b / 1024**2, 2),
                "mem_get_info_total_mb": round(total_b / 1024**2, 2),
                "memory_allocated_mb": round(torch.cuda.memory_allocated(0) / 1024**2, 2),
                "memory_reserved_mb": round(torch.cuda.memory_reserved(0) / 1024**2, 2),
            }
            flags["low_free_memory"] = free_b < 1024**3
            flags["high_reserved_vs_allocated"] = torch.cuda.memory_reserved(0) > max(torch.cuda.memory_allocated(0) * 2, 512 * 1024**2)
        else:
            flags["low_free_memory"] = None
            flags["high_reserved_vs_allocated"] = None
    except Exception as e:
        report["torch_error"] = f"{type(e).__name__}: {e}"
        report["cudnn_abi_numeric_flags"]["torch_import_failed"] = True

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
