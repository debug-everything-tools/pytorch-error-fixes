#!/usr/bin/env python3
import argparse, json, os, platform, sys

def _to_mb(x):
    try:
        return round(float(x) / (1024 ** 2), 2)
    except Exception:
        return None

def collect():
    report = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "torch_imported": False,
        "cuda_available": False,
        "allocator_fragment_ratio": None,
    }
    try:
        import torch
        report["torch_imported"] = True
        report["torch_version"] = getattr(torch, "__version__", None)
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["device_count"] = torch.cuda.device_count() if report["cuda_available"] else 0
        if report["cuda_available"]:
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            free_b, total_b = torch.cuda.mem_get_info()
            report.update({
                "current_device": idx,
                "device_name": props.name,
                "total_memory_mb": _to_mb(props.total_memory),
                "free_memory_mb": _to_mb(free_b),
                "used_memory_mb": _to_mb(total_b - free_b),
                "compute_capability": f"{props.major}.{props.minor}",
            })
            stats = torch.cuda.memory_stats(idx)
            reserved = int(stats.get("reserved_bytes.all.current", 0))
            allocated = int(stats.get("allocated_bytes.all.current", 0))
            inactive = int(stats.get("inactive_split_bytes.all.current", 0))
            report["reserved_memory_mb"] = _to_mb(reserved)
            report["allocated_memory_mb"] = _to_mb(allocated)
            report["inactive_split_memory_mb"] = _to_mb(inactive)
            report["allocator_fragment_ratio"] = round(inactive / reserved, 6) if reserved > 0 else 0.0
            report["memory_summary_excerpt"] = torch.cuda.memory_summary(idx, abbreviated=True).splitlines()[:12]
    except Exception as e:
        report["torch_error"] = f"{type(e).__name__}: {e}"
    return report


def main():
    p = argparse.ArgumentParser(
        description="Read-only PyTorch CUDA OOM audit; prints JSON including allocator_fragment_ratio."
    )
    p.add_argument("--pretty", action="store_true", help="accepted for compatibility; JSON is always indented")
    args = p.parse_args()
    _ = args.pretty
    print(json.dumps(collect(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
