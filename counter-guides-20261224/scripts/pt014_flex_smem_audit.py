#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys


def _safe_torch_info():
    info = {
        "torch_imported": False,
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "device_count": 0,
        "devices": [],
    }
    try:
        import torch  # type: ignore
    except Exception as e:
        info["import_error"] = repr(e)
        return info
    info["torch_imported"] = True
    info["torch_version"] = getattr(torch, "__version__", None)
    info["cuda_available"] = bool(torch.cuda.is_available())
    info["cuda_version"] = getattr(torch.version, "cuda", None)
    if info["cuda_available"]:
        info["device_count"] = int(torch.cuda.device_count())
        for i in range(info["device_count"]):
            p = torch.cuda.get_device_properties(i)
            total_kb = int(getattr(p, "total_memory", 0) // 1024)
            smem = getattr(p, "shared_memory_per_block_optin", 0) or getattr(p, "shared_memory_per_block", 0)
            headroom = None
            if smem:
                headroom = round((smem - 131072) / 1024.0, 2)
            info["devices"].append({
                "index": i,
                "name": getattr(p, "name", None),
                "capability": f"{p.major}.{p.minor}",
                "multi_processor_count": getattr(p, "multi_processor_count", None),
                "shared_memory_per_block_bytes": int(getattr(p, "shared_memory_per_block", 0)),
                "shared_memory_per_block_optin_bytes": int(getattr(p, "shared_memory_per_block_optin", 0)),
                "total_memory_kb": total_kb,
                "smem_budget_headroom": headroom,
            })
    return info


def main():
    ap = argparse.ArgumentParser(
        description="Audit CUDA shared-memory headroom relevant to flex_attention OutOfResources diagnostics."
    )
    ap.add_argument("--required-bytes", type=int, default=131072, help="Reference shared-memory need in bytes")
    args = ap.parse_args()

    report = {
        "script": os.path.basename(__file__),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "required_bytes": args.required_bytes,
        "smem_budget_headroom": None,
    }
    tinfo = _safe_torch_info()
    report["torch"] = tinfo

    values = []
    for d in tinfo.get("devices", []):
        optin = d.get("shared_memory_per_block_optin_bytes") or d.get("shared_memory_per_block_bytes") or 0
        if optin:
            values.append(round((optin - args.required_bytes) / 1024.0, 2))
    if values:
        report["smem_budget_headroom"] = min(values)
    else:
        report["smem_budget_headroom"] = "unknown"

    report["notes"] = [
        "Negative smem_budget_headroom means the reference requirement exceeds per-block shared memory.",
        "This script is read-only and does not modify torch.compile, kernel_options, or environment variables.",
    ]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
