#!/usr/bin/env python3
import argparse
import json
import platform
import sys


def _torch_info():
    try:
        import torch
    except Exception as e:
        return {"available": False, "import_error": repr(e)}

    info = {
        "available": True,
        "version": getattr(torch, "__version__", "unknown"),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
    }
    if info["cuda_available"]:
        try:
            info["cuda_device_count"] = torch.cuda.device_count()
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
            info["current_device"] = torch.cuda.current_device()
        except Exception as e:
            info["cuda_probe_error"] = repr(e)

    samples = []
    for q_dtype, m_dtype in [
        ("float16", "float32"),
        ("bfloat16", "float32"),
        ("float32", "float32"),
        ("float16", "bool"),
    ]:
        same = q_dtype == m_dtype
        compatible = same or m_dtype == "bool"
        samples.append({
            "query_dtype": q_dtype,
            "mask_or_bias_dtype": m_dtype,
            "dtype_match_or_bool": compatible,
        })
    info["sdpa_dtype_examples"] = samples
    return info


def main():
    parser = argparse.ArgumentParser(
        description="Read-only SDPA bias/mask dtype audit for RuntimeError: invalid dtype for bias - should match query's dtype."
    )
    parser.add_argument("--case", default="pt_035", help="Case identifier for reporting")
    args = parser.parse_args()

    torch_info = _torch_info()
    report = {
        "case_id": args.case,
        "error_signature": "RuntimeError: invalid dtype for bias - should match query's dtype (in scaled_dot_product_attention)",
        "method": "Mask-Origin-DtypeAlign",
        "mask_query_dtype_delta": {
            "rule": "For additive SDPA bias, dtype should match query dtype; bool masks are a separate semantic path.",
            "first_check": [
                "Verify whether the call is using attn_mask or an internally created bias tensor.",
                "Create mask/bias at the source with dtype=query.dtype and device=query.device.",
                "Print query/key/value/mask_or_bias dtype and device together before SDPA."
            ]
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "executable": sys.executable,
            "torch": torch_info,
        },
        "safe_notice": "This script is read-only. It does not modify packages, files, drivers, or runtime configuration."
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
