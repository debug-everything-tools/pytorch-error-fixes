#!/usr/bin/env python3
import argparse
import json
import platform
import sys


def main():
    ap = argparse.ArgumentParser(
        description="Audit PyTorch SDPA backend eligibility without modifying the environment."
    )
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Preferred device for the probe")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"], help="Probe dtype")
    ap.add_argument("--seq-len", type=int, default=128, help="Sequence length for a tiny probe")
    args = ap.parse_args()

    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_importable": False,
        "sdpa_backend_eligibility": {
            "recommended_action": "verify torch/cuda/cudnn match and remove exclusive sdpa backend constraints so SDPA can auto-dispatch",
            "requested_device": args.device,
            "requested_dtype": args.dtype,
            "probe": "not_run"
        }
    }

    try:
        import torch
    except Exception as e:
        report["import_error"] = repr(e)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    report["torch_importable"] = True
    report["torch_version"] = getattr(torch, "__version__", "unknown")
    report["cuda_available"] = bool(torch.cuda.is_available())
    report["cuda_version"] = getattr(torch.version, "cuda", None)
    report["cudnn_version"] = getattr(torch.backends.cudnn, "version", lambda: None)()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        report["sdpa_backend_eligibility"]["probe"] = "skipped"
        report["sdpa_backend_eligibility"]["reason"] = "CUDA not available"
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        report["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "capability": f"{props.major}.{props.minor}",
            "total_memory_gb": round(props.total_memory / (1024 ** 3), 2)
        }

    dtype = getattr(torch, args.dtype)
    q = k = v = None
    try:
        q = torch.randn(2, 4, args.seq_len, 64, device=device, dtype=dtype)
        k = torch.randn(2, 4, args.seq_len, 64, device=device, dtype=dtype)
        v = torch.randn(2, 4, args.seq_len, 64, device=device, dtype=dtype)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        report["sdpa_backend_eligibility"].update({
            "probe": "ok",
            "output_shape": list(out.shape),
            "output_dtype": str(out.dtype).replace("torch.", "")
        })
    except Exception as e:
        report["sdpa_backend_eligibility"].update({
            "probe": "failed",
            "error_type": type(e).__name__,
            "error": str(e)
        })
    finally:
        del q, k, v
        if device == "cuda":
            torch.cuda.synchronize()

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
