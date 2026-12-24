#!/usr/bin/env python3
import argparse, json, os, platform, sys

def main():
    p = argparse.ArgumentParser(
        description="Diagnose basic risk factors for torch.compile + Inductor CUDAGraph output lifetime issues."
    )
    p.add_argument("--json-only", action="store_true", help="kept for CLI compatibility; output is always JSON")
    args = p.parse_args()

    report = {
        "error_signature": "RuntimeError: Error: accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run.",
        "script": os.path.basename(__file__),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_importable": False,
        "torch_version": None,
        "cuda_available": None,
        "cuda_version": None,
        "device_count": None,
        "compiler_has_cudagraph_mark_step_begin": False,
        "compile_available": False,
        "env": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "TORCHINDUCTOR_FREEZING": os.environ.get("TORCHINDUCTOR_FREEZING"),
            "TORCH_LOGS": os.environ.get("TORCH_LOGS"),
            "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        },
        "observations": [],
        "cg_pool_alias_risk": "unknown"
    }

    try:
        import torch  # type: ignore
        report["torch_importable"] = True
        report["torch_version"] = getattr(torch, "__version__", None)
        report["compile_available"] = hasattr(torch, "compile")
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["cuda_version"] = getattr(torch.version, "cuda", None)
        report["device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
        compiler_mod = getattr(torch, "compiler", None)
        report["compiler_has_cudagraph_mark_step_begin"] = bool(
            compiler_mod is not None and hasattr(compiler_mod, "cudagraph_mark_step_begin")
        )
        if not report["cuda_available"]:
            report["observations"].append("CUDA is unavailable; the exact CUDAGraph overwrite path is unlikely in this runtime.")
            report["cg_pool_alias_risk"] = "low"
        elif not report["compile_available"]:
            report["observations"].append("torch.compile is unavailable; Inductor CUDAGraph replay cannot be assessed here.")
            report["cg_pool_alias_risk"] = "medium"
        elif report["compiler_has_cudagraph_mark_step_begin"]:
            report["observations"].append("torch.compiler.cudagraph_mark_step_begin is present; prefer explicit logical-step boundaries over output cloning.")
            report["cg_pool_alias_risk"] = "medium"
        else:
            report["observations"].append("No cudagraph_mark_step_begin API detected; upgrade PyTorch if you hit overwrite errors under torch.compile.")
            report["cg_pool_alias_risk"] = "high"
    except Exception as e:
        report["observations"].append("torch import failed: %s: %s" % (type(e).__name__, str(e)))
        report["cg_pool_alias_risk"] = "unknown"

    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
