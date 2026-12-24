#!/usr/bin/env python3
import argparse
import json
import os
import platform
import sys

def build_report(args):
    report = {
        "script": "pt038_ckpt_boundary_check.py",
        "topic": "torch.utils.checkpoint use_reentrant=False with compiled_autograd/hooks",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "pid": os.getpid(),
        "torch_available": False,
        "ckpt_hook_boundary_flags": {
            "torch_import_ok": False,
            "checkpoint_symbol_present": False,
            "compile_symbol_present": False,
            "compiled_autograd_symbol_present": False,
            "compiled_autograd_enabled": None,
            "hook_api_present": False,
            "checkpoint_default_use_reentrant": None,
            "risk_nonreentrant_with_compile": "unknown",
            "advice": []
        }
    }
    try:
        import torch  # type: ignore
        report["torch_available"] = True
        report["torch_version"] = getattr(torch, "__version__", "unknown")
        flags = report["ckpt_hook_boundary_flags"]
        flags["torch_import_ok"] = True
        ckpt_mod = getattr(getattr(torch, "utils", None), "checkpoint", None)
        flags["checkpoint_symbol_present"] = hasattr(ckpt_mod, "checkpoint")
        flags["compile_symbol_present"] = hasattr(torch, "compile")
        ca = getattr(torch, "_dynamo", None)
        flags["compiled_autograd_symbol_present"] = hasattr(ca, "compiled_autograd")
        if flags["compiled_autograd_symbol_present"]:
            enabled = getattr(ca.compiled_autograd, "_enabled", None)
            flags["compiled_autograd_enabled"] = bool(enabled) if isinstance(enabled, bool) else None
        nn_mod = getattr(torch, "nn", None)
        module_cls = getattr(nn_mod, "Module", None)
        flags["hook_api_present"] = bool(module_cls and hasattr(module_cls, "register_forward_hook") and hasattr(module_cls, "register_full_backward_hook"))
        if flags["checkpoint_symbol_present"]:
            import inspect
            sig = inspect.signature(ckpt_mod.checkpoint)
            default = sig.parameters.get("use_reentrant")
            flags["checkpoint_default_use_reentrant"] = None if default is None else (None if default.default is inspect._empty else default.default)
        risky = flags["checkpoint_symbol_present"] and flags["compile_symbol_present"] and flags["hook_api_present"]
        flags["risk_nonreentrant_with_compile"] = "elevated" if risky else "low_or_unknown"
        flags["advice"] = [
            "Keep framework version fixed first; do not assume upgrade alone removes hook/non-reentrant boundary failures.",
            "Wrap checkpoint(..., use_reentrant=False) in a pure explicit-input function and place torch.compile outside that boundary.",
            "If failures persist, isolate the checkpoint call with torch._dynamo.disable() and remove hooks, detach, closures, or side effects from the recompute region."
        ]
    except Exception as e:
        report["import_error"] = repr(e)
        report["ckpt_hook_boundary_flags"]["advice"] = [
            "Torch import failed, so this script only reports environment-level facts.",
            "Review the training code for hooks, closures, detach, side effects, and non-reentrant checkpoint boundaries.",
            "Use a pure checkpoint wrapper or torch._dynamo.disable() around the call site for controlled isolation."
        ]
    if args.include_env:
        report["env_subset"] = {k: os.environ.get(k) for k in ["CUDA_VISIBLE_DEVICES", "TORCH_LOGS", "PYTORCH_JIT", "OMP_NUM_THREADS"] if k in os.environ}
    return report


def main():
    ap = argparse.ArgumentParser(description="Diagnose checkpoint/use_reentrant=False boundary risks with compile/hooks and print JSON report.")
    ap.add_argument("--include-env", action="store_true", help="include a tiny safe subset of environment variables")
    args = ap.parse_args()
    print(json.dumps(build_report(args), indent=2))


if __name__ == "__main__":
    main()
