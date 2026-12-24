#!/usr/bin/env python3
import argparse, json, os, platform, sys, importlib.util

def mod_exists(name):
    return importlib.util.find_spec(name) is not None

def main():
    ap = argparse.ArgumentParser(
        description="Read-only preflight for torch.compile + inductor Triton readiness"
    )
    ap.add_argument("--probe-import", action="store_true", help="try importing torch/triton")
    args = ap.parse_args()

    report = {
        "python": sys.version.split()[0],
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "env": {
            "venv": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "torch": {
            "installed": mod_exists("torch"),
            "version": None,
            "cuda": None,
            "git_version": None,
            "compile_available": False,
        },
        "triton": {
            "module_found": mod_exists("triton"),
            "version": None,
            "import_ok": None,
        },
        "inductor_triton_readiness": {
            "status": "unknown",
            "summary": "torch not installed",
            "reasons": [],
            "recommended_action": "install a supported PyTorch build first",
        },
    }

    torch_mod = None
    if report["torch"]["installed"] and args.probe_import:
        try:
            import torch as torch_mod
            report["torch"].update({
                "version": getattr(torch_mod, "__version__", None),
                "cuda": getattr(getattr(torch_mod, "version", None), "cuda", None),
                "git_version": getattr(getattr(torch_mod, "version", None), "git_version", None),
                "compile_available": hasattr(torch_mod, "compile"),
            })
        except Exception as e:
            report["torch"]["import_error"] = f"{type(e).__name__}: {e}"

    if report["triton"]["module_found"] and args.probe_import:
        try:
            import triton
            report["triton"]["version"] = getattr(triton, "__version__", None)
            report["triton"]["import_ok"] = True
        except Exception as e:
            report["triton"]["import_ok"] = False
            report["triton"]["import_error"] = f"{type(e).__name__}: {e}"

    ready = report["inductor_triton_readiness"]
    sysname = report["platform"]["system"]
    if not report["torch"]["installed"]:
        pass
    elif sysname == "Windows":
        ready.update({
            "status": "unlikely",
            "summary": "Windows is commonly not a working inductor+triton target",
            "reasons": ["backend='inductor' Triton path is primarily supported on Linux/x86_64 CUDA", "installing a triton wheel alone often does not create a usable compiler chain on Windows"],
            "recommended_action": "prefer eager, or enable torch.compile only on verified supported platforms",
        })
    elif report["triton"]["module_found"]:
        ready.update({
            "status": "partial",
            "summary": "triton module is present; real usability still depends on torch/CUDA/platform compatibility",
            "reasons": ["the error means no working Triton was found, not just a missing package name"],
            "recommended_action": "verify import triton and run a minimal torch.compile test on this exact environment",
        })
    else:
        ready.update({
            "status": "missing_triton",
            "summary": "PyTorch is installed but no triton module is visible",
            "reasons": ["Linux environments may work after installing a compatible triton wheel", "non-Linux or mismatched CUDA/PyTorch builds may still fail after installation"],
            "recommended_action": "on supported Linux CUDA environments, try installing/upgrading compatible triton; otherwise use eager or avoid backend='inductor'",
        })

    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
