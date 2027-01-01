#!/usr/bin/env python3
import argparse, json, os, platform, shutil, subprocess, sys

def run(cmd):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=8)
        return {"cmd": cmd, "code": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except Exception as e:
        return {"cmd": cmd, "code": None, "stdout": "", "stderr": repr(e)}


def find_libcuda():
    hits = []
    for name in ("libcuda.so", "libcuda.so.1"):
        p = shutil.which(name)
        if p:
            hits.append(p)
    for d in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if not d:
            continue
        for name in ("libcuda.so", "libcuda.so.1"):
            p = os.path.join(d, name)
            if os.path.exists(p):
                hits.append(os.path.realpath(p))
    seen, out = set(), []
    for x in hits:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def main():
    ap = argparse.ArgumentParser(description="Audit CUDA driver ABI hints for torch.compile/Inductor undefined symbol issues.")
    ap.add_argument("--symbol", default="cuOccupancyMaxActiveClusters", help="Driver symbol to probe in common tools output")
    args = ap.parse_args()

    report = {
        "platform": {
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "env": {
            "CUDA_HOME": os.environ.get("CUDA_HOME"),
            "CUDA_PATH": os.environ.get("CUDA_PATH"),
            "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
            "CONDA_PREFIX": os.environ.get("CONDA_PREFIX"),
        },
        "torch": {"import_ok": False},
        "system_tools": {
            "nvidia_smi": run(["nvidia-smi"]),
            "nvcc_version": run(["nvcc", "--version"]),
            "ldconfig_libcuda": run(["sh", "-lc", "ldconfig -p 2>/dev/null | grep libcuda || true"]),
        },
        "cu_symbol_abi_matrix": {
            "symbol": args.symbol,
            "libcuda_candidates": find_libcuda(),
            "risk_signals": [],
            "summary": "",
        },
    }

    try:
        import torch
        report["torch"] = {
            "import_ok": True,
            "version": getattr(torch, "__version__", None),
            "cuda_compiled": getattr(torch.version, "cuda", None),
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }
    except Exception as e:
        report["torch"] = {"import_ok": False, "error": repr(e)}

    m = report["cu_symbol_abi_matrix"]
    if report["env"]["LD_LIBRARY_PATH"]:
        m["risk_signals"].append("LD_LIBRARY_PATH is set; custom library precedence may shadow host libcuda.so")
    if report["env"]["CONDA_PREFIX"]:
        m["risk_signals"].append("Conda environment detected; mixed CUDA runtime libraries are possible")
    if len(m["libcuda_candidates"]) > 1:
        m["risk_signals"].append("Multiple libcuda candidates discovered")
    if report["system_tools"]["nvidia_smi"]["code"] not in (0, None):
        m["risk_signals"].append("nvidia-smi failed; driver visibility may be broken")
    if report["torch"].get("import_ok") and report["torch"].get("cuda_compiled") and not report["torch"].get("cuda_available"):
        m["risk_signals"].append("Torch was built with CUDA but torch.cuda.is_available() is false")
    m["summary"] = "Likely ABI/path mismatch around libcuda resolution" if m["risk_signals"] else "No obvious ABI/path mismatch detected from lightweight checks"

    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
