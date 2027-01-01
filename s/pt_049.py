#!/usr/bin/env python3
import argparse, json, os, platform, shutil, subprocess, sys

def run(cmd):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return {"cmd": cmd, "returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except Exception as e:
        return {"cmd": cmd, "error": repr(e)}

def find_torch_lib_dir(torch_mod):
    base = os.path.dirname(getattr(torch_mod, "__file__", "") or "")
    for cand in (os.path.join(base, "lib"), os.path.join(base, "..", "lib")):
        cand = os.path.abspath(cand)
        if os.path.isdir(cand):
            return cand
    return None

def scan_missing(lib_dir):
    out, files = [], []
    if not lib_dir:
        return out, files
    for name in sorted(os.listdir(lib_dir)):
        if name.endswith(".so") or ".so." in name:
            path = os.path.join(lib_dir, name)
            if os.path.isfile(path):
                files.append(path)
    if not shutil.which("ldd"):
        return out, files
    for path in files:
        r = run(["ldd", path])
        text = (r.get("stdout", "") + "\n" + r.get("stderr", "")).splitlines()
        miss = []
        for line in text:
            if "not found" in line:
                miss.append(line.strip().split()[0])
        if miss:
            out.append({"library": os.path.basename(path), "missing": sorted(set(miss))})
    return out, files

def main():
    ap = argparse.ArgumentParser(description="Audit PyTorch shared-library CUDA dependency gaps without modifying the system.")
    ap.add_argument("--verbose", action="store_true", help="include command outputs when available")
    args = ap.parse_args()

    report = {
        "missing_cuda_so_deps": [],
        "script": os.path.basename(__file__),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
    }

    try:
        import torch  # type: ignore
        report["torch_present"] = True
        report["torch_version"] = getattr(torch, "__version__", None)
        report["torch_cuda"] = getattr(getattr(torch, "version", None), "cuda", None)
        report["torch_file"] = getattr(torch, "__file__", None)
        lib_dir = find_torch_lib_dir(torch)
        report["torch_lib_dir"] = lib_dir
        missing, files = scan_missing(lib_dir)
        report["missing_cuda_so_deps"] = missing
        report["torch_lib_count"] = len(files)
    except Exception as e:
        report["torch_present"] = False
        report["torch_import_error"] = repr(e)

    for tool in ("ldd", "nvidia-smi", "nvcc"):
        if shutil.which(tool):
            cmd = [tool] if tool != "nvcc" else [tool, "--version"]
            res = run(cmd)
            report[f"{tool}_available"] = True
            if args.verbose:
                report[f"{tool}_probe"] = res
        else:
            report[f"{tool}_available"] = False

    print(json.dumps(report, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
