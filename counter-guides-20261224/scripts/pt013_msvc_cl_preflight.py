#!/usr/bin/env python3
import argparse, json, os, platform, shutil, subprocess, sys

def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=8, shell=isinstance(cmd, str))
        return {"ok": p.returncode == 0, "code": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except Exception as e:
        return {"ok": False, "code": None, "stdout": "", "stderr": repr(e)}

def split_env(name):
    v = os.environ.get(name, "")
    return [x for x in v.split(os.pathsep) if x]

def main():
    ap = argparse.ArgumentParser(description="Preflight check for Windows MSVC visibility used by torch.compile/Inductor.")
    ap.add_argument("--verbose", action="store_true", help="include extra command outputs")
    args = ap.parse_args()

    torch_info = {"installed": False}
    try:
        import torch  # type: ignore
        torch_info = {
            "installed": True,
            "version": getattr(torch, "__version__", None),
            "cuda": getattr(torch.version, "cuda", None),
            "git_version": getattr(torch.version, "git_version", None),
        }
    except Exception as e:
        torch_info["import_error"] = repr(e)

    cl_path = shutil.which("cl") or shutil.which("cl.exe")
    where_cl = run(["where", "cl"]) if os.name == "nt" else {"ok": False, "stderr": "where is Windows-only"}
    cl_probe = run(["cl"]) if cl_path and os.name == "nt" else {"ok": False, "stderr": "cl not directly invokable"}

    include_dirs = split_env("INCLUDE")
    lib_dirs = split_env("LIB")
    path_dirs = split_env("PATH")
    sdk_hits = [p for p in path_dirs if "Windows Kits" in p or "MSVC" in p or "BuildTools" in p or "Visual Studio" in p]

    visible = bool(cl_path) and bool(include_dirs) and bool(lib_dirs)
    report = {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "executable": sys.executable,
        },
        "torch": torch_info,
        "compiler": {
            "cl_path": cl_path,
            "where_cl_ok": where_cl.get("ok", False),
            "where_cl_stdout": where_cl.get("stdout", "") if args.verbose else "",
            "cl_invocation_ok": cl_probe.get("ok", False),
            "cl_invocation_stderr": cl_probe.get("stderr", "") if args.verbose else "",
        },
        "env": {
            "PATH_entries": len(path_dirs),
            "INCLUDE_entries": len(include_dirs),
            "LIB_entries": len(lib_dirs),
            "toolchain_like_PATH_hits": sdk_hits[:12],
        },
        "cl_toolchain_visibility": {
            "ready": visible,
            "summary": "MSVC toolchain looks persistently visible" if visible else "MSVC visibility is incomplete for arbitrary terminals",
            "needs": [
                x for x, ok in {
                    "cl.exe on PATH": bool(cl_path),
                    "INCLUDE populated": bool(include_dirs),
                    "LIB populated": bool(lib_dirs),
                }.items() if not ok
            ],
            "recommended_next_step": "Use eager fallback if Windows Inductor is not required, otherwise persist MSVC/SDK paths before retrying torch.compile().",
        },
    }
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
