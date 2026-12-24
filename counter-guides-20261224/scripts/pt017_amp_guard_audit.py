#!/usr/bin/env python3
import argparse, json, os, platform, re, sys
from pathlib import Path


def scan_text(path):
    try:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        return {"path": path, "error": str(e), "matches": []}
    patterns = {
        "explicit_float_cast": r"\.float\s*\(",
        "explicit_half_cast": r"\.half\s*\(",
        "explicit_to_dtype": r"\.to\s*\([^\n#]*dtype\s*=",
        "autocast_usage": r"(?:torch\.)?(?:cuda\.)?amp\.autocast\s*\(|torch\.autocast\s*\(",
        "compile_dynamic_true": r"torch\.compile\s*\([^\n#]*dynamic\s*=\s*True",
        "compiler_disable": r"torch\.compiler\.disable\s*\(",
        "mark_dynamic": r"torch\._dynamo\.mark_dynamic\s*\(",
    }
    matches = []
    for i, line in enumerate(text.splitlines(), 1):
        for kind, pat in patterns.items():
            if re.search(pat, line):
                matches.append({"line": i, "kind": kind, "code": line.strip()[:220]})
    return {"path": path, "matches": matches}


def env_info():
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "torch_importable": False,
    }
    try:
        import torch
        info.update({
            "torch_importable": True,
            "torch_version": getattr(torch, "__version__", None),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": getattr(torch.version, "cuda", None),
            "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        })
        if torch.cuda.is_available():
            info["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as e:
        info["torch_error"] = str(e)
    return info


def main():
    ap = argparse.ArgumentParser(description="Audit torch.compile AMP dtype-guard risk sites without modifying the environment.")
    ap.add_argument("paths", nargs="*", default=["."], help="Files or directories to scan, default: current directory")
    args = ap.parse_args()
    files = []
    for p in args.paths:
        pp = Path(p)
        if pp.is_file() and pp.suffix == ".py":
            files.append(str(pp))
        elif pp.is_dir():
            files.extend(str(x) for x in pp.rglob("*.py"))
    files = sorted(dict.fromkeys(files))[:400]
    scanned = [scan_text(f) for f in files]
    mixed = []
    for item in scanned:
        bad = [m for m in item["matches"] if m["kind"] in {"explicit_float_cast", "explicit_half_cast", "explicit_to_dtype", "autocast_usage", "compile_dynamic_true"}]
        if bad:
            mixed.append({"path": item["path"], "matches": bad[:20]})
    report = {
        "error_signature": "AMP guards recompilation: dtype mismatch. expected Half, actual Float under torch.compile",
        "method": "Autocast-Boundary-Align",
        "environment": env_info(),
        "files_scanned": len(files),
        "mixed_cast_conflict_sites": mixed,
        "notes": [
            "Static audit only: looks for explicit dtype casts, autocast regions, and compile(dynamic=True) usage.",
            "Review hits near compiled forward paths, custom ops, graph breaks, and dynamic-shape code.",
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
