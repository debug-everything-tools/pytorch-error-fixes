#!/usr/bin/env python3
import argparse
import json
import os
import re
import sys

OUTPUT_FIELD = "inplace_mutation_candidates"
LOG_TAG = "[PT-INPLACE-AUDIT]"
PATTERNS = {
    "augmented_assign": re.compile(r"\b([A-Za-z_][A-Za-z0-9_\.]*)\s*(\+=|-=|\*=|/=|//=|%=)"),
    "inplace_method": re.compile(r"\b([A-Za-z_][A-Za-z0-9_\.]*)\.([A-Za-z][A-Za-z0-9]*)_\s*\("),
    "index_write": re.compile(r"\b([A-Za-z_][A-Za-z0-9_\.]*)\s*\[[^\n\]]+\]\s*="),
    "module_inplace": re.compile(r"\b(nn\.)?(ReLU|LeakyReLU|ELU|SELU|CELU|SiLU|Hardswish|Dropout|AlphaDropout)\s*\([^\n\)]*inplace\s*=\s*True")
}


def scan_text(text, path):
    hits = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for kind, pat in PATTERNS.items():
            m = pat.search(line)
            if m:
                hits.append({
                    "path": path,
                    "line": lineno,
                    "kind": kind,
                    "code": line.strip()
                })
    return hits


def collect(paths):
    out = []
    scanned = 0
    skip_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", ".tox", "build", "dist"}
    for p in paths:
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs[:] = [d for d in dirs if d not in skip_dirs]
                for name in files:
                    if scanned >= 400:
                        return out
                    if name.endswith(".py"):
                        scanned += 1
                        fp = os.path.join(root, name)
                        try:
                            with open(fp, "r", encoding="utf-8") as f:
                                out.extend(scan_text(f.read(), fp))
                        except Exception as e:
                            out.append({"path": fp, "line": 0, "kind": "read_error", "code": str(e)})
        else:
            try:
                with open(p, "r", encoding="utf-8") as f:
                    out.extend(scan_text(f.read(), p))
            except Exception as e:
                out.append({"path": p, "line": 0, "kind": "read_error", "code": str(e)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Static audit for common inplace mutation patterns related to autograd version counter errors.")
    ap.add_argument("paths", nargs="*", default=["."], help="Python files or directories to scan")
    args = ap.parse_args(argv)

    report = {
        "tool": os.path.basename(__file__),
        "log_tag": LOG_TAG,
        "torch_importable": False,
        "torch_version": None,
        OUTPUT_FIELD: collect(args.paths)
    }
    try:
        import torch  # noqa: F401
        report["torch_importable"] = True
        report["torch_version"] = getattr(torch, "__version__", None)
    except Exception:
        pass

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
