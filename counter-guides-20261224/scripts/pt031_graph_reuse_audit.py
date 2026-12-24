#!/usr/bin/env python3
import argparse
import json
import os
import re
import sys


def scan_text(text):
    findings = []
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if ".backward(" in s:
            findings.append({"line": i, "kind": "backward_call", "code": s})
        if "retain_graph=True" in s:
            findings.append({"line": i, "kind": "retain_graph_true", "code": s})
        if ".detach()" in s or ".detach_(" in s:
            findings.append({"line": i, "kind": "detach_call", "code": s})
        if re.search(r"hidden\s*=", s) or re.search(r"state\s*=", s):
            findings.append({"line": i, "kind": "state_assignment", "code": s})
        if "total_loss" in s and "=" in s:
            findings.append({"line": i, "kind": "loss_merge_hint", "code": s})
    return findings


def main():
    ap = argparse.ArgumentParser(
        description="Audit a training script for repeated-backward and graph-retention hotspots."
    )
    ap.add_argument("path", nargs="?", default=None, help="Python file to inspect")
    args = ap.parse_args()

    report = {
        "ok": True,
        "python": sys.version.split()[0],
        "cwd": os.getcwd(),
        "target": args.path,
        "torch": None,
        "graph_retention_sites": [],
        "notes": [
            "Static read-only audit; no code execution.",
            "Focus: repeated backward, retain_graph, detach, recurrent state reuse."
        ]
    }

    try:
        import torch  # type: ignore
        report["torch"] = {"version": getattr(torch, "__version__", "unknown")}
    except Exception as e:
        report["torch"] = {"available": False, "error": str(e)}

    if args.path:
        if not os.path.isfile(args.path):
            report["ok"] = False
            report["notes"].append("Target file does not exist")
        else:
            with open(args.path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            report["graph_retention_sites"] = scan_text(text)
            if not report["graph_retention_sites"]:
                report["notes"].append("No obvious hotspots found by simple pattern scan")
    else:
        report["notes"].append("No path provided; environment-only report generated")

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
