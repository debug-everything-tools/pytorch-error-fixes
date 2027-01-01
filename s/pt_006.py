#!/usr/bin/env python3
import argparse
import json
import os
import sys
import zipfile


def probe(path):
    report = {
        "path": os.path.abspath(path),
        "exists": os.path.exists(path),
        "is_file": os.path.isfile(path),
        "size_bytes": None,
        "torch_available": False,
        "zip_like": False,
        "members": [],
        "archive_member_signature": "missing_path",
    }
    if not report["exists"] or not report["is_file"]:
        return report
    report["size_bytes"] = os.path.getsize(path)
    try:
        import torch  # noqa: F401
        report["torch_available"] = True
    except Exception:
        report["torch_available"] = False
    if not zipfile.is_zipfile(path):
        report["archive_member_signature"] = "not_zip_container"
        return report
    report["zip_like"] = True
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
        report["members"] = names[:64]
        wanted = [
            "archive/data.pkl",
            "data.pkl",
            "constants.pkl",
            "version",
            "archive/version",
            "archive/code/",
            "code/",
            "data/",
            "archive/data/",
        ]
        hits = [n for n in names if n in wanted or n.startswith(("archive/data/", "data/", "archive/code/", "code/"))]
        if "archive/data.pkl" in names:
            sig = "zip_has_archive_data_pkl"
        elif "data.pkl" in names:
            sig = "zip_has_root_data_pkl"
        elif any(n.endswith(".pkl") for n in names):
            sig = "zip_missing_expected_data_pkl_but_has_other_pkl"
        else:
            sig = "zip_missing_data_pkl"
        report["archive_member_signature"] = sig
        report["member_hit_count"] = len(hits)
    except Exception as e:
        report["archive_member_signature"] = "zip_read_error"
        report["error"] = f"{type(e).__name__}: {e}"
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="Read-only probe for PyTorch checkpoint container members.")
    p.add_argument("path", nargs="?", default=None, help="Path to archive/checkpoint file to inspect")
    args = p.parse_args(argv)
    if not args.path:
        print(json.dumps({"path": None, "archive_container_format": "no_input", "note": "Pass a file path to inspect archive format and data.pkl."}, indent=2, ensure_ascii=False))
        return 0
    print(json.dumps(probe(args.path), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
