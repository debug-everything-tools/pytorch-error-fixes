#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path


def probe_file(path_str):
    p = Path(path_str)
    report = {
        "path": str(p),
        "exists": p.exists(),
        "size_bytes": None,
        "zip_signature": None,
        "tail_has_eocd": None,
        "is_likely_git_lfs_pointer": False,
        "is_likely_html_or_text_error": False,
        "torch_available": False,
        "torch_load_weights_only": None,
        "torch_load_error": None,
        "zip_central_dir_status": "unknown"
    }
    if not p.exists() or not p.is_file():
        report["zip_central_dir_status"] = "missing_file"
        return report

    report["size_bytes"] = p.stat().st_size
    with p.open("rb") as f:
        head = f.read(4096)
        try:
            f.seek(max(0, report["size_bytes"] - 65557))
            tail = f.read()
        except OSError:
            tail = b""
    report["zip_signature"] = head[:4].hex() if len(head) >= 4 else None
    report["tail_has_eocd"] = b"PK\x05\x06" in tail

    text = head.decode("utf-8", errors="ignore").strip()
    if text.startswith("version https://git-lfs.github.com/spec/"):
        report["is_likely_git_lfs_pointer"] = True
    low = text.lower()
    if "<html" in low or "<!doctype html" in low or low.startswith("<?xml"):
        report["is_likely_html_or_text_error"] = True

    if report["is_likely_git_lfs_pointer"]:
        report["zip_central_dir_status"] = "git_lfs_pointer_not_checkpoint"
    elif report["is_likely_html_or_text_error"]:
        report["zip_central_dir_status"] = "html_or_text_error_not_checkpoint"
    elif report["size_bytes"] == 0:
        report["zip_central_dir_status"] = "empty_file"
    elif report["tail_has_eocd"]:
        report["zip_central_dir_status"] = "eocd_found_or_nonzip_format"
    else:
        report["zip_central_dir_status"] = "eocd_missing_possible_truncation"

    try:
        import torch
        report["torch_available"] = True
        try:
            obj = torch.load(str(p), map_location="cpu", weights_only=True)
            report["torch_load_weights_only"] = type(obj).__name__
        except Exception as e:
            report["torch_load_error"] = f"{type(e).__name__}: {e}"
    except Exception:
        pass
    return report


def main():
    ap = argparse.ArgumentParser(description="Probe a .pth/.pt file for zip central directory and loading clues.")
    ap.add_argument("path", nargs="?", default=None, help="Path to checkpoint file to inspect")
    args = ap.parse_args()
    if not args.path:
        import json as _j
        print(_j.dumps({"path": None, "zip_central_dir_status": "no_input", "note": "Pass a checkpoint path to inspect ZIP magic/EOCD."}, indent=2, ensure_ascii=False))
        return 0
    print(json.dumps(probe_file(args.path), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
