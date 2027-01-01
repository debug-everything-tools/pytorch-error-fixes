#!/usr/bin/env python3
import argparse, json, os, platform, sys

def fd_count():
    proc_fd = "/proc/self/fd"
    if os.path.isdir(proc_fd):
        try:
            return len(os.listdir(proc_fd))
        except OSError:
            return None
    return None

def nofile_limits():
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        return soft, hard
    except Exception:
        return None, None

def torch_info():
    try:
        import torch
    except Exception as e:
        return {"available": False, "error": repr(e)}
    info = {
        "available": True,
        "version": getattr(torch, "__version__", None),
        "cuda_available": bool(torch.cuda.is_available()) if hasattr(torch, "cuda") else False,
    }
    try:
        info["sharing_strategy"] = torch.multiprocessing.get_sharing_strategy()
    except Exception as e:
        info["sharing_strategy_error"] = repr(e)
    return info

def main():
    p = argparse.ArgumentParser(
        description="Read-only audit for PyTorch DataLoader file-descriptor headroom."
    )
    p.add_argument("--expected-workers", type=int, default=4, help="Planned DataLoader num_workers")
    p.add_argument("--prefetch-factor", type=int, default=2, help="Planned DataLoader prefetch_factor")
    p.add_argument("--concurrent-loaders", type=int, default=1, help="Number of DataLoaders active at once")
    args = p.parse_args()

    soft, hard = nofile_limits()
    open_now = fd_count()
    planned_inflight = max(args.expected_workers, 0) * max(args.prefetch_factor, 0) * max(args.concurrent_loaders, 0)
    estimated_reserved = 32 + planned_inflight * 4
    if isinstance(soft, int) and soft > 0 and isinstance(open_now, int):
        headroom = max(soft - open_now, 0)
        ratio = round(headroom / float(soft), 6)
    else:
        headroom, ratio = None, None

    report = {
        "error_signature": "OSError: [Errno 24] Too many open files (in PyTorch DataLoader)",
        "script_name": "pt048_dataloader_fd_audit.py",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "pid": os.getpid(),
        "open_fd_count": open_now,
        "rlimit_nofile_soft": soft,
        "rlimit_nofile_hard": hard,
        "expected_workers": args.expected_workers,
        "prefetch_factor": args.prefetch_factor,
        "concurrent_loaders": args.concurrent_loaders,
        "planned_inflight_batches": planned_inflight,
        "estimated_fd_pressure_hint": estimated_reserved,
        "process_fd_headroom_ratio": ratio,
        "torch": torch_info(),
        "notes": [
            "Read-only diagnostic only; does not change ulimit, sharing strategy, or training code.",
            "Low process_fd_headroom_ratio with high planned inflight batches suggests capacity risk.",
            "A normal ratio does not rule out leaks inside Dataset, PIL/Image.open, h5py, lmdb, zip readers, or custom iterators."
        ]
    }
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
