#!/usr/bin/env python3
import argparse, json, os, platform, shutil, subprocess, sys

def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
        return {"ok": p.returncode == 0, "stdout": p.stdout.strip(), "stderr": p.stderr.strip(), "code": p.returncode}
    except Exception as e:
        return {"ok": False, "error": repr(e)}

def main():
    ap = argparse.ArgumentParser(description="Audit minimal CUDA/cuBLAS readiness and memory headroom for cublasCreate(handle) failures.")
    ap.add_argument("--device", type=int, default=0, help="CUDA device index to probe")
    args = ap.parse_args()

    report = {
        "script": os.path.basename(__file__),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_context_mem_headroom": None,
        "torch": {"installed": False},
        "nvidia_smi": None,
        "ulimit_nofile": None,
        "dev_shm": None,
    }

    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        report["ulimit_nofile"] = {"soft": soft, "hard": hard}
    except Exception as e:
        report["ulimit_nofile"] = {"error": repr(e)}

    try:
        du = shutil.disk_usage("/dev/shm")
        report["dev_shm"] = {"total_mb": round(du.total / 2**20, 2), "free_mb": round(du.free / 2**20, 2)}
    except Exception as e:
        report["dev_shm"] = {"error": repr(e)}

    smi = run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits"])
    report["nvidia_smi"] = smi

    try:
        import torch
        report["torch"] = {
            "installed": True,
            "version": getattr(torch, "__version__", None),
            "cuda_compiled": getattr(torch.version, "cuda", None),
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }
        if torch.cuda.is_available() and args.device < torch.cuda.device_count():
            torch.cuda.set_device(args.device)
            props = torch.cuda.get_device_properties(args.device)
            free_b, total_b = torch.cuda.mem_get_info(args.device)
            probe = {"ok": False}
            try:
                x = torch.randn((128, 128), device=f"cuda:{args.device}")
                y = x @ x
                torch.cuda.synchronize(args.device)
                probe = {"ok": True, "matmul_shape": [128, 128]}
                del x, y
            except Exception as e:
                probe = {"ok": False, "error": repr(e)}
            report["torch"].update({
                "device": args.device,
                "device_name": props.name,
                "total_mem_mb": round(total_b / 2**20, 2),
                "free_mem_mb": round(free_b / 2**20, 2),
                "probe": probe,
            })
            report["cuda_context_mem_headroom"] = {
                "device": args.device,
                "free_mb": round(free_b / 2**20, 2),
                "total_mb": round(total_b / 2**20, 2),
                "free_ratio": round(float(free_b) / float(total_b), 4) if total_b else None,
                "minimal_probe_ok": probe.get("ok", False),
            }
    except Exception as e:
        report["torch_error"] = repr(e)

    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
