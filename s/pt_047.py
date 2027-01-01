#!/usr/bin/env python3
import argparse, json, os, sys, platform, pickle

def check_obj(name, obj, refs):
    try:
        pickle.dumps(obj)
        return True
    except Exception as e:
        refs.append({"name": name, "type": type(obj).__name__, "error": repr(e)})
        return False

def audit_dataset(ds):
    refs = []
    check_obj("dataset", ds, refs)
    for attr in ("transform", "target_transform", "transforms", "collate_fn", "worker_init_fn"):
        if hasattr(ds, attr):
            check_obj(attr, getattr(ds, attr), refs)
    d = getattr(ds, "__dict__", {})
    for k, v in sorted(d.items()):
        if k.startswith("_"):
            continue
        mod = getattr(type(v), "__module__", "")
        if callable(v) or "lambda" in repr(v) or "functools" in mod:
            check_obj("dataset." + k, v, refs)
    return refs

def build_demo():
    try:
        import torch
        from torch.utils.data import Dataset
    except Exception as e:
        return None, {"torch_import_error": repr(e)}
    class DemoDataset(Dataset):
        def __init__(self):
            self.transform = lambda x: x + 1
            self.note = "demo"
        def __len__(self):
            return 4
        def __getitem__(self, idx):
            return self.transform(idx)
    return DemoDataset(), {}

def main():
    ap = argparse.ArgumentParser(description="Audit likely DataLoader worker pickle blockers without modifying environment.")
    ap.add_argument("--demo", action="store_true", help="audit a built-in demo dataset containing a lambda")
    args = ap.parse_args()

    report = {
        "script": os.path.basename(__file__),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_present": False,
        "mode": "demo" if args.demo else "env-only",
        "unpicklable_transform_refs": []
    }

    try:
        import torch
        report["torch_present"] = True
        report["torch_version"] = getattr(torch, "__version__", "unknown")
        report["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as e:
        report["torch_import_error"] = repr(e)

    if args.demo:
        ds, extra = build_demo()
        report.update(extra)
        if ds is not None:
            report["dataset_type"] = type(ds).__name__
            report["unpicklable_transform_refs"] = audit_dataset(ds)
    else:
        report["note"] = "Use --demo to verify detection against a local lambda-based Dataset."
        report["advice"] = "If your real Dataset lives in a package, import it in your own script and run similar pickle checks on transform/collate_fn/worker_init_fn."

    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
