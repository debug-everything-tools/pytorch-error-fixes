#!/usr/bin/env python3
import argparse
import ast
import json
import os
import sys


def collect_attr_mutations(source):
    tree = ast.parse(source)
    muts = []

    class V(ast.NodeVisitor):
        def __init__(self):
            self.stack = []

        def visit_FunctionDef(self, node):
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def _in_forward(self):
            return self.stack and self.stack[-1] == "forward"

        def _attr_chain(self, node):
            parts = []
            cur = node
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
                return ".".join(reversed(parts))
            return None

        def _record(self, node, kind):
            chain = self._attr_chain(node)
            if chain and chain.startswith("self."):
                muts.append({
                    "kind": kind,
                    "target": chain,
                    "lineno": getattr(node, "lineno", None),
                })

        def visit_Assign(self, node):
            if self._in_forward():
                for t in node.targets:
                    if isinstance(t, ast.Attribute):
                        self._record(t, "assign")
            self.generic_visit(node)

        def visit_AnnAssign(self, node):
            if self._in_forward() and isinstance(node.target, ast.Attribute):
                self._record(node.target, "ann_assign")
            self.generic_visit(node)

        def visit_AugAssign(self, node):
            if self._in_forward() and isinstance(node.target, ast.Attribute):
                self._record(node.target, "aug_assign")
            self.generic_visit(node)

    V().visit(tree)
    return muts


def main():
    p = argparse.ArgumentParser(description="Audit forward-time module attribute mutations for torch.export issues.")
    p.add_argument("path", nargs="?", default=None, help="Python source file to inspect")
    args = p.parse_args()

    report = {
        "script": os.path.basename(__file__),
        "path": args.path,
        "python": sys.version.split()[0],
        "torch_available": False,
        "torch_version": None,
        "forward_attr_mutations": [],
        "error": None,
    }

    try:
        import torch  # type: ignore
        report["torch_available"] = True
        report["torch_version"] = getattr(torch, "__version__", None)
    except Exception:
        pass

    if args.path is None:
        report["error"] = "no_input_path"
    else:
        try:
            with open(args.path, "r", encoding="utf-8") as f:
                src = f.read()
            report["forward_attr_mutations"] = collect_attr_mutations(src)
        except Exception as e:
            report["error"] = f"{type(e).__name__}: {e}"

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
