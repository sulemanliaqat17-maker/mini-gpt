"""Training text: the documentation strings inside Python's standard library."""
import ast
import hashlib
import sysconfig
from pathlib import Path

SKIP = {"test", "tests", "idlelib", "site-packages", "__pycache__", "lib2to3", "turtledemo"}


def load(max_chars=2_500_000):
    """Returns (train, validation). Whole files go to one side only, so nothing overlaps."""
    root, sides, seen = Path(sysconfig.get_path("stdlib")), {"train": [], "valid": []}, set()
    for path in sorted(root.rglob("*.py")):
        name = path.relative_to(root)
        if SKIP & set(name.parts):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        docs = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node)
                if doc and len(doc) > 40 and doc not in seen:
                    seen.add(doc)
                    docs.append(doc)
        if docs:
            digest = hashlib.sha256(str(name).encode()).digest()[0]
            sides["valid" if digest < 26 else "train"].append("\n\n".join(docs))
    return "\n\n".join(sides["train"])[:max_chars], "\n\n".join(sides["valid"])
