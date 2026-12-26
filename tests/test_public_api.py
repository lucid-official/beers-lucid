"""Only lucid's public API is used, and every name from the highest module that offers it."""

import ast
import importlib
import inspect
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted(
    p
    for folder in ("beers_lucid", "tests", "benchmarks", "scripts")
    for p in (ROOT / folder).rglob("*.py")
)


def private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def lucid_imports(tree: ast.AST):
    """``(module, name)`` of every import from lucid; ``name`` is None for a plain import."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "lucid":
                    yield alias.name, None
        elif (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] == "lucid"
        ):
            for alias in node.names:
                yield node.module, alias.name


def shorter_path(module: str, name: str) -> str | None:
    """A parent package that offers the very same object."""
    value = getattr(importlib.import_module(module), name)
    parts = module.split(".")
    for n in range(1, len(parts)):
        parent = ".".join(parts[:n])
        if getattr(importlib.import_module(parent), name, None) is value:
            return parent
    return None


def lucid_classes(tree: ast.AST, path: Path):
    """The classes a package file defines, as objects."""
    if path.parts[-2] != "beers_lucid":
        return
    module = importlib.import_module(f"beers_lucid.{path.stem}")
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            yield getattr(module, node.name)


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_public_only(path):
    tree, bad = ast.parse(path.read_text(encoding="utf-8")), []
    for module, name in lucid_imports(tree):
        if any(private(part) for part in [*module.split("."), name or ""]):
            bad.append(f"private import {module} {name}")
        elif name is not None and (parent := shorter_path(module, name)):
            bad.append(f"{name} is available from {parent}, not only {module}")
    bound = {"lucid", "nn", "F"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and private(node.attr):
            root = node.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name) and root.id in bound:
                bad.append(f"private attribute {ast.unparse(node)}")
    assert not bad, bad


@pytest.mark.parametrize(
    "path", [p for p in FILES if p.parent.name == "beers_lucid"], ids=lambda p: p.stem
)
def test_no_private_override(path):
    """No subclass redefines or calls an underscore member it inherits from lucid."""
    if path.stem.startswith("__"):
        pytest.skip("defines no classes")
    bad = []
    for cls in lucid_classes(ast.parse(path.read_text(encoding="utf-8")), path):
        inherited = {
            name
            for base in cls.__mro__[1:]
            if base.__module__.split(".")[0] == "lucid"
            for name in vars(base)
            if private(name)
        }
        source = ast.parse(inspect.getsource(cls)).body[0]
        used = {n.attr for n in ast.walk(source) if isinstance(n, ast.Attribute)}
        for node in source.body:  # written in the class body, not added by Python
            if isinstance(node, ast.FunctionDef):
                used.add(node.name)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                used.add(node.target.id)
            elif isinstance(node, ast.Assign):
                used |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        bad += [f"{cls.__name__}.{name}" for name in inherited & used]
    assert not bad, bad
