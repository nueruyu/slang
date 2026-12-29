import ast
from pathlib import Path

from slang_core import __file__ as package_file


def test_space_dependencies() -> None:
    root = Path(package_file).parent
    allowed = {
        "common": set(),
        "semantic": {"common"},
        "relational": {"common"},
        "scoring": {"common", "semantic"},
        "memory": {"semantic", "common", "possibility"},
        "possibility": {"common"},
        "inference": {
            "common",
            "possibility",
            "memory",
            "semantic",
            "scoring",
            "relational",
        },
    }
    for package, dependencies in allowed.items():
        for path in (root / package).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    if node.level == 1:
                        continue
                    assert node.level == 0, path
                    names = [node.module]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                for name in names:
                    if name.startswith(("slang", "evals")):
                        assert name in {f"slang_core.{dep}" for dep in dependencies}, (
                            path,
                            name,
                        )


def test_core_is_independent_of_adapters() -> None:
    root = Path(package_file).parent
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or "", *(alias.name for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                assert name.split(".")[0] not in {
                    "slang_language",
                    "slang_cli",
                    "evals",
                }, (path, name)
                if path.name != "__init__.py" and "_optimization" not in path.parts:
                    assert "_optimization" not in name.split("."), (path, name)
