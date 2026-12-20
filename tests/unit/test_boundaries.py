import ast
from pathlib import Path

from slang import __file__ as package_file


def test_space_dependencies() -> None:
    root = Path(package_file).parent
    allowed = {
        "common": set(),
        "semantic": {"common"},
        "language": {"semantic"},
        "learning": {"semantic", "language"},
        "scoring": {"common", "semantic"},
        "memory": {"language", "semantic", "common"},
        "inference": {"common", "memory", "language", "semantic", "scoring"},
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
                    if name == "slang" or name.startswith("slang."):
                        assert name in {f"slang.{dep}" for dep in dependencies}, (
                            path,
                            name,
                        )
