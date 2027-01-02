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
        for path in (root / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    if node.level:
                        relative = path.parent.relative_to(root).parts
                        target = relative[: len(relative) - node.level + 1]
                        assert target and target[0] == package, (path, node.module)
                        continue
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


def test_runtime_module_dependencies_are_acyclic():
    """Include private modules and function-local imports, excluding type hints."""
    roots = [*Path("packages").glob("*/src"), *Path("apps").glob("*/src")]
    modules = {}
    for root in roots:
        for path in root.rglob("*.py"):
            parts = list(path.relative_to(root).with_suffix("").parts)
            if parts[-1] == "__init__":
                parts.pop()
            modules[".".join(parts)] = path
    graph = {name: set() for name in modules}
    for name, path in modules.items():
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Name)
                and node.test.id == "TYPE_CHECKING"
            ):
                node.body = []
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = package.split(".")
                    base = ".".join(parts[: len(parts) - node.level + 1])
                    if node.module:
                        base += "." + node.module
                else:
                    base = node.module or ""
                targets = [base, *(base + "." + alias.name for alias in node.names)]
            graph[name].update(target for target in targets if target in modules)
    visited = set()
    pending = []

    def visit(name):
        assert name not in pending, " -> ".join([*pending, name])
        if name in visited:
            return
        pending.append(name)
        for dependency in graph[name]:
            visit(dependency)
        pending.pop()
        visited.add(name)

    for name in graph:
        visit(name)


def test_domain_models_do_not_depend_on_execution_clocks():
    root = Path(package_file).parent
    for package in ("semantic", "relational", "possibility"):
        for path in (root / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    assert all(alias.name != "time" for alias in node.names), path
                elif isinstance(node, ast.ImportFrom):
                    assert node.module != "time", path
