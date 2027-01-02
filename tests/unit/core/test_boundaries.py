import ast
from pathlib import Path

from slang_core import __file__ as package_file


def test_space_dependencies() -> None:
    root = Path(package_file).parent
    allowed = {
        "models": {"models"},
        "inference": {"models", "inference"},
        "implementations": {"models", "inference", "implementations"},
    }
    for layer, dependencies in allowed.items():
        paths = list((root / layer).rglob("*.py"))
        assert paths, layer
        for path in paths:
            module = "slang_core." + ".".join(
                path.relative_to(root).with_suffix("").parts
            )
            package = (
                module.removesuffix(".__init__")
                if path.name == "__init__.py"
                else module.rpartition(".")[0]
            )
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    from importlib.util import resolve_name

                    target = (
                        resolve_name("." * node.level + (node.module or ""), package)
                        if node.level
                        else node.module or ""
                    )
                    names = [target]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                for name in names:
                    if name.startswith("slang_core"):
                        parts = name.split(".")
                        assert len(parts) > 1 and parts[1] in dependencies, (path, name)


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
        for path in (root / "models" / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    assert all(alias.name != "time" for alias in node.names), path
                elif isinstance(node, ast.ImportFrom):
                    assert node.module != "time", path


def test_language_models_do_not_depend_on_execution_or_implementations():
    root = Path("packages/language/src/slang_language/models")
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                if name.startswith("slang_language"):
                    assert name.startswith("slang_language.models."), (path, name)
                if name.startswith("slang_core"):
                    assert name.startswith("slang_core.models."), (path, name)


def test_architecture_layout_has_distinct_owners_and_no_legacy_packages():
    core = Path(package_file).parent
    language = Path("packages/language/src/slang_language")
    for root, paths in (
        (
            core,
            (
                "inference/ports/_concept_store.py",
                "inference/ports/_memory_store.py",
                "inference/ports/_possibility_search.py",
                "_composition.py",
                "models/relational/_slot.py",
                "models/possibility/_worldline.py",
            ),
        ),
        (
            language,
            (
                "models/_lexicon.py",
                "models/_grammar.py",
                "_input.py",
                "_rendering.py",
                "implementations/parsing",
                "implementations/loading",
            ),
        ),
    ):
        for path in paths:
            assert (root / path).exists(), path
    assert not list(Path("tests/unit").glob("test_*.py"))
    for path in ("language", "learning", "_knowledge_loader.py", "slots.py"):
        assert not (language / path).exists(), path
