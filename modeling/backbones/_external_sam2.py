"""Load author packages under the top-level names their code expects."""

from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
import sys
from threading import RLock


_IMPORT_LOCK = RLock()


def _check_module(name, module, root):
    path = getattr(module, "__file__", None)
    if not path or not Path(path).resolve().is_relative_to(root):
        raise RuntimeError(
            f"Conflicting {name!r} module from {path!r}. "
            f"Expected source under {root}."
        )


def _module_snapshot(roots):
    """Remove checkout-owned modules and return them for restoration."""
    snapshot = {}
    prefixes = tuple(roots)
    for name, module in tuple(sys.modules.items()):
        if name.partition(".")[0] in prefixes:
            snapshot[name] = module
            del sys.modules[name]
    return snapshot


def _restore_modules(roots, snapshot):
    prefixes = tuple(roots)
    for name in tuple(sys.modules):
        if name.partition(".")[0] in prefixes:
            del sys.modules[name]
    sys.modules.update(snapshot)


@contextmanager
def external_sam2(repo, *, tools=False):
    """Use the checkout's package and restore the caller's import and Hydra settings."""
    from hydra import initialize_config_dir, initialize_config_module, version
    from hydra.core.global_hydra import GlobalHydra

    repo = Path(repo).expanduser().resolve(strict=True)
    roots = {"sam2": repo / "sam2"}
    if not roots["sam2"].is_dir():
        raise FileNotFoundError(f"SAM2 package is missing from external checkout: {roots['sam2']}")
    paths = [str(repo)]
    if tools:
        tool_root = repo / "tools"
        roots.update(lvos=tool_root, lvos_inference=tool_root)
        paths.insert(0, str(tool_root))
    with _IMPORT_LOCK:
        original_path = sys.path[:]
        original_modules = _module_snapshot(roots)
        global_hydra = GlobalHydra.instance()
        original_hydra = global_hydra.hydra
        # Hydra's initializer also sets the compatibility version globally.
        version_state = version.VersionBase.instance()
        original_version = version_state.version_base
        try:
            sys.path[:0] = paths
            global_hydra.clear()
            if tools:
                # The Lean runner resolves model config names relative to this directory.
                initialize_config_dir(str(repo / "sam2/configs"), version_base="1.2")
            else:
                initialize_config_module("sam2", version_base="1.2")
            for name, root in roots.items():
                _check_module(name, import_module(name), root)
            yield
        finally:
            global_hydra.hydra = original_hydra
            version_state.version_base = original_version
            sys.path[:] = original_path
            _restore_modules(roots, original_modules)
