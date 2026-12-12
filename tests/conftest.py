"""Make the repository importable as the package ``asbuiltbench`` whatever its folder is called."""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if "asbuiltbench" not in sys.modules:
    spec = importlib.util.spec_from_file_location("asbuiltbench", os.path.join(ROOT, "__init__.py"),
                                                  submodule_search_locations=[ROOT])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["asbuiltbench"] = pkg
    spec.loader.exec_module(pkg)
