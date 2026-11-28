import importlib.util
import itertools

import pytest

_counter = itertools.count()


@pytest.fixture
def make_kernel(tmp_path):
    """Create a function ``k`` from a source written to a real file
    (the translator needs to read the source again)."""
    def make(source: str, name: str = "k"):
        path = tmp_path / f"generated_kernel_{next(_counter)}.py"
        path.write_text(source)
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, name)
    return make
