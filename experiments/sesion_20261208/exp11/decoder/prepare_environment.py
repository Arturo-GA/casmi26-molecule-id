"""Apply FRIGID's documented SAFE inference import fix in the isolated site."""

from common import HERE

SAFE_INIT = """from ._exception import SAFEDecodeError, SAFEEncodeError, SAFEFragmentationError
from .converter import SAFEConverter, decode, encode
from . import utils
"""


def main():
    # Upstream env/fix_safe_imports.sh removes the same training imports.
    init = HERE / "site/safe/__init__.py"
    if not init.is_file():
        raise FileNotFoundError("Install safe-mol 0.1.13 in decoder/site before the import fix")
    init.write_text(SAFE_INIT, encoding="utf-8")


if __name__ == "__main__":
    main()
