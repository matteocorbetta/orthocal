"""The package can be imported, and its folder names do not hide the real packages."""

from pathlib import Path

import botorch

import orthocal
import orthocal.adapters.botorch as adapter


def test_adapter_does_not_hide_botorch():
    assert hasattr(botorch, "models")
    assert Path(adapter.__file__).is_relative_to(Path(orthocal.__file__).parent)
    assert adapter is not botorch


def test_core_does_not_import_the_adapters():
    """The rule of the layout: adapters import the core, never the other way round."""
    core = Path(orthocal.__file__).parent
    for file in core.rglob("*.py"):
        if "adapters" not in file.relative_to(core).parts:
            lines = [line.strip() for line in file.read_text().splitlines()]
            imports = [line for line in lines if line.startswith(("import ", "from "))]
            assert not [line for line in imports if "botorch" in line or "adapters" in line], file
