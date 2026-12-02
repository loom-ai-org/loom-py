"""The Windows wheel carries `msvcp140.dll`, for a PC without the Visual C++ Redistributable.

This runs where the PC has one (Visual Studio is installed), so it can only check that the copy ships and
loads. Importing loom without an installed copy is `windows-clean-check` in .github/workflows/wheels.yml.
"""
import pathlib
import subprocess
import sys

import pytest

import loom

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="a Windows wheel's file")

PACKAGE_DIR = pathlib.Path(loom.__file__).resolve().parent


def test_the_cpp_runtime_ships_and_loads():
    runtime = PACKAGE_DIR / "_msvc" / "msvcp140.dll"
    assert runtime.is_file(), f"{runtime} is missing: `import loom` fails on a PC without the VC++ Redistributable"
    # A fresh process, so that this is the copy that gets loaded and not one already there.
    subprocess.run([sys.executable, "-c", f"import ctypes; ctypes.WinDLL({str(runtime)!r})"], check=True)


def test_the_cpp_runtime_is_not_beside_the_extension():
    """There, Windows would load it ahead of a newer installed copy, for every package in the process."""
    assert not (PACKAGE_DIR / "msvcp140.dll").exists()
