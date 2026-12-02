"""Do the Windows wheels run on a PC that has never had the Visual C++ Redistributable?

Run by wheels.yml's `windows-clean-check` in a Windows Server Core container, after `pip install` of the
base and Vulkan wheels. The build runners cannot answer this: Visual Studio is installed on them, so
their System32 has the `msvcp140.dll` every DLL in these wheels imports.

Usage: python windows_clean_check.py <directory holding vulkan-1.dll>
"""
import ctypes
import os
import pathlib
import shutil
import sys
from ctypes import wintypes

SYSTEM32 = pathlib.Path(os.environ["SystemRoot"], "System32")


def mapped(name: str) -> pathlib.Path:
    """The file this process has loaded `name` from."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetModuleHandleW.restype = wintypes.HMODULE
    k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    k32.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    handle = k32.GetModuleHandleW(name)
    assert handle, f"{name} is not loaded"
    buf = ctypes.create_unicode_buffer(32768)
    k32.GetModuleFileNameW(handle, buf, len(buf))
    return pathlib.Path(buf.value)


# Without this the check would pass for the same reason the build runners do.
assert not (SYSTEM32 / "msvcp140.dll").exists(), "this image has the C++ runtime, so it proves nothing"

# The container has no GPU and no Vulkan loader. With the loader in place, ggml-vulkan.dll can be loaded
# and finds no device, which is a PC with no Vulkan driver.
shutil.copy2(pathlib.Path(sys.argv[1], "vulkan-1.dll"), SYSTEM32)

import loom  # noqa: E402  (after the assertion above, which is about the state before it)

devices = loom.devices()
runtime = mapped("msvcp140.dll")
print(f"loom {loom.__version__} devices={[d['name'] for d in devices]} msvcp140={runtime}")
assert any(d["is_cpu"] for d in devices), "no CPU device: no ggml-cpu-*.dll could be loaded"
assert runtime.parent == pathlib.Path(loom.__file__).resolve().parent / "_msvc", runtime

# ggml skips a backend it cannot load without an error, and here there is no device to miss. So load it
# the way ggml does (LoadLibraryW, no search flags): this fails if any import of it does not resolve
# against the base wheel's ggml-base.dll and C++ runtime.
import loom_rt_vulkan  # noqa: E402

# `__path__`: a backend wheel holds the DLL alone, so this is a namespace package, with no `__file__`.
vulkan = pathlib.Path(list(loom_rt_vulkan.__path__)[0]).resolve() / "ggml-vulkan.dll"
ctypes.CDLL(str(vulkan), winmode=0)
print(f"{vulkan.name} loads")
