"""These tests write their own GGUFs, unsigned, so they load them with the signature check off -- as
loom.cpp's ctest does (ADR-148). `test_signatures.py` sets each policy itself. A value already in the
environment wins, so a run can still ask for `warn` or `require`."""
import os

os.environ.setdefault("LOOM_VERIFY", "off")
