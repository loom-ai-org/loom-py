"""The gate loads published files. `warn` checks every signature that is there and refuses a file that
does not match it, while still loading the files published before the zoo was signed (loom.cpp ADR-148).
Once every gated repo has its `.sig`, run it with `LOOM_VERIFY=require`; a value already in the
environment wins."""
import os

os.environ.setdefault("LOOM_VERIFY", "warn")
