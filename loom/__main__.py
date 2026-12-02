"""`python -m loom trust ...`: which publishers' keys this machine trusts (loom.cpp ADR-148, ADR-149).

    python -m loom trust add acme.pub --scope 'hf://acme/*'   trust a publisher's key, for its own models
    python -m loom trust list                                  every trusted key, with its scopes and source
    python -m loom trust remove 0a745d8850e611a4               stop trusting it (the user's file only)

The keys live in the user's trusted-keys file (`~/.config/loom/trusted_keys`), which the engine reads at
every load. `loom-serve` is the other command this package installs.
"""
from __future__ import annotations

import argparse
import sys
from typing import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    from . import _loom, _trust  # noqa: PLC0415

    parser = argparse.ArgumentParser(prog="python -m loom", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    trust = commands.add_parser("trust", help="manage trusted publisher keys")
    action = trust.add_subparsers(dest="action", required=True)
    add = action.add_parser("add", help="trust a key: a .pub file or an 'ed25519 <key> [name]' line")
    add.add_argument("key")
    add.add_argument("--scope", action="append", default=[],
                     help="limit it to origins matching this pattern (repeatable), e.g. 'hf://acme/*'")
    action.add_parser("list", help="every trusted key")
    remove = action.add_parser("remove", help="stop trusting a key, by its id")
    remove.add_argument("key_id")
    remove.add_argument("--scope", help="only its lines with this scope")
    args = parser.parse_args(argv)

    try:
        if args.action == "add":
            key_id = _trust.trust_key(args.key, scope=args.scope)
            print(f"trusted {key_id}{' for ' + ', '.join(args.scope) if args.scope else ' for any origin'} "
                  f"({_loom.user_keys_file()})")
            if not args.scope:
                print("note: with no --scope it vouches for every file; give one for a third party's key",
                      file=sys.stderr)
        elif args.action == "list":
            keys = _trust.trusted_keys()
            if not keys:
                print("no trusted keys")
            for k in keys:
                scopes = ", ".join(k["scopes"]) or "any origin"
                print(f"{k['id']}  {k['name'] or '(unnamed)'}  for {scopes}  [{k['source']}]")
        else:
            removed = _trust.untrust_key(args.key_id, scope=args.scope)
            print(f"removed {removed} line{'s' if removed != 1 else ''} for {args.key_id} ({_loom.user_keys_file()})")
    except (ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
