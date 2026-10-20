"""List every global (module.name) a pickle would import, without loading it.

LSWMD.pkl is a pickle, and loading a pickle can run arbitrary code. Run this
first and only load the file if every global comes from numpy / pandas /
builtins.

Usage: python scan_pickle.py <zip-or-pkl> [member-name]
"""
import pickletools
import sys
import zipfile
from collections import Counter

STRING_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
              "SHORT_BINSTRING", "BINSTRING", "STRING"}
PUT_OPS = {"PUT", "BINPUT", "LONG_BINPUT"}
GET_OPS = {"GET", "BINGET", "LONG_BINGET"}


def scan(stream):
    globals_seen = Counter()
    memo = {}
    recent = []  # recently pushed strings, enough to resolve STACK_GLOBAL
    memo_counter = 0
    for op, arg, _ in pickletools.genops(stream):
        name = op.name
        if name in STRING_OPS:
            recent.append(arg)
            recent = recent[-2:]
        elif name in PUT_OPS:
            memo[arg] = recent[-1] if recent else None
        elif name == "MEMOIZE":
            memo[memo_counter] = recent[-1] if recent else None
            memo_counter += 1
        elif name in GET_OPS:
            value = memo.get(arg)
            if isinstance(value, str):
                recent.append(value)
                recent = recent[-2:]
        elif name == "GLOBAL":
            globals_seen[arg.replace(" ", ".", 1)] += 1
        elif name == "STACK_GLOBAL":
            if len(recent) == 2:
                globals_seen[f"{recent[0]}.{recent[1]}"] += 1
            else:
                globals_seen["<unresolved STACK_GLOBAL>"] += 1
        elif name in {"INST", "OBJ", "EXT1", "EXT2", "EXT4"}:
            globals_seen[f"<{name} {arg}>"] += 1
    return globals_seen


def main():
    path = sys.argv[1]
    if path.endswith(".zip"):
        member = sys.argv[2] if len(sys.argv) > 2 else "LSWMD.pkl"
        with zipfile.ZipFile(path) as zf, zf.open(member) as f:
            found = scan(f)
    else:
        with open(path, "rb") as f:
            found = scan(f)
    for g, n in sorted(found.items()):
        print(f"{n:>10}  {g}")


if __name__ == "__main__":
    main()
