# -*- coding: utf-8 -*-
"""Environment guard for this simulation package.

The project borrows an existing conda environment instead of installing its own.
This is fine because the dependency surface is tiny (numpy / scipy.linalg /
matplotlib, no CUDA, no compiled extensions of our own), but the exact versions
must be pinned so that anyone re-running the package reproduces the same curves.

Run this before any experiment, and quote its output in the replication README.
"""
import sys

REQUIRED = {"numpy": (1, 24), "scipy": (1, 10), "matplotlib": (3, 6)}


def vtuple(s):
    out = []
    for part in s.split(".")[:3]:
        num = "".join(ch for ch in part if ch.isdigit())
        out.append(int(num) if num else 0)
    return tuple(out)


def main():
    print(f"interpreter : {sys.executable}")
    print(f"python      : {sys.version.split()[0]}")

    ok = True
    for mod, need in REQUIRED.items():
        try:
            m = __import__(mod)
            got = getattr(m, "__version__", "?")
            good = vtuple(got) >= need
            flag = "ok " if good else "LOW"
            print(f"{mod:<12}: {got:<10} {flag} (need >= {'.'.join(map(str, need))})")
            ok &= good
        except ImportError:
            print(f"{mod:<12}: MISSING  -> pip install {mod}")
            ok = False

    print("\nRESULT:", "environment OK" if ok else "environment INCOMPLETE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
