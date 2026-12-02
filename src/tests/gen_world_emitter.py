#!/usr/bin/env python3
"""Generate a world with one emitter and one element directly above it."""

import sys
import struct
from pathlib import Path

from gen_world import ELEMENTS, WORLDS


def main(args):
    if len(args) not in (1, 2) or args[0].lower() not in ELEMENTS:
        raise ValueError("usage: gen_world_emitter.py ELEMENT [OUTPUT]")
    element = args[0].lower()
    filename = args[1] if len(args) == 2 else f"world_{element}_emitter.bin"
    if not filename or Path(filename).name != filename or filename in (".", ".."):
        raise ValueError("output must be a filename without directories")
    n = m = k = 100
    cells = bytearray(n * m * k)
    cells[50 + k * (80 + m * 50)] = ELEMENTS["emitter"]
    cells[50 + k * (81 + m * 50)] = ELEMENTS[element]
    WORLDS.mkdir(parents=True, exist_ok=True)
    output = WORLDS / filename
    with output.open("wb") as stream:
        stream.write(struct.pack("@NNN", n, m, k))
        stream.write(cells)
    print(f"Wrote {output}: {n}x{m}x{k} with an emitter and {element} above it")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, OverflowError, MemoryError, struct.error) as error:
        print(f"Could not generate world: {error}", file=sys.stderr)
        sys.exit(1)
