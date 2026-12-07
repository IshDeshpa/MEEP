#!/usr/bin/env python3
"""Generate a random world in the existing binary format.

Each cell is non-air with probability DENSITY; non-air cells get an element chosen
uniformly from --elements. Output goes to worlds/ unless --output names a path.

Examples:
  gen_random_world.py 100 50 100 --density 0.25
  gen_random_world.py 64 64 64 --density 0.1 --elements water,sand --seed 7
"""

import argparse
import random
import struct
import sys
from pathlib import Path

from gen_world import ELEMENTS, WORLDS

AIR = ELEMENTS["air"]
# Void is excluded by default because it is not a normal material to scatter.
DEFAULT_ELEMENTS = [name for name in ELEMENTS if name not in ("air", "void")]
CHUNK = 1 << 20


def parse_elements(text):
    names = [name.strip().lower() for name in text.split(",") if name.strip()]
    if not names:
        raise argparse.ArgumentTypeError("--elements needs at least one element")
    for name in names:
        if name not in ELEMENTS:
            raise argparse.ArgumentTypeError(f"unknown element {name!r}")
        if name == "air":
            raise argparse.ArgumentTypeError("air is the empty cell; density already controls it")
    return names


def density_value(text):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"density must be a number, got {text!r}")
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("density must be between 0 and 1")
    return value


def random_cells(total, density, elements, rng):
    """Yield the cell bytes in chunks so large worlds do not need a list of ints."""
    population = [ELEMENTS[name] for name in elements]
    remaining = total
    while remaining > 0:
        count = min(CHUNK, remaining)
        filled = [rng.choice(population) if rng.random() < density else AIR
                  for _ in range(count)]
        yield bytes(filled)
        remaining -= count


def generate(n, m, k, density, elements, seed, output):
    rng = random.Random(seed)
    total = n * m * k
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        stream.write(struct.pack("@NNN", n, m, k))
        for chunk in random_cells(total, density, elements, rng):
            stream.write(chunk)
    print(f"Wrote {output}: {n}x{m}x{k}, density {density:.3f}, "
          f"{len(elements)} elements, seed {seed}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("x", type=int, help="size in x")
    parser.add_argument("y", type=int, help="size in y (height)")
    parser.add_argument("z", type=int, help="size in z")
    parser.add_argument("--density", type=density_value, default=0.2,
                        help="fraction of cells that are not air, 0 to 1 (default 0.2)")
    parser.add_argument("--elements", type=parse_elements, default=DEFAULT_ELEMENTS,
                        help="comma-separated elements to scatter (default: all but air and void)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--output", type=Path,
                        help="output path (default: worlds/random_XxYxZ_dD_sS.bin)")
    args = parser.parse_args(argv)

    for name, value in (("x", args.x), ("y", args.y), ("z", args.z)):
        if value <= 0:
            parser.error(f"size {name} must be a positive integer")

    output = args.output
    if output is None:
        output = WORLDS / f"random_{args.x}x{args.y}x{args.z}_d{args.density:g}_s{args.seed}.bin"
    generate(args.x, args.y, args.z, args.density, args.elements, args.seed, output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, MemoryError) as error:
        print(f"Could not generate world: {error}", file=sys.stderr)
        sys.exit(1)
