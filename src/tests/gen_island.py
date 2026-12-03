#!/usr/bin/env python3
"""Build the island demo world by inserting cells programmatically.

Writes src/worlds/island.bin in the same format as gen_world.py. Shapes are
applied in order, so later ones override earlier ones.
"""

import math
import struct
import sys

from gen_world import ELEMENTS, WORLDS

DIMENSIONS = (80, 48, 80)


class World:
    def __init__(self, dimensions):
        self.n, self.m, self.k = dimensions
        self.cells = bytearray(self.n * self.m * self.k)

    def set(self, x, y, z, element):
        if 0 <= x < self.n and 0 <= y < self.m and 0 <= z < self.k:
            self.cells[z + self.k * (y + self.m * x)] = ELEMENTS[element]

    def box(self, low, high, element):
        for x in range(low[0], high[0] + 1):
            for y in range(low[1], high[1] + 1):
                for z in range(low[2], high[2] + 1):
                    self.set(x, y, z, element)

    def sphere(self, center, radius, element):
        x0, y0, z0 = center
        reach = math.ceil(radius)
        for x in range(math.floor(x0) - reach, math.ceil(x0) + reach + 1):
            for y in range(math.floor(y0) - reach, math.ceil(y0) + reach + 1):
                for z in range(math.floor(z0) - reach, math.ceil(z0) + reach + 1):
                    if (x - x0) ** 2 + (y - y0) ** 2 + (z - z0) ** 2 <= radius ** 2:
                        self.set(x, y, z, element)


def build_island(world):
    world.box((0, 0, 0), (79, 7, 79), "water")          # sea
    world.box((44, 4, 30), (56, 8, 50), "sand")         # beach on the east side
    world.sphere((40, 2, 40), 16, "earth")              # island base
    world.sphere((40, 18, 40), 10, "earth")             # volcano, lower cone
    world.sphere((40, 26, 40), 6, "earth")              # volcano, upper cone
    world.sphere((40, 28, 40), 3.5, "air")              # crater
    world.sphere((40, 25, 40), 2.5, "lava")             # lava in the crater
    world.sphere((43, 24, 40), 1.5, "bomb")             # bomb in the crater wall
    world.sphere((26, 12, 40), 2, "ice")                # ice on the west slope
    world.sphere((34, 14, 36), 3, "nature")             # jungle, south-west
    world.sphere((46, 10, 48), 3, "nature")             # jungle, south-east
    world.sphere((36, 12, 34), 1.5, "fire")             # fire next to the jungle
    world.sphere((22, 22, 40), 2, "acid")               # acid over the west coast
    world.sphere((52, 26, 24), 2, "steam")
    world.sphere((28, 28, 56), 2, "hotair")
    world.sphere((46, 30, 44), 1, "explosion")


def main():
    if len(sys.argv) > 1:
        sys.exit("usage: gen_island.py (takes no arguments)")
    world = World(DIMENSIONS)
    build_island(world)

    WORLDS.mkdir(parents=True, exist_ok=True)
    output = WORLDS / "island.bin"
    with output.open("wb") as stream:
        stream.write(struct.pack("@NNN", world.n, world.m, world.k))
        stream.write(world.cells)
    print(f"Wrote {output}: {world.n}x{world.m}x{world.k}")


if __name__ == "__main__":
    main()
