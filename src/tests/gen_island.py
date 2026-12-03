#!/usr/bin/env python3
"""Build the island demo world one cell at a time.

The terrain height comes from seeded value noise shaped by an island dome and a
volcano. Sea, beach, jungle, volcano, lava stream, bomb, ice spike, and acid
are placed as individual cells. Writes src/worlds/island.bin in the same format
as gen_world.py.
"""

import math
import random
import struct
import sys

from gen_world import ELEMENTS, WORLDS

DIMENSIONS = (96, 48, 96)
CENTER_X, CENTER_Z = 48, 48
SEA_LEVEL = 7          # water fills every column up to and including this y
CRATER_FLOOR = 15
RIM_HEIGHT = 22        # the crater rim is a flat ring here; lava spills over it
SEED = 7
NOISE_SCALE = 12
NOISE_AMPLITUDE = 3.0


def lattice_value(ix, iz, seed):
    """Deterministic pseudo-random value in [0, 1] for a lattice point."""
    h = (ix * 374761393 + iz * 668265263 + seed * 1442695040) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFFFF) / 0xFFFFFFFF


def value_noise(x, z, scale, seed):
    """Smoothly interpolated value noise in [0, 1]."""
    fx, fz = x / scale, z / scale
    ix, iz = math.floor(fx), math.floor(fz)
    tx, tz = fx - ix, fz - iz
    tx, tz = tx * tx * (3 - 2 * tx), tz * tz * (3 - 2 * tz)
    top = lattice_value(ix, iz, seed) + (lattice_value(ix + 1, iz, seed) - lattice_value(ix, iz, seed)) * tx
    bottom = (lattice_value(ix, iz + 1, seed)
              + (lattice_value(ix + 1, iz + 1, seed) - lattice_value(ix, iz + 1, seed)) * tx)
    return top + (bottom - top) * tz


def fractal_noise(x, z, seed):
    """Three octaves of value noise, normalized to [0, 1]."""
    total, weight, amplitude = 0.0, 0.0, 1.0
    for octave in range(3):
        total += amplitude * value_noise(x, z, NOISE_SCALE / (2 ** octave), seed + octave)
        weight += amplitude
        amplitude *= 0.5
    return total / weight


class World:
    def __init__(self, dimensions):
        self.n, self.m, self.k = dimensions
        self.cells = bytearray(self.n * self.m * self.k)

    def set(self, x, y, z, element):
        if 0 <= x < self.n and 0 <= y < self.m and 0 <= z < self.k:
            self.cells[z + self.k * (y + self.m * x)] = ELEMENTS[element]


def terrain_height(x, z):
    """Column height in cells: the top of the ground at (x, z)."""
    dx, dz = x - CENTER_X, z - CENTER_Z
    d = math.hypot(dx, dz)
    # The crater and its rim stay flat so lava can pool and spill evenly.
    if d < 4:
        return CRATER_FLOOR
    if d < 6:
        return RIM_HEIGHT
    base = 2 + 10 * max(0.0, 1 - (d / 24) ** 2)
    volcano = RIM_HEIGHT * max(0.0, 1 - ((d - 6) / 9) ** 2)
    noise = NOISE_AMPLITUDE * (2 * fractal_noise(x, z, SEED) - 1)
    return max(0, round(max(base, volcano) + noise))


def build_terrain(world, heights):
    for x in range(world.n):
        for z in range(world.k):
            h = heights[x][z]
            for y in range(0, h + 1):
                world.set(x, y, z, "earth")
            for y in range(h + 1, SEA_LEVEL + 1):
                world.set(x, y, z, "water")
            # Sand on the shoreline, on the east side only.
            dx = x - CENTER_X
            if SEA_LEVEL - 1 <= h <= SEA_LEVEL + 1 and dx > 0:
                world.set(x, h, z, "sand")


def build_jungle(world, heights, rng):
    jungle = []
    for x in range(world.n):
        for z in range(world.k):
            h = heights[x][z]
            d = math.hypot(x - CENTER_X, z - CENTER_Z)
            if 9 <= h <= 18 and 8 < d < 16 and rng.random() < 0.3:
                world.set(x, h + 1, z, "nature")
                jungle.append((x, z))
    # Fire starts on a few jungle cells and spreads into their neighbors.
    for x, z in rng.sample(jungle, min(5, len(jungle))):
        nx = x + 1
        if nx < world.n and heights[nx][z] >= 9:
            world.set(nx, heights[nx][z] + 1, z, "fire")


def build_volcano(world, heights):
    # The crater fills with lava up to the rim.
    for x in range(world.n):
        for z in range(world.k):
            if math.hypot(x - CENTER_X, z - CENTER_Z) < 4:
                for y in range(CRATER_FLOOR + 1, RIM_HEIGHT + 1):
                    world.set(x, y, z, "lava")

    # Lava spills over the rim and follows the steepest downhill path to the sea.
    x, z = CENTER_X + 5, CENTER_Z
    path = [(x, z)]
    for _ in range(300):
        h = heights[x][z]
        dist = math.hypot(x - CENTER_X, z - CENTER_Z)
        if h <= SEA_LEVEL:
            break
        # Go downhill; on flat ground, step outward so the stream keeps moving.
        best = None
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nx, nz = x + dx, z + dz
                if (dx, dz) == (0, 0) or not (0 <= nx < world.n and 0 <= nz < world.k):
                    continue
                nh = heights[nx][nz]
                nd = math.hypot(nx - CENTER_X, nz - CENTER_Z)
                if nh > h or (nh == h and nd <= dist):
                    continue
                if best is None or (nh, -nd) < best[0]:
                    best = ((nh, -nd), (nx, nz))
        if best is None:
            break
        x, z = best[1]
        path.append((x, z))

    # The bomb sits where the stream reaches land; lava runs down to it.
    shore = max(i for i, (x, z) in enumerate(path) if heights[x][z] > SEA_LEVEL)
    bomb_x, bomb_z = path[shore]
    world.set(bomb_x, heights[bomb_x][bomb_z] + 1, bomb_z, "bomb")
    path = path[:shore]
    for x, z in path:
        world.set(x, heights[x][z] + 1, z, "lava")


def build_ice_spike(world, rng):
    # Jagged spike standing in the sea, narrowing toward the tip.
    spike_x, spike_z = 22, 48
    for y in range(3, 15):
        radius = max(0.6, 3.2 * (1 - (y - 3) / 12))
        for dx in range(-4, 5):
            for dz in range(-4, 5):
                if dx * dx + dz * dz <= radius * radius * (0.7 + 0.6 * rng.random()):
                    world.set(spike_x + dx, y, spike_z + dz, "ice")


def build_acid(world, rng):
    # A small drip of acid hanging over the west coast.
    for x in range(28, 33):
        for y in range(20, 23):
            for z in range(46, 51):
                if rng.random() < 0.6:
                    world.set(x, y, z, "acid")


def build_island(world):
    rng = random.Random(SEED)
    heights = [[terrain_height(x, z) for z in range(world.k)] for x in range(world.n)]
    build_terrain(world, heights)
    build_jungle(world, heights, rng)
    build_volcano(world, heights)
    build_ice_spike(world, rng)
    build_acid(world, rng)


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
