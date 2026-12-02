#!/usr/bin/env python3
"""Scale src/worlds/elem_spheres.json to larger worlds.

Contents stay identical: same 16 spheres, same radii (in cells). Each sphere
center keeps its *relative* position: (c + 0.5) / old_dim * new_dim - 0.5.
Writes JSONs to ./worlds/ and binaries to src/worlds/ via tests/gen_world.py.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
BASE = SRC / "worlds" / "elem_spheres.json"
SIZES = [100, 150, 200, 250, 300, 400, 500]  # cubic; base file is 81x21x81


def main():
    sizes = [int(s) for s in sys.argv[1:]] or SIZES
    base = json.loads(BASE.read_text())
    old = base["dimensions"]
    (HERE / "worlds").mkdir(exist_ok=True)
    for n in sizes:
        dims = [n, n, n]
        cfg = {"dimensions": dims, "spheres": [
            {**s, "center": [round((c + 0.5) / o * d - 0.5, 3)
                             for c, o, d in zip(s["center"], old, dims)]}
            for s in base["spheres"]]}
        name = f"elem_spheres_{n}x{n}x{n}"
        path = HERE / "worlds" / f"{name}.json"
        path.write_text(json.dumps(cfg, indent=2) + "\n")
        subprocess.run([sys.executable, str(SRC / "tests" / "gen_world.py"),
                        "--json", str(path), f"{name}.bin"], check=True)


if __name__ == "__main__":
    main()
