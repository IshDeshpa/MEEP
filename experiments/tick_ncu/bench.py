#!/usr/bin/env python3
"""Build and run the benches with CMake, on Windows or Linux.

  python bench.py build  [TAG ...]   configure and build each variant
  python bench.py timing [TAG ...]   tick_bench, no profiler -> results/bench/timing.csv
  python bench.py ncu    [TAG ...]   Nsight Compute capture  -> results/bench/TAG_WORLD.ncu-rep*
  python bench.py render [TAG ...]   render_bench            -> results/bench/render.txt
  python bench.py test   [TAG ...]   world_dirty / world_age

TAG is tm{0,1}_a{0,1}_p{0,1}_d{0,1}: TILEMAJOR, AGE, PROBABILITY, DIRTY.
DIRTY with PROBABILITY is not supported. Each TAG gets its own build folder in
src/build/bench/. Don't compare timings taken on different operating systems.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
BUILDS = SRC / "build" / "bench"
OUT = HERE / "results" / "bench"
WINDOWS = os.name == "nt"
DEFAULT_TAGS = ["tm1_a1_p1_d0", "tm1_a1_p0_d1"]
DEFAULT_WORLDS = ["elem_spheres_r10_100x100x100", "elem_spheres_500x200x500"]
TARGETS = ["tick_bench", "render_bench", "world_dirty", "world_age", "lut"]
CSV_HEADER = ("label,variant,dims,cells,ticks,host_mean_ms,host_p50_ms,host_p99_ms,"
              "host_max_ms,gpu_mean_ms,tps_unpaced,meets_30tps_p99,last_active_fraction,run_s")


def flags(tag):
    match = re.fullmatch(r"tm([01])_a([01])_p([01])_d([01])", tag)
    if not match:
        sys.exit(f"Bad tag {tag!r}; expected e.g. tm1_a1_p0_d1")
    tm, age, prob, dirty = (part == "1" for part in match.groups())
    if prob and dirty:
        sys.exit(f"{tag}: DIRTY with PROBABILITY is not supported")
    return tm, age, prob, dirty


def binary(tag, name):
    folder = BUILDS / tag
    path = folder / "Release" / f"{name}.exe" if WINDOWS else folder / name
    if not path.exists():
        sys.exit(f"{path} is missing; run: python bench.py build {tag}")
    return str(path)


def lut(tag):
    _, age, prob, _ = flags(tag)
    return str(BUILDS / tag / f"lut_a{int(age)}_p{int(prob)}_s0.bin")


def world_path(name):
    path = SRC / "worlds" / f"{name}.bin"
    if not path.exists():
        sys.exit(f"{path} is missing; see README.md for generating worlds")
    return str(path)


def platform_args():
    """On Windows, reuse the toolchain settings of the main build folder."""
    if not WINDOWS:
        return ["-DCMAKE_BUILD_TYPE=Release"]
    cache = SRC / "build" / "glfw-windows" / "CMakeCache.txt"
    if not cache.exists():
        sys.exit(f"{cache} is missing; configure the game first, or use --cmake-args")
    entries = dict(re.findall(r"^([\w-]+):\w+=(.*)$", cache.read_text(), re.M))
    args = ["-G", entries["CMAKE_GENERATOR"]]
    if entries.get("CMAKE_GENERATOR_PLATFORM"):
        args += ["-A", entries["CMAKE_GENERATOR_PLATFORM"]]
    if entries.get("CMAKE_GENERATOR_TOOLSET"):
        args += ["-T", entries["CMAKE_GENERATOR_TOOLSET"]]
    if entries.get("CMAKE_TOOLCHAIN_FILE"):
        args.append(f"-DCMAKE_TOOLCHAIN_FILE={entries['CMAKE_TOOLCHAIN_FILE']}")
    if entries.get("VCPKG_INSTALLED_DIR"):  # Already-installed glfw/glew.
        args += [f"-DVCPKG_INSTALLED_DIR={entries['VCPKG_INSTALLED_DIR']}",
                 "-DVCPKG_MANIFEST_INSTALL=OFF"]
    return args


def build(args):
    extra = args.cmake_args.split()
    for tag in args.tags:
        tm, age, prob, dirty = flags(tag)
        features = ["LIGHTING", "TRANSPARENCY", "FACEMASK", "DYNAMIC_SCAN"]
        features += [name for name, on in (("TILEMAJOR", tm), ("AGE", age),
                                           ("PROBABILITY", prob), ("DIRTY", dirty)) if on]
        folder = BUILDS / tag
        print(f"== {tag}: {','.join(features)}", flush=True)
        subprocess.run(["cmake", "-S", str(SRC), "-B", str(folder), *platform_args(),
                        f"-DFEATURES={','.join(features)}", "-DMEEP_SWAP_INTERVAL=0", *extra],
                       check=True)
        subprocess.run(["cmake", "--build", str(folder), "--config", "Release",
                        "--parallel", "4", "--target", *TARGETS], check=True)


def timing(args):
    (OUT / "per_tick").mkdir(parents=True, exist_ok=True)
    summary = OUT / "timing.csv"
    if not summary.exists():
        summary.write_text(CSV_HEADER + "\n")
    for world in args.worlds:
        for tag in args.tags:
            result = subprocess.run(
                [binary(tag, "tick_bench"), "--world", world_path(world), "--lut", lut(tag),
                 "--ticks", str(args.ticks), "--label", world,
                 "--per-tick", str(OUT / "per_tick" / f"{tag}_{world}.csv")],
                stdout=subprocess.PIPE, text=True, check=True)
            row = next(line for line in result.stdout.splitlines()
                       if line.startswith("SUMMARY,")).split(",")[1:]
            row[1] = tag  # The bench itself only knows full/dirty.
            with summary.open("a") as file:
                file.write(",".join(row) + "\n")
            print(f"{tag} {world}: {row[9]} ms GPU, {row[5]} ms host per tick", flush=True)


def ncu(args):
    OUT.mkdir(parents=True, exist_ok=True)
    tool = args.ncu or shutil.which("ncu")
    if not tool:
        sys.exit("ncu is not on PATH; pass --ncu PATH")
    for world in args.worlds:
        for tag in args.tags:
            # Ticks 192-199 cover both tile phases and both face orders; 192 is an
            # aging tick. Tick 200 matches 192's phase and order without aging.
            subprocess.run(
                [tool, "--set", args.set, "--profile-from-start", "off", "-f",
                 "-o", str(OUT / f"{tag}_{world}"),
                 binary(tag, "tick_bench"), "--world", world_path(world), "--lut", lut(tag),
                 "--ticks", "203", "--profile-ticks", "192:9", "--label", world], check=True)


def render(args):
    OUT.mkdir(parents=True, exist_ok=True)
    for world in args.worlds:
        for tag in args.tags:
            result = subprocess.run(
                [binary(tag, "render_bench"), "--world", world_path(world), "--lut", lut(tag),
                 "--frames", str(args.frames), "--label", f"{tag} {world}"],
                stdout=subprocess.PIPE, text=True, check=True)
            line = result.stdout.strip().splitlines()[-1]
            print(line, flush=True)
            with (OUT / "render.txt").open("a") as file:
                file.write(line + "\n")


def test(args):
    failed = []
    for tag in args.tags:
        _, _, prob, _ = flags(tag)
        if prob:
            print(f"== {tag}: skipped, the CPU references don't model PROBABILITY")
            continue
        for name, extra in (("world_dirty", []), ("world_age", [lut(tag)])):
            print(f"== {tag} {name}", flush=True)
            if subprocess.run([binary(tag, name), *extra]).returncode:
                failed.append(f"{tag} {name}")
    if failed:
        sys.exit("FAILED: " + ", ".join(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "timing", "ncu", "render", "test"])
    parser.add_argument("tags", nargs="*", default=DEFAULT_TAGS, metavar="TAG")
    parser.add_argument("--worlds", nargs="+", default=DEFAULT_WORLDS,
                        help="names in src/worlds, without .bin")
    parser.add_argument("--ticks", type=int, default=2000)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--set", default="full", help="ncu section set")
    parser.add_argument("--ncu", help="path to ncu")
    parser.add_argument("--cmake-args", default="", help="extra configure arguments")
    args = parser.parse_args()
    args.tags = args.tags or DEFAULT_TAGS
    globals()[args.command](args)


if __name__ == "__main__":
    main()
