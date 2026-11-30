# cell orientation
# 0 1
# 2 3

# 1. define elem IDs and reaction rules
# 2. decode/encode four cell tiles
# 3. eval reactions for each tile
# 4. gen and export lut into bin file
import sys
import argparse
from enum import IntEnum

# -----------
# flag parsing
# -----------

def parseArgs():
    parser = argparse.ArgumentParser(description="Generate the sim LUT")

    parser.add_argument( "output", nargs="?", default="la.bin", help="output binary filename")
    parser.add_argument("--sym", action="store_true")
    parser.add_argument("--age", action="store_true")
    parser.add_argument("--prob", action="store_true")

    args = parser.parse_args()

    if args.age or args.prob:
        parser.error("age and prob not implem yet :(")

    return args

# -----------
# elem properties
# -----------

class Elem(IntEnum):
    AIR = 0
    WATER = 1
    EARTH = 2
    LAVA = 3
    NATURE = 4
    STEAM = 5
    FIRE = 6
    ACID = 7
    ICE = 8
    HOTAIR = 9
    EXPLOSION = 10
    SAND = 11
    BOMB = 12
    # debug elem
    BLOCK = 13
    EMITTER = 14
    VOID = 15

unused = set()

properties = {
    Elem.AIR:     {"density": 1, "movable": True},
    Elem.WATER:   {"density": 2, "movable": True},
    Elem.LAVA:    {"density": 5, "movable": True},
    Elem.EARTH:   {"density": 6, "movable": True},
    Elem.NATURE:  {"density": 4, "movable": True},
    Elem.STEAM:   {"density": 0, "movable": True},
    Elem.FIRE:    {"density": 0, "movable": True},
    Elem.ACID:    {"density": 2, "movable": True},
    Elem.ICE:     {"density": 2, "movable": True},
    Elem.HOTAIR:  {"density": 0, "movable": True},
    # explosion may need a special rule
    Elem.EXPLOSION: {"density": 0, "movable": True},
    Elem.SAND:    {"density": 3, "movable": True},
    Elem.BOMB:    {"density": 4, "movable": True},
    Elem.BLOCK:   {"density": 0, "movable": False},
    Elem.EMITTER: {"density": 0, "movable": False},
    Elem.VOID:    {"density": 0, "movable": False},
}
reserved_properties = {"density": 0, "movable": False}
debug = (Elem.BLOCK, Elem.VOID, Elem.EMITTER)

# all non-debug elements should fall downwards in gravity, maybe later fire can fizzle upwards
# TODO: figure out if reactions and movements should happen together? i think so but need to confirm

# note: block does nothing, emitter spawns stuff in its tile, void replaces all in its tile with air
# rules[source][neighbour] = result

# void reaction will occur in a separate handler in evaluating the whole tile.
rules = {
    Elem.AIR: {
        Elem.FIRE: Elem.HOTAIR, Elem.LAVA: Elem.HOTAIR
    },
    Elem.WATER: {
        Elem.EARTH: Elem.AIR,
        Elem.LAVA: Elem.STEAM, Elem.FIRE: Elem.STEAM,
        Elem.HOTAIR: Elem.STEAM, Elem.NATURE: Elem.NATURE
    },
    Elem.LAVA: {
        Elem.WATER: Elem.EARTH, Elem.ICE: Elem.EARTH
    },
    Elem.EARTH: {
        Elem.ACID: Elem.AIR,
        Elem.WATER: Elem.NATURE
    },
    Elem.NATURE: {
        Elem.ACID: Elem.AIR,
        Elem.FIRE: Elem.FIRE, Elem.LAVA: Elem.FIRE
    },
    Elem.STEAM: {},
    Elem.FIRE: {
        Elem.WATER: Elem.AIR, Elem.ICE: Elem.AIR
    },
    Elem.ACID: {
        Elem.EXPLOSION: Elem.AIR, Elem.BOMB: Elem.AIR,
        Elem.WATER: Elem.WATER, 
        Elem.FIRE: Elem.STEAM, Elem.LAVA: Elem.STEAM
    },
    Elem.ICE: {
        Elem.ACID: Elem.AIR, Elem.LAVA: Elem.AIR,
        Elem.FIRE: Elem.WATER, Elem.HOTAIR: Elem.WATER
    },
    Elem.HOTAIR: {
        Elem.WATER: Elem.AIR, Elem.ICE: Elem.AIR
    },
    Elem.EXPLOSION: {},
    Elem.SAND: {
        Elem.ACID: Elem.AIR, 
        Elem.WATER: Elem.EARTH
    },
    Elem.BOMB: {
        Elem.FIRE: Elem.EXPLOSION, Elem.LAVA: Elem.EXPLOSION, 
        Elem.EXPLOSION: Elem.EXPLOSION, Elem.ACID: Elem.EXPLOSION
    },
    Elem.BLOCK: {},
    Elem.EMITTER: {},
    Elem.VOID: {}
}

# -----------
# logic for creating the luts
# -----------

def toElem(value):
    try:
        return Elem(value)
    except ValueError:
        if value not in unused:
            print(f"Unused element ID: {value}")
            unused.add(value)

        return value

def react(elem, neighbour):
    element_rules = rules.get(elem, {})
    return element_rules.get(neighbour, elem) # the result from looking at the element's dictionary of rules

def decodeTile(tile):
    return [
        toElem((tile >> 12) & 0xF),
        toElem((tile >> 8) & 0xF),
        toElem((tile >> 4) & 0xF),
        toElem(tile & 0xF)
    ]

def encodeTile(elems):
    return (elems[0] << 12) | (elems[1] << 8) | (elems[2] << 4) | elems[3]

def chooseEmission(elems):
    counts = {}
    for elem in elems:
        if elem == Elem.AIR or elem in debug:
            continue
        counts[elem] = counts.get(elem, 0) + 1
    if not counts:
        return None
    highest = max(counts.values())
    candidates = [elem for elem, count in counts.items() if count == highest]
    return min(candidates)  # choose the first one in case of a tie


def applyGravity(elems):
    outputs = elems.copy()
    moved = [False] * 4
    
    for top, bottom in ((0,2), (1,3)):
        top_p = properties.get(outputs[top], reserved_properties)
        bot_p = properties.get(outputs[bottom], reserved_properties)

        if (top_p["movable"]
                and bot_p["movable"]
                and top_p["density"] > bot_p["density"]):
            outputs[top], outputs[bottom] = outputs[bottom], outputs[top]
            moved[top] = True
            moved[bottom] = True     

    return outputs, moved

def diagonalFlow(elems, moved):
    outputs = elems.copy()
    hasMoved = moved.copy()

    liquids = (Elem.WATER, Elem.LAVA, Elem.ACID, Elem.SAND)
    gases = (Elem.HOTAIR, Elem.STEAM)

    # each entry is a set of the source pos, the vertical neighbour, then diagonal one then the type (liquid/gas)

    directions = (
        (0,2,3, liquids), # top left --> bottom right
        (1,3,2, liquids), # top right --> bottom left
        (2,0,1, gases), # bottom left --> top right
        (3,1,0, gases), # bottom right --> top left
    )

    for source, straight, diagonal, material in directions:
        if hasMoved[source] or hasMoved[diagonal]:
            continue
        if outputs[source] not in material:
            continue

        # prioritize straight for now
        if outputs[straight] == Elem.AIR:
            continue
        # no diagonal space
        if outputs[diagonal] != Elem.AIR:
            continue

        outputs[source], outputs[diagonal] = (
            outputs[diagonal], outputs[source]
        )

        hasMoved[source] = True
        hasMoved[diagonal] = True

    return outputs, hasMoved

# adjacency defintion
# 0 1
# 2 3

# 0's neighbours: 1, 2
# 1's neighbours: 0, 3
# 2's neighbours: 0, 3
# 3's neighbours: 1, 2

neighbours = (
    (1,2), 
    (0,3), 
    (0,3), 
    (1,2)
)

def evalTile(tile):
    original = decodeTile(tile)
    moved = [False] * 4
    g_original, moved = applyGravity(original)
    g_original, moved = diagonalFlow(g_original, moved)

    output = g_original.copy()
    used = moved.copy()

    for i in range(4):
        if used[i]:
            continue

        for j in neighbours[i]:
            if used[j]:
                continue
            result_i = react(g_original[i], g_original[j])
            result_j = react(g_original[j], g_original[i])

            if result_i != g_original[i] or result_j != g_original[j]:
                output[i] = result_i
                output[j] = result_j
                used[i] = True
                used[j] = True
                break

    if Elem.EMITTER in g_original:
        emission = chooseEmission(g_original)
        if emission is not None:
            for k in range(4):
                if g_original[k] == Elem.AIR:
                    output[k] = emission

    if Elem.VOID in g_original:
        for k in range(4):
            if g_original[k] not in debug:
                output[k] = Elem.AIR

    

    return encodeTile(output)

# -----------
# symmetry optimization for lut
# -----------

def mirrorTile(tile):
    elems = decodeTile(tile)
    return encodeTile([elems[1], elems[0], elems[3], elems[2]])

# chooses which xXXXX to use for lookup
def canonTile(tile):
    mirrored = mirrorTile(tile)
    if mirrored < tile:
        return mirrored, True
    return tile, False

def canShareMirror(tile):
    return ( evalTile(mirrorTile(tile)) == mirrorTile(evalTile(tile)) )

# -----------
# stuff for creating the file and helpers for printing
# -----------

# helper to test reaction pairs
def printReaction(a, b):
    result_a = react(a, b)
    result_b = react(b, a)

    print(f"{a.name} + {b.name} -> "
          f"{result_a.name} + {result_b.name}")

def printTile(tile):
    elems = decodeTile(tile)
    print(f"{int(elems[0])} {int(elems[1])}")
    print(f"{int(elems[2])} {int(elems[3])}")

def generateLUT():
    outputs = []
    for tile in range(0x10000):
        outputs.append(evalTile(tile))
    return outputs

def writeLUT(outputs, filename):
    with open(filename, "wb") as file:
        for output in outputs:
            file.write(output.to_bytes(2, byteorder="little")) # x86 little endian

def readLUT(filename, expected_entries):
    with open(filename, "rb") as file:
        data = file.read()

    expected_bytes = expected_entries * 2

    if len(data) != expected_bytes:
        raise ValueError(
            f"Expected {expected_bytes} bytes, got {len(data)}"
        )

    return [
        int.from_bytes(data[i:i + 2], byteorder="little")
        for i in range(0, len(data), 2)
    ]

# -----------
# makes the symmetrical lut
# -----------

ELEMENT_COUNT = len(Elem)
COLUMN_COUNT = ELEMENT_COUNT ** 2
SYMMETRY_ENTRY_COUNT = COLUMN_COUNT * (COLUMN_COUNT + 1) // 2

# creates a compact index for the symmetry lut, explanation below:
# stores an unordered column pair once (unordered bc l/r symmetry so that (0,1) = (1,0), where left number (x) <= right number (y))
# index based on skipping earlier groups of 0, 1, 2, ... up to y then add x  
def symmetryIndex(tile):
    rep, was_mirrored = canonTile(tile)
    a,b,c,d = decodeTile(rep)
    # a b
    # c d
    left = a * ELEMENT_COUNT + c 
    right = b * ELEMENT_COUNT + d

    index = (right * (right+1))//2 + left
    return index, was_mirrored


def generateSymLUT(outputs):
    compact = [None] * SYMMETRY_ENTRY_COUNT

    for tile, output in enumerate(outputs):
        index, was_mirrored = symmetryIndex(tile)
        if was_mirrored:
            output = mirrorTile(output)
        if compact[index] is None:
            compact[index] = output
        elif compact[index] != output:
            raise ValueError (f"Symmetry mismatch for tile 0x{tile:04X}")

    assert all(output is not None for output in compact)
    return compact
    
def verifySymmetryLUT(outputs, compact):
    for tile, expected in enumerate(outputs):
        index, was_mirrored = symmetryIndex(tile)

        actual = compact[index]

        # Restore the original input's orientation.
        if was_mirrored:
            actual = mirrorTile(actual)

        assert actual == expected, (
            f"Reconstruction failed for tile 0x{tile:04X}: "
            f"expected 0x{expected:04X}, got 0x{actual:04X}"
        )

    print(f"All {len(outputs)} symmetry reconstruction checks passed.")
 
def main():
    args = parseArgs()
    outputs = generateLUT()

    if args.sym:
        stored_outputs = generateSymLUT(outputs)
        verifySymmetryLUT(outputs, stored_outputs)
    else:
        stored_outputs = outputs

    writeLUT(stored_outputs, args.output)

    loaded = readLUT(args.output, len(stored_outputs))
    assert loaded == stored_outputs

    print(f"Mode: {'symmetry' if args.sym else 'full'}")
    print(f"Entries: {len(stored_outputs)}")
    print(f"Bytes: {len(stored_outputs) * 2}")
    print(f"Written to: {args.output}")
    print("Binary round-trip check passed.")

if __name__ == "__main__":
    main()