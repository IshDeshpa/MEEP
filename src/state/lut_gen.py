# 1. define elem IDs and reaction rules
# 2. decode/encode four cell tiles
# 3. eval reactions for each tile
# 4. gen and export lut into c array
import sys
from enum import IntEnum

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

# helper to test reaction pairs
def printReaction(a, b):
    result_a = react(a, b)
    result_b = react(b, a)

    print(f"{a.name} + {b.name} -> "
          f"{result_a.name} + {result_b.name}")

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
    return candidates[0]  # choose the first one in case of a tie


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
                if g_original[k] in (Elem.AIR, Elem.STEAM, Elem.HOTAIR):
                    output[k] = emission

    if Elem.VOID in g_original:
        for k in range(4):
            if g_original[k] not in debug:
                output[k] = Elem.AIR

    return encodeTile(output)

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

def readLUT(filename):
    with open(filename, "rb") as file:
        data = file.read()

    if len(data) != 65536 * 2:
        raise ValueError("Expected a 131072-byte LUT file")

    return [
        int.from_bytes(data[i:i + 2], byteorder="little")
        for i in range(0, len(data), 2)
    ]


def main():
    # tile = 0x0031
    # elems = decodeTile(tile)

    # print("Before:")
    # printTile(tile)
    # print(f"Repacked: 0x{encodeTile(elems):04X}")

    # assert encodeTile(elems) == tile
    # assert react(Elem.WATER, Elem.LAVA) == Elem.AIR
    # assert react(Elem.LAVA, Elem.WATER) == Elem.EARTH

    # print(chooseEmission([Elem.EMITTER, Elem.WATER, Elem.WATER, Elem.AIR]))
    # print(chooseEmission([Elem.EMITTER, Elem.WATER, Elem.EARTH, Elem.AIR]))
    # print(chooseEmission([Elem.EMITTER, Elem.AIR, Elem.BLOCK, Elem.VOID]))
    # newTile = evalTile(tile)
    # print(f"Evaluated tile: 0x{newTile:04X}")
    # printTile(newTile)

    outputs = generateLUT()
    # print(f"Generated {len(outputs)} entries")
    # assert outputs[0x0031] == 0x0020

    filename = sys.argv[1] if len(sys.argv) > 1 else "la.bin"
    writeLUT(outputs, filename)

    loaded = readLUT(filename)
    assert loaded == outputs
    print("All LUT entries survived writing and reading.")

    i = 0x6510
    print("Input (tick 0): ")
    printTile(i)
    print("Intermediate (tick 1): ")
    printTile(loaded[i])
    j = loaded[i]
    print("Next Output (tick 2): ")
    printTile(loaded[j])

    elems = list(Elem)

    for i, a in enumerate(elems):
        for b in elems[i:]:
            printReaction(a, b)

    # 1. Water and lava fall: neither should react.
    tile = encodeTile([
        Elem.WATER, Elem.LAVA,
        Elem.AIR,   Elem.AIR,
    ])
    assert decodeTile(evalTile(tile)) == [
        Elem.AIR,   Elem.AIR,
        Elem.WATER, Elem.LAVA,
    ]

    # 2. Water and lava stay still on blocks: they should react.
    tile = encodeTile([
        Elem.WATER, Elem.LAVA,
        Elem.BLOCK, Elem.BLOCK,
    ])
    assert decodeTile(evalTile(tile)) == [
        Elem.STEAM, Elem.EARTH,
        Elem.BLOCK, Elem.BLOCK,
    ]

    # 3. Earth sinks through water.
    tile = encodeTile([
        Elem.EARTH, Elem.BLOCK,
        Elem.WATER, Elem.BLOCK,
    ])
    assert decodeTile(evalTile(tile)) == [
        Elem.WATER, Elem.BLOCK,
        Elem.EARTH, Elem.BLOCK,
    ]

    print("Movement and reaction checks passed.")

    tile = encodeTile([
    Elem.EMITTER, Elem.EXPLOSION,
    Elem.AIR,     Elem.VOID,
    ])

    assert decodeTile(evalTile(tile)) == [
        Elem.EMITTER, Elem.AIR,
        Elem.AIR,     Elem.VOID,
    ]

    print("Void overrides emission: PASS")


if __name__ == "__main__":
    main()