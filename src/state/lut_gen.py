# cell orientation
# 0 1
# 2 3

# 1. define elem IDs and reaction rules
# 2. decode/encode four cell tiles
# 3. eval reactions for each tile
# 4. gen and export lut into bin file
import sys
import argparse
import struct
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
    Elem.NATURE:  {"density": 3, "movable": True},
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
        Elem.EARTH: Elem.AIR, Elem.SAND: Elem.AIR, Elem.ACID: Elem.AIR,
        Elem.LAVA: Elem.STEAM, Elem.FIRE: Elem.STEAM,
        Elem.HOTAIR: Elem.STEAM
    },
    Elem.LAVA: {
        Elem.WATER: Elem.EARTH, Elem.ICE: Elem.EARTH,
        Elem.ACID: Elem.AIR
    },
    Elem.EARTH: {
        Elem.ACID: Elem.AIR,
        Elem.WATER: Elem.NATURE
    },
    Elem.NATURE: {
        Elem.ACID: Elem.AIR,
        Elem.FIRE: Elem.FIRE, Elem.LAVA: Elem.FIRE
    },
    Elem.STEAM: {
        Elem.ICE: Elem.WATER
    },
    Elem.FIRE: {
        Elem.WATER: Elem.AIR, Elem.ICE: Elem.AIR
    },
    Elem.ACID: {
        Elem.EXPLOSION: Elem.AIR, Elem.BOMB: Elem.AIR,
        # Used up by whatever it dissolves.
        Elem.WATER: Elem.AIR, Elem.EARTH: Elem.AIR,
        Elem.SAND: Elem.AIR, Elem.NATURE: Elem.AIR,
        Elem.ICE: Elem.AIR, Elem.LAVA: Elem.AIR,
        Elem.FIRE: Elem.AIR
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
# age rules
# -----------

RESET_AGE = -1

CELLS_PER_FACE = 4

# Origins 0–3 identify input cells; 4 means reset age.
RESET_ORIGIN_CODE = CELLS_PER_FACE
ORIGIN_BITS = RESET_ORIGIN_CODE.bit_length()  # 3 bits
ORIGIN_MASK = (1 << ORIGIN_BITS) - 1

ELEMENT_ID_BITS = 4
FACE_ELEMENT_BITS = CELLS_PER_FACE * ELEMENT_ID_BITS
FACE_ELEMENT_MASK = (1 << FACE_ELEMENT_BITS) - 1

# Cell lifecycles (lifetimes) live only in LIFECYCLE_RULES in state/lifecycle.hpp.

# -----------
# probability 
# -----------

# these are chances for choosing A while the remaining prob would choose B
PROBABILITY_BITS = 2

# Thresholds out of 64: 1.6%, 6.25%, 25%, 50%. Mirrored in faceTransition() in tick.wgsl.
PROBABILITY_SCALE = 64
PROBABILITY_THRESHOLDS = (1, 4, 16, 32)

assert len(PROBABILITY_THRESHOLDS) == (1 << PROBABILITY_BITS)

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


# (top, bottom) pairs that only sink in the alternative outcome (PROBABILITY builds).
SLOW_SINKING_PAIRS = {(Elem.EARTH, Elem.SAND), (Elem.SAND, Elem.HOTAIR)}

# Solids rest on each other whatever their density, except for SLOW_SINKING_PAIRS.
SOLIDS = (Elem.EARTH, Elem.NATURE, Elem.ICE, Elem.SAND, Elem.BOMB)

def canSink(top, bottom):
    if top in SOLIDS and bottom in SOLIDS and (top, bottom) not in SLOW_SINKING_PAIRS:
        return False

    top_p = properties.get(top, reserved_properties)
    bot_p = properties.get(bottom, reserved_properties)
    return top_p["movable"] and bot_p["movable"] and top_p["density"] > bot_p["density"]

def applyGravity(elems, origins=None, moved=None, slow_sinking=True):
    outputs = elems.copy()
    moved = [False] * len(elems) if moved is None else moved.copy()

    for top, bottom in ((0, 2), (1, 3)):
        if moved[top] or moved[bottom]:
            continue

        # Explosion movement is handled by explosionScatter().
        if Elem.EXPLOSION in (outputs[top], outputs[bottom]):
            continue

        if not slow_sinking and (outputs[top], outputs[bottom]) in SLOW_SINKING_PAIRS:
            continue

        # Keep the existing FIRE/AIR restriction.
        if (
            (outputs[top] == Elem.AIR and outputs[bottom] == Elem.FIRE)
            or
            (outputs[top] == Elem.FIRE and outputs[bottom] == Elem.AIR)
        ):
            continue

        if canSink(outputs[top], outputs[bottom]):
            outputs[top], outputs[bottom] = (
                outputs[bottom], outputs[top]
            )

            if origins is not None:
                origins[top], origins[bottom] = (
                    origins[bottom], origins[top]
                )

            moved[top] = True
            moved[bottom] = True

    return outputs, moved

# Gravity for SLOW_SINKING_PAIRS alone, for the outcome without other movement.
def slowSink(elems, moved, origins=None):
    outputs = elems.copy()
    has_moved = moved.copy()

    for top, bottom in ((0, 2), (1, 3)):
        if has_moved[top] or has_moved[bottom]:
            continue
        if (outputs[top], outputs[bottom]) not in SLOW_SINKING_PAIRS:
            continue

        outputs[top], outputs[bottom] = outputs[bottom], outputs[top]
        if origins is not None:
            origins[top], origins[bottom] = origins[bottom], origins[top]

        has_moved[top] = True
        has_moved[bottom] = True

    return outputs, has_moved

# Hot air carries the sand below it upward.
def hotAirLift(elems, moved, origins=None):
    outputs = elems.copy()
    has_moved = moved.copy()

    for top, bottom in ((0, 2), (1, 3)):
        if has_moved[top] or has_moved[bottom]:
            continue
        if (outputs[top], outputs[bottom]) != (Elem.HOTAIR, Elem.SAND):
            continue

        outputs[top], outputs[bottom] = outputs[bottom], outputs[top]
        if origins is not None:
            origins[top], origins[bottom] = origins[bottom], origins[top]

        has_moved[top] = True
        has_moved[bottom] = True

    return outputs, has_moved

def diagonalFlow(elems, moved, origins=None, slow_sinking=True):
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
        if not slow_sinking and (outputs[source], outputs[diagonal]) in SLOW_SINKING_PAIRS:
            continue
        # no diagonal space
        if outputs[source] in liquids:
            if outputs[diagonal] not in (
                Elem.AIR, Elem.HOTAIR, Elem.STEAM
            ):
                continue
        elif outputs[diagonal] != Elem.AIR:
            continue

        outputs[source], outputs[diagonal] = (
            outputs[diagonal], outputs[source]
        )

        if origins is not None:
            origins[source], origins[diagonal] = (origins[diagonal], origins[source])   

        hasMoved[source] = True
        hasMoved[diagonal] = True

    return outputs, hasMoved

def horizontalFlow(elems, moved, origins=None):
    outputs = elems.copy()
    moved = moved.copy()

    gases = (Elem.HOTAIR, Elem.STEAM)

    for left, right in ((0, 1), (2, 3)):
        if moved[left] or moved[right]:
            continue

        gas_on_left = (
            outputs[left] in gases
            and outputs[right] == Elem.AIR
        )

        gas_on_right = (
            outputs[right] in gases
            and outputs[left] == Elem.AIR
        )

        if not (gas_on_left or gas_on_right):
            continue

        outputs[left], outputs[right] = (
            outputs[right], outputs[left]
        )

        # Age follows the moved cells.
        if origins is not None:
            origins[left], origins[right] = (
                origins[right], origins[left]
            )

        moved[left] = True
        moved[right] = True

    return outputs, moved

def liquidSpread(elems, moved, origins=None):
    outputs = elems.copy()
    has_moved = moved.copy()
    liquids = (Elem.WATER, Elem.ACID)

    for left, right in ((0, 1), (2, 3)):
        if has_moved[left] or has_moved[right]:
            continue

        if (
            outputs[left] in liquids
            and outputs[right] == Elem.AIR
        ):
            source, destination = left, right
        elif (
            outputs[right] in liquids
            and outputs[left] == Elem.AIR
        ):
            source, destination = right, left
        else:
            continue

        # If the cell below is visible, prioritize falling.
        if source < 2:
            support = properties.get(
                outputs[source + 2], reserved_properties
            )

            if (
                support["movable"]
                and properties[outputs[source]]["density"] > support["density"]
            ):
                continue

        outputs[source], outputs[destination] = (
            outputs[destination], outputs[source]
        )

        if origins is not None:
            origins[source], origins[destination] = (
                origins[destination], origins[source]
            )

        has_moved[source] = True
        has_moved[destination] = True

    return outputs, has_moved

def fireRise(elems, moved, origins=None):
    outputs = elems.copy()
    has_moved = moved.copy()

        # Try diagonally upward, then straight upward.
    for top, bottom in ((1, 2), (0, 3), (0, 2), (1, 3),):
        if has_moved[top] or has_moved[bottom]:
            continue

        if outputs[bottom] != Elem.FIRE:
            continue

        if outputs[top] not in (Elem.AIR, Elem.HOTAIR):
            continue

                # Prevent diagonal movement across two blocked corners.
        if (top ^ bottom) == 3:
            passable = (Elem.AIR, Elem.HOTAIR, Elem.FIRE)
            if (outputs[bottom ^ 1] not in passable
                and outputs[bottom ^ 2] not in passable):
                continue

        outputs[top], outputs[bottom] = (
            outputs[bottom], outputs[top]
        )

        # Preserve the age of both swapped cells.
        if origins is not None:
            origins[top], origins[bottom] = (
                origins[bottom], origins[top]
            )

        has_moved[top] = True
        has_moved[bottom] = True

    return outputs, has_moved

def explosionScatter(elems, moved, origins=None):
    outputs = elems.copy()
    has_moved = moved.copy()

    passable = (
        Elem.AIR,
        Elem.HOTAIR,
        Elem.STEAM,
    )

    # Diagonal first, horizontal next, vertical fallback.
    pairs = (
        (0, 3), (1, 2),
        (0, 1), (2, 3),
        (0, 2), (1, 3),
    )

    for a, b in pairs:
        if has_moved[a] or has_moved[b]:
            continue

        if (
            outputs[a] == Elem.EXPLOSION
            and outputs[b] in passable
        ):
            source, destination = a, b

        elif (
            outputs[b] == Elem.EXPLOSION
            and outputs[a] in passable
        ):
            source, destination = b, a

        else:
            continue

        # Avoid moving diagonally across two blocked side cells.
        if (source ^ destination) == 3:
            if (
                outputs[source ^ 1] not in passable
                and outputs[source ^ 2] not in passable
            ):
                continue

        outputs[source], outputs[destination] = (
            outputs[destination], outputs[source]
        )

        if origins is not None:
            origins[source], origins[destination] = (
                origins[destination], origins[source]
            )

        has_moved[source] = True
        has_moved[destination] = True

    return outputs, has_moved

# What an explosion can replace. Solids block it, and so does the fire it leaves behind.
BLASTABLE = (Elem.AIR, Elem.HOTAIR, Elem.STEAM, Elem.WATER, Elem.ACID, Elem.SAND, Elem.NATURE)

# Explosion replaces its soft neighbours. Each new cell copies the age of the explosion
# beside it, or else above or below it, so a blast shares one clock and two blasts
# share the space between them. Bombs react instead, starting a blast of their own.
def explosionGrow(elems, moved, origins=None):
    outputs = elems.copy()
    has_moved = moved.copy()

    for i in range(len(elems)):
        if has_moved[i] or elems[i] not in BLASTABLE:
            continue

        for source in (i ^ 1, i ^ 2):
            if elems[source] != Elem.EXPLOSION:
                continue

            outputs[i] = Elem.EXPLOSION
            has_moved[i] = True
            if origins is not None:
                origins[i] = origins[source]
            break

    return outputs, has_moved

# A falling grain, or sand in hot air, occasionally shifts sideways.
def solidFlutter(elems, moved, origins=None):
    outputs = elems.copy()
    has_moved = moved.copy()

    granular = (Elem.SAND, Elem.EARTH)
    gases = (Elem.AIR, Elem.HOTAIR, Elem.STEAM)

    for source, destination in ((2, 3), (3, 2)):
        if has_moved[source] or has_moved[destination]:
            continue
        if (outputs[source], outputs[destination]) != (Elem.SAND, Elem.HOTAIR):
            continue

        outputs[source], outputs[destination] = outputs[destination], outputs[source]
        if origins is not None:
            origins[source], origins[destination] = origins[destination], origins[source]

        has_moved[source] = True
        has_moved[destination] = True

    for source, destination, below in ((0, 1, 2), (1, 0, 3)):
        if has_moved[source] or has_moved[destination]:
            continue

        if (
            outputs[source] not in granular
            or outputs[destination] not in gases
        ):
            continue

        # Only while falling.
        if not canSink(outputs[source], outputs[below]):
            continue

        outputs[source], outputs[destination] = (
            outputs[destination], outputs[source]
        )

        if origins is not None:
            origins[source], origins[destination] = (
                origins[destination], origins[source]
            )

        has_moved[source] = True
        has_moved[destination] = True

    return outputs, has_moved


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

# Contact reactions that set nature on fire. PROBABILITY builds skip them in the
# alternative outcome, so each contact ignites about 94% of the time.
IGNITION_PAIRS = {
    frozenset((Elem.NATURE, Elem.LAVA)),
    frozenset((Elem.NATURE, Elem.FIRE)),
}

# Reactions that run before movement and before all other reactions, so neither
# gravity nor AIR + FIRE/LAVA can pre-empt them.
CONTACT_REACTION_PAIRS = IGNITION_PAIRS | {
    frozenset((Elem.ACID, Elem.LAVA)),
    frozenset((Elem.BOMB, Elem.FIRE)),
    frozenset((Elem.BOMB, Elem.LAVA)),
    frozenset((Elem.BOMB, Elem.EXPLOSION)),
}

# Reactions that only happen in the rare (1/64) outcome.
SLOW_REACTION_PAIRS = {
    frozenset((Elem.WATER, Elem.EARTH)),
    frozenset((Elem.ACID, Elem.EARTH)),
    frozenset((Elem.ACID, Elem.NATURE)),
    frozenset((Elem.ACID, Elem.ICE)),
}

# Acid and lava use each other up one for one. Lava and fire survive igniting
# nature, so one cell can ignite every neighbour, even while acid consumes it.
def contactReactions(elems, moved, origins=None, ignition=True):
    outputs = elems.copy()
    has_moved = moved.copy()

    for i in range(len(elems)):
        if has_moved[i]:
            continue

        for j in neighbours[i]:
            pair = frozenset((elems[i], elems[j]))
            if pair not in CONTACT_REACTION_PAIRS or (not ignition and pair in IGNITION_PAIRS):
                continue

            result_i = react(elems[i], elems[j])
            result_j = react(elems[j], elems[i])
            if result_i == elems[i]:
                continue

            changed = [(i, result_i)]
            if result_j != elems[j]:
                if has_moved[j]:
                    continue  # Already used up by another cell.
                changed.append((j, result_j))

            for k, result in changed:
                outputs[k] = result
                has_moved[k] = True  # Done for this pass.
                if origins is not None:
                    origins[k] = RESET_AGE
            break

    return outputs, has_moved


def evalTile(tile, with_age=False, drift=False, movement=True, flame_tips=False, flame_rise=False, explosion_growth=False, slow_reactions=True, slow_sinking=True, solid_flutter=False, ignition=True, hot_air_lift=False):
    original = decodeTile(tile)

    origins = list(range(len(original)))
    current = original.copy()
    moved = [False] * len(original)

    current, moved = contactReactions(current, moved, origins, ignition)

    if explosion_growth:
        # Explosions that touch move into open space; a lone one only grows.
        if current.count(Elem.EXPLOSION) > 1:
            current, moved = explosionScatter(current, moved, origins)
        current, moved = explosionGrow(current, moved, origins)

    if drift:
        current, moved = horizontalFlow(current, moved, origins)

    if hot_air_lift:
        current, moved = hotAirLift(current, moved, origins)

    if movement:
        current, moved = applyGravity(current, origins, moved, slow_sinking)
        current, moved = diagonalFlow(current, moved, origins, slow_sinking)
        current, moved = liquidSpread(current, moved, origins)
    elif slow_sinking:
        current, moved = slowSink(current, moved, origins)

    if solid_flutter:
        current, moved = solidFlutter(current, moved, origins)

    if flame_rise:
        current, moved = fireRise(current, moved, origins)

    g_original = current

    output = g_original.copy()
    used = moved.copy()

    fuel_present = Elem.NATURE in g_original

    # Reactions: moved cells cannot participate.
    for i in range(len(output)):
        if used[i]:
            continue

        for j in neighbours[i]:
            if used[j]:
                continue

            # Skip the entire reaction, preserving both cells and ages.
            pair = frozenset((g_original[i], g_original[j]))
            if (
                (not slow_reactions and pair in SLOW_REACTION_PAIRS)
                or (not ignition and pair in IGNITION_PAIRS)
            ):
                continue

            result_i = react(g_original[i], g_original[j])
            result_j = react(g_original[j], g_original[i])

            if flame_tips and fuel_present:
            # Only create a tip directly ABOVE an existing flame.
                if i < 2 and j == i + 2:
                    if (
                        g_original[i] in (Elem.AIR, Elem.HOTAIR)
                        and g_original[j] == Elem.FIRE
                    ):
                        result_i = Elem.FIRE

                elif j < 2 and i == j + 2:
                    if (
                        g_original[j] in (Elem.AIR, Elem.HOTAIR)
                        and g_original[i] == Elem.FIRE
                    ):
                        result_j = Elem.FIRE

            changed_i = result_i != g_original[i]
            changed_j = result_j != g_original[j]

            if changed_i or changed_j:
                output[i] = result_i
                output[j] = result_j

                # Only cells that become new elements reset age.
                if changed_i:
                    origins[i] = RESET_AGE
                if changed_j:
                    origins[j] = RESET_AGE

                used[i] = True
                used[j] = True
                break

    # Newly emitted cells start at age zero.
    if Elem.EMITTER in g_original:
        emission = chooseEmission(g_original)

        if emission is not None:
            for k in range(len(output)):
                if g_original[k] == Elem.AIR:
                    output[k] = emission
                    origins[k] = RESET_AGE

    # Void takes precedence over reactions and emission.
    if Elem.VOID in g_original:
        for k in range(len(output)):
            if g_original[k] not in debug:
                if output[k] != Elem.AIR:
                    origins[k] = RESET_AGE

                output[k] = Elem.AIR

    encoded = encodeTile(output)

    if with_age:
        return encoded, origins

    # Existing generators still receive the same integer format.
    return encoded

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
# age stuff, anything to do with 'origins' has to do with age 
# -----------

def packOrigins(origins):
    packed = 0

    for position, origin in enumerate(origins):
        code = RESET_ORIGIN_CODE if origin == RESET_AGE else origin

        if not 0 <= code <= RESET_ORIGIN_CODE:
            raise ValueError(f"Invalid origin: {origin}")

        packed |= code << (position * ORIGIN_BITS)

    return packed


def unpackOrigins(packed):
    origins = []

    for position in range(CELLS_PER_FACE):
        code = (packed >> (position * ORIGIN_BITS)) & ORIGIN_MASK

        if code > RESET_ORIGIN_CODE:
            raise ValueError(f"Invalid origin code: {code}")

        origins.append(
            RESET_AGE if code == RESET_ORIGIN_CODE else code
        )

    return origins

def packAgeEntry(output, origins): 
    return output | (packOrigins(origins) << FACE_ELEMENT_BITS)

def unpackAgeEntry(entry):
    output = entry & FACE_ELEMENT_MASK
    origins = unpackOrigins(entry >> FACE_ELEMENT_BITS)

    return output, origins

MIRROR_POSITIONS = (1, 0, 3, 2)


def mirrorAgeEntry(entry):
    output, origins = unpackAgeEntry(entry)

    mirrored_origins = []

    for position in MIRROR_POSITIONS:
        origin = origins[position]

        if origin == RESET_AGE:
            mirrored_origins.append(RESET_AGE)
        else:
            mirrored_origins.append(MIRROR_POSITIONS[origin])

    return packAgeEntry(
        mirrorTile(output),
        mirrored_origins,
    )


# -----------
# stuff for creating the file and helpers for testing
# -----------

# helper to test reaction pairs
def printReaction(a, b):
    result_a = react(a, b)
    result_b = react(b, a)

    print(f"{a.name} + {b.name} -> "
          f"{result_a.name} + {result_b.name}")

def chooseOutcome(probability_code, roll):
    if not 0 <= probability_code < len(PROBABILITY_THRESHOLDS):
        raise ValueError("Invalid probability code")

    if not 0 <= roll < PROBABILITY_SCALE:
        raise ValueError(f"Roll must be from 0 through {PROBABILITY_SCALE - 1}")

    threshold = PROBABILITY_THRESHOLDS[probability_code]

    return 0 if roll < threshold else 1

def printTile(tile):
    elems = decodeTile(tile)
    print(f"{int(elems[0])} {int(elems[1])}")
    print(f"{int(elems[2])} {int(elems[3])}")

def generateLUT(with_age=False):
    outputs = []

    for tile in range(0x10000):
        if with_age:
            output, origins = evalTile(tile, with_age=True)
            outputs.append(packAgeEntry(output, origins))
        else:
            outputs.append(evalTile(tile))

    return outputs

def writeLUT(outputs, filename, entry_bytes=2):
    with open(filename, "wb") as file:
        for output in outputs:
            file.write(output.to_bytes(entry_bytes, byteorder="little"))


def readLUT(filename, expected_entries, entry_bytes=2):
    with open(filename, "rb") as file:
        data = file.read()

    expected_bytes = expected_entries * entry_bytes

    if len(data) != expected_bytes:
        raise ValueError(
            f"Expected {expected_bytes} bytes, got {len(data)}"
        )

    return [
        int.from_bytes(data[i:i + entry_bytes], byteorder="little")
        for i in range(0, len(data), entry_bytes)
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


def generateSymLUT(outputs, with_age=False):
    mirror_entry = mirrorAgeEntry if with_age else mirrorTile
    compact = [None] * SYMMETRY_ENTRY_COUNT

    for tile, output in enumerate(outputs):
        index, was_mirrored = symmetryIndex(tile)
        if was_mirrored:
            output = mirror_entry(output)
        if compact[index] is None:
            compact[index] = output
        elif compact[index] != output:
            raise ValueError (f"Symmetry mismatch for tile 0x{tile:04X}")

    assert all(output is not None for output in compact)
    return compact
    
def verifySymmetryLUT(outputs, compact, with_age=False):
    mirror_entry = mirrorAgeEntry if with_age else mirrorTile
    for tile, expected in enumerate(outputs):
        index, was_mirrored = symmetryIndex(tile)

        actual = compact[index]

        # Restore the original input's orientation.
        if was_mirrored:
            actual = mirror_entry(actual)

        assert actual == expected, (
            f"Reconstruction failed for tile 0x{tile:04X}: "
            f"expected 0x{expected:04X}, got 0x{actual:04X}"
        )

    print(f"All {len(outputs)} symmetry reconstruction checks passed.")

# -----------
# probababababability
# -----------

def generateProbabilityLUT(with_age=False):
    entries = []

    for tile in range(0x10000):
        normal = evalTile(
            tile,
            with_age=with_age,
            movement=True,
            flame_tips=False,
            flame_rise=False,
            explosion_growth=False,
            slow_reactions=False,
            slow_sinking=False,
            hot_air_lift=True,
        )

        alternative = evalTile(
            tile,
            with_age=with_age,
            movement=False,
            drift=True,
            flame_tips=True,
            flame_rise=True,
            explosion_growth=with_age,  # Without AGE a blast would never end.
            slow_reactions=True,
            slow_sinking=True,
            solid_flutter=True,
            ignition=False,
        )

        if with_age:
            normal = packAgeEntry(*normal)
            alternative = packAgeEntry(*alternative)

        elems = decodeTile(tile)
        present = set(elems)
        columns = {(elems[0], elems[2]), (elems[1], elems[3])}

        if Elem.EXPLOSION in present:
            code = 0b10  # 25% alternative.
        elif (
            any(pair <= present for pair in SLOW_REACTION_PAIRS)
            or (Elem.EARTH, Elem.SAND) in columns
        ):
            code = 0b00  # 1.6% alternative.
        elif any(pair <= present for pair in IGNITION_PAIRS):
            code = 0b01  # 6.25% alternative.
        elif {Elem.SAND, Elem.HOTAIR} <= present:
            code = 0b10  # 25% alternative.
        elif present & {Elem.FIRE, Elem.SAND, Elem.EARTH}:
            code = 0b01  # 6.25% alternative.
        else:
            code = 0b10  # 25% alternative.

        entries.append((alternative, normal, code))

    return entries

def generateSymProbabilityLUT(entries, with_age=False):
    mirror_entry = mirrorAgeEntry if with_age else mirrorTile
    compact = [None] * SYMMETRY_ENTRY_COUNT

    for tile, (normal, drifted, code) in enumerate(entries):
        index, was_mirrored = symmetryIndex(tile)

        if was_mirrored:
            normal = mirror_entry(normal)
            drifted = mirror_entry(drifted)

        entry = (normal, drifted, code)

        if compact[index] is None:
            compact[index] = entry
        elif compact[index] != entry:
            raise ValueError(
                f"Probability symmetry mismatch: 0x{tile:04X}"
            )

    assert all(entry is not None for entry in compact)

    # Reconstruct each original entry.
    for tile, expected in enumerate(entries):
        index, was_mirrored = symmetryIndex(tile)
        normal, drifted, code = compact[index]

        if was_mirrored:
            normal = mirror_entry(normal)
            drifted = mirror_entry(drifted)

        assert (normal, drifted, code) == expected, (
            f"Probability reconstruction failed: 0x{tile:04X}"
        )

    print("All probability symmetry reconstruction checks passed.")
    return compact

def probabilityOutcomeBits(with_age=False):
    if with_age:
        return FACE_ELEMENT_BITS + CELLS_PER_FACE * ORIGIN_BITS

    return FACE_ELEMENT_BITS


def packProbabilityEntry(normal, drifted, code, with_age=False):
    outcome_bits = probabilityOutcomeBits(with_age)
    outcome_limit = 1 << outcome_bits

    if not 0 <= normal < outcome_limit:
        raise ValueError("Normal outcome does not fit")

    if not 0 <= drifted < outcome_limit:
        raise ValueError("Drift outcome does not fit")

    if not 0 <= code < (1 << PROBABILITY_BITS):
        raise ValueError("Invalid probability code")

    return (
        normal
        | (drifted << outcome_bits)
        | (code << (2 * outcome_bits))
    )


def unpackProbabilityEntry(entry, with_age=False):
    outcome_bits = probabilityOutcomeBits(with_age)
    outcome_mask = (1 << outcome_bits) - 1
    code_mask = (1 << PROBABILITY_BITS) - 1

    normal = entry & outcome_mask
    drifted = (entry >> outcome_bits) & outcome_mask
    code = (entry >> (2 * outcome_bits)) & code_mask

    return normal, drifted, code


PROBABILITY_ENTRY_BYTES = 8

# Magic, version, flags, entry bytes, probability scale,
# entry count, and four probability thresholds.
PROBABILITY_HEADER = struct.Struct("<4sBBBBI4B")


def probabilityHeader(entry_count, with_age=False, symmetry=False):
    flags = int(with_age) | (int(symmetry) << 1)

    return PROBABILITY_HEADER.pack(
        b"MPRB",
        1,
        flags,
        PROBABILITY_ENTRY_BYTES,
        PROBABILITY_SCALE,
        entry_count,
        *PROBABILITY_THRESHOLDS,
    )


def writeProbabilityLUT(
    entries, filename, with_age=False, symmetry=False
):
    header = probabilityHeader(
        len(entries), with_age, symmetry
    )

    with open(filename, "wb") as file:
        file.write(header)

        for normal, drifted, code in entries:
            packed = packProbabilityEntry(
                normal, drifted, code, with_age=with_age
            )

            file.write(packed.to_bytes(
                PROBABILITY_ENTRY_BYTES,
                byteorder="little",
            ))


def readProbabilityLUT(
    filename, expected_entries, with_age=False, symmetry=False
):
    with open(filename, "rb") as file:
        data = file.read()

    expected_header = probabilityHeader(
        expected_entries, with_age, symmetry
    )

    expected_bytes = (
        PROBABILITY_HEADER.size
        + expected_entries * PROBABILITY_ENTRY_BYTES
    )

    if len(data) != expected_bytes:
        raise ValueError(
            f"Expected {expected_bytes} bytes, got {len(data)}"
        )

    if data[:PROBABILITY_HEADER.size] != expected_header:
        raise ValueError("Probability LUT header mismatch")

    return [
        unpackProbabilityEntry(
            int.from_bytes(
                data[i:i + PROBABILITY_ENTRY_BYTES],
                byteorder="little",
            ),
            with_age=with_age,
        )
        for i in range(
            PROBABILITY_HEADER.size,
            len(data),
            PROBABILITY_ENTRY_BYTES,
        )
    ]

def main():
    args = parseArgs()

    if args.prob:
        outputs = generateProbabilityLUT(with_age=args.age)

        if args.sym:
            stored_outputs = generateSymProbabilityLUT(
                outputs, with_age=args.age
            )
        else:
            stored_outputs = outputs

        writeProbabilityLUT(
            stored_outputs,
            args.output,
            with_age=args.age,
            symmetry=args.sym,
        )

        loaded = readProbabilityLUT(
            args.output,
            len(stored_outputs),
            with_age=args.age,
            symmetry=args.sym,
        )

        total_bytes = (
            PROBABILITY_HEADER.size
            + len(stored_outputs) * PROBABILITY_ENTRY_BYTES
        )

    else:
        # Preserve the existing deterministic formats.
        outputs = generateLUT(with_age=args.age)

        if args.sym:
            stored_outputs = generateSymLUT(
                outputs, with_age=args.age
            )
            verifySymmetryLUT(
                outputs, stored_outputs, with_age=args.age
            )
        else:
            stored_outputs = outputs

        entry_bytes = 4 if args.age else 2

        writeLUT(stored_outputs, args.output, entry_bytes)

        loaded = readLUT(
            args.output, len(stored_outputs), entry_bytes
        )

        total_bytes = len(stored_outputs) * entry_bytes

    assert loaded == stored_outputs

    print(f"Mode: {'symmetry' if args.sym else 'full'}")
    print(f"Age metadata: {args.age}")
    print(f"Probability: {args.prob}")
    print(f"Entries: {len(stored_outputs)}")
    print(f"Bytes: {total_bytes}")
    print(f"Written to: {args.output}")
    print("Binary round-trip check passed.")

if __name__ == "__main__":
    main()