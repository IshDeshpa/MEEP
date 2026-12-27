// One world tick. The world is cut into 2x2x2 tiles in two ways (phases), one cell apart.
// Each tile updates on its own, one pair of vertical 2x2 faces at a time, by looking up
// the face's four elements in the rule table (state/lut_gen.py).
//
// world.cpp prepends the LIFECYCLE_*, EXPLOSION and EXPLOSION_GROWTH_AGE constants.
//
// A tile is 8 cells, one byte each (age << 4 | element), in cell order
// (dx << 2) | (dy << 1) | dz. Here it is two words: .x has cells 0-3, .y 4-7.

struct Params {
  tiles: vec3u,       // Tile grid of this tick's phase.
  tile_count: u32,
  other_tiles: vec3u, // Tile grid of the other phase.
  phase: u32,
  face_phase: u32,
  orientation: u32,   // 0: X faces, 1: Z faces.
  age_step: u32,
  age_epoch: u32,
  tick: u32,
  row_width: u32,     // Threads per dispatch row.
  wake_all: u32,      // DIRTY only.
}

const AGE_ALL = 1u; // Any other nonzero age_step ages explosions only.

@group(0) @binding(0) var<storage, read_write> own: array<vec2u>;
@group(0) @binding(1) var<storage, read> other: array<vec2u>;
@group(0) @binding(2) var<storage, read> lut: array<vec2u>;
@group(0) @binding(3) var<uniform> params: Params;

fn hash(v: u32) -> u32 {
  var value = v;
  value ^= value >> 16u;
  value *= 0x7FEB352Du;
  value ^= value >> 15u;
  value *= 0x846CA68Bu;
  value ^= value >> 16u;
  return value;
}

// One 4-bit entry per element, 8 per word.
fn lifecycleNibble(table: vec2u, element: u32) -> u32 {
  return (select(table.x, table.y, element >= 8u) >> (4u * (element & 7u))) & 15u;
}

// Ages four cells and applies their lifecycles. Elements that never expire keep
// their age: nothing reads it.
fn ageWord(word: u32, random_key: u32) -> u32 {
  var result = 0u;
  for (var lane = 0u; lane < 4u; lane++) {
    let cell = (word >> (8u * lane)) & 0xFFu;
    let element = cell & 15u;
    let lifetime = lifecycleNibble(LIFECYCLE_LIFETIME, element);
    if (lifetime == 0u || (params.age_step != AGE_ALL && element != EXPLOSION)) {
      result |= cell << (8u * lane);
      continue;
    }

    let age = min((cell >> 4u) + 1u, 15u);
    // Thresholds out of 8: 1, 2, 4, 6, and 8 for always.
    let code = lifecycleNibble(LIFECYCLE_PROBABILITY, element);
    let threshold = select((0x06040201u >> (8u * (code & 3u))) & 0xFFu, 8u, code == 4u);
    let roll = hash(random_key ^ (0x9E3779B9u * (lane + 1u))) & 7u;

    let expired = age >= lifetime && roll < threshold;
    let next = select((age << 4u) | element, lifecycleNibble(LIFECYCLE_NEXT, element), expired);
    result |= next << (8u * lane);
  }
  return result;
}

fn explosionFading(word: u32) -> bool {
  for (var lane = 0u; lane < 4u; lane++) {
    let cell = (word >> (8u * lane)) & 0xFFu;
    if ((cell & 15u) == EXPLOSION && (cell >> 4u) >= EXPLOSION_GROWTH_AGE) { return true; }
  }
  return false;
}

// A face word holds bottom-left, bottom-right, top-left, top-right, from byte 0.
// Face position p (top-left first, as in lut_gen.py) is therefore byte p ^ 2.
fn faceIndex(face: u32) -> u32 {
  return ((face >> 4u) & 0xF000u) | ((face >> 16u) & 0x0F00u) |
         ((face << 4u) & 0x00F0u) | ((face >> 8u) & 0x000Fu);
}

fn faceTransition(face: u32, roll: u32) -> u32 {
  // 64-bit entry: two 28-bit outcomes, then a 2-bit odds code.
  let entry = lut[faceIndex(face)];
  let code = (entry.y >> 24u) & 3u;
  let threshold = (0x20100401u >> (8u * code)) & 0xFFu;
  let outcome = select(entry.x, (entry.x >> 28u) | (entry.y << 4u), roll >= threshold);

  var result = 0u;
  for (var p = 0u; p < 4u; p++) {
    let element = (outcome >> (12u - 4u * p)) & 15u;
    let origin = (outcome >> (16u + 3u * p)) & 7u; // 0-3: input cell; 4: age 0.
    let age = select(0u, (face >> (8u * ((origin & 3u) ^ 2u) + 4u)) & 15u, origin < 4u);
    result |= ((age << 4u) | element) << (8u * (p ^ 2u));
  }
  return result;
}

const LOW = 0x00FF00FFu;
const HIGH = 0xFF00FF00u;

// The tile's two faces for this tick's orientation. X faces are the two words already;
// Z faces are cells (1, 5, 3, 7) and (0, 4, 2, 6).
fn splitFaces(tile: vec2u) -> vec2u {
  if (params.orientation == 0u) { return tile; }
  return vec2u(((tile.x >> 8u) & LOW) | (tile.y & HIGH),
               (tile.x & LOW) | ((tile.y & LOW) << 8u));
}

fn joinFaces(faces: vec2u) -> vec2u {
  if (params.orientation == 0u) { return faces; }
  return vec2u((faces.y & LOW) | ((faces.x & LOW) << 8u),
               ((faces.y >> 8u) & LOW) | (faces.x & HIGH));
}

fn advance(input: vec2u, tile_id: u32) -> vec2u {
  let tile_hash = hash(tile_id);
  var tile = input;
  if (params.age_step != 0u) {
    let key = params.age_epoch ^ tile_hash;
    tile = vec2u(ageWord(tile.x, key), ageWord(tile.y, key ^ 0xA511E9B3u));
  }

  let key = params.tick ^ tile_hash;
  // Without an age limit on growth, a blast would never end. A roll of 63 is
  // always the normal outcome.
  let fading = explosionFading(tile.x) || explosionFading(tile.y);
  let roll_x = select(hash(key ^ 0xD1B54A35u) & 63u, 63u, fading);
  let roll_y = select(hash(key ^ 0x94D049BBu) & 63u, 63u, fading);
  let faces = splitFaces(tile);
  return joinFaces(vec2u(faceTransition(faces.x, roll_x), faceTransition(faces.y, roll_y)));
}

// First tick of a phase: collect the tile's cells from the other phase's tiles.
// Shell cells they don't cover keep this tile's old bytes.
fn gatherTile(tile_id: u32) -> vec2u {
  let row = tile_id / params.tiles.z;
  let t = vec3u(row / params.tiles.y, row % params.tiles.y, tile_id % params.tiles.z);
  // Phase 0 overlaps other tiles t - 1 and t per axis; phase 1 overlaps t and t + 1.
  let first = vec3i(t) + i32(params.phase) - 1;
  let size = vec3i(params.other_tiles);

  let old = own[tile_id];
  var tile = vec2u(0u);
  for (var c = 0u; c < 8u; c++) {
    let o = first + vec3i(vec3u(c >> 2u, (c >> 1u) & 1u, c & 1u));
    var word: u32;
    var shift: u32;
    if (all(o >= vec3i(0)) && all(o < size)) {
      let source = other[u32((o.x * size.y + o.y) * size.z + o.z)];
      word = select(source.x, source.y, c < 4u); // Cell 7 - c.
      shift = 8u * (3u - (c & 3u));
    } else {
      word = select(old.y, old.x, c < 4u);
      shift = 8u * (c & 3u);
    }
    let cell = ((word >> shift) & 0xFFu) << (8u * (c & 3u));
    if (c < 4u) { tile.x |= cell; } else { tile.y |= cell; }
  }
  return tile;
}

fn loadTile(tile_id: u32) -> vec2u {
  if (params.face_phase == 0u) { return gatherTile(tile_id); }
  return own[tile_id];
}

@compute @workgroup_size(256)
fn updateTile(@builtin(global_invocation_id) id: vec3u) {
  let tile_id = id.y * params.row_width + id.x;
  if (tile_id >= params.tile_count) { return; }

  let before = loadTile(tile_id);
  let after = advance(before, tile_id);
  // The first tick must write: own holds the previous visit's cells.
  if (params.face_phase == 0u || any(after != before)) { own[tile_id] = after; }
}
