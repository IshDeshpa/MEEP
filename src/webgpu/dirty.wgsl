// The tick for DIRTY worlds: skips tiles that an update could not change. Appended to
// tick.wgsl, whose results it must match exactly.
//
// changed_own and changed_other hold one bit per tile and phase: set if the tile's last
// visit changed it, or might change it later. A tile is awake if its own bit is set, or
// that of any tile of the other phase that shares cells with it.
//
// Every visit starts with resetAwake and findAwake, which list the 32-tile groups that
// have an awake tile. updateAwake then runs on those groups only, for both ticks.

struct Awake {
  groups: atomic<u32>,
  list: array<vec2u>, // Group index, awake tiles.
}

// world.cpp prepends AGING_ELEMENTS (one bit per element that expires).
const MAX_WORKGROUPS = 65535u; // Per dimension.

@group(1) @binding(0) var<storage, read_write> changed_own: array<atomic<u32>>;
@group(1) @binding(1) var<storage, read> changed_other: array<u32>;
@group(1) @binding(2) var<storage, read_write> awake: Awake;
@group(2) @binding(0) var<storage, read_write> dispatch: array<atomic<u32>, 3>;

@compute @workgroup_size(1)
fn resetAwake() {
  atomicStore(&awake.groups, 0u);
  atomicStore(&dispatch[0], 0u);
  atomicStore(&dispatch[1], 1u);
  atomicStore(&dispatch[2], 1u);
}

// Changed bits of 32 tiles of the other phase, from (row, z) on; tiles outside the grid
// are 0. row is the index of the row's first tile.
fn changedBits(row: i32, z: i32) -> u32 {
  let low = max(z, 0);
  let high = min(z + 32, i32(params.other_tiles.z));
  if (low >= high) { return 0u; }

  let first = u32(row + low);
  let shift = first & 31u;
  var bits = changed_other[first >> 5u] >> shift;
  let next = (first >> 5u) + 1u;
  if (shift != 0u && next < arrayLength(&changed_other)) {
    bits |= changed_other[next] << (32u - shift);
  }
  let count = u32(high - low);
  if (count < 32u) { bits &= (1u << count) - 1u; }
  return bits << u32(low - z);
}

// One thread per group of 32 tiles.
@compute @workgroup_size(256)
fn findAwake(@builtin(global_invocation_id) id: vec3u) {
  let group = id.y * params.row_width + id.x;
  let first_tile = group * 32u;
  if (first_tile >= params.tile_count) { return; }
  let count = min(32u, params.tile_count - first_tile);

  var bits = atomicLoad(&changed_own[group]);
  if (params.face_phase == 0u) { atomicStore(&changed_own[group], 0u); } // A new visit.
  if (params.wake_all != 0u) { bits = 0xFFFFFFFFu; }

  // The group can span several rows of tiles. A tile overlaps two others per axis.
  let size = vec3i(params.other_tiles);
  let back = 1 - i32(params.phase);
  for (var i = 0u; i < count && bits != 0xFFFFFFFFu;) {
    let tile = first_tile + i;
    let row = tile / params.tiles.z;
    let z = tile % params.tiles.z;
    let first = vec2i(vec2u(row / params.tiles.y, row % params.tiles.y)) - back;
    var row_bits = 0u;
    for (var n = 0; n < 4; n++) {
      let other_row = first + vec2i(n >> 1u, n & 1);
      if (any(other_row < vec2i(0)) || any(other_row >= size.xy)) { continue; }
      let row_start = (other_row.x * size.y + other_row.y) * size.z;
      row_bits |= changedBits(row_start, i32(z) - back) | changedBits(row_start, i32(z) - back + 1);
    }
    let length = params.tiles.z - z; // Tiles left in this row.
    if (length < 32u) { row_bits &= (1u << length) - 1u; }
    bits |= row_bits << i;
    i += length;
  }
  if (count < 32u) { bits &= (1u << count) - 1u; }
  if (bits == 0u) { return; }

  let slot = atomicAdd(&awake.groups, 1u);
  awake.list[slot] = vec2u(group, bits);
  let workgroup = slot / 8u; // 256 threads for 8 groups.
  atomicMax(&dispatch[0], min(workgroup + 1u, MAX_WORKGROUPS));
  atomicMax(&dispatch[1], workgroup / MAX_WORKGROUPS + 1u);
}

fn canExpire(word: u32) -> bool {
  for (var lane = 0u; lane < 4u; lane++) {
    if (((AGING_ELEMENTS >> ((word >> (8u * lane)) & 15u)) & 1u) != 0u) { return true; }
  }
  return false;
}

// Whether the face has two different outcomes to pick from.
fn isRandom(face: u32) -> bool {
  let entry = lut[faceIndex(face)];
  return (entry.x & 0xFFFFFFFu) != ((entry.x >> 28u) | ((entry.y & 0xFFFFFFu) << 4u));
}

// Whether an update that left the tile as it is could still change it later. Covers this
// tick's faces; the visit's other tick covers the rest.
fn isRestless(tile: vec2u) -> bool {
  if (canExpire(tile.x) || canExpire(tile.y)) { return true; }
  let faces = splitFaces(tile);
  return isRandom(faces.x) || isRandom(faces.y);
}

@compute @workgroup_size(256)
fn updateAwake(@builtin(global_invocation_id) id: vec3u) {
  let thread = id.y * (MAX_WORKGROUPS * 256u) + id.x;
  let slot = thread / 32u;
  if (slot >= atomicLoad(&awake.groups)) { return; }
  let group = awake.list[slot];
  let bit = 1u << (thread % 32u);
  if ((group.y & bit) == 0u) { return; }

  let tile_id = group.x * 32u + thread % 32u;
  let before = loadTile(tile_id);
  let after = advance(before, tile_id);
  if (params.face_phase == 0u || any(after != before)) { own[tile_id] = after; }
  if (any(after != before) || isRestless(after)) { atomicOr(&changed_own[group.x], bit); }
}
