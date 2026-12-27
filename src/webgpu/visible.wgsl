// Lists the cells to draw, in three passes:
//   findVisible      one thread per tile appends its exposed cells to two lists
//   prepareDraws     turns the counts into draw arguments and bucket offsets
//   sortTransparent  moves the transparent cells into back-to-front order
//
// renderer.cpp prepends view.wgsl, WORKGROUP_SIZE, BUCKETS, and OPAQUE_ELEMENTS (one
// bit per element with full alpha).

struct Counts {
  opaque_cells: atomic<u32>, // Found, even if they did not fit.
  transparent_cells: atomic<u32>,
  buckets: array<atomic<u32>, BUCKETS>,
}

struct Draws {
  opaque_cells: vec4u, // Vertices, instances, first vertex, first instance.
  transparent_cells: vec4u,
  sort: vec3u,         // Workgroups for sortTransparent.
}

const AIR = 0u;

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> tiles: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> opaque_cells: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> unsorted_cells: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> counts: Counts;
@group(0) @binding(5) var<storage, read_write> draws: Draws;
@group(0) @binding(6) var<storage, read_write> sorted_cells: array<vec2u>;

fn isOpaque(element: u32) -> bool {
  return ((OPAQUE_ELEMENTS >> element) & 1u) != 0u;
}

fn tileElement(tile: vec2u, c: u32) -> u32 {
  return (select(tile.y, tile.x, c < 4u) >> (8u * (c & 3u))) & 15u;
}

// Element at p, which must be in the visible world. tile holds the cells of tile t.
fn elementAt(p: vec3i, t: vec3u, tile: vec2u) -> u32 {
  let q = vec3u(p + 1 - i32(view.phase));
  let c = ((q.x & 1u) << 2u) | ((q.y & 1u) << 1u) | (q.z & 1u);
  let other = q >> vec3u(1u);
  if (all(other == t)) { return tileElement(tile, c); }
  return tileElement(tiles[(other.x * view.tiles.y + other.y) * view.tiles.z + other.z], c);
}

fn isVisible(p: vec3i) -> bool {
  return all(p >= vec3i(0)) && all(p < vec3i(view.size));
}

const DIRECTIONS = array<vec3i, 6>(
  vec3i(1, 0, 0), vec3i(-1, 0, 0), vec3i(0, 1, 0),
  vec3i(0, -1, 0), vec3i(0, 0, 1), vec3i(0, 0, -1));
const Y_MINUS = 3u;

fn exposedFaces(p: vec3i, element: u32, t: vec3u, tile: vec2u) -> u32 {
  var faces = 0u;
  for (var d = 0u; d < 6u; d++) {
    let neighbor = p + DIRECTIONS[d];
    var exposed: bool;
    if (isVisible(neighbor)) {
      let other = elementAt(neighbor, t, tile);
      exposed = other != element && !isOpaque(other);
    } else {
      exposed = d != Y_MINUS; // The drawn floor hides bottom faces.
    }
    faces |= u32(exposed) << d;
  }
  return faces;
}

// Farthest first. The key is the number of cell steps from the camera's cell: a line
// of sight only steps away from it, so a cell in front of another always has fewer
// steps, and cells with equal steps never cover each other.
fn bucketOf(p: vec3i) -> u32 {
  let d = abs(p - view.camera_cell);
  return BUCKETS - 1u - min(u32(d.x + d.y + d.z), BUCKETS - 1u);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn findVisible(@builtin(global_invocation_id) id: vec3u) {
  let tile_id = id.y * view.row_width + id.x;
  if (tile_id >= view.tiles.x * view.tiles.y * view.tiles.z) { return; }
  let tile = tiles[tile_id];
  if (((tile.x | tile.y) & 0x0F0F0F0Fu) == AIR) { return; }

  let row = tile_id / view.tiles.z;
  let t = vec3u(row / view.tiles.y, row % view.tiles.y, tile_id % view.tiles.z);
  let origin = vec3i(2u * t) + i32(view.phase) - 1;

  var cells: array<vec2u, 8>;
  var opaque_mask = 0u;
  var transparent_mask = 0u;
  for (var c = 0u; c < 8u; c++) {
    let element = tileElement(tile, c);
    let p = origin + vec3i(vec3u(c >> 2u, (c >> 1u) & 1u, c & 1u));
    if (element == AIR || !isVisible(p) ||
        any(abs(vec2f(p.xz) - view.player) > vec2f(view.render_distance))) { continue; }

    let faces = exposedFaces(p, element, t, tile);
    if (faces == 0u) { continue; }
    cells[c] = packCell(p, element, faces);
    if (isOpaque(element)) { opaque_mask |= 1u << c; } else { transparent_mask |= 1u << c; }
  }

  if (opaque_mask != 0u) {
    var i = atomicAdd(&counts.opaque_cells, countOneBits(opaque_mask));
    for (var c = 0u; c < 8u; c++) {
      if ((opaque_mask & (1u << c)) == 0u) { continue; }
      if (i < view.opaque_capacity) { opaque_cells[i] = cells[c]; }
      i++;
    }
  }
  if (transparent_mask != 0u) {
    var i = atomicAdd(&counts.transparent_cells, countOneBits(transparent_mask));
    for (var c = 0u; c < 8u; c++) {
      if ((transparent_mask & (1u << c)) == 0u) { continue; }
      if (i < view.transparent_capacity) {
        unsorted_cells[i] = cells[c];
        atomicAdd(&counts.buckets[bucketOf(cellPosition(cells[c]))], 1u);
      }
      i++;
    }
  }
}

const LANES = 256u;
var<workgroup> lane_totals: array<u32, LANES>;

// A single workgroup. Each lane covers an equal run of buckets, and replaces each
// bucket's count with the number of cells in the buckets before it.
@compute @workgroup_size(LANES)
fn prepareDraws(@builtin(local_invocation_index) lane: u32) {
  const RUN = BUCKETS / LANES;
  var total = 0u;
  for (var i = 0u; i < RUN; i++) { total += atomicLoad(&counts.buckets[lane * RUN + i]); }
  lane_totals[lane] = total;
  workgroupBarrier();

  var start = 0u;
  for (var i = 0u; i < lane; i++) { start += lane_totals[i]; }
  for (var i = 0u; i < RUN; i++) {
    let bucket = lane * RUN + i;
    let count = atomicLoad(&counts.buckets[bucket]);
    atomicStore(&counts.buckets[bucket], start);
    start += count;
  }

  if (lane == 0u) {
    let opaque_count = min(atomicLoad(&counts.opaque_cells), view.opaque_capacity);
    let transparent_count = min(atomicLoad(&counts.transparent_cells), view.transparent_capacity);
    draws.opaque_cells = vec4u(36u, opaque_count, 0u, 0u);
    draws.transparent_cells = vec4u(36u, transparent_count, 0u, 0u);
    draws.sort = vec3u((transparent_count + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE, 1u, 1u);
  }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn sortTransparent(@builtin(global_invocation_id) id: vec3u) {
  let count = min(atomicLoad(&counts.transparent_cells), view.transparent_capacity);
  if (id.x >= count) { return; }
  let cell = unsorted_cells[id.x];
  sorted_cells[atomicAdd(&counts.buckets[bucketOf(cellPosition(cell))], 1u)] = cell;
}
