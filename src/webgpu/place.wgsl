// Fills a sphere with one cell value, in both tile buffers, so that it survives
// whichever phase runs next. One thread per tile: a tile's cells share words.
// Radius 1 is a single cell.

struct Place {
  center: vec3i,
  reach: f32,     // Radius - 0.5.
  size: vec3i,    // World size without the shell.
  cell: u32,      // Repeated in all four bytes.
  first: vec3i,   // First cell of the box around the sphere; may be outside the world.
}

@group(0) @binding(0) var<uniform> place: Place;
@group(0) @binding(1) var<storage, read_write> tiles0: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> tiles1: array<vec2u>;

// Bytes of the tile whose first cell is origin that the sphere covers.
fn coveredBytes(origin: vec3i) -> vec2u {
  var mask = vec2u(0u);
  for (var c = 0u; c < 8u; c++) {
    let p = origin + vec3i(vec3u(c >> 2u, (c >> 1u) & 1u, c & 1u));
    let d = vec3f(p - place.center);
    if (any(p < vec3i(0)) || any(p >= place.size) || dot(d, d) > place.reach * place.reach) {
      continue;
    }
    mask[c >> 2u] |= 0xFFu << (8u * (c & 3u));
  }
  return mask;
}

@compute @workgroup_size(4, 4, 4)
fn placeSphere(@builtin(global_invocation_id) id: vec3u) {
  let fill = vec2u(place.cell);
  for (var phase = 0; phase < 2; phase++) {
    let grid = (place.size + 2 - phase) / 2;
    let t = ((place.first + 1 - phase) >> vec3u(1u)) + vec3i(id);
    if (any(t < vec3i(0)) || any(t >= grid)) { continue; }

    let mask = coveredBytes(2 * t + phase - 1);
    if (all(mask == vec2u(0u))) { continue; }
    let i = u32((t.x * grid.y + t.y) * grid.z + t.z);
    if (phase == 0) {
      tiles0[i] = (tiles0[i] & ~mask) | (fill & mask);
    } else {
      tiles1[i] = (tiles1[i] & ~mask) | (fill & mask);
    }
  }
}
