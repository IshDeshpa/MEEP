// Prepended to visible.wgsl and draw.wgsl. Mirrors View in renderer.cpp.
struct View {
  view_projection: mat4x4f,
  tiles: vec3u,           // Tile grid of the live phase.
  phase: u32,
  size: vec3u,            // World size without the shell.
  row_width: u32,         // Threads per dispatch row.
  camera_cell: vec3i,
  render_distance: f32,
  player: vec2f,          // x, z
  opaque_capacity: u32,
  transparent_capacity: u32,
  floor_min: vec2f,       // x, z
  floor_max: vec2f,
  light: vec3f,
  light_ambient: f32,
  light_intensity: f32,
}

// A visible cell in two words:
//   x: x (12 bits), y (12 bits), element (4 bits)
//   y: z (12 bits), exposed faces (6 bits, in Direction order)
fn packCell(p: vec3i, element: u32, faces: u32) -> vec2u {
  let u = vec3u(p);
  return vec2u(u.x | (u.y << 12u) | (element << 24u), u.z | (faces << 12u));
}

fn cellPosition(cell: vec2u) -> vec3i {
  return vec3i(vec3u(cell.x & 0xFFFu, (cell.x >> 12u) & 0xFFFu, cell.y & 0xFFFu));
}
