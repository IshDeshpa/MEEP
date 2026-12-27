// Draws visible cells as cubes, and the floor. The geometry comes from the vertex
// index, so there are no vertex buffers.
//
// renderer.cpp prepends view.wgsl, ELEMENT_COLORS and FLOOR_COLOR.

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> cells: array<vec2u>;

struct Vertex {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(flat, either) color: vec4f,
}

// Normal and the two edge directions of each face, in Direction order. Corners go
// clockwise when seen from outside the cube.
const NORMALS = array<vec3f, 6>(
  vec3f(1, 0, 0), vec3f(-1, 0, 0), vec3f(0, 1, 0),
  vec3f(0, -1, 0), vec3f(0, 0, 1), vec3f(0, 0, -1));
const RIGHTS = array<vec3f, 6>(
  vec3f(0, 0, 1), vec3f(0, 0, -1), vec3f(1, 0, 0),
  vec3f(1, 0, 0), vec3f(-1, 0, 0), vec3f(1, 0, 0));
const UPS = array<vec3f, 6>(
  vec3f(0, 1, 0), vec3f(0, 1, 0), vec3f(0, 0, 1),
  vec3f(0, 0, -1), vec3f(0, 1, 0), vec3f(0, 1, 0));
const CORNERS = array<vec2f, 6>(
  vec2f(-0.5, -0.5), vec2f(0.5, -0.5), vec2f(0.5, 0.5),
  vec2f(-0.5, -0.5), vec2f(0.5, 0.5), vec2f(-0.5, 0.5));

fn brightness(normal: vec3f, face_center: vec3f) -> f32 {
  let diffuse = max(dot(normal, normalize(view.light - face_center)), 0.0);
  return view.light_ambient + view.light_intensity * diffuse;
}

@vertex
fn cellVertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Vertex {
  let cell = cells[instance];
  let face = vertex / 6u;
  var out: Vertex;
  if (((cell.y >> (12u + face)) & 1u) == 0u) {
    out.position = vec4f(0, 0, 2, 1); // Hidden face: all corners in one point, outside the view.
    return out;
  }

  let corner = CORNERS[vertex % 6u];
  let normal = NORMALS[face];
  let face_center = vec3f(cellPosition(cell)) + 0.5 * normal;
  out.position = view.view_projection *
                 vec4f(face_center + corner.x * RIGHTS[face] + corner.y * UPS[face], 1.0);
  let color = ELEMENT_COLORS[(cell.x >> 24u) & 15u];
  out.color = vec4f(color.rgb * brightness(normal, face_center), color.a);
  return out;
}

@fragment
fn cellFragment(in: Vertex) -> @location(0) vec4f {
  return in.color;
}

struct FloorVertex {
  @builtin(position) position: vec4f,
  @location(0) world: vec3f,
}

// One quad at the top of the cells below the world.
@vertex
fn floorVertex(@builtin(vertex_index) vertex: u32) -> FloorVertex {
  let xz = mix(view.floor_min, view.floor_max, CORNERS[vertex] + 0.5);
  var out: FloorVertex;
  out.world = vec3f(xz.x, -0.5, xz.y);
  out.position = view.view_projection * vec4f(out.world, 1.0);
  return out;
}

@fragment
fn floorFragment(in: FloorVertex) -> @location(0) vec4f {
  // Flat per cell, like the cubes.
  let center = vec3f(floor(in.world.x + 0.5), in.world.y, floor(in.world.z + 0.5));
  return vec4f(FLOOR_COLOR * brightness(vec3f(0, 1, 0), center), 1.0);
}
