// Spray and foam: one small voxel cube per particle, drawn into the HDR image
// after the trace. Hidden where the traced scene (or the water surface seen
// from above) is nearer; cubes sort among themselves with a depth buffer.

struct Params {
    cam_pos: vec4<f32>,     // xyz grid-local, w = tan(fov/2)
    cam_fwd: vec4<f32>,     // w = aspect
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    sun_dir: vec4<f32>,     // w = time (s)
    grid_dims: vec4<i32>,
    misc: vec4<i32>,
    selected: vec4<i32>,
    sel_normal: vec4<i32>,
    resolution: vec4<u32>,  // xy internal resolution, z = frame, w = res
    hotbar: vec4<u32>,
    ripple: vec4<f32>,
    jitter: vec4<f32>,      // xy = sub-pixel offset this frame (pixels, TAA)
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var scene_depth: texture_2d<f32>;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) normal: vec3<f32>,
    @location(2) @interpolate(flat) albedo: vec3<f32>,
};

const NEAR: f32 = 0.05;

// Instance: xyz = cube centre (grid-local cells), w = size * 8 + kind * 4 +
// shade (size in cells; kind 0 = spray, 1 = foam; shade 0..1).
@vertex
fn vs(@builtin(vertex_index) vi: u32, @location(0) inst: vec4<f32>) -> VOut {
    let face = vi / 6u;
    let k = vi % 6u;
    // two triangles per face: corners (0,0) (1,0) (1,1) / (0,0) (1,1) (0,1)
    var uvs = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
                                  vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let uv = uvs[k];
    let axis = face / 2u;
    let sgn = select(-1.0, 1.0, face % 2u == 1u);
    var n = vec3<f32>(0.0);
    var corner = vec3<f32>(0.0);
    // culling is off, so the winding does not matter
    if (axis == 0u) { n = vec3<f32>(sgn, 0.0, 0.0); corner = vec3<f32>(sgn, uv.x, uv.y); }
    if (axis == 1u) { n = vec3<f32>(0.0, sgn, 0.0); corner = vec3<f32>(uv.x, sgn, uv.y); }
    if (axis == 2u) { n = vec3<f32>(0.0, 0.0, sgn); corner = vec3<f32>(uv.x, uv.y, sgn); }
    let size = floor(inst.w / 8.0);
    let rest = inst.w - size * 8.0;
    let kind = floor(rest / 4.0);
    let shade = rest - kind * 4.0;
    let wp = inst.xyz + corner * (0.5 * size);

    let v = wp - P.cam_pos.xyz;
    let z = dot(v, P.cam_fwd.xyz);
    let tanf = P.cam_pos.w;
    let aspect = P.cam_fwd.w;
    var o: VOut;
    // reversed z: depth = NEAR / z
    // the trace's jitter, so the cubes get anti-aliased with the rest
    let j = P.jitter.xy / vec2<f32>(P.resolution.xy) * 2.0 * z;
    o.pos = vec4<f32>(dot(v, P.cam_right.xyz) / (tanf * aspect) - j.x, dot(v, P.cam_up.xyz) / tanf + j.y, NEAR, z);
    o.world = wp;
    o.normal = n;
    let spray = vec3<f32>(0.70, 0.84, 0.90);
    let foam = vec3<f32>(0.88, 0.92, 0.94);
    o.albedo = select(spray, foam, kind > 0.5) * (0.85 + 0.15 * shade);
    return o;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.pos.xy);
    let scene = textureLoad(scene_depth, px, 0).x;
    let d = length(in.world - P.cam_pos.xyz);
    if (scene < 0.0 || d > scene + 0.02) { discard; }
    let sun = normalize(P.sun_dir.xyz);
    let n = in.normal;
    let ndl = max(dot(n, sun), 0.0);
    let sky_amb = mix(vec3<f32>(0.16, 0.16, 0.18), vec3<f32>(0.40, 0.50, 0.68), n.y * 0.5 + 0.5);
    let light = vec3<f32>(3.0, 2.75, 2.35) * ndl * 0.8 + sky_amb * 1.3;
    var col = in.albedo * light;
    // the same aerial perspective as the trace, towards a plain haze colour
    let dm = f32(max(P.resolution.w, 1u));
    let fog = 1.0 - exp(-(d / dm) * 0.00035);
    col = mix(col, vec3<f32>(0.5, 0.62, 0.78), clamp(fog, 0.0, 1.0));
    return vec4<f32>(col, 1.0);
}
