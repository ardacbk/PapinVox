// Flames, compiled after particles.wgsl: a box round each, and in it a march
// through a small field of fire one voxel at a time. The field is a body
// that narrows to a tip, eaten into by noise that streams upwards, so the
// tongues rise, part and go out. A voxel either burns or it does not, and
// shows one colour of fire over its whole cube, its sides a little darker
// than its top: fire built of the same cells as the world.

struct Flame {
    a: vec4<f32>, // middle of the wick (grid-local cells), w = height (cells)
    b: vec4<f32>, // half the wick's size, w = its own time offset (s)
};
@group(1) @binding(0) var<storage, read> flames: array<Flame>;
@group(1) @binding(1) var fire_noise: texture_3d<f32>;
@group(1) @binding(2) var fire_samp: sampler;

struct FlameOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) id: u32,
};

struct FlamePx {
    @location(0) col: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

// The box a flame stays in: from the foot of its wick to over its tip, wide
// enough for its sway.
fn flame_box(f: Flame) -> array<vec3<f32>, 2> {
    let side = f.b.xz + vec2<f32>(0.55 * f.a.w + 1.0);
    let foot = f.b.y + 0.04 * f.a.w;
    return array<vec3<f32>, 2>(f.a.xyz - vec3<f32>(side.x, foot, side.y), f.a.xyz + vec3<f32>(side.x, f.b.y + 1.55 * f.a.w, side.y));
}

@vertex
fn vs_flame(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> FlameOut {
    let box = flame_box(flames[ii]);
    let face = vi / 6u;
    var uvs = array<vec2<f32>, 6>(vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
                                  vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0));
    let uv = uvs[vi % 6u];
    let s = f32(face % 2u);
    var k = vec3<f32>(s, uv.x, uv.y);
    if (face / 2u == 1u) { k = vec3<f32>(uv.x, s, uv.y); }
    if (face / 2u == 2u) { k = vec3<f32>(uv.x, uv.y, s); }
    var o: FlameOut;
    o.world = mix(box[0], box[1], k);
    o.pos = project(o.world);
    o.id = ii;
    return o;
}

fn fire_tex(p: vec3<f32>) -> f32 {
    return textureSampleLevel(fire_noise, fire_samp, p, 0.0).r;
}

// Whether the voxel round p burns (x > 0) and how hot it is (y).
fn fire_at(p: vec3<f32>, f: Flame, time: f32) -> vec2<f32> {
    let t = time + f.b.w;
    // it never stands still: it leaps and ducks several times a second
    let leap = 1.0 + 0.16 * sin(t * 8.7) * sin(t * 5.1 + 1.0) + 0.10 * sin(t * 19.0) + 0.08 * sin(t * 3.3);
    let tall = f.a.w * leap;
    var q = p - f.a.xyz;
    // height over the wick's foot: it licks round the wick and up
    let y = (q.y + f.b.y) / (tall + 2.0 * f.b.y);
    if (y < -0.04 || y > 1.3) { return vec2<f32>(0.0); }
    let h = clamp(y, 0.0, 1.0);
    // it leans with the wind, and waves run up it, the tip swinging most
    let lean = P.sway.zw * ((0.05 + 0.22 * P.sway.y) * (0.75 + 0.35 * sin(t * 2.3)));
    let wave = vec2<f32>(sin(t * 11.0 - h * 6.2) + 0.6 * sin(t * 6.3 - h * 3.1), cos(t * 9.3 - h * 5.6) + 0.6 * sin(t * 7.1 + 2.0 - h * 3.7)) * 0.075;
    let off = (lean * h * h + wave * h) * tall;
    q.x -= off.x;
    q.z -= off.y;
    // noise streaming up faster than the eye can follow: tongues about a
    // fifth of the flame wide, and licks that tear them apart
    let cpm = 10.0 * f32(max(P.resolution.w, 1u));
    let rise = t * 2.3 * sqrt(f.a.w * cpm);
    let s = 1.0 / max(f.a.w, 1.0);
    let seed = f.b.w * vec3<f32>(0.37, 0.11, 0.73);
    let broad = fire_tex((q - vec3<f32>(0.0, rise, 0.0)) * vec3<f32>(1.05, 0.46, 1.05) * s + seed);
    let fine = fire_tex((q - vec3<f32>(0.0, rise * 1.4, 0.0)) * vec3<f32>(2.5, 1.25, 2.5) * s + seed.zxy);
    let n = (0.64 * broad + 0.36 * fine - 0.5) * 2.6;
    // the body: round the wick at the foot, a belly, then in to the tip
    let body = f.b.xz * (1.0 - 0.72 * h);
    let edge = tall * (0.05 + 0.42 * h * (1.0 - h)) * (1.0 - 0.6 * h) + 0.6;
    let out = abs(q.xz) - body;
    let sd = length(max(out, vec2<f32>(0.0))) + min(max(out.x, out.y), 0.0);
    let inside = min((edge - sd) / edge, 1.0);
    // the higher, the more the noise decides: solid at the foot, tongues
    // above, and loose flecks that tear off past the tip
    let k = inside + n * mix(0.45, 1.75, h) - 0.85 * y * y;
    return vec2<f32>(k, clamp(0.50 + 0.46 * k - 0.55 * y - 0.22 * (1.0 - smoothstep(0.0, 0.16, y)), 0.0, 1.0));
}

@fragment
fn fs_flame(in: FlameOut) -> FlamePx {
    let f = flames[in.id];
    let scene = textureLoad(scene_depth, vec2<i32>(in.pos.xy), 0).x;
    if (scene < 0.0) { discard; }
    let eye = P.cam_pos.xyz;
    let v = in.world - eye;
    let far = length(v);
    let d = v / max(far, 1e-4);
    let box = flame_box(f);
    let safe = select(d, vec3<f32>(1e-6), abs(d) < vec3<f32>(1e-6));
    let ta = (box[0] - eye) / safe;
    let tb = (box[1] - eye) / safe;
    let near3 = min(ta, tb);
    let far3 = max(ta, tb);
    let t0 = max(max(near3.x, max(near3.y, near3.z)), 0.0);
    var t1 = min(far3.x, min(far3.y, far3.z));
    // once a pixel: on the faces turned away (also seen from inside)
    if (far < 0.5 * (t0 + t1)) { discard; }
    // (short of the scene: the cell it is in belongs to the wood or the iron)
    t1 = min(t1, scene - 0.02);
    if (t1 <= t0) { discard; }
    // one cell a voxel, more where a cell is under a pixel
    let spread = 2.0 * P.cam_pos.w / f32(P.resolution.y);
    let size = exp2(ceil(log2(max(t0 * spread, 1.0))));
    let step = vec3<i32>(sign(safe));
    let start = (eye + d * (t0 + 1e-3)) / size;
    var c = vec3<i32>(floor(start));
    let inv = size / safe;
    let o = eye / size;
    var tn = (vec3<f32>(c + max(step, vec3<i32>(0))) - o) * inv;
    let dt = abs(inv);
    var t = t0;
    var light = vec3<f32>(0.0);
    var clear = 1.0;
    var depth_t = -1.0;
    var shade = 1.0;
    let time = P.sun_dir.w;
    for (var i = 0; i < 96; i++) {
        let next = min(min(tn.x, min(tn.y, tn.z)), t1);
        let s = fire_at((vec3<f32>(c) + 0.5) * size, f, time);
        if (s.x > 0.0) {
            // whole cubes, as solid through a corner as through the middle;
            // the ragged outer ones let the hot core behind them through
            let a = mix(0.46, 0.95, smoothstep(0.0, 0.45, s.x));
            // steps of heat, so that neighbours read as cubes of their own
            let heat = (floor(s.y * 8.0) + 0.5) / 8.0;
            light += clear * a * fire_colour(heat) * shade;
            clear *= 1.0 - a;
            if (depth_t < 0.0) { depth_t = t; }
            if (clear < 0.03) { break; }
        }
        t = next;
        if (t >= t1) { break; }
        let m = tn == vec3<f32>(min(tn.x, min(tn.y, tn.z)));
        // the face the next voxel is entered by
        shade = select(select(0.74, 0.90, m.x), 1.16, m.y);
        c += step * select(vec3<i32>(0), vec3<i32>(1), m);
        tn += select(vec3<f32>(0.0), dt, m);
    }
    if (clear > 0.985) { discard; }
    if (depth_t < 0.0) { depth_t = t1; }
    let dm = f32(max(P.resolution.w, 1u));
    let haze = air_scatter(t0 * 0.1 / dm, f.a.y * 0.1 / dm);
    var r: FlamePx;
    r.col = vec4<f32>(light * (1.0 - haze), 1.0 - clear);
    r.depth = NEAR / max(depth_t * dot(d, P.cam_fwd.xyz), NEAR);
    return r;
}
