// Surface ripples, for the eye only: a wave-equation height field in a
// window of N×N texels (5 cm each) that follows the camera. Addressing is
// toroidal: world texel w lives at w mod N, so the window moves without
// copying; texels that newly enter the window start flat.
// Texture: r = height now, g = height one step ago.

struct RippleParams {
    origin: vec2<i32>,      // world texel at the window's low corner
    prev_origin: vec2<i32>, // the same at the previous step
    count: u32,             // impacts this step
    c2: f32,                // (wave speed · dt / texel)²
    damp: f32,
    n: i32,
};

@group(0) @binding(0) var<uniform> R: RippleParams;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rg32float, write>;
// xy = centre (world texels), z = radius (texels), w = strength
@group(0) @binding(3) var<storage, read> impacts: array<vec4<f32>>;

fn wrap(a: vec2<i32>) -> vec2<i32> {
    // The host guarantees a power-of-two window, including below zero.
    return a & vec2<i32>(R.n - 1);
}

// World texel stored at texel t for a window starting at `o`.
fn world_of(t: vec2<i32>, o: vec2<i32>) -> vec2<i32> {
    return o + wrap(t - o);
}

// Height pair at world texel w, zero outside the window or if the texel was
// not yet part of the window at the previous step.
fn load(w: vec2<i32>) -> vec2<f32> {
    if (any(w < R.origin) || any(w >= R.origin + vec2<i32>(R.n))) { return vec2<f32>(0.0); }
    let t = wrap(w);
    if (any(world_of(t, R.prev_origin) != w)) { return vec2<f32>(0.0); }
    return textureLoad(src, t, 0).xy;
}

@compute @workgroup_size(8, 8, 1)
fn ripple_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = vec2<i32>(gid.xy);
    if (any(t >= vec2<i32>(R.n))) { return; }
    let w = world_of(t, R.origin);
    let here = load(w);
    let lap = load(w + vec2<i32>(1, 0)).x + load(w - vec2<i32>(1, 0)).x + load(w + vec2<i32>(0, 1)).x + load(w - vec2<i32>(0, 1)).x - 4.0 * here.x;
    // Dampen velocity so a passing crest settles without ringing
    // in place. A weak restoring force removes the offset of a drop.
    var h = 0.999 * here.x + R.damp * (here.x - here.y) + R.c2 * lap;
    let p = vec2<f32>(w) + vec2<f32>(0.5);
    for (var i = 0u; i < R.count; i++) {
        let im = impacts[i];
        let v = p - im.xy;
        let d2 = dot(v, v);
        if (d2 < im.z * im.z) {
            h += im.w * (0.5 + 0.5 * cos(sqrt(d2) / im.z * 3.14159265));
        }
    }
    textureStore(dst, t, vec4<f32>(h, here.x, 0.0, 0.0));
}
