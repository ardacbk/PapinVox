// Temporal anti-aliasing. The trace jitters its rays by a sub-pixel offset
// that changes every frame; this pass reprojects last frame's result with the
// traced distance, clamps it to the current 3×3 neighbourhood (so moving
// things and changed pixels do not smear) and blends a little of the new
// frame in. Thin voxel edges and far, sub-pixel voxels average out instead
// of crawling and forming moiré bands.

struct Cam {
    pos: vec4<f32>,   // grid-local cells, w = tan(fov/2)
    fwd: vec4<f32>,   // w = aspect
    right: vec4<f32>,
    up: vec4<f32>,
};

struct TaaParams {
    cur: Cam,
    prev: Cam,
    jitter: vec4<f32>, // xy = this frame's jitter (pixels), z = blend of the new frame, w = history valid
};

@group(0) @binding(0) var<uniform> T: TaaParams;
@group(0) @binding(1) var cur_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_2d<f32>;
@group(0) @binding(3) var hist_tex: texture_2d<f32>;
@group(0) @binding(4) var samp: sampler;
@group(0) @binding(5) var out_tex: texture_storage_2d<rgba16float, write>;

// Tone-mapped-ish weight so bright pixels (sun glints) do not dominate.
fn luma_w(c: vec3<f32>) -> f32 {
    return 1.0 / (1.0 + dot(c, vec3<f32>(0.299, 0.587, 0.114)));
}

@compute @workgroup_size(8, 8, 1)
fn resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(cur_tex);
    if (gid.x >= size.x || gid.y >= size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let cur = textureLoad(cur_tex, p, 0).rgb;
    let d = textureLoad(depth_tex, p, 0).x;
    if (T.jitter.w < 0.5 || d < 0.0) {
        textureStore(out_tex, p, vec4<f32>(cur, 1.0));
        return;
    }
    // neighbourhood box of the current frame
    var lo = cur;
    var hi = cur;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            if (i == 0 && j == 0) { continue; }
            let q = clamp(p + vec2<i32>(i, j), vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
            let c = textureLoad(cur_tex, q, 0).rgb;
            lo = min(lo, c);
            hi = max(hi, c);
        }
    }
    // the ray this pixel traced (with this frame's jitter)
    let res = vec2<f32>(size);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5) + T.jitter.xy) / res * 2.0 - vec2<f32>(1.0);
    let c = T.cur;
    let dir = normalize(c.fwd.xyz + c.right.xyz * (uv.x * c.pos.w * c.fwd.w) - c.up.xyz * (uv.y * c.pos.w));
    // where that point was on last frame's screen
    var v = dir;
    if (d < 1e20) { v = c.pos.xyz + dir * d - T.prev.pos.xyz; }
    let z = dot(v, T.prev.fwd.xyz);
    if (z <= 1e-4) {
        textureStore(out_tex, p, vec4<f32>(cur, 1.0));
        return;
    }
    let sx = dot(v, T.prev.right.xyz) / (z * T.prev.pos.w * T.prev.fwd.w);
    let sy = -dot(v, T.prev.up.xyz) / (z * T.prev.pos.w);
    let huv = vec2<f32>(sx, sy) * 0.5 + vec2<f32>(0.5);
    if (any(huv < vec2<f32>(0.0)) || any(huv > vec2<f32>(1.0))) {
        textureStore(out_tex, p, vec4<f32>(cur, 1.0));
        return;
    }
    let hist = clamp(textureSampleLevel(hist_tex, samp, huv, 0.0).rgb, lo, hi);
    let a = T.jitter.z;
    let wc = a * luma_w(cur);
    let wh = (1.0 - a) * luma_w(hist);
    let outc = (cur * wc + hist * wh) / (wc + wh);
    textureStore(out_tex, p, vec4<f32>(outc, 1.0));
}
