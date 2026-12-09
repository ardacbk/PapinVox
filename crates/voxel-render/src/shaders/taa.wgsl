// Temporal anti-aliasing and upscaling. The trace jitters its rays by a
// sub-pixel offset that changes every frame; this pass reprojects last
// frame's result with the traced distance, clamps it to the current 3×3
// neighbourhood (so moving things and changed pixels do not smear) and blends
// a little of the new frame in. Thin voxel edges and far, sub-pixel voxels
// average out instead of crawling and forming moiré bands.
//
// When the trace runs below the output resolution, this pass runs at the
// output resolution: each output pixel takes the nearest traced sample,
// weighted by how close the jittered sample landed to the pixel's centre, so
// over the jitter cycle every output pixel gathers its own samples.

struct Cam {
    pos: vec4<f32>,   // grid-local cells, w = tan(fov/2)
    fwd: vec4<f32>,   // w = aspect
    right: vec4<f32>,
    up: vec4<f32>,
};

struct TaaParams {
    cur: Cam,
    prev: Cam,
    jitter: vec4<f32>, // xy = this frame's jitter (traced pixels), z = blend of the new frame, w = history valid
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

// Store ray distance in the spare FP16 history channel. A negative tag
// separates sky from geometry, even at long view distances.
fn history_depth(d: f32) -> f32 {
    if (d < 0.0) { return -2.0; } // HUD
    if (d >= 1e20) { return -1.0; }
    return log2(1.0 + d);
}

@compute @workgroup_size(8, 8, 1)
fn resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let osize = textureDimensions(out_tex);
    if (gid.x >= osize.x || gid.y >= osize.y) { return; }
    let isize = textureDimensions(cur_tex);
    let ores = vec2<f32>(osize);
    let ires = vec2<f32>(isize);
    let up = any(isize != osize);
    let o = vec2<i32>(gid.xy);
    // the output pixel's centre in traced pixels, and the traced sample nearest it
    let pin = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * ires / ores;
    var p = o;
    var cur: vec3<f32>;
    var near = 1.0;
    if (up) {
        p = clamp(vec2<i32>(floor(pin - T.jitter.xy)), vec2<i32>(0), vec2<i32>(isize) - vec2<i32>(1));
        cur = textureLoad(cur_tex, p, 0).rgb;
        // distance from that sample to the pixel centre, in output pixels
        let dd = (pin - (vec2<f32>(p) + vec2<f32>(0.5) + T.jitter.xy)) * ores / ires;
        near = exp(-2.3 * dot(dd, dd));
    } else {
        cur = textureLoad(cur_tex, p, 0).rgb;
    }
    let d = textureLoad(depth_tex, p, 0).x;
    let depth = history_depth(d);
    // what to show without history: the sample itself, or the traced image
    // interpolated at this pixel when upscaling
    var fresh = cur;
    if (up) { fresh = textureSampleLevel(cur_tex, samp, (pin - T.jitter.xy) / ires, 0.0).rgb; }
    if (T.jitter.w < 0.5 || d < 0.0) {
        textureStore(out_tex, o, vec4<f32>(fresh, depth));
        return;
    }
    // neighbourhood box of the current frame
    var lo = cur;
    var hi = cur;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            if (i == 0 && j == 0) { continue; }
            let q = clamp(p + vec2<i32>(i, j), vec2<i32>(0), vec2<i32>(isize) - vec2<i32>(1));
            let c = textureLoad(cur_tex, q, 0).rgb;
            lo = min(lo, c);
            hi = max(hi, c);
        }
    }
    // History lives on the fixed output lattice. Reapplying trace jitter
    // here would convolve a stationary image with a new filter every frame.
    let center = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / ores;
    let uv = center * 2.0 - vec2<f32>(1.0);
    let c = T.cur;
    let dir = normalize(c.fwd.xyz + c.right.xyz * (uv.x * c.pos.w * c.fwd.w) - c.up.xyz * (uv.y * c.pos.w));
    // where that point was on last frame's screen
    var v = dir;
    if (d < 1e20) { v = (c.pos.xyz - T.prev.pos.xyz) + dir * d; }
    let z = dot(v, T.prev.fwd.xyz);
    if (z <= 1e-4) {
        textureStore(out_tex, o, vec4<f32>(fresh, depth));
        return;
    }
    let sx = dot(v, T.prev.right.xyz) / (z * T.prev.pos.w * T.prev.fwd.w);
    let sy = -dot(v, T.prev.up.xyz) / (z * T.prev.pos.w);
    let huv = vec2<f32>(sx, sy) * 0.5 + vec2<f32>(0.5);
    if (any(huv < vec2<f32>(0.0)) || any(huv > vec2<f32>(1.0))) {
        textureStore(out_tex, o, vec4<f32>(fresh, depth));
        return;
    }
    let hist = clamp(textureSampleLevel(hist_tex, samp, huv, 0.0).rgb, lo, hi);
    // Subpixel coverage changes are useful while stationary. In motion,
    // release history that belonged to a newly uncovered surface.
    let motion = length((huv - center) * ores);
    let previous_px = clamp(vec2<i32>(huv * ores), vec2<i32>(0), vec2<i32>(osize) - 1);
    let old_depth = textureLoad(hist_tex, previous_px, 0).a;
    let expected = select(history_depth(length(v)), depth, depth < 0.0);
    let tolerance = 0.04 + 1.5 / (1.0 + length(v));
    let mismatch = old_depth != expected && (min(old_depth, expected) < 0.0 || abs(old_depth - expected) > tolerance);
    // a still pixel takes more frames: the jittered samples at a crown's
    // or a ridge's outline then average out instead of flickering
    var a = mix(T.jitter.z * 0.5, 0.32, smoothstep(0.1, 3.0, motion)) * near;
    if (mismatch) { a = mix(a, 1.0, smoothstep(0.1, 1.0, motion)); }
    let wc = a * luma_w(cur);
    let wh = (1.0 - a) * luma_w(hist);
    let outc = (cur * wc + hist * wh) / (wc + wh);
    textureStore(out_tex, o, vec4<f32>(outc, depth));
}
