// Temporal anti-aliasing and upscaling. The trace jitters its rays by a
// sub-pixel offset that changes every frame; this pass reprojects last
// frame's result with the traced distance, clamps it to the current 3×3
// neighbourhood (so moving things and changed pixels do not smear) and blends
// a little of the new frame in. Thin voxel edges and far, sub-pixel voxels
// average out instead of crawling and forming moiré bands.
//
// When the trace runs below the output resolution, this pass runs at the
// output resolution: each output pixel gathers the 3×3 traced samples round
// it, each weighted by how close its jittered position landed to the pixel's
// centre, and trusts the frame as much as those samples cover it. Over the
// jitter cycle every output pixel gathers its own samples. The history is
// read with a Catmull-Rom filter (bilinear blurs it a little more every frame
// the view moves) and clipped to the spread of the samples' colours.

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
    if (d >= 1e20) { return -1.0; }
    return log2(1.0 + d);
}

// In place of a depth: fire or something that flies was drawn here.
const FIRE: f32 = -3.0;

fn to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(0.25 * (c.r + 2.0 * c.g + c.b), 0.5 * (c.r - c.b), 0.25 * (-c.r + 2.0 * c.g - c.b));
}

fn from_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

// Bicubic Catmull-Rom of the history at `uv` from five bilinear taps.
fn history_cubic(uv: vec2<f32>, size: vec2<f32>) -> vec3<f32> {
    let pos = uv * size;
    let c = floor(pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = pos - c;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let t0 = (c - vec2<f32>(1.0)) / size;
    let t3 = (c + vec2<f32>(2.0)) / size;
    let t12 = (c + w2 / w12) / size;
    var r = textureSampleLevel(hist_tex, samp, vec2<f32>(t12.x, t0.y), 0.0).rgb * (w12.x * w0.y);
    r += textureSampleLevel(hist_tex, samp, vec2<f32>(t0.x, t12.y), 0.0).rgb * (w0.x * w12.y);
    r += textureSampleLevel(hist_tex, samp, t12, 0.0).rgb * (w12.x * w12.y);
    r += textureSampleLevel(hist_tex, samp, vec2<f32>(t3.x, t12.y), 0.0).rgb * (w3.x * w12.y);
    r += textureSampleLevel(hist_tex, samp, vec2<f32>(t12.x, t3.y), 0.0).rgb * (w12.x * w3.y);
    let w = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(r / w, vec3<f32>(0.0));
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
    var gathered: vec3<f32>;
    // mean and spread of the samples' colours (YCoCg), upscaling
    var mean = vec3<f32>(0.0);
    var sigma = vec3<f32>(1e30);
    // neighbourhood box of the current frame
    var lo: vec3<f32>;
    var hi: vec3<f32>;
    if (up) {
        // the traced samples round the pixel centre, each weighted by how
        // close its jittered position is (in output pixels). The nearest one
        // goes into the history, weighted the same way: over the jitter
        // cycle that adds up every sample with its own weight, sharper than
        // adding up a blend of the neighbours each frame. The blend of them
        // stands in where there is no history yet.
        let base = vec2<i32>(floor(pin - T.jitter.xy));
        p = clamp(base, vec2<i32>(0), vec2<i32>(isize) - vec2<i32>(1));
        var sum = vec3<f32>(0.0);
        var wsum = 0.0;
        var m1 = vec3<f32>(0.0);
        var m2 = vec3<f32>(0.0);
        lo = vec3<f32>(1e30);
        hi = vec3<f32>(-1e30);
        var best = 0.0;
        for (var j = -1; j <= 1; j++) {
            for (var i = -1; i <= 1; i++) {
                let q = clamp(base + vec2<i32>(i, j), vec2<i32>(0), vec2<i32>(isize) - vec2<i32>(1));
                let c = textureLoad(cur_tex, q, 0).rgb;
                let dd = (pin - (vec2<f32>(q) + vec2<f32>(0.5) + T.jitter.xy)) * ores / ires;
                let w = exp(-2.3 * dot(dd, dd));
                sum += c * w;
                wsum += w;
                // the depth of the sample nearest the centre
                if (w > best) {
                    best = w;
                    p = q;
                    cur = c;
                }
                let y = to_ycocg(c);
                m1 += y;
                m2 += y * y;
                lo = min(lo, y);
                hi = max(hi, y);
            }
        }
        gathered = sum / max(wsum, 1e-4);
        near = best;
        mean = m1 / 9.0;
        sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));
    } else {
        cur = textureLoad(cur_tex, p, 0).rgb;
        gathered = cur;
        lo = cur;
        hi = cur;
        for (var j = -1; j <= 1; j++) {
            for (var i = -1; i <= 1; i++) {
                if (i == 0 && j == 0) { continue; }
                let q = clamp(p + vec2<i32>(i, j), vec2<i32>(0), vec2<i32>(isize) - vec2<i32>(1));
                let c = textureLoad(cur_tex, q, 0).rgb;
                lo = min(lo, c);
                hi = max(hi, c);
            }
        }
    }
    let traced = textureLoad(depth_tex, p, 0);
    let d = traced.x;
    let depth = history_depth(d);
    // how far the wind took it since the last frame (trace.wgsl `main`)
    var swing = vec3<f32>(0.0);
    if (traced.z <= -16.0) {
        let v = u32(-16.0 - traced.z);
        swing = (vec3<f32>(vec3<u32>(v, v >> 7u, v >> 14u) & vec3<u32>(127u)) - 64.0) / 32.0;
    }
    // what to show without history: the sample itself, or the samples round
    // this pixel when upscaling
    let fresh = gathered;
    if (T.jitter.w < 0.5) {
        textureStore(out_tex, o, vec4<f32>(fresh, depth));
        return;
    }
    // History lives on the fixed output lattice. Reapplying trace jitter
    // here would convolve a stationary image with a new filter every frame.
    let center = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / ores;
    let uv = center * 2.0 - vec2<f32>(1.0);
    let c = T.cur;
    let dir = normalize(c.fwd.xyz + c.right.xyz * (uv.x * c.pos.w * c.fwd.w) - c.up.xyz * (uv.y * c.pos.w));
    // where that point was on last frame's screen
    var v = dir;
    if (d < 1e20) { v = (c.pos.xyz - T.prev.pos.xyz) + dir * d - swing; }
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
    // Subpixel coverage changes are useful while stationary. In motion,
    // release history that belonged to a newly uncovered surface.
    let motion = length((huv - center) * ores);
    let cubic = history_cubic(huv, ores);
    // Lamp light comes from one random shadow ray a pixel. In a half shadow
    // all nine neighbours can miss the lamp at once, and the box round them
    // would throw away the average that the history holds. The trace says how
    // far apart its samples may lie (alpha over 1); the box opens that much.
    let mark = textureLoad(cur_tex, p, 0).a;
    var span = clamp(mark - 1.0, 0.0, 1.0) * 4.0 * mix(1.0, 0.3, smoothstep(0.5, 4.0, motion));
    let previous_px = clamp(vec2<i32>(huv * ores), vec2<i32>(0), vec2<i32>(osize) - 1);
    let old_depth = textureLoad(hist_tex, previous_px, 0).a;
    if (span > 0.0) {
        // not for what a spark or a flame left there a frame ago
        for (var i = 0; i < 4; i++) {
            let q = previous_px + vec2<i32>(i32(i & 1) * 4 - 2, (i >> 1u) * 4 - 2);
            if (textureLoad(hist_tex, clamp(q, vec2<i32>(0), vec2<i32>(osize) - 1), 0).a == FIRE) { span = 0.0; }
        }
        if (old_depth == FIRE) { span = 0.0; }
    }
    var hist: vec3<f32>;
    if (up) {
        // moving: the box narrows to the spread of the colours, tighter
        // than their extremes, so less of an old surface's colour trails
        // over a new one (still, the extremes: the jittered samples of a
        // fine edge differ a lot from frame to frame)
        let k = mix(4.0, 1.25, smoothstep(0.5, 4.0, motion));
        let room = span * vec3<f32>(1.0, 0.5, 0.5);
        hist = from_ycocg(clamp(to_ycocg(cubic), max(lo, mean - k * sigma) - room, min(hi, mean + k * sigma) + room));
    } else {
        hist = clamp(cubic, max(lo - span, vec3<f32>(0.0)), hi + span);
    }
    let expected = select(history_depth(length(v)), depth, depth < 0.0);
    let tolerance = 0.04 + 1.5 / (1.0 + length(v));
    let mismatch = old_depth != expected && old_depth != FIRE && (min(old_depth, expected) < 0.0 || abs(old_depth - expected) > tolerance);
    // a still pixel takes more frames: the jittered samples at a crown's
    // or a ridge's outline then average out instead of flickering
    var a = mix(T.jitter.z * 0.5, 0.32, smoothstep(0.1, 3.0, motion)) * near;
    if (mismatch) { a = mix(a, 1.0, smoothstep(0.1, 1.0, motion)); }
    let wc = a * luma_w(cur);
    let wh = (1.0 - a) * luma_w(hist);
    // Fire and what flies past change faster than the blend follows: their
    // pixels (drawn with alpha towards 0) show mostly this frame.
    let quick = 1.0 - clamp(mark, 0.0, 1.0);
    let outc = mix((cur * wc + hist * wh) / (wc + wh), fresh, 0.85 * quick);
    textureStore(out_tex, o, vec4<f32>(outc, select(depth, FIRE, quick > 0.01)));
}
