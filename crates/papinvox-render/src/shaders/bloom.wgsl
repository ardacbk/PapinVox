// Bloom: the bright parts of the image (sunlit leaves and grass, glints,
// the sky round the sun, glowstone) blurred over a chain of ever smaller
// copies and added back before tone mapping, so they glow into what is
// around them.
//
// `prefilter` keeps what is brighter than THRESHOLD (soft knee) at half
// size, `down` halves again, `up` adds each level to the blurred level below
// it. Downsampling is the 13-tap filter of Jimenez (2014); the first one
// weights its five boxes by 1 / (1 + luma) so single bright pixels (a sun
// glint on one water cell) do not flicker into large blobs.

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;
// `up`: the level of the same size from the way down
@group(0) @binding(3) var add_tex: texture_2d<f32>;

const THRESHOLD: f32 = 0.76;
const KNEE: f32 = 0.5;

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn s(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(src, samp, uv, 0.0).rgb;
}

// The 13 taps around `uv` (one texel of `src` = `t`), as five boxes.
fn down13(uv: vec2<f32>, t: vec2<f32>, karis: bool) -> vec3<f32> {
    let a = s(uv + t * vec2<f32>(-2.0, -2.0));
    let b = s(uv + t * vec2<f32>(0.0, -2.0));
    let c = s(uv + t * vec2<f32>(2.0, -2.0));
    let d = s(uv + t * vec2<f32>(-1.0, -1.0));
    let e = s(uv + t * vec2<f32>(1.0, -1.0));
    let f = s(uv + t * vec2<f32>(-2.0, 0.0));
    let g = s(uv);
    let h = s(uv + t * vec2<f32>(2.0, 0.0));
    let i = s(uv + t * vec2<f32>(-1.0, 1.0));
    let j = s(uv + t * vec2<f32>(1.0, 1.0));
    let k = s(uv + t * vec2<f32>(-2.0, 2.0));
    let l = s(uv + t * vec2<f32>(0.0, 2.0));
    let m = s(uv + t * vec2<f32>(2.0, 2.0));
    var boxes = array<vec3<f32>, 5>((d + e + i + j) * 0.25, (a + b + f + g) * 0.25, (b + c + g + h) * 0.25, (f + g + k + l) * 0.25, (g + h + l + m) * 0.25);
    var w = array<f32, 5>(0.5, 0.125, 0.125, 0.125, 0.125);
    var sum = vec3<f32>(0.0);
    var ws = 0.0;
    for (var n = 0; n < 5; n++) {
        var wn = w[n];
        if (karis) { wn /= 1.0 + luma(boxes[n]); }
        sum += boxes[n] * wn;
        ws += wn;
    }
    return sum / ws;
}

fn bright_part(c: vec3<f32>) -> vec3<f32> {
    let br = max(c.r, max(c.g, c.b));
    var rq = clamp(br - THRESHOLD + KNEE, 0.0, 2.0 * KNEE);
    rq = rq * rq / (4.0 * KNEE + 1e-4);
    return c * (max(rq, br - THRESHOLD) / max(br, 1e-4));
}

@compute @workgroup_size(8, 8, 1)
fn prefilter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let t = 1.0 / vec2<f32>(textureDimensions(src));
    let c = min(down13(uv, t, true), vec3<f32>(64.0));
    textureStore(dst, vec2<i32>(gid.xy), vec4<f32>(bright_part(c), 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn down(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let t = 1.0 / vec2<f32>(textureDimensions(src));
    textureStore(dst, vec2<i32>(gid.xy), vec4<f32>(down13(uv, t, false), 1.0));
}

// 3×3 tent over the smaller level, plus this level's own copy.
@compute @workgroup_size(8, 8, 1)
fn up(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let t = 1.0 / vec2<f32>(textureDimensions(src));
    var c = s(uv) * 4.0;
    c += (s(uv + vec2<f32>(t.x, 0.0)) + s(uv - vec2<f32>(t.x, 0.0)) + s(uv + vec2<f32>(0.0, t.y)) + s(uv - vec2<f32>(0.0, t.y))) * 2.0;
    c += s(uv + t) + s(uv - t) + s(uv + vec2<f32>(t.x, -t.y)) + s(uv + vec2<f32>(-t.x, t.y));
    let own = textureLoad(add_tex, vec2<i32>(gid.xy), 0).rgb;
    textureStore(dst, vec2<i32>(gid.xy), vec4<f32>(c / 16.0 + own, 1.0));
}
