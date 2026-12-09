// Upscale the traced HDR image to the swapchain: add the bloom, tone-map,
// grade.

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(1) @binding(0) var bloom: texture_2d<f32>;
// x: bloom strength; y: scene exposure; z: sharpening (0 off, upscaling)
@group(1) @binding(1) var<uniform> bloom_k: vec4<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: VsOut;
    o.pos = vec4<f32>(p * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
    o.uv = vec2<f32>(p.x, 1.0 - p.y);
    return o;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// The ACES curve per channel bleaches saturated colours on the way up (a
// sunlit leaf turns yellow-white); on the brightness alone it keeps the hue.
// Mostly the latter, with enough of the former that the sun's disc and
// glints still burn out to white.
fn tonemap(c: vec3<f32>) -> vec3<f32> {
    let l = luma(c);
    let lm = aces(vec3<f32>(l)).x;
    var hue = c * (lm / max(l, 1e-5));
    // over the top: towards white, not clipped per channel
    let over = max(max(hue.r, max(hue.g, hue.b)) - 1.0, 0.0);
    hue = mix(hue, vec3<f32>(lm), clamp(over, 0.0, 1.0));
    return mix(aces(c), min(hue, vec3<f32>(1.0)), 0.65);
}

// Lift the colour of what is greyish, leave what is already vivid.
fn vibrance(c: vec3<f32>, k: f32) -> vec3<f32> {
    let mx = max(c.r, max(c.g, c.b));
    let mn = min(c.r, min(c.g, c.b));
    let sat = (mx - mn) / max(mx, 1e-4);
    let l = luma(c);
    return max(mix(vec3<f32>(l), c, 1.0 + k * (1.0 - sat)), vec3<f32>(0.0));
}

fn compress(c: vec3<f32>) -> vec3<f32> {
    return c / (vec3<f32>(1.0) + max(c, vec3<f32>(0.0)));
}

fn tap(px: vec2<i32>, size: vec2<i32>) -> vec3<f32> {
    return compress(textureLoad(src, clamp(px, vec2<i32>(0), size - vec2<i32>(1)), 0).rgb);
}

// Contrast-adaptive sharpening of the upscaled image (before the tone
// curve): the pixel pushed away from its four neighbours, most where the
// local contrast is low, so edges that are already crisp do not ring. Works
// on c / (1 + c), where bright highlights do not dominate.
fn sharpen(px: vec2<i32>, k: f32) -> vec3<f32> {
    let size = vec2<i32>(textureDimensions(src));
    let m = tap(px, size);
    let n = tap(px + vec2<i32>(0, -1), size);
    let s = tap(px + vec2<i32>(0, 1), size);
    let e = tap(px + vec2<i32>(1, 0), size);
    let w = tap(px + vec2<i32>(-1, 0), size);
    let mn = min(m, min(min(n, s), min(e, w)));
    let mx = max(m, max(max(n, s), max(e, w)));
    let amp = sqrt(clamp(min(mn, vec3<f32>(1.0) - mx) / max(mx, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0)));
    let lobe = -amp * 0.2 * k;
    let t = clamp((m + lobe * (n + s + e + w)) / (vec3<f32>(1.0) + 4.0 * lobe), vec3<f32>(0.0), vec3<f32>(0.999));
    return t / (vec3<f32>(1.0) - t);
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    var c = textureSample(src, samp, in.uv).rgb;
    if (bloom_k.z > 0.0) { c = sharpen(vec2<i32>(in.pos.xy), bloom_k.z); }
    c += textureSample(bloom, samp, in.uv).rgb * bloom_k.x;
    // Compress daylight midtones and highlights. The dark toe keeps
    // enclosed rooms readable when the sun is high outside.
    let exposure = mix(1.0, bloom_k.y, smoothstep(0.018, 0.16, luma(c)));
    c = tonemap(c * exposure);
    c = vibrance(c, 0.05);
    return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
