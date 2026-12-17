// Upscale the traced HDR image to the swapchain: add the bloom, tone-map,
// grade.

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(1) @binding(0) var bloom: texture_2d<f32>;
struct Composite {
    // x: bloom strength; y: scene exposure; z: sharpening (0 off, upscaling)
    k: vec4<f32>,
    // a tint creeping in from the edges of the view: rgb and how far
    edge: vec4<f32>,
};
@group(1) @binding(1) var<uniform> comp: Composite;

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
    // over the top: towards white, not clipped per channel, but slowly: a
    // sunlit red leaf stays red (whitening it early reads as pastel)
    let over = max(max(hue.r, max(hue.g, hue.b)) - 1.0, 0.0);
    hue = mix(hue, vec3<f32>(lm), clamp(over * 0.3, 0.0, 1.0));
    hue = hue / max(max(hue.r, max(hue.g, hue.b)), 1.0);
    return mix(aces(c), hue, 0.59);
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

// The look of the picture, after tone mapping: a warm white balance, a
// wide range of values (shade goes deep, not grey: a shaded leaf is dark
// red or dark olive, keeping its hue and saturation) and only a little
// extra colour, for what is greyish. Lifting saturation across the board
// with a narrow value range reads as poster paint.
fn grade(c_in: vec3<f32>) -> vec3<f32> {
    var c = max(c_in, vec3<f32>(0.0));
    // warm in the shadows and midtones, near neutral in the highlights (the
    // sky keeps its blue)
    c *= mix(vec3<f32>(1.05, 1.0, 0.84), vec3<f32>(1.0, 1.0, 0.97), smoothstep(0.25, 0.8, luma(c)));
    let l = luma(c);
    let mx = max(c.r, max(c.g, c.b));
    let mn = min(c.r, min(c.g, c.b));
    let sat = (mx - mn) / max(mx, 1e-4);
    // Favour low-chroma materials over already saturated petals.
    let k = 0.98 + 0.20 * (1.0 - sat) * (1.0 - sat);
    c = max(mix(vec3<f32>(l), c, k), vec3<f32>(0.0));
    // keep the hue when a channel went over the top
    let over = max(c.r, max(c.g, c.b));
    c = select(c, c / over, over > 1.0);
    // contrast on the brightness alone (about gamma 2.2), the colour scaled
    // with it: the dark half sinks, the highlights stay
    let g = pow(max(luma(c), 1e-5), 1.0 / 2.2);
    // (the darkest stays: a sealed room keeps a readable floor)
    let deep = mix(pow(g, 1.035), g, smoothstep(0.5, 1.0, g) + 1.0 - smoothstep(0.03, 0.2, g));
    let s = deep * deep * (3.0 - 2.0 * deep);
    let g2 = mix(deep, s, 0.12 * smoothstep(0.03, 0.2, g));
    c *= pow(g2 / g, 2.2);
    let top = max(c.r, max(c.g, c.b));
    return select(c, c / top, top > 1.0);
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    var c = textureSample(src, samp, in.uv).rgb;
    let bloom_k = comp.k;
    if (bloom_k.z > 0.0) { c = sharpen(vec2<i32>(in.pos.xy), bloom_k.z); }
    c += textureSample(bloom, samp, in.uv).rgb * bloom_k.x;
    // Compress daylight midtones and highlights. The dark toe keeps
    // enclosed rooms readable when the sun is high outside.
    let exposure = mix(1.0, bloom_k.y, smoothstep(0.018, 0.16, luma(c)));
    c = tonemap(c * exposure);
    c = grade(c);
    // Soft optical falloff toward the corners, before the HUD.
    let radial = in.uv * 2.0 - 1.0;
    c *= 1.0 - 0.19 * smoothstep(0.38, 1.95, dot(radial, radial));
    // The edge tint (frost when cold): creeps in from the border, deepest
    // in the corners, in feathery grains, and lit like the scene behind it
    // (pale by day, a dim blue at night), so it reads as rime on the eye's
    // edge, not a painted frame.
    if (comp.edge.a > 0.0) {
        let size = vec2<f32>(textureDimensions(src));
        let aspect = vec2<f32>(size.x / size.y, 1.0);
        let q = abs(radial) * aspect;
        let box = length(max(q - aspect + vec2<f32>(0.75), vec2<f32>(0.0))) / 0.75;
        let fine = fract(sin(dot(floor(in.pos.xy / 2.0), vec2<f32>(12.9898, 78.233))) * 43758.5453);
        let coarse = fract(sin(dot(floor(in.pos.xy / 9.0), vec2<f32>(39.346, 11.135))) * 24634.6345);
        let reach = comp.edge.a;
        let front = box + (coarse - 0.5) * 0.10 + (fine - 0.5) * 0.05;
        let f = smoothstep(1.0 - 0.45 * reach, 1.0 + 0.12 - 0.3 * reach, front);
        let lit = mix(0.07, 1.0, sqrt(clamp(luma(c) * 2.0, 0.0, 1.0)));
        let rime = comp.edge.rgb * lit * (0.85 + 0.3 * fine);
        c = mix(c, max(rime, c), f * min(0.3 + reach, 0.7));
    }
    return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
