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

// The tone curve and the look of the picture, in one (after AgX by Troy
// Sobotka, with the polynomial fit by Benjamin Wrensch). The colour is mixed
// a little towards grey, each channel goes along one long S in stops of
// light, and is spread again. So a colour bends towards white the brighter
// it gets, as on film: sunlit grass is pale and warm, not a lamp of its own
// hue, a red leaf stays red up to full sun, and only the sun's disc, flames
// and glints burn out. A curve on the brightness alone kept every colour as
// vivid in the light as in the shade, which reads as neon.
const INSET = mat3x3<f32>(
    vec3<f32>(0.842479, 0.042328, 0.042376), vec3<f32>(0.078434, 0.878469, 0.078434), vec3<f32>(0.079224, 0.079166, 0.879143));
const OUTSET = mat3x3<f32>(
    vec3<f32>(1.196879, -0.052897, -0.052972), vec3<f32>(-0.098021, 1.151903, -0.098043), vec3<f32>(-0.099030, -0.098961, 1.151074));
// Stops of light the curve covers.
const DARKEST: f32 = -12.47393;
const BRIGHTEST: f32 = 2.8;
// Colour and contrast on top of it. The eye sees little colour in the dark:
// a meadow by moonlight is nearly grey.
const VIVID: f32 = 1.15;
const VIVID_DARK: f32 = 0.72;
// White balance: sunlit white is a little warm.
const WARM: vec3<f32> = vec3<f32>(1.03, 1.0, 0.94);
const CONTRAST: f32 = 1.42;

fn tonemap(c: vec3<f32>) -> vec3<f32> {
    let stops = clamp(log2(max(INSET * (c * WARM), vec3<f32>(1e-6))), vec3<f32>(DARKEST), vec3<f32>(BRIGHTEST));
    let x = (stops - DARKEST) / (BRIGHTEST - DARKEST);
    let x2 = x * x;
    let x4 = x2 * x2;
    var y = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
    y = pow(max(y, vec3<f32>(0.0)), vec3<f32>(CONTRAST));
    let light = luma(y);
    y = mix(vec3<f32>(light), y, mix(VIVID_DARK, VIVID, smoothstep(0.04, 0.38, light)));
    // The curve gives what the display is fed, and the target encodes what
    // is written to it: the exact inverse, or the darkest tones sink to black.
    let code = clamp(OUTSET * y, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(pow((code + 0.055) / 1.055, vec3<f32>(2.4)), code / 12.92, code < vec3<f32>(0.04045));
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
    let bloom_k = comp.k;
    if (bloom_k.z > 0.0) { c = sharpen(vec2<i32>(in.pos.xy), bloom_k.z); }
    c += textureSample(bloom, samp, in.uv).rgb * bloom_k.x;
    // The dark keeps its own exposure: enclosed rooms stay readable when the
    // sun is high outside.
    let exposure = mix(1.0, bloom_k.y, smoothstep(0.018, 0.16, luma(c)));
    c = tonemap(c * exposure);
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
