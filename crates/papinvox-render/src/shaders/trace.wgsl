// Direct voxel ray tracing in a compute pass.
// Line-by-line mirror of papinvox_core::raycast::GpuGrid::raycast (two-level DDA).
// Units: 1.0 = one cell (10 cm / res, res = resolution.w). Grid-local coordinates.
// Distances that mean something physical (fog, water) are divided by res.

struct Params {
    cam_pos: vec4<f32>,     // xyz grid-local, w = tan(fov/2)
    cam_fwd: vec4<f32>,     // w = aspect
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,       // w = local snowfall intensity
    sun_dir: vec4<f32>,     // w = time (s)
    grid_dims: vec4<i32>,   // bricks, w = max steps
    misc: vec4<i32>,        // x = debug mode, y = shadows on, z = ao on, w = body count
    selected: vec4<i32>,    // xyz grid-local cell, w = valid
    sel_normal: vec4<i32>,  // xyz normal, w = brush radius (cells)
    resolution: vec4<u32>,  // xy internal resolution, z = frame, w = res (cells per 10 cm)
    hotbar: vec4<u32>,      // material ids as bytes in xyz; w: bits 0-7 selected, 8-15 count
    ripple: vec4<f32>,      // ripple window: xy = low corner (texels), z = texel size (cells), w = texels across
    jitter: vec4<f32>,      // xy = sub-pixel ray offset this frame (pixels, TAA), z = far filter on, w = light shafts on
    key_light: vec4<f32>,   // rgb = key light (sun or moon, along sun_dir), w = night (0 day .. 1 night)
    sky_sun: vec4<f32>,     // xyz = the sun's own direction, w = cloud cover 0..1
    lights: vec4<i32>,      // light grid cells along xyz, w = light count
    lights_f: vec4<f32>,    // x = light grid cell (cells), yz = cloud drift (m), w = rain 0..1
    snow: vec4<f32>,
    sway: vec4<f32>,        // x = leaf sway (cells), y = grass sway 0..1, zw = wind direction
    object: vec4<i32>,      // highlighted object: xyz lowest cell, w = 1; or w = 2, x = body index
    object_size: vec4<i32>, // its box, cells
    lights_o: vec4<f32>,    // xyz = low corner of the light grid (cells), w = 1 glass + 2 polished things about
    lod_head: vec4<i32>,    // x = coarse levels drawn, y = 1 when level 0 is the near window (near_data), z = what the kept densities go by, w = the kept places
    lod_f: vec4<f32>,       // x = pixels per cell at hand-over, y = grass radius (m), z = TAA detail scale
    lod: array<vec4<i32>, 24>, // per level: origin (its cells) + shift; dims (bricks) + table base; pool base
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> bindex: array<u32>;
@group(0) @binding(2) var<storage, read> pool: array<u32>;
@group(0) @binding(3) var<storage, read> palette: array<vec4<f32>>;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba16float, write>;
// distance to the first opaque thing along each ray (cells; water surface
// counts when seen from above, -1 = covered by the HUD), and in y to the
// first solid one (water never counts); effects test them
@group(0) @binding(8) var depth_out: texture_storage_2d<rgba32float, write>;
// the reflection pass (reflect_ssr) reads the depth and a copy of the image
@group(0) @binding(16) var depth_in: texture_2d<f32>;
// The scene distance alone: depth_out's x again, for neighbour taps.
@group(0) @binding(32) var z_out: texture_storage_2d<r32float, write>;
@group(0) @binding(33) var z_in: texture_2d<f32>;
@group(0) @binding(17) var scene_in: texture_2d<f32>;
// surface ripples (ripple.wgsl): r = height, toroidal window
@group(0) @binding(9) var ripples: texture_2d<f32>;

// Appearance recipes (papinvox_render::looks): `look_eval` is generated from
// them and appended to this file. Inputs: the grid's origin in world cells
// (patterns are anchored to the world), x of flags = recipes on.
struct LookParams {
    origin: vec4<i32>,
    flags: vec4<u32>,
};
@group(0) @binding(18) var<uniform> L: LookParams;
// periodic noise volume (64³, mipmapped) and gradient rows (sRGB, 256 wide)
@group(0) @binding(19) var look_noise_tex: texture_3d<f32>;
@group(0) @binding(20) var look_lut: texture_2d<f32>;
@group(0) @binding(21) var look_samp: sampler;

struct LookOut {
    albedo: vec3<f32>,
    emission: vec3<f32>,
    // share of a polished material's shine left here (0 where it is worn or jointed)
    gloss: f32,
};

const LOOK_LUT_ROWS: f32 = 64.0;
const LOOK_NOISE_TEXELS: f32 = 64.0;
const MAT_FLAG_LOOK: u32 = 1u;
const MAT_FLAG_FOLIAGE: u32 = 2u;
const MAT_FLAG_JOINERY: u32 = 8u;
const MAT_FLAG_TIMBER: u32 = 16u;
const MAT_FLAG_EMIT: u32 = 4u;  // palette[256 + id].rgb = the light it gives off

// Lights from glowing cells (papinvox_render::lights): centre (grid-local
// cells) and reach in pos, intensity (cells²) and lump radius in col; the
// grid holds per cell (first << 8 | count), then the index lists.
struct Light {
    pos: vec4<f32>,
    col: vec4<f32>,
};
@group(0) @binding(25) var<storage, read> lights: array<Light>;
@group(0) @binding(26) var<storage, read> light_grid: array<u32>;
// the highlighted object's cells: one bit per cell of its box (P.object)
@group(0) @binding(27) var<storage, read> highlight: array<u32>;

// The noise volume holds four blobs across; it is tilted against the grid
// so its repeat (every 4 × size) does not line up with the cells.
const LOOK_NOISE_TILT = mat3x3<f32>(
    vec3<f32>(0.819419, 0.294017, -0.492044),
    vec3<f32>(-0.097059, 0.917198, 0.386428),
    vec3<f32>(0.564918, -0.268889, 0.780107)
);

// Noise with blobs about `size` cells across at p, with the mip level the
// pixel's footprint `fp` (cells) asks for: one value per cell up close, the
// average far away instead of flicker.
fn look_noise(p: vec3<f32>, size: f32, fp: f32) -> f32 {
    let tile = max(size, 1e-3) * 4.0;
    let lod = log2(max(fp * LOOK_NOISE_TEXELS / tile, 1.0));
    return textureSampleLevel(look_noise_tex, look_samp, LOOK_NOISE_TILT * (p / tile), lod).r;
}

// 0/1 in blocks of `size` cells, fading to 0.5 once a block is under a pixel.
fn look_checker(p: vec3<f32>, size: f32, fp: f32) -> f32 {
    let c = vec3<i32>(floor(p / max(size, 1e-3)));
    let v = f32((c.x + c.y + c.z) & 1);
    return mix(v, 0.5, smoothstep(0.5, 1.0, fp / max(size, 1e-3)));
}

// The nearest of one jittered point per `size` block. x: a random value of
// that point, y: how much farther the second nearest is (0 on the border).
// Hashed from the block, so unlike the noise volume it never repeats. Both
// settle on their average once a fragment is under a pixel or two.
fn look_shard(p: vec3<f32>, size: f32, fp: f32) -> vec2<f32> {
    let s = max(size, 1e-3);
    let far = smoothstep(0.35, 0.9, fp / s);
    if (far >= 1.0) { return vec2<f32>(0.5, 0.3); }
    let q = p / s;
    let c = vec3<i32>(floor(q - 0.5));
    var near = vec2<f32>(9.0);
    var id = 0u;
    for (var i = 0; i < 8; i++) {
        let b = c + vec3<i32>(i & 1, (i >> 1u) & 1, i >> 2u);
        var h = u32(b.x) * 73856093u ^ u32(b.y) * 19349663u ^ u32(b.z) * 83492791u;
        h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
        h = (h ^ (h >> 12u)) * 0x297a2d39u;
        h ^= h >> 15u;
        let j = vec3<f32>(vec3<u32>(h, h >> 10u, h >> 20u) & vec3<u32>(1023u)) / 1023.0;
        let d = vec3<f32>(b) + 0.14 + 0.72 * j - q;
        let l = dot(d, d);
        if (l < near.x) {
            near = vec2<f32>(l, near.x);
            id = h;
        } else if (l < near.y) {
            near.y = l;
        }
    }
    let v = f32(((id * 0x5bd1e995u) >> 16u) & 0xFFFFu) / 65535.0;
    let e = sqrt(near);
    return mix(vec2<f32>(v, e.y - e.x), vec2<f32>(0.5, 0.3), far);
}

// Irregular grains with a controlled physical size. In contrast to a
// raw cell hash this fades to the average before a grain is subpixel.
fn look_flecks(p: vec3<f32>, size: f32, fp: f32) -> f32 {
    let s = max(1.0, size);
    let h = hash3(vec3<i32>(floor(p / s)));
    return mix(h, 0.5, smoothstep(0.35, 1.0, fp / s));
}

fn look_hash(p: vec3<f32>) -> f32 {
    return hash3(vec3<i32>(floor(p)));
}

fn look_hsv(h: f32, s: f32, v: f32) -> vec3<f32> {
    let k = fract(vec3<f32>(h) + vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - vec3<f32>(3.0);
    let rgb = clamp(abs(k) - vec3<f32>(1.0), vec3<f32>(0.0), vec3<f32>(1.0));
    // linear output, like every other colour here
    return pow(v * mix(vec3<f32>(1.0), rgb, s), vec3<f32>(2.2));
}

fn look_gradient(row: u32, s: f32) -> vec3<f32> {
    let u = (clamp(s, 0.0, 1.0) * 255.0 + 0.5) / 256.0;
    return textureSampleLevel(look_lut, look_samp, vec2<f32>(u, (f32(row) + 0.5) / LOOK_LUT_ROWS), 0.0).rgb;
}

// Moving voxel bodies: world→local rotation rows (= columns of R), origin
// (grid-local cells), brick dims + index base into `bindex`.
struct Body {
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    pos: vec4<f32>,
    dims: vec4<i32>,
};
@group(0) @binding(7) var<storage, read> bodies: array<Body>;

const UNIFORM_BIT: u32 = 0x80000000u;
const FLAT_BIT: u32 = 0x40000000u; // papinvox_core::raycast::FLAT_BIT
const PACKED_FULL: u32 = 0x100000u; // papinvox_core::packed::FULL_BIT
const MAT_WATER: u32 = 9u;
const MAT_GLOW: u32 = 11u;
const INF: f32 = 1e30;
override TRACE_BODIES: bool = true;
// Keep a full camera ray per pixel. Bound secondary work to the sun map
// and the moving objects that aren't baked into it.
override MAP_LIGHTING: bool = false;
// Off: no glass is near, and rays need not look for any (it is a twentieth of
// the trace). Panes far away are then drawn as solid cells.
override GLASS_NEAR: bool = true;

struct Hit {
    hit: bool,
    limit: bool,
    cell: vec3<i32>,
    normal: vec3<i32>,
    t: f32,
    mat: u32,
    steps: u32,
    // first water segment along the ray: entry and exit distance (-1 = none)
    water_t: f32,
    water_x: f32,
};

fn blocks_ray(m: u32) -> bool {
    return m != 0u && m != MAT_WATER;
}

// 1 for what takes skylight from a surface beside it.
fn shades(m: u32) -> f32 {
    return select(0.0, 1.0, blocks_ray(m) && !(HAS_GLASS && GLASS_NEAR && is_glass(m)));
}

// Glass (papinvox_core::material::Finish). `is_glass`, `is_polished` and
// `HAS_GLASS` are generated from the registered materials
// (papinvox_render::palette::finish_source), so a scene without any costs
// nothing. Set `pass_glass` before tracing light or sight: rays then go
// through glass and note in `glass_seen` the last they met. What asks for
// something solid (rain, snow, the panes themselves) leaves it off.
// palette[256 + id] holds what 5 cm of a glass let through and its frost,
// or a polished material's roughness and whether it is metal.
var<private> pass_glass: bool = false;
var<private> glass_seen: u32 = 0u;

fn lets_through(m: u32) -> bool {
    if (!HAS_GLASS || !GLASS_NEAR || !pass_glass || !is_glass(m)) { return false; }
    glass_seen = m;
    return true;
}

// The same for a cell the ray enters at t (fine cells), and how far along it
// the first and the last glass are.
var<private> glass_from: f32 = 1e30;
var<private> glass_to: f32 = -1.0;

fn passes_glass(m: u32, t: f32) -> bool {
    if (!lets_through(m)) { return false; }
    glass_from = min(glass_from, t);
    glass_to = max(glass_to, t);
    return true;
}

fn glass_near() -> bool {
    return HAS_GLASS && GLASS_NEAR && (u32(P.lights_o.w) & 1u) != 0u;
}

// Packed brick record (papinvox_core::packed): header (bits | palette_len << 8 |
// FULL), 16-word occupancy mask unless FULL, palette (u16 pairs), dense indices.
fn cell_mat(entry: u32, c: vec3<i32>) -> u32 {
    if ((entry & UNIFORM_BIT) != 0u) {
        return entry & 0xFFFFu;
    }
    let off = entry - 1u;
    let i = u32(c.x + c.y * 8 + c.z * 64);
    let hdr = pool[off];
    var base = off + 1u;
    if ((hdr & PACKED_FULL) == 0u) {
        if (((pool[base + (i >> 5u)] >> (i & 31u)) & 1u) == 0u) {
            return 0u;
        }
        base += 16u;
    }
    return packed_material(hdr, base, i);
}

// Sparse traversal has already tested the occupancy word.
fn packed_material(hdr: u32, base: u32, i: u32) -> u32 {
    let b = hdr & 0xFFu;
    if (b == 0u) {
        return pool[base] & 0xFFFFu;
    }
    let idx_start = base + (((hdr >> 8u) & 0x1FFu) + 1u) / 2u;
    let bit = i * b;
    let idx = (pool[idx_start + (bit >> 5u)] >> (bit & 31u)) & ((1u << b) - 1u);
    if (b == 16u) {
        return idx;
    }
    return (pool[base + (idx >> 1u)] >> ((idx & 1u) * 16u)) & 0xFFFFu;
}

// World grid (ibase 0) is indexed in two levels: a table with one entry per
// group of 4x4x4 bricks (0 = all empty, UNIFORM|mat = all mat, else page+1),
// and 64-entry pages of brick entries in the pool. Bodies use a flat index at ibase.
fn group_entry(q: vec3<i32>, d: vec3<i32>) -> u32 {
    let gd = (d + vec3<i32>(3)) / 4;
    return bindex[u32(q.x + q.y * gd.x + q.z * gd.x * gd.y)];
}

fn page_entry(g: u32, b: vec3<i32>) -> u32 {
    if (g == 0u || (g & UNIFORM_BIT) != 0u) { return g; }
    let r = b & vec3<i32>(3);
    return pool[g - 1u + u32(r.x + r.y * 4 + r.z * 16)];
}

fn brick_entry(b: vec3<i32>, d: vec3<i32>, ibase: u32) -> u32 {
    if (any(b < vec3<i32>(0)) || any(b >= d)) {
        return 0u;
    }
    if (ibase == 0u) {
        return page_entry(group_entry(b >> vec3<u32>(2), d), b);
    }
    return bindex[ibase + u32(b.x + b.y * d.x + b.z * d.x * d.y)];
}

// Material of a flat body cell: two per pool word, x fastest.
fn flat_mat(c: vec3<i32>, d: vec3<i32>, off: u32) -> u32 {
    if (any(c < vec3<i32>(0)) || any(c >= d)) {
        return 0u;
    }
    let i = u32(c.x + d.x * (c.y + d.y * c.z));
    return (pool[off + (i >> 1u)] >> ((i & 1u) * 16u)) & 0xFFFFu;
}

// Material at a cell of a grid (world: dims = P.grid_dims, ibase = 0; or a
// body: brick dims and index base, or with FLAT_BIT cell dims and pool word).
fn mat_at(c: vec3<i32>, d: vec3<i32>, ibase: u32) -> u32 {
    if ((ibase & FLAT_BIT) != 0u) {
        return flat_mat(c, d, ibase & ~FLAT_BIT);
    }
    let b = vec3<i32>(floor(vec3<f32>(c) / 8.0));
    let e = brick_entry(b, d, ibase);
    if (e == 0u) {
        return 0u;
    }
    return cell_mat(e, c - b * 8);
}

fn next_t(cell: vec3<i32>, scale: i32, step: vec3<i32>, o: vec3<f32>, inv: vec3<f32>) -> vec3<f32> {
    let b = vec3<f32>((cell + select(vec3<i32>(0), vec3<i32>(1), step > vec3<i32>(0))) * scale);
    let r = (b - o) * inv;
    return select(r, vec3<f32>(INF), step == vec3<i32>(0));
}

fn first_axis_normal(mask: vec3<bool>, step: vec3<i32>) -> vec3<i32> {
    // Keep X/Y/Z tie priority without branching on each ray step.
    let yz = select(vec3<i32>(0, 0, -step.z), vec3<i32>(0, -step.y, 0), mask.y);
    return select(yz, vec3<i32>(-step.x, 0, 0), mask.x);
}

// Direction-aware cell lookup (a point on a boundary belongs to the cell the ray moves into).
fn cell_at(p: vec3<f32>, step: vec3<i32>) -> vec3<i32> {
    // ceil(p) - 1 = ~floor(-p), including exact grid boundaries.
    let negative = step < vec3<i32>(0);
    let cell = vec3<i32>(floor(select(p, -p, negative)));
    return select(cell, ~cell, negative);
}

// How far a leaf cell has swayed in the wind (cells): smooth over space and
// time, so a clump moves together, a little more in the gusts.
fn leaf_sway(c: vec3<i32>) -> vec3<f32> {
    let t = P.sun_dir.w;
    let p = vec3<f32>(c) / (10.0 * f32(max(P.resolution.w, 1u))); // metres
    let w = P.sway.zw;
    let along = dot(p.xz, w);
    let gust = 0.6 + 0.4 * sin(t * 0.7 - along * 0.35);
    let s1 = sin(t * 1.9 - along * 0.9 + p.y * 0.6);
    let s2 = sin(t * 2.7 + p.x * 1.3 - p.z * 1.1 + p.y * 0.8);
    // each cluster of leaves (30 cm) flutters on its own besides: its own
    // phase and pace, harder in the gusts
    let k = vec3<i32>(floor(p / 0.3));
    let ph = hash3(k) * 6.2832;
    let pace = 2.6 + 1.8 * hash3(k + vec3<i32>(17, 5, 31));
    let s3 = sin(t * pace + ph);
    let s4 = sin(t * pace * 1.37 + ph * 2.1);
    let flutter = 0.55 * gust * vec3<f32>(s3, 0.5 * s4, s4 - 0.3 * s3);
    return P.sway.x * (gust * vec3<f32>(w.x * s1 - 0.35 * w.y * s2, 0.25 * s2, w.y * s1 + 0.35 * w.x * s2) + flutter);
}

// Whether a leaf cell sways (the camera's rays only, so shadows and the
// rest keep the cells where they are).
fn sways(m: u32, near: f32) -> bool {
    return near > 0.0 && P.sway.x > 0.0 && (u32(palette[m].w) & MAT_FLAG_FOLIAGE) != 0u;
}

// Diffuse sky rays transmit foliage. In the common air/leaf brick every
// occupied cell shares one palette entry, so the entire brick transmits.
fn foliage_brick(entry: u32) -> bool {
    if (entry == 0u) { return false; }
    var mat = entry & 0xFFFFu;
    if ((entry & UNIFORM_BIT) == 0u) {
        let header = pool[entry - 1u];
        if ((header & 0xFFu) != 0u) { return false; }
        mat = pool[entry + select(16u, 0u, (header & PACKED_FULL) != 0u)] & 0xFFFFu;
    }
    return (u32(palette[mat].w) & MAT_FLAG_FOLIAGE) != 0u;
}

fn trace(o: vec3<f32>, d: vec3<f32>, max_steps: u32) -> Hit {
    return trace_levels(o, d, 0.0, -1, 0, INF, max_steps, 0.0, false, INF, 0.0, false).h;
}

// `near`: foliage cells entered closer than this are passed through (the
// camera ray of a player walking through leaves). INF transmits diffuse
// skylight through foliage; zero keeps it opaque for direct shadows.
fn trace_grid(o: vec3<f32>, d: vec3<f32>, max_steps: u32, dims: vec3<i32>, ibase: u32, near: f32) -> Hit {
    var h: Hit;
    h.hit = false;
    h.limit = false;
    h.steps = 0u;
    h.water_t = -1.0;
    h.water_x = -1.0;
    h.t = INF;

    let zero = d == vec3<f32>(0.0);
    let safe = select(d, vec3<f32>(1.0), zero);
    let inv = select(vec3<f32>(1.0) / safe, vec3<f32>(INF), zero);
    let size = vec3<f32>(dims * 8);

    // slab test against [0, size)
    var t0 = -INF;
    var t1 = INF;
    var entry_axis = -1;
    for (var a = 0; a < 3; a++) {
        if (zero[a]) {
            if (o[a] < 0.0 || o[a] >= size[a]) { return h; }
            continue;
        }
        let ta = (0.0 - o[a]) * inv[a];
        let tb = (size[a] - o[a]) * inv[a];
        let n = min(ta, tb);
        let f = max(ta, tb);
        if (n > t0) { t0 = n; entry_axis = a; }
        t1 = min(t1, f);
    }
    var t = max(t0, 0.0);
    if (t1 < t) { return h; }

    let step = vec3<i32>(sign(d));
    var bcell = clamp(cell_at((o + d * t) / 8.0, step), vec3<i32>(0), dims - vec3<i32>(1));
    var normal = vec3<i32>(0);
    if (t0 > 0.0 && entry_axis >= 0) {
        normal[entry_axis] = -step[entry_axis];
    }

    var steps = 0u;
    loop {
        var g = 1u; // bodies: no group level
        var entry = 0u;
        if (ibase == 0u) {
            g = group_entry(bcell >> vec3<u32>(2), dims);
            entry = page_entry(g, bcell);
        } else {
            entry = bindex[ibase + u32(bcell.x + bcell.y * dims.x + bcell.z * dims.x * dims.y)];
        }
        if (entry == 0u && h.water_t >= 0.0 && h.water_x < 0.0) {
            h.water_x = t; // left the water into an empty brick
        }
        // all-water group or brick: nothing to hit inside, note the water
        // entry and cross it in one step (32 or 8 cells)
        let water_g = ibase == 0u && g == (UNIFORM_BIT | MAT_WATER);
        let water_b = entry == (UNIFORM_BIT | MAT_WATER);
        if (water_b && h.water_t < 0.0) { h.water_t = t; }
        let leaf_group = near == INF && (g & UNIFORM_BIT) != 0u && (u32(palette[g & 0xFFFFu].w) & MAT_FLAG_FOLIAGE) != 0u;
        if (g == 0u || water_g || leaf_group) {
            // step over the whole empty group of 4x4x4 bricks
            steps += 1u;
            if (steps > max_steps) { h.limit = true; h.steps = steps; return h; }
            let group = bcell >> vec3<u32>(2);
            let tg = next_t(group, 32, step, o, inv);
            let mg = min(tg.x, min(tg.y, tg.z));
            let gmask = tg == vec3<f32>(mg);
            t = mg;
            let glo = (group + step * select(vec3<i32>(0), vec3<i32>(1), gmask)) * 4;
            normal = first_axis_normal(gmask, step);
            bcell = clamp(cell_at((o + d * t) / 8.0, step), glo, glo + vec3<i32>(3));
            if (any(vec3<u32>(bcell) >= vec3<u32>(dims))) {
                h.steps = steps;
                return h;
            }
            continue;
        }
        if (entry != 0u && !water_b && !(near == INF && foliage_brick(entry))) {
            let base = bcell * 8;
            var c = clamp(cell_at(o + d * t, step) - base, vec3<i32>(0), vec3<i32>(7));
            var tc = t;
            var n = normal;
            var header = PACKED_FULL;
            if ((entry & UNIFORM_BIT) == 0u) { header = pool[entry - 1u]; }
            let sparse = (header & PACKED_FULL) == 0u;
            loop {
                steps += 1u;
                if (steps > max_steps) { h.limit = true; h.steps = steps; return h; }
                var m = 0u;
                if (sparse) {
                    let i = u32(c.x + c.y * 8 + c.z * 64);
                    if (((pool[entry + (i >> 5u)] >> (i & 31u)) & 1u) != 0u) {
                        m = packed_material(header, entry + 16u, i);
                    }
                } else {
                    m = cell_mat(entry, c);
                }
                if (blocks_ray(m) && (tc >= near || (u32(palette[m].w) & MAT_FLAG_FOLIAGE) == 0u) && !passes_glass(m, tc)) {
                    h.hit = true;
                    h.cell = base + c;
                    h.normal = n;
                    h.t = tc;
                    h.mat = m;
                    h.steps = steps;
                    return h;
                }
                if (m == MAT_WATER) {
                    if (h.water_t < 0.0) { h.water_t = tc; }
                } else if (h.water_t >= 0.0 && h.water_x < 0.0) {
                    h.water_x = tc;
                }
                let tm = next_t(base + c, 1, step, o, inv);
                let mn = min(tm.x, min(tm.y, tm.z));
                let mask = tm == vec3<f32>(mn);
                tc = mn;
                c += step * select(vec3<i32>(0), vec3<i32>(1), mask);
                n = first_axis_normal(mask, step);
                if (any(vec3<u32>(c) >= vec3<u32>(8u))) { break; }
            }
        }
        steps += 1u;
        if (steps > max_steps) { h.limit = true; h.steps = steps; return h; }
        let tm = next_t(bcell, 8, step, o, inv);
        let mn = min(tm.x, min(tm.y, tm.z));
        let mask = tm == vec3<f32>(mn);
        t = mn;
        bcell += step * select(vec3<i32>(0), vec3<i32>(1), mask);
        normal = first_axis_normal(mask, step);
        if (any(vec3<u32>(bcell) >= vec3<u32>(dims))) {
            h.steps = steps;
            return h;
        }
    }
    return h;
}

// ---------------------------------------------------------------------------
// Coarse levels (papinvox_core::lod): level k has cells 2^shift fine cells wide
// in a box of its own (its window); all of them sit in one buffer, each a
// group table and a brick pool laid out like the world's. Positions passed
// to these functions are in the level's own cells, from its window's corner.
@group(0) @binding(29) var<storage, read> lod_data: array<u32>;
// The far land in fine cells around the eye, level 0 when lod_head.y is 1.
@group(0) @binding(30) var<storage, read> near_data: array<u32>;

// Word i of level k's group table and pool.
fn lw(k: i32, i: u32) -> u32 {
    if (k < P.lod_head.y) { return near_data[i]; }
    return lod_data[i];
}

fn lod_scale(k: i32) -> f32 {
    return f32(1u << u32(P.lod[3 * k].w));
}

fn lod_corner(k: i32) -> vec3<f32> {
    return vec3<f32>(P.lod[3 * k].xyz);
}

// The entry of brick b (0: empty or outside the window).
fn lod_brick(k: i32, b: vec3<i32>) -> u32 {
    let d = P.lod[3 * k + 1].xyz;
    if (any(b < vec3<i32>(0)) || any(b >= d)) { return 0u; }
    let gd = (d + vec3<i32>(3)) / 4;
    let q = b >> vec3<u32>(2);
    let g = lw(k, u32(P.lod[3 * k + 1].w) + u32(q.x + q.y * gd.x + q.z * gd.x * gd.y));
    if (g == 0u || (g & UNIFORM_BIT) != 0u) { return g; }
    let r = b & vec3<i32>(3);
    return lw(k, u32(P.lod[3 * k + 2].x) + g - 1u + u32(r.x + r.y * 4 + r.z * 16));
}

// cell_mat for a record in level k's pool
fn lod_cell(k: i32, entry: u32, c: vec3<i32>) -> u32 {
    if ((entry & UNIFORM_BIT) != 0u) {
        return entry & 0xFFFFu;
    }
    let off = u32(P.lod[3 * k + 2].x) + entry - 1u;
    let i = u32(c.x + c.y * 8 + c.z * 64);
    let hdr = lw(k, off);
    var base = off + 1u;
    if ((hdr & PACKED_FULL) == 0u) {
        if (((lw(k, base + (i >> 5u)) >> (i & 31u)) & 1u) == 0u) {
            return 0u;
        }
        base += 16u;
    }
    return packed_lod_material(k, hdr, base, i);
}

fn packed_lod_material(k: i32, hdr: u32, base: u32, i: u32) -> u32 {
    let b = hdr & 0xFFu;
    if (b == 0u) {
        return lw(k, base) & 0xFFFFu;
    }
    let idx_start = base + (((hdr >> 8u) & 0x1FFu) + 1u) / 2u;
    let bit = i * b;
    let idx = (lw(k, idx_start + (bit >> 5u)) >> (bit & 31u)) & ((1u << b) - 1u);
    if (b == 16u) {
        return idx;
    }
    return (lw(k, base + (idx >> 1u)) >> ((idx & 1u) * 16u)) & 0xFFFFu;
}

fn lod_mat(k: i32, c: vec3<i32>) -> u32 {
    let b = vec3<i32>(floor(vec3<f32>(c) / 8.0));
    let e = lod_brick(k, b);
    if (e == 0u) { return 0u; }
    return lod_cell(k, e, c - b * 8);
}

// Preserve motion on large leaf voxels whose outline remains visible
// farther away. At 2.5 cm and finer, fade from five to eight metres.
fn sway_range() -> f32 {
    return 80.0 * f32(max(P.resolution.w, 4u));
}

// Skip the three neighbour reads and box test when motion has faded.
fn sway_visible(t: f32) -> bool {
    return t < sway_range() && t * 2.0 * P.cam_pos.w < 0.7 * f32(P.resolution.y);
}

// (`t`: distance, cells): a sway of part of a pixel only makes the outline
// flicker.
fn leaf_sway_at(cell: vec3<i32>, t: f32) -> vec3<f32> {
    let px_cells = t * 2.0 * P.cam_pos.w / f32(P.resolution.y);
    let range = sway_range();
    return leaf_sway(cell) * (1.0 - smoothstep(0.3, 0.7, px_cells)) * (1.0 - smoothstep(0.625 * range, range, t));
}

// Positive ray interval inside a grid. A miss gives an empty interval.
fn grid_span(o: vec3<f32>, d: vec3<f32>, size: vec3<f32>) -> vec2<f32> {
    var t0 = 0.0;
    var t1 = INF;
    for (var a = 0; a < 3; a++) {
        if (d[a] == 0.0) {
            if (o[a] < 0.0 || o[a] >= size[a]) { return vec2<f32>(INF, 0.0); }
            continue;
        }
        let ta = (0.0 - o[a]) / d[a];
        let tb = (size[a] - o[a]) / d[a];
        t0 = max(t0, min(ta, tb));
        t1 = min(t1, max(ta, tb));
    }
    return vec2<f32>(t0, t1);
}

// ---------------------------------------------------------------------------
// Rays through the land: the fine grid (level -1), the near land and the
// coarse levels, in one loop.
//
// What a ray costs on the GPU is less its steps than the registers and the
// instructions of the loop they are taken in: many registers leave few rays
// in flight to hide the memory's delay, and a large loop does not fit the
// instruction cache. So there is one small loop for every level, and it
// holds little: a ray is mirrored to go up all three axes (cell c is ~c
// where it went down, which keeps the bounds of bricks and blocks), the
// block of 4x4x4 cells it is in is kept as two words of bits, and the face it
// came in through is worked out only once it has hit something.
// Each turn crosses the largest empty cube around the cell: a group of
// bricks (32 cells), a brick (8), a block (4), an eighth of one (2) or a cell.

struct LodHit {
    h: Hit,
    k: i32, // level of the hit, -1 = the fine grid (or none)
    leaf: bool, // stopped at a leaf that sways (trace_levels)
};

// What the beam of this workgroup's tile found clear (read_beam).
var<workgroup> tile_beam: array<f32, BEAM_SLOTS>;

// The buffer a level's bricks are in: 0 the fine grid's, 1 the near land's,
// 2 the coarse levels'.
fn land_buffer(k: i32) -> u32 {
    return select(select(2u, 1u, k < P.lod_head.y), 0u, k < 0);
}

fn land_word(src: u32, i: u32) -> u32 {
    if (src == 0u) { return pool[i]; }
    if (src == 1u) { return near_data[i]; }
    return lod_data[i];
}

// Entry `i` of a group table.
fn land_group(src: u32, i: u32) -> u32 {
    if (src == 0u) { return bindex[i]; }
    return land_word(src, i);
}

// The entry of a brick (`slot` of the 64 in group `g`), and one less than
// the cells across the cube it holds for: the brick or the whole group.
fn land_entry(src: u32, table: u32, pool0: u32, g: u32, slot: u32) -> vec2<u32> {
    let e = land_group(src, table + g);
    if (e == 0u || (e & UNIFORM_BIT) != 0u) { return vec2<u32>(e, 31u); }
    return vec2<u32>(land_word(src, pool0 + e - 1u + slot), 7u);
}

// The occupancy of block `h` (0 or 1 each way) of a brick record, a bit a
// cell: x + 8y + 4(z & 1), slices 0 and 1 in the first word. The record's
// words 2z + y/4 hold 8x4 cells each.
fn land_block(src: u32, rec: u32, h: vec3<u32>) -> vec2<u32> {
    let w = rec + 1u + 8u * h.z + h.y;
    var head: u32;
    var a: vec4<u32>;
    if (src == 0u) {
        head = pool[rec];
        a = vec4<u32>(pool[w], pool[w + 2u], pool[w + 4u], pool[w + 6u]);
    } else if (src == 1u) {
        head = near_data[rec];
        a = vec4<u32>(near_data[w], near_data[w + 2u], near_data[w + 4u], near_data[w + 6u]);
    } else {
        head = lod_data[rec];
        a = vec4<u32>(lod_data[w], lod_data[w + 2u], lod_data[w + 4u], lod_data[w + 6u]);
    }
    if ((head & PACKED_FULL) != 0u) { return vec2<u32>(0xFFFFFFFFu); }
    let quads = (a >> vec4<u32>(4u * h.x)) & vec4<u32>(0x0F0F0F0Fu);
    return quads.xz | (quads.yw << vec2<u32>(4u));
}

// Material of cell `i` of a brick known to be solid or water there.
fn land_material(src: u32, pool0: u32, entry: u32, i: u32) -> u32 {
    if ((entry & UNIFORM_BIT) != 0u) { return entry & 0xFFFFu; }
    let rec = pool0 + entry - 1u;
    let head = land_word(src, rec);
    let base = rec + select(17u, 1u, (head & PACKED_FULL) != 0u);
    let b = head & 0xFFu;
    var pair = 0u;
    if (b != 0u) {
        let bit = i * b;
        let idx = (land_word(src, base + (((head >> 8u) & 0x1FFu) + 1u) / 2u + (bit >> 5u)) >> (bit & 31u)) & ((1u << b) - 1u);
        if (b == 16u) { return idx; }
        pair = idx;
    }
    return (land_word(src, base + (pair >> 1u)) >> ((pair & 1u) * 16u)) & 0xFFFFu;
}

// What cell c of level k holds (air past its window).
fn level_mat(k: i32, c: vec3<i32>) -> u32 {
    let b = c >> vec3<u32>(3u);
    var dims = P.grid_dims.xyz;
    var table = 0u;
    var pool0 = 0u;
    if (k >= 0) {
        dims = P.lod[3 * k + 1].xyz;
        table = u32(P.lod[3 * k + 1].w);
        pool0 = u32(P.lod[3 * k + 2].x);
    }
    if (any(bitcast<vec3<u32>>(b) >= bitcast<vec3<u32>>(dims))) { return 0u; }
    let src = land_buffer(k);
    let q = b >> vec3<u32>(2u);
    let gd = (dims + 3) >> vec3<u32>(2u);
    let l = b & vec3<i32>(3);
    let e = land_entry(src, table, pool0, u32(q.x + gd.x * (q.y + gd.y * q.z)), u32(l.x + l.y * 4 + l.z * 16)).x;
    if (e == 0u) { return 0u; }
    let v = vec3<u32>(c & vec3<i32>(7));
    if ((e & UNIFORM_BIT) == 0u) {
        let bits = land_block(src, pool0 + e - 1u, v >> vec3<u32>(2u));
        let word = select(bits.x, bits.y, (v.z & 2u) != 0u);
        if (((word >> ((v.x & 3u) + 8u * (v.y & 3u) + 4u * (v.z & 1u))) & 1u) == 0u) { return 0u; }
    }
    return land_material(src, pool0, e, v.x + 8u * v.y + 64u * v.z);
}

struct Box {
    lo: vec3<f32>,
    hi: vec3<f32>,
};

// A leaf cell of the fine grid (k < 0) or the near land, swayed: its exposed
// faces bend into the cell. Faces shared with another solid stay joined,
// including across bricks.
fn sway_box(k: i32, cell: vec3<i32>, t: f32) -> Box {
    var place = cell;
    if (k >= 0) { place += vec3<i32>(lod_corner(0)); }
    let sway = leaf_sway_at(place, t);
    var s: Box;
    s.lo = vec3<f32>(cell);
    s.hi = s.lo + 1.0;
    for (var a = 0u; a < 3u; a++) {
        let axis = vec3<u32>(0u, 1u, 2u) == vec3<u32>(a);
        let side = select(vec3<i32>(0), select(vec3<i32>(1), vec3<i32>(-1), sway > vec3<f32>(0.0)), axis);
        if (!blocks_ray(level_mat(k, cell + side))) {
            let bend = select(vec3<f32>(0.0), sway, axis);
            s.lo += max(bend, vec3<f32>(0.0));
            s.hi += min(bend, vec3<f32>(0.0));
        }
    }
    return s;
}

// The first solid from o along d (fine cells) in levels k0 (-1 the fine
// grid) to k1 - 1. Everywhere along the ray the finest level drawn there
// answers: the fine grid to `reach`, each coarser one twice as far as the
// one before, the last to the end of its window (at INF: all of them). So a
// ray that comes in from outside goes from coarse to fine and out again.
// `near`: leaves entered closer than this are passed through (a player
// walking through them); 0 for all but the camera's rays. `sway`: whether
// leaves sway for them, else the first that does ends the ray (`r.leaf`).
// `stop_at`: nothing past it matters. `lift`: levels coarser than the first
// begin this many of their own cells out, clear of the ground under the
// receiver of a shadow, which their fatter cells may hold. `beam`: whether
// to skip what the tile's beam found clear (`tile_beam`). `from_t`: nothing
// before it is looked at.
fn trace_levels(o: vec3<f32>, d: vec3<f32>, from_t: f32, k0: i32, k1: i32, reach: f32, max_steps: u32, near: f32, sway: bool, stop_at: f32, lift: f32, beam: bool) -> LodHit {
    var r: LodHit;
    r.k = -1;
    r.h.t = INF;
    r.h.water_t = -1.0;
    r.h.water_x = -1.0;
    let down = d < vec3<f32>(0.0);
    let flip = select(vec3<i32>(0), vec3<i32>(-1), down);
    let sg = select(vec3<f32>(1.0), vec3<f32>(-1.0), down);
    let ad = max(abs(d), vec3<f32>(1e-12));
    let inv = 1.0 / ad;

    // the stretch of the ray being walked: its level, that level's table,
    // and where it begins and ends (`to`: fine cells, the rest its own)
    var k = k0;
    var to = from_t;
    var scale = 1.0;
    var start = 0.0;
    var stop = 0.0;
    var src = 0u;
    var table = 0u;
    var pool0 = 0u;
    var dims = vec3<i32>(0);
    var ol = vec3<f32>(0.0);

    var t = 0.0;
    var cell = vec3<i32>(0);
    var moved = 32;          // which bits of the cell the last step changed
    var room = 0;            // one less than the empty cube known round it
    var entry = 0u;          // its brick, and that one's cells (land_block)
    var bits = vec2<u32>(0u);
    var steps = 0u;
    loop {
        if (t >= stop) {
            // the next stretch: the finest level at `to`, up to where it
            // ends or a finer one begins
            var at = to;
            var found = false;
            var next = INF;
            for (var j = k0; j < k1; j++) {
                var s = 1.0;
                var corner = vec3<f32>(0.0);
                var size = P.grid_dims.xyz;
                var end = select(INF, reach, coarse_levels());
                if (j >= 0) {
                    s = lod_scale(j);
                    corner = lod_corner(j);
                    size = P.lod[3 * j + 1].xyz;
                    end = select(reach * s, INF, j == P.lod_head.x - 1);
                }
                let oj = (o / s - corner) * sg;
                let across = vec3<f32>(size * 8);
                let a = (select(vec3<f32>(0.0), -across, down) - oj) * inv;
                let b = (select(across, vec3<f32>(0.0), down) - oj) * inv;
                let lo = max(max(a.x, max(a.y, a.z)) * s, select(0.0, lift * s, j > max(k0, 0)));
                let hi = min(min(b.x, min(b.y, b.z)) * s, min(end, stop_at));
                if (lo <= at && at < hi) {
                    k = j;
                    scale = s;
                    ol = oj;
                    dims = size;
                    to = min(hi, next);
                    found = true;
                    break;
                }
                if (lo > at && lo < hi) { next = min(next, lo); }
            }
            if (!found) {
                if (next >= INF) { break; }
                to = next;
                continue;
            }
            if (beam) {
                // this level is clear from `from_t` (the fine one from the
                // eye) to the distance after it
                var begin = 0.0;
                if (k >= 0) { begin = tile_beam[1u + 2u * u32(k)]; }
                if (at < begin) {
                    to = min(to, begin);
                } else {
                    at = max(at, tile_beam[select(2u + 2u * u32(k), 0u, k < 0)]);
                    if (at >= to) { continue; }
                }
            }
            src = land_buffer(k);
            // (a ray from outside comes to the fine grid from a level)
            table = 0u;
            pool0 = 0u;
            if (k >= 0) {
                table = u32(P.lod[3 * k + 1].w);
                pool0 = u32(P.lod[3 * k + 2].x);
            }
            start = at / scale;
            stop = to / scale;
            t = start;
            // (rounding must not put it a cell outside the window)
            let first = select(vec3<i32>(0), -dims * 8, down);
            cell = clamp(vec3<i32>(floor(ol + ad * t)), first, first + dims * 8 - 1);
            moved = 32;
            steps = 0u;
        }
        steps++;
        if (steps > max_steps) {
            r.h.steps = steps;
            r.h.limit = k < 0;
            if (r.h.limit) { break; }
            t = stop;
            continue;
        }
        let c = cell ^ flip;
        if (moved >= 4) {
            if (moved >= 8) {
                let b = c >> vec3<u32>(3u);
                if (any(bitcast<vec3<u32>>(b) >= bitcast<vec3<u32>>(dims))) {
                    t = stop;
                    continue;
                }
                let q = b >> vec3<u32>(2u);
                let gd = (dims + 3) >> vec3<u32>(2u);
                let l = b & vec3<i32>(3);
                let e = land_entry(src, table, pool0, u32(q.x + gd.x * (q.y + gd.y * q.z)), u32(l.x + l.y * 4 + l.z * 16));
                entry = e.x;
                room = i32(e.y);
                if (entry != 0u && entry != (UNIFORM_BIT | MAT_WATER)) { room = 0; }
            }
            if (room == 0) {
                bits = vec2<u32>(0xFFFFFFFFu);
                if ((entry & UNIFORM_BIT) == 0u) {
                    bits = land_block(src, pool0 + entry - 1u, vec3<u32>(c >> vec3<u32>(2u)) & vec3<u32>(1u));
                }
            }
        }
        var free = room;
        var m = 0u;
        if (room == 0) {
            let l = vec3<u32>(c & vec3<i32>(3));
            let word = select(bits.x, bits.y, l.z > 1u);
            if (((word >> (l.x + 8u * l.y + 4u * (l.z & 1u))) & 1u) != 0u) {
                let v = vec3<u32>(c & vec3<i32>(7));
                m = land_material(src, pool0, entry, v.x + 8u * v.y + 64u * v.z);
                if (blocks_ray(m) && (k >= 0 || t >= near || (u32(palette[m].w) & MAT_FLAG_FOLIAGE) == 0u) && !passes_glass(m, t * scale)) {
                    // the face it came in through, none if it began inside
                    let back = (vec3<f32>(cell) - ol) * inv;
                    var ht = max(back.x, max(back.y, back.z));
                    var side = back == vec3<f32>(ht);
                    var hit = true;
                    if (k < P.lod_head.y && sways(m, near) && sway_visible(t)) {
                        r.leaf = !sway;
                        if (r.leaf) {
                            r.h.t = t * scale;
                            break;
                        }
                        let s = sway_box(k, c, t);
                        // mirrored, a box's lower corner is its upper one's
                        let ta = (select(s.lo, -s.hi, down) - ol) * inv;
                        let tb = (select(s.hi, -s.lo, down) - ol) * inv;
                        ht = max(ta.x, max(ta.y, ta.z));
                        side = ta == vec3<f32>(ht);
                        let least = select(start, near, k < 0);
                        let out = min(tb.x, min(tb.y, tb.z));
                        hit = ht <= out && out > least;
                        t = select(t, max(ht, least), hit);
                    }
                    if (hit) {
                        r.k = k;
                        r.h.hit = true;
                        r.h.cell = c;
                        if (ht >= start && ht > 0.0) { r.h.normal = first_axis_normal(side, vec3<i32>(sg)); }
                        r.h.t = t * scale;
                        r.h.mat = m;
                        r.h.steps = steps;
                        break;
                    }
                }
            } else if ((word & (0x3333u << ((l.x & 2u) + 8u * (l.y & 2u)))) == 0u) {
                free = select(1, 3, (bits.x | bits.y) == 0u);
            }
        }
        if (m == MAT_WATER || (entry == (UNIFORM_BIT | MAT_WATER))) {
            if (r.h.water_t < 0.0) { r.h.water_t = t * scale; }
        } else if (r.h.water_t >= 0.0 && r.h.water_x < 0.0) {
            r.h.water_x = t * scale;
        }
        // out of the cube through its nearest far face
        let top = cell | vec3<i32>(free);
        let far = (vec3<f32>(top + 1) - ol) * inv;
        t = min(far.x, min(far.y, far.z));
        let next = select(clamp(vec3<i32>(floor(ol + ad * t)), cell, top), top + 1, far == vec3<f32>(t));
        let changed = cell ^ next;
        moved = changed.x | changed.y | changed.z;
        cell = next;
    }
    return r;
}

// Fine grid and levels as the camera sees them (trace_levels).
fn trace_landscape(o: vec3<f32>, d: vec3<f32>, reach: f32, max_steps: u32, near: f32, stop_at: f32) -> LodHit {
    return trace_levels(o, d, 0.0, -1, P.lod_head.x, reach, max_steps, near, true, stop_at, 0.0, false);
}

// Is p (fine cells) in the shade along d, through level k and the coarser ones?
fn lod_occluded(p: vec3<f32>, d: vec3<f32>, k0: i32, max_steps: u32) -> bool {
    return trace_levels(p, d, 0.0, k0, P.lod_head.x, INF, max_steps, 0.0, false, INF, 2.5, false).h.hit;
}

// Shade from the land past the fine grid: for a ray from p (fine cells) that
// met nothing inside the grid, from where it leaves the grid on.
fn land_occluded(p: vec3<f32>, d: vec3<f32>, max_steps: u32) -> bool {
    let out = grid_span(p, d, vec3<f32>(P.grid_dims.xyz * 8)).y;
    return lod_occluded(p + d * (out + 0.01), d, 0, max_steps);
}

// Ambient occlusion of a face in level k (-1 the fine grid): how many of the
// eight cells around the one in front of it are solid.
fn land_face_ao(k: i32, cell: vec3<i32>, n: vec3<i32>) -> f32 {
    let u = select(vec3<i32>(1, 0, 0), vec3<i32>(0, 1, 0), n.x != 0);
    let v = select(vec3<i32>(0, 0, 1), vec3<i32>(0, 1, 0), n.z != 0);
    var dims = P.grid_dims.xyz;
    var table = 0u;
    var pool0 = 0u;
    if (k >= 0) {
        dims = P.lod[3 * k + 1].xyz;
        table = u32(P.lod[3 * k + 1].w);
        pool0 = u32(P.lod[3 * k + 2].x);
    }
    let src = land_buffer(k);
    let gd = (dims + 3) >> vec3<u32>(2u);
    // most of the eight share a brick: it is looked up once
    var held = vec3<i32>(-1);
    var entry = 0u;
    var head = 0u;
    var occ = 0.0;
    for (var i = 0; i < 9; i++) {
        if (i == 4) { continue; }
        let a = vec2<i32>(i % 3, i / 3) - 1;
        let c = cell + n + u * a.x + v * a.y;
        let b = c >> vec3<u32>(3u);
        if (any(b != held)) {
            held = b;
            entry = 0u;
            head = 0u;
            if (all(bitcast<vec3<u32>>(b) < bitcast<vec3<u32>>(dims))) {
                let q = b >> vec3<u32>(2u);
                let l = b & vec3<i32>(3);
                entry = land_entry(src, table, pool0, u32(q.x + gd.x * (q.y + gd.y * q.z)), u32(l.x + l.y * 4 + l.z * 16)).x;
                if (entry != 0u && (entry & UNIFORM_BIT) == 0u) { head = land_word(src, pool0 + entry - 1u); }
            }
        }
        if (entry == 0u) { continue; }
        let w = vec3<u32>(c & vec3<i32>(7));
        if ((entry & UNIFORM_BIT) == 0u && (head & PACKED_FULL) == 0u
            && ((land_word(src, pool0 + entry + 2u * w.z + (w.y >> 2u)) >> (w.x + 8u * (w.y & 3u))) & 1u) == 0u) { continue; }
        occ += select(0.15, 0.25, a.x == 0 || a.y == 0) * shades(land_material(src, pool0, entry, w.x + 8u * w.y + 64u * w.z));
    }
    return clamp(1.0 - occ * 0.32, 0.35, 1.0);
}

// A flat body (see flat_mat): one cell step at a time through its box.
fn trace_flat(o: vec3<f32>, d: vec3<f32>, max_steps: u32, dims: vec3<i32>, off: u32, skip_foliage: bool) -> Hit {
    var h: Hit;
    h.hit = false;
    h.limit = false;
    h.steps = 0u;
    h.water_t = -1.0;
    h.water_x = -1.0;
    h.t = INF;
    let zero = d == vec3<f32>(0.0);
    let safe = select(d, vec3<f32>(1.0), zero);
    let inv = select(vec3<f32>(1.0) / safe, vec3<f32>(INF), zero);
    let size = vec3<f32>(dims);
    var t0 = -INF;
    var t1 = INF;
    var entry_axis = -1;
    for (var a = 0; a < 3; a++) {
        if (zero[a]) {
            if (o[a] < 0.0 || o[a] >= size[a]) { return h; }
            continue;
        }
        let ta = (0.0 - o[a]) * inv[a];
        let tb = (size[a] - o[a]) * inv[a];
        let n = min(ta, tb);
        let f = max(ta, tb);
        if (n > t0) { t0 = n; entry_axis = a; }
        t1 = min(t1, f);
    }
    var t = max(t0, 0.0);
    if (t1 < t) { return h; }
    let step = vec3<i32>(sign(d));
    var c = clamp(cell_at(o + d * t, step), vec3<i32>(0), dims - vec3<i32>(1));
    var normal = vec3<i32>(0);
    if (t0 > 0.0 && entry_axis >= 0) {
        normal[entry_axis] = -step[entry_axis];
    }
    var steps = 0u;
    loop {
        steps += 1u;
        if (steps > max_steps) { h.limit = true; h.steps = steps; return h; }
        let m = flat_mat(c, dims, off);
        if (blocks_ray(m) && (!skip_foliage || (u32(palette[m].w) & MAT_FLAG_FOLIAGE) == 0u) && !passes_glass(m, t)) {
            h.hit = true;
            h.cell = c;
            h.normal = normal;
            h.t = t;
            h.mat = m;
            h.steps = steps;
            return h;
        }
        let tm = next_t(c, 1, step, o, inv);
        let mn = min(tm.x, min(tm.y, tm.z));
        let mask = tm == vec3<f32>(mn);
        t = mn;
        c += step * select(vec3<i32>(0), vec3<i32>(1), mask);
        normal = first_axis_normal(mask, step);
        if (any(c < vec3<i32>(0)) || any(c >= dims)) {
            h.steps = steps;
            return h;
        }
    }
    return h;
}

fn hash3(p: vec3<i32>) -> f32 {
    var h = u32(p.x) * 73856093u ^ u32(p.y) * 19349663u ^ u32(p.z) * 83492791u;
    h ^= h >> 13u;
    h *= 0x5bd1e995u;
    h ^= h >> 15u;
    return f32(h & 0xFFFFu) / 65535.0;
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    let q = vec2<u32>(vec2<i32>(p));
    var h = q.x * 1597334677u ^ q.y * 3812015801u;
    h ^= h >> 15u;
    h *= 0x2c1b3c6du;
    h ^= h >> 12u;
    let a = f32(h & 0xFFFFu) / 65535.0;
    let b = f32(h >> 16u) / 65535.0;
    return vec2<f32>(a, b);
}

// One layer of moving light lines: the F2 - F1 edge distance of a Voronoi
// pattern whose feature points circle slowly. Bright where cells meet.
fn caustic_layer(p: vec2<f32>, t: f32) -> f32 {
    let ip = floor(p);
    let fp = p - ip;
    var d1 = 8.0;
    var d2 = 8.0;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let g = vec2<f32>(f32(i), f32(j));
            let r = hash22(ip + g);
            let o = vec2<f32>(0.5) + 0.38 * vec2<f32>(sin(t * (0.7 + 0.5 * r.y) + 6.2831 * r.x), cos(t * (0.6 + 0.5 * r.x) + 6.2831 * r.y));
            let v = g + o - fp;
            let d = dot(v, v);
            if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) { d2 = d; }
        }
    }
    let e = sqrt(d2) - sqrt(d1);
    return pow(1.0 - smoothstep(0.0, 0.32, e), 3.0);
}

// Caustic brightness at a surface point p (10 cm units, xz), 0..~2.
fn caustics(p: vec2<f32>, t: f32) -> f32 {
    let a = caustic_layer(p * 0.23 + vec2<f32>(t * 0.05, t * 0.03), t * 0.9);
    let b = caustic_layer(p * 0.37 + vec2<f32>(-t * 0.04, t * 0.06) + vec2<f32>(17.3, 5.1), t * 1.1 + 2.0);
    return min(2.0, a * 0.55 + b * 0.45 + a * b * 2.2);
}

// A ray entering a water voxel hits an integer plane. Choose the
// nearest crossing in ray time, ignoring axes parallel to the ray.
// Both daylight and shading must see the same face, including above
// the horizon and when two faces meet.
fn water_face(p: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let speed = abs(d);
    let epsilon = vec3<f32>(1e-6);
    let dt = select(vec3<f32>(INF), abs(p - round(p)) / max(speed, epsilon), speed > epsilon);
    if (dt.y <= min(dt.x, dt.z)) { return vec3<f32>(0.0, -sign(d.y), 0.0); }
    if (dt.x < dt.z) { return vec3<f32>(-sign(d.x), 0.0, 0.0); }
    return vec3<f32>(0.0, 0.0, -sign(d.z));
}

// Calm water surface normal: a few directional waves, analytic gradient.
fn water_normal(p: vec2<f32>, t: f32, dist: f32) -> vec3<f32> {
    var g = vec2<f32>(0.0);
    // (direction xy, wavenumber per 10 cm, amplitude); speeds in sp
    let w0 = vec4<f32>(0.8, 0.6, 0.55, 0.010);
    let w1 = vec4<f32>(-0.4, 0.92, 0.95, 0.007);
    let w2 = vec4<f32>(0.2, -0.98, 1.6, 0.005);
    let w3 = vec4<f32>(-0.9, -0.43, 2.4, 0.003);
    let ws = array<vec4<f32>, 4>(w0, w1, w2, w3);
    let sp = vec4<f32>(1.1, 1.5, 2.1, 2.7);
    // flatten with distance: at grazing angles the fresnel term turns any
    // slope into bright bands, and small waves would shimmer
    let fade_big = 1.0 / (1.0 + dist * 0.012);
    let fade_small = 1.0 / (1.0 + dist * 0.035);
    for (var k = 0; k < 4; k++) {
        let w = ws[k];
        let d = normalize(w.xy);
        let ph = dot(p, d) * w.z + t * sp[k];
        let a = w.w * w.z * select(fade_big, fade_small, k >= 2);
        g += d * (a * cos(ph) * 10.0);
    }
    return normalize(vec3<f32>(-g.x, 1.0, -g.y));
}

// Ripple height at texel t (world texels), zero outside the window (a
// power-of-two torus: `%` of a negative integer is undefined in Vulkan).
fn ripple_at(t: vec2<i32>) -> f32 {
    let o = vec2<i32>(P.ripple.xy);
    let n = i32(P.ripple.w);
    if (any(t < o) || any(t >= o + vec2<i32>(n))) { return 0.0; }
    return textureLoad(ripples, t & vec2<i32>(n - 1), 0).x;
}

// Ripple slope (height per texel) at a point given in cells, bilinear.
fn ripple_slope(p: vec2<f32>) -> vec2<f32> {
    if (P.ripple.z <= 0.0) { return vec2<f32>(0.0); }
    let u = p / P.ripple.z - vec2<f32>(0.5);
    let i = vec2<i32>(floor(u));
    let f = u - floor(u);
    let h00 = ripple_at(i);
    let h10 = ripple_at(i + vec2<i32>(1, 0));
    let h01 = ripple_at(i + vec2<i32>(0, 1));
    let h11 = ripple_at(i + vec2<i32>(1, 1));
    let dx = mix(h10 - h00, h11 - h01, f.y);
    let dz = mix(h01 - h00, h11 - h10, f.x);
    return vec2<f32>(dx, dz);
}

// How much of the day is left: 1 in daylight, 0 at night.
fn day_amount() -> f32 {
    return 1.0 - P.key_light.w;
}

// The sky without clouds (also the colour of the far haze).
fn sky_base(d: vec3<f32>) -> vec3<f32> {
    let sun = normalize(P.sky_sun.xyz);
    let up = clamp(d.y, -1.0, 1.0);
    var c = mix(vec3<f32>(0.55, 0.68, 0.85), vec3<f32>(0.12, 0.30, 0.68), pow(max(up, 0.0), 0.6));
    // below the horizon: far haze, not a floor (the world ends there)
    c = mix(c, vec3<f32>(0.40, 0.50, 0.64), clamp(-up * 3.0, 0.0, 1.0));
    let s = max(dot(d, sun), 0.0);
    // the sun's disc and glow, gone once it has set
    let up_sun = smoothstep(-0.06, 0.02, sun.y);
    c += vec3<f32>(1.0, 0.85, 0.6) * (pow(s, 900.0) * 12.0 + pow(s, 12.0) * 0.25) * up_sun;
    // a low sun warms the horizon on its side
    let low = 1.0 - smoothstep(0.1, 0.6, sun.y);
    let toward = pow(max(dot(normalize(vec2<f32>(d.x, d.z) + vec2<f32>(1e-5)), normalize(sun.xz + vec2<f32>(1e-5))), 0.0), 3.0);
    let h = pow(1.0 - abs(up), 6.0) * toward;
    c = mix(c, vec3<f32>(1.0, 0.72, 0.42), h * low * 0.6);
    // dusk: the sky darkens from the top, the horizon on the sun's side glows longest
    let dusk = smoothstep(-0.22, 0.08, sun.y);
    let glow = pow(1.0 - abs(up), 4.0) * (0.35 + 0.65 * toward) * smoothstep(-0.25, -0.02, sun.y) * (1.0 - smoothstep(-0.02, 0.15, sun.y));
    var night = mix(vec3<f32>(0.006, 0.010, 0.022), vec3<f32>(0.0015, 0.003, 0.010), pow(max(up, 0.0), 0.5));
    night += vec3<f32>(0.55, 0.28, 0.12) * glow;
    if (up > 0.0) {
        // stars: one in a few hundred cells of a direction grid, twinkling a little
        let k = vec2<f32>(atan2(d.z, d.x), asin(up)) * 160.0;
        let cell = floor(k);
        let hsh = hash3(vec3<i32>(i32(cell.x), i32(cell.y), 7));
        if (hsh > 0.994) {
            let at = cell + vec2<f32>(0.25) + 0.5 * vec2<f32>(fract(hsh * 37.0), fract(hsh * 91.0));
            let r = length(k - at);
            let tw = 0.75 + 0.25 * sin(P.sun_dir.w * (1.5 + 3.0 * fract(hsh * 13.0)) + hsh * 40.0);
            night += vec3<f32>(0.9, 0.95, 1.0) * (1.0 - smoothstep(0.08, 0.3, r)) * (hsh - 0.994) * 180.0 * tw * smoothstep(0.0, 0.15, up);
        }
    }
    // the moon, opposite the sun
    let m = max(dot(d, -sun), 0.0);
    night += vec3<f32>(0.75, 0.8, 0.9) * (smoothstep(0.99985, 0.99992, m) * 3.0 + pow(m, 60.0) * 0.04);
    let out = mix(night, c * mix(vec3<f32>(1.0, 0.75, 0.6), vec3<f32>(1.0), smoothstep(0.0, 0.25, sun.y)), dusk);
    // rain: a flat grey
    let grey = vec3<f32>(dot(out, vec3<f32>(0.2126, 0.7152, 0.0722))) * vec3<f32>(0.62, 0.65, 0.70);
    return mix(out, grey, P.lights_f.w * 0.75);
}

// Clouds: a layer of voxels CLOUD_CELL metres across from CLOUD_LO to
// CLOUD_HI metres above the bottom of the world, drifting with the wind. A
// cloud voxel is filled where the recipes' noise volume, at two scales,
// rises over a cut set by the cloud cover.
const CLOUD_CELL: f32 = 20.0;
const CLOUD_LO: f32 = 560.0;  // (whole cloud voxels up; over the mountains)
const CLOUD_HI: f32 = 720.0;

// Density 0..1 at pm (metres, in the drifting frame of the clouds).
fn cloud_density(pm: vec3<f32>) -> f32 {
    let cover = P.sky_sun.w;
    let h = clamp((pm.y - CLOUD_LO) / (CLOUD_HI - CLOUD_LO), 0.0, 1.0);
    let big = textureSampleLevel(look_noise_tex, look_samp, LOOK_NOISE_TILT * (pm * vec3<f32>(1.0, 1.6, 1.0) / 4200.0), 0.0).r;
    let mid = textureSampleLevel(look_noise_tex, look_samp, (pm * vec3<f32>(1.0, 1.3, 1.0) + vec3<f32>(311.0, 0.0, 97.0)) / 1100.0, 0.0).r;
    let v = big * 0.62 + mid * 0.38;
    // flat bottoms, rounded tops: the cut rises with height
    // Thick banks have lower bases than thin wisps. Varying the base
    // across the layer breaks up a single flat underside overhead.
    let base = 0.03 + 0.28 * (1.0 - mid);
    let rise = smoothstep(base - 0.08, base + 0.12, h) * (1.0 - smoothstep(0.4, 1.0, h));
    // (the two scales together stay near 0.5: the cover moves the cut)
    let thr = 0.64 - cover * 0.32;
    return clamp((v - thr) * 8.0, 0.0, 1.0) * rise;
}

// The density of cloud voxel `c` (0 = empty), thin ones dropping out at
// random so the edges are ragged.
fn cloud_cell(c: vec3<i32>) -> f32 {
    let den = cloud_density((vec3<f32>(c) + vec3<f32>(0.5)) * CLOUD_CELL);
    if (den <= 0.0 || (den < 0.3 && hash3(c + vec3<i32>(0, 977, 0)) > den * 3.3)) { return 0.0; }
    return den;
}

// The camera (grid-local cells) in the clouds' drifting frame, metres.
fn cloud_frame(o: vec3<f32>) -> vec3<f32> {
    return o / (10.0 * f32(max(P.resolution.w, 1u))) + vec3<f32>(P.lights_f.y, 0.0, P.lights_f.z);
}

// The clouds along a view ray from o (grid-local cells): their colour (rgb)
// and how much of what is behind shows (w). The ray steps through the cloud
// voxels; each filled one is a cube lit face by face by the key light (in
// the shadow of the voxels above it towards the light) and the sky.
fn clouds(o: vec3<f32>, d: vec3<f32>) -> vec4<f32> {
    if (P.sky_sun.w <= 0.001 || d.y < 0.01) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let om = cloud_frame(o);
    let t0 = max((CLOUD_LO - om.y) / d.y, 0.0);
    let t_end = min((CLOUD_HI - om.y) / d.y, t0 + 6000.0);
    if (t_end <= t0) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let key = normalize(P.sun_dir.xyz);
    let kc = P.key_light.rgb;
    let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
    let zen = sky_base(vec3<f32>(0.0, 1.0, 0.0));
    let hor = sky_base(normalize(vec3<f32>(1.0, 0.1, 0.3)));
    // light from the sky around, mostly grey: on top, on the sides, beneath
    let amb_top = mix(vec3<f32>(dot(zen, lum)), zen, 0.3) * 1.8 + kc * 0.05;
    let amb_bot = mix(vec3<f32>(dot(hor, lum)), hor, 0.2) * 0.62;
    // a little light through the cloud towards the eye near the light (silver lining)
    let fwd = pow(max(dot(d, key), 0.0), 8.0);
    // grid walk (in cloud voxels)
    let p0 = om + d * (t0 + 0.01);
    var cell = vec3<i32>(floor(p0 / CLOUD_CELL));
    let stp = vec3<i32>(sign(d));
    let inv = 1.0 / select(d, vec3<f32>(1e-6), abs(d) < vec3<f32>(1e-6));
    var tmax = ((vec3<f32>(cell) + max(vec3<f32>(stp), vec3<f32>(0.0))) * CLOUD_CELL - om) * inv;
    let tdelta = abs(CLOUD_CELL * inv);
    var t = t0;
    var n = vec3<f32>(0.0, -1.0, 0.0); // the face the ray came in through
    var tr = 1.0;
    var lit = vec3<f32>(0.0);
    var first = -1.0;
    for (var i = 0; i < 96; i++) {
        if (t > t_end || tr < 0.03) { break; }
        let den = cloud_cell(cell);
        if (den > 0.0) {
            if (first < 0.0) { first = t; }
            let hp = om + d * t;
            // shadow: the voxels towards the light
            var occ = 0.0;
            for (var j = 1; j <= 3; j++) {
                let q = hp + key * (CLOUD_CELL * (f32(j) - 0.3)) - n * 0.5;
                if (cloud_cell(vec3<i32>(floor(q / CLOUD_CELL))) > 0.0) { occ += 1.0; }
            }
            let sh = exp(-occ * 0.9);
            let ndl = max(dot(n, key), 0.0);
            // tops take the sky, sides half of it, undersides what the ground sends up
            let amb = mix(amb_bot, amb_top, n.y * 0.5 + 0.5) * (0.8 + 0.2 * sh);
            var col = 0.95 * (kc * (ndl * 0.4 + fwd * 0.12) * sh + amb);
            col *= 1.0 - 0.55 * P.lights_f.w;
            let alpha = 0.35 + 0.63 * den;
            lit += tr * alpha * col;
            tr *= 1.0 - alpha;
        }
        // next voxel
        if (tmax.x < tmax.y && tmax.x < tmax.z) {
            t = tmax.x;
            tmax.x += tdelta.x;
            cell.x += stp.x;
            n = vec3<f32>(-f32(stp.x), 0.0, 0.0);
        } else if (tmax.y < tmax.z) {
            t = tmax.y;
            tmax.y += tdelta.y;
            cell.y += stp.y;
            n = vec3<f32>(0.0, -f32(stp.y), 0.0);
        } else {
            t = tmax.z;
            tmax.z += tdelta.z;
            cell.z += stp.z;
            n = vec3<f32>(0.0, 0.0, -f32(stp.z));
        }
    }
    if (first < 0.0) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    // far clouds fade into the haze at the horizon
    let fade = exp(-first / 9000.0) * smoothstep(0.01, 0.07, d.y);
    return vec4<f32>(lit * fade, mix(1.0, tr, fade));
}

// The sky seen along a ray from o (grid-local cells): with its clouds.
fn sky(o: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let c = clouds(o, d);
    return sky_base(d) * c.w + c.rgb;
}

// The solar disc blurs the small edges of a cloud's shadow on the land.
// Integrate its continuous density rather than projecting 20 m squares.
fn cloud_shadow(p: vec3<f32>) -> f32 {
    let key = normalize(P.sun_dir.xyz);
    if (P.sky_sun.w <= 0.001 || key.y < 0.03) { return 1.0; }
    let pm = cloud_frame(p);
    let start = max(CLOUD_LO, pm.y);
    if (start >= CLOUD_HI) { return 1.0; }
    let step = (CLOUD_HI - start) / 4.0;
    var depth = 0.0;
    for (var k = 0; k < 4; k++) {
        let y = start + (f32(k) + 0.5) * step;
        let q = pm + key * ((y - pm.y) / key.y);
        depth += cloud_density(q);
    }
    return mix(1.0, exp(-depth * step / (45.0 * max(key.y, 0.35))), 0.86);
}

// Sunlight (particles.wgsl keeps a copy): golden when the sun is low,
// gone below the horizon; moonlight at night (the CPU works it out).
fn sun_light(sun: vec3<f32>) -> vec3<f32> {
    return P.key_light.rgb;
}

// Light from the sky on a face whose normal points `up` (0 = down, 1 = up):
// blue, weaker than the sun so that sunlit faces stand out; a dim blue at night.
fn sky_fill(up: f32) -> vec3<f32> {
    var day = mix(vec3<f32>(0.11, 0.12, 0.15), vec3<f32>(0.30, 0.40, 0.60), up);
    // late in the day the sky gives less light, and warmer: what the low
    // sun misses goes deep
    let low = 1.0 - smoothstep(0.12, 0.6, P.sky_sun.y);
    day *= mix(vec3<f32>(1.0), vec3<f32>(0.85, 0.75, 0.66), low);
    let night = mix(vec3<f32>(0.012, 0.015, 0.026), vec3<f32>(0.030, 0.042, 0.080), up);
    return mix(night, day, day_amount()) * (1.0 - 0.3 * P.lights_f.w);
}

// Noise 0..1 that is as even as can be over the pixels next to each other
// and over the frames after each other: what is picked with it averages out
// in far fewer frames than plain random numbers, and leaves much less grain.
fn even_px(px: vec2<u32>, k: f32) -> f32 {
    // (the pattern moves on every frame, or its fine lines would stay, and
    // each number drawn has a step of its own: with one step for all of
    // them a pixel would only ever see the points of one line)
    var steps = array<f32, 4>(0.85667488, 0.73389185, 0.62870672, 0.53859725);
    let frame = f32(P.resolution.z & 63u);
    let p = vec2<f32>(px) + 5.588238 * frame + k * vec2<f32>(17.31, 41.77);
    let spread = fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
    return fract(spread + f32(P.resolution.z & 1023u) * steps[u32(k) % 4u]);
}

// Light from the glowing cells nearby on a surface at hp (grid-local cells)
// with normal n. One light of the grid cell's list is picked at random in
// proportion to what it would give here, and a shadow ray goes to a random
// point on it; the result is weighted so that it averages out right. Light
// of less than `faint` brings none: nobody would see its shadows.
// `glow_span`: how bright that one random ray could make the surface, which
// tells the temporal blend how far apart its frames may lie.
var<private> glow_span: f32;
fn glow_light(hp: vec3<f32>, n: vec3<f32>, sp: vec3<f32>, px: vec2<u32>, max_steps: u32, faint: f32) -> vec3<f32> {
    let count = P.lights.w;
    if (count <= 0) { return vec3<f32>(0.0); }
    let g = vec3<i32>(floor((hp - P.lights_o.xyz) / P.lights_f.x));
    if (any(g < vec3<i32>(0)) || any(g >= P.lights.xyz)) { return vec3<f32>(0.0); }
    let head = light_grid[u32(g.x + g.y * P.lights.x + g.z * P.lights.x * P.lights.y)];
    let first = head >> 8u;
    let num = head & 0xFFu;
    if (num == 0u) { return vec3<f32>(0.0); }
    var total = 0.0;
    var pick = 0u;
    var pick_w = 0.0;
    var pick_e = vec3<f32>(0.0);
    var sum = vec3<f32>(0.0);
    // one number picks: after each light it is stretched back to 0..1
    var u = even_px(px, 0.0);
    for (var i = 0u; i < num; i++) {
        let li = light_grid[first + i];
        let l = flame_light(lights[li]);
        let v = l.pos.xyz - hp;
        let d2 = dot(v, v);
        let reach = l.pos.w;
        if (d2 >= reach * reach) { continue; }
        let ndl = max(dot(n,v),0.)*inverseSqrt(max(d2,1e-8));
        // a lump up close lights a wide angle, not a point: soften inside it
        let r = l.col.w;
        let rr = d2/(reach*reach);
        let win = 1.0 - rr * rr;
        let e = l.col.rgb * (ndl * win * win / max(d2, r * r + 1.0));
        let w = dot(e, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (w <= 0.0) { continue; }
        total += w;
        sum += e;
        let share = w / total;
        if (u >= share) {
            u = (u - share) / max(1.0 - share, 1e-6);
        } else {
            u = u / share;
            pick = li;
            pick_w = w;
            pick_e = e;
        }
    }
    if (total <= 0.0) { return vec3<f32>(0.0); }
    // too faint for a shadow to show: no shadow ray
    if (total < max(0.02, faint)) { return sum; }
    glow_span = total;
    // shadow ray to a random point on the picked lump
    let l = flame_light(lights[pick]);
    glass_seen = 0u;
    let jit = vec3<f32>(even_px(px, 1.0), even_px(px, 2.0), even_px(px, 3.0)) * 2.0 - vec3<f32>(1.0);
    let target_p = l.pos.xyz + jit * l.col.w * 0.7;
    let v = target_p - sp;
    let dist = length(v);
    let dir = v / max(dist, 1e-4);
    // (short: a ray that has not arrived after this many steps counts as lit)
    let steps = min(max_steps, 96u + u32(dist) * 2u);
    var sh = trace(sp, dir, steps);
    // past the box: the land drawn there stands in the way
    if (!sh.hit && P.lod_head.y == 1 && any((sp < vec3<f32>(0.0)) | (sp >= vec3<f32>(P.grid_dims.xyz * 8)))) {
        sh = trace_landscape(sp, dir, dist, steps, 0.0, INF).h;
    }
    // reached it: nothing on the way, or what it met glows itself (the lump)
    var seen = !sh.hit || sh.limit || sh.t >= dist - l.col.w - 1.0 || (u32(palette[sh.mat].w) & MAT_FLAG_EMIT) != 0u;
    if (seen && P.misc.w > 0) {
        let bh = trace_bodies(sp, dir, max_steps, dist - 0.5, true);
        if (bh.hit && (u32(palette[bh.h.mat].w) & MAT_FLAG_EMIT) == 0u) { seen = false; }
    }
    if (!seen) { return vec3<f32>(0.0); }
    if (HAS_GLASS && glass_seen != 0u) { pick_e *= palette[256u + glass_seen].rgb; }
    return pick_e * (total / pick_w);
}

fn solid_f(c: vec3<i32>, d: vec3<i32>, ibase: u32) -> f32 {
    return shades(mat_at(c, d, ibase));
}

// Ray-blocking fraction (0..1) of a world brick: GPU records carry their
// solid-cell count in header bits 21..30; uniform bricks are 0 or 1.
fn brick_density(b: vec3<i32>, k: i32) -> f32 {
    var e: u32;
    if (k < 0) { e = brick_entry(b, P.grid_dims.xyz, 0u); }
    else { e = lod_brick(k, b); }
    if (e == 0u) { return 0.0; }
    if ((e & UNIFORM_BIT) != 0u) { return select(0.0, 1.0, blocks_ray(e & 0xFFFFu)); }
    var header: u32;
    if (k < 0) { header = pool[e - 1u]; }
    else { header = lw(k, u32(P.lod[3 * k + 2].x) + e - 1u); }
    return f32((header >> 21u) & 0x3FFu) / 512.0;
}

// The densities around a brick, kept from frame to frame (surfaces.rs): of
// each brick `b` three slices of 3x3, a vec4 each. A word is a row along x,
// ten bits a brick in 1/512; the fourth word tells the keys of a slot apart.
// The words of a slice are written together, so one with the right tag is
// whole. The marks of the regions edits change follow the slots.
@group(0) @binding(40) var<storage, read_write> surfaces: array<vec4<u32>>;
const SURFACE_SLOTS: u32 = 262144u;
const REGION_SHIFT: u32 = 3u;

fn region_mark(b: vec3<i32>) -> u32 {
    let r = bitcast<vec3<u32>>(b >> vec3<u32>(REGION_SHIFT)) * vec3<u32>(0x9e3779b1u, 0x85ebca6bu, 0xc2b2ae35u);
    let h = r.x ^ r.y ^ r.z;
    let i = (h ^ (h >> 15u)) & 4095u;
    return surfaces[3u * SURFACE_SLOTS + (i >> 2u)][i & 3u];
}

// Slice z (0 to 2) of the bricks around `b` in level k (-1 the fine grid).
fn density_slice(b: vec3<i32>, k: i32, z: i32) -> vec3<u32> {
    let mark = region_mark(b);
    let key = vec4<u32>(bitcast<vec3<u32>>(b), u32(k + 1) | (u32(P.lod_head.z) << 4u));
    let slot = 3u * (relief_key(vec4<u32>(key.xyz, u32(k + 1)), 0x2545f491u) & (SURFACE_SLOTS - 1u)) + u32(z);
    let tag = relief_key(vec4<u32>(key.xyz, key.w ^ (mark * 0x9e3779b1u)), 0x7f4a7c15u) | 1u;
    let kept = surfaces[slot];
    if (kept.w == tag) { return kept.xyz; }
    var rows = vec3<u32>(0u);
    for (var i = 0u; i < 9u; i++) {
        let d = brick_density(b + vec3<i32>(vec3<u32>(i % 3u, i / 3u, u32(z))) - 1, k);
        rows |= select(vec3<u32>(0u), vec3<u32>(u32(d * 512.0) << (10u * (i % 3u))), vec3<u32>(0u, 1u, 2u) == vec3<u32>(i / 3u));
    }
    surfaces[slot] = vec4<u32>(rows, tag);
    return rows;
}

fn density_row(slice: vec3<u32>, y: i32) -> vec3<f32> {
    return vec3<f32>((vec3<u32>(slice[y]) >> vec3<u32>(0u, 10u, 20u)) & vec3<u32>(1023u)) / 512.0;
}

// Four bricks of a slice from `at` (0 or 1 each way) on: x, x + 1, then y + 1.
fn density_square(slice: vec3<u32>, at: vec2<i32>) -> vec4<f32> {
    let row = select(slice.yyzz, slice.xxyy, at.y == 0) >> (vec4<u32>(0u, 10u, 0u, 10u) + 10u * u32(at.x));
    return vec4<f32>(row & vec4<u32>(1023u)) / 512.0;
}

// Quadratic B-spline reconstruction for close banks. The derivative is
// continuous at brick boundaries. Only the lighting changes, never the hit.
fn bank_surface(p: vec3<f32>, k: i32) -> vec4<f32> {
    let q = p / 8.0;
    let c = vec3<i32>(floor(q));
    let f = fract(q);
    let lo = (1.0 - f) * (1.0 - f) * 0.5;
    let hi = f * f * 0.5;
    let mid = 1.0 - lo - hi;
    let dl = f - 1.0;
    let dc = 1.0 - 2.0*f;
    let wx = vec3<f32>(lo.x,mid.x,hi.x);
    let dx = vec3<f32>(dl.x,dc.x,f.x);
    var sum = vec4<f32>(0.0);
    for (var z = 0; z < 3; z++) {
        let wz = select(select(lo.z,mid.z,z==1),hi.z,z==2);
        let dz = select(select(dl.z,dc.z,z==1),f.z,z==2);
        let slice = density_slice(c, k, z);
        for (var y = 0; y < 3; y++) {
            let wy = select(select(lo.y,mid.y,y==1),hi.y,y==2);
            let dy = select(select(dl.y,dc.y,y==1),f.y,y==2);
            let row = density_row(slice, y);
            let v = dot(row,wx);
            sum += vec4<f32>(dot(row,dx)*wy*wz, v*dy*wz, v*wy*dz, v*wy*wz);
        }
    }
    return vec4<f32>(-sum.xyz * inverseSqrt(max(dot(sum.xyz,sum.xyz),1e-6)),sum.w);
}

// Interpolate occupancy at eight neighbouring sample centres. The gradient
// and AO use the same samples. Stored brick density includes thin branches
// and the slope across several terrace steps.
fn smooth_surface(p: vec3<f32>, k: i32) -> vec4<f32> {
    let q = p / 8.0 - 0.5;
    let c = vec3<i32>(floor(q));
    let f = fract(q);
    // (the eight are among the 27 around the brick p is in)
    let mid = vec3<i32>(floor(p / 8.0));
    let at = c - mid + 1;
    let a = density_square(density_slice(mid, k, at.z), at.xy);
    let b = density_square(density_slice(mid, k, at.z + 1), at.xy);
    let xy = mix(a, b, f.z);
    let y = mix(xy.xz, xy.yw, f.x);
    let dz = b - a;
    let g = vec3<f32>(mix(xy.y - xy.x, xy.w - xy.z, f.y), y.y - y.x,
        mix(mix(dz.x, dz.y, f.x), mix(dz.z, dz.w, f.x), f.y));
    return vec4<f32>(-g * inverseSqrt(max(dot(g,g), 1e-8)), mix(y.x, y.y, f.y));
}

// Shadow ray for fully pre-filtered (distant) hits: walks the world grid a
// brick at a time; a brick at least half solid occludes. Far fewer steps than
// the cell walk, and at that distance a brick is about a pixel anyway.
fn occluded_coarse(o: vec3<f32>, d: vec3<f32>, max_steps: u32) -> bool {
    let dims = P.grid_dims.xyz;
    let zero = d == vec3<f32>(0.0);
    let safe = select(d, vec3<f32>(1.0), zero);
    let inv = select(vec3<f32>(1.0) / safe, vec3<f32>(INF), zero);
    let size = vec3<f32>(dims * 8);
    var t0 = 0.0;
    var t1 = INF;
    for (var a = 0; a < 3; a++) {
        if (zero[a]) {
            if (o[a] < 0.0 || o[a] >= size[a]) { return false; }
            continue;
        }
        let ta = (0.0 - o[a]) * inv[a];
        let tb = (size[a] - o[a]) * inv[a];
        t0 = max(t0, min(ta, tb));
        t1 = min(t1, max(ta, tb));
    }
    if (t1 < t0) { return false; }
    let step = vec3<i32>(sign(d));
    var t = t0;
    var b = clamp(cell_at((o + d * t) / 8.0, step), vec3<i32>(0), dims - vec3<i32>(1));
    for (var steps = 0u; steps < max_steps; steps++) {
        let g = group_entry(b / 4, dims);
        if (g == 0u) {
            let group = vec3<i32>(floor(vec3<f32>(b) / 4.0));
            let tg = next_t(group, 32, step, o, inv);
            let mg = min(tg.x, min(tg.y, tg.z));
            let gmask = tg == vec3<f32>(mg);
            t = mg;
            let glo = (group + step * select(vec3<i32>(0), vec3<i32>(1), gmask)) * 4;
            b = clamp(cell_at((o + d * t) / 8.0, step), glo, glo + vec3<i32>(3));
        } else {
            let e = page_entry(g, b);
            if (e != 0u) {
                if ((e & UNIFORM_BIT) != 0u) {
                    if (blocks_ray(e & 0xFFFFu)) { return true; }
                } else if (((pool[e - 1u] >> 21u) & 0x3FFu) >= 256u) {
                    return true;
                }
            }
            let tm = next_t(b, 8, step, o, inv);
            let mn = min(tm.x, min(tm.y, tm.z));
            t = mn;
            b += step * select(vec3<i32>(0), vec3<i32>(1), tm == vec3<f32>(mn));
        }
        if (any(b < vec3<i32>(0)) || any(b >= dims)) { return false; }
    }
    return false;
}

// Evaluate once at the face centre. A neighbouring step must not
// paint a dark border inside the receiving voxel.
fn face_ao(cell: vec3<i32>, n: vec3<i32>, d: vec3<i32>, ib: u32) -> f32 {
    var u = vec3<i32>(1, 0, 0);
    var v = vec3<i32>(0, 0, 1);
    if (n.x != 0) { u = vec3<i32>(0, 1, 0); v = vec3<i32>(0, 0, 1); }
    if (n.z != 0) { u = vec3<i32>(1, 0, 0); v = vec3<i32>(0, 1, 0); }
    let o = cell + n;
    // When the whole stencil lies in an empty brick, all eight neighbours
    // are known from one lookup. Flat body storage has no brick entries.
    if ((ib & FLAT_BIT) == 0u) {
        let local = o & vec3<i32>(7);
        let span = u + v;
        if (all(local >= span) && all(local + span < vec3<i32>(8))) {
            let brick = vec3<i32>(floor(vec3<f32>(o) / 8.0));
            let entry = brick_entry(brick, d, ib);
            if (entry == 0u || entry == (UNIFORM_BIT | MAT_WATER)) { return 1.0; }
        }
    }
    let pu = solid_f(o + u, d, ib);
    let mu = solid_f(o - u, d, ib);
    let pv = solid_f(o + v, d, ib);
    let mv = solid_f(o - v, d, ib);
    let pp = solid_f(o + u + v, d, ib);
    let pm = solid_f(o + u - v, d, ib);
    let mp = solid_f(o - u + v, d, ib);
    let mm = solid_f(o - u - v, d, ib);
    let occ = 0.25 * (pu + mu + pv + mv) + 0.15 * (pp + pm + mp + mm);
    return clamp(1.0 - occ * 0.32, 0.35, 1.0);
}

struct BodyHit {
    hit: bool,
    idx: u32,
    h: Hit,
    lo: vec3<f32>,
    ld: vec3<f32>,
};

fn to_local(b: Body, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(b.r0.xyz, v), dot(b.r1.xyz, v), dot(b.r2.xyz, v));
}

fn to_world_dir(b: Body, v: vec3<f32>) -> vec3<f32> {
    return v.x * b.r0.xyz + v.y * b.r1.xyz + v.z * b.r2.xyz;
}

// Air protected by a hull below its lip. The record is only present for
// bodies with dry cells and is refreshed when the voxel shape changes.
fn inside_hull(b: Body, local: vec3<f32>) -> bool {
    if (b.pos.w == 0.0 || b.r1.y < 0.68) { return false; }
    let start = bitcast<u32>(b.pos.w) & 0x1FFFFFFFu;
    let p = vec3<i32>(floor(local));
    let d = vec3<i32>(i32(bindex[start]), i32(bindex[start+1u]), i32(bindex[start+2u]));
    if (any(p < vec3<i32>(0)) || any(p >= d)) { return false; }
    let bit = u32(p.x + d.x * (p.z + d.z * p.y));
    return (bindex[start + 3u + (bit >> 5u)] & (1u << (bit & 31u))) != 0u;
}

// Entry distance of a ray into the box [0, size], INF if missed.
fn box_enter(o: vec3<f32>, d: vec3<f32>, size: vec3<f32>) -> f32 {
    let inv = 1.0 / select(d, vec3<f32>(1e-20), d == vec3<f32>(0.0));
    let ta = (vec3<f32>(0.0) - o) * inv;
    let tb = (size - o) * inv;
    let t0 = max(max(min(ta.x, tb.x), min(ta.y, tb.y)), min(ta.z, tb.z));
    let t1 = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
    if (t1 < max(t0, 0.0)) { return INF; }
    return max(t0, 0.0);
}

// Entry distance into the world box [lo, hi] (inv = 1 / d), INF if missed.
fn aabb_enter(o: vec3<f32>, inv: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> f32 {
    let ta = (lo - o) * inv;
    let tb = (hi - o) * inv;
    let t0 = max(max(min(ta.x, tb.x), min(ta.y, tb.y)), min(ta.z, tb.z));
    let t1 = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
    if (t1 < max(t0, 0.0)) { return INF; }
    return max(t0, 0.0);
}

// Nearest body hit closer than t_max (rotation keeps |d|, so t is comparable),
// or with `any` the first one found (shadows). Walks the bounding volume
// hierarchy stored after the n body records (see `with_bvh`) without a stack:
// into a box that starts before the best hit, past it otherwise.
fn trace_bodies(o: vec3<f32>, d: vec3<f32>, max_steps: u32, t_max: f32, any: bool) -> BodyHit {
    return trace_body_materials(o, d, max_steps, t_max, any, false);
}

fn trace_body_materials(o: vec3<f32>, d: vec3<f32>, max_steps: u32, t_max: f32, any: bool, skip_foliage: bool) -> BodyHit {
    var best: BodyHit;
    best.hit = false;
    best.h.t = t_max;
    let n = u32(P.misc.w);
    if (!TRACE_BODIES || n == 0u) { return best; }
    let inv = 1.0 / select(d, vec3<f32>(1e-20), d == vec3<f32>(0.0));
    let count = 2u * n - 1u;
    var k = 0u;
    while (k < count) {
        let nd = bodies[n + k];
        if (aabb_enter(o, inv, nd.r0.xyz, nd.r1.xyz) >= best.h.t) {
            k = u32(nd.r1.w);
            continue;
        }
        k += 1u;
        if (nd.r0.w < 0.0) { continue; }
        let i = u32(nd.r0.w);
        let b = bodies[i];
        let lo = to_local(b, o - b.pos.xyz);
        let ld = to_local(b, d);
        let ib = u32(b.dims.w);
        let flat = (ib & FLAT_BIT) != 0u;
        if (box_enter(lo, ld, vec3<f32>(select(b.dims.xyz * 8, b.dims.xyz, flat))) >= best.h.t) { continue; }
        var h: Hit;
        if (flat) {
            h = trace_flat(lo, ld, max_steps, b.dims.xyz, ib & ~FLAT_BIT, skip_foliage);
        } else {
            h = trace_grid(lo, ld, max_steps, b.dims.xyz, ib, select(0.0, INF, skip_foliage));
        }
        if (h.hit && h.t < best.h.t) {
            best.hit = true;
            best.idx = i;
            best.h = h;
            best.lo = lo;
            best.ld = ld;
            if (any) { return best; }
        }
    }
    return best;
}

// A vertical sky query never changes column. Skip empty or transmissive
// groups and bricks by integer address instead of running a 3D DDA.
fn open_column(p: vec3<f32>) -> f32 {
    return column_open(-1, vec3<i32>(floor(p)));
}

// Does this keep the sky off what is under it?
fn roofs(m: u32) -> bool {
    return blocks_ray(m) && (u32(palette[m].w) & MAT_FLAG_FOLIAGE) == 0u && !lets_through(m);
}

// 1 when nothing roofs cell c of level k (-1 the fine grid) up to the top of
// its window. Empty groups and bricks are passed whole, and of a brick only
// the cells that are not air are looked up.
fn column_open(k: i32, from_c: vec3<i32>) -> f32 {
    var dims = P.grid_dims.xyz;
    var table = 0u;
    var pool0 = 0u;
    if (k >= 0) {
        dims = P.lod[3 * k + 1].xyz;
        table = u32(P.lod[3 * k + 1].w);
        pool0 = u32(P.lod[3 * k + 2].x);
    }
    if (any(from_c.xz < vec2<i32>(0)) || any(from_c.xz >= dims.xz * 8)) { return 1.0; }
    let src = land_buffer(k);
    let gd = (dims + 3) >> vec3<u32>(2u);
    let b = vec3<u32>(from_c >> vec3<u32>(3u)) & vec3<u32>(3u);
    let v = vec3<u32>(from_c & vec3<i32>(7));
    var y = max(from_c.y, 0);
    while (y < dims.y * 8) {
        let g = land_group(src, table + u32((from_c.x >> 5u) + gd.x * ((y >> 5u) + gd.y * (from_c.z >> 5u))));
        let group_end = (y | 31) + 1;
        if (g == 0u || (g & UNIFORM_BIT) != 0u) {
            if (g != 0u && roofs(g & 0xFFFFu)) { return 0.0; }
            y = group_end;
            continue;
        }
        let page = pool0 + g - 1u;
        let filled = land_word(src, page - 2u + (b.z >> 1u)) >> (b.x + 4u * (b.z & 1u));
        while (y < group_end) {
            let by = u32(y >> 3u) & 3u;
            let end = (y | 7) + 1;
            if (((filled >> (8u * by)) & 1u) == 0u) {
                y = end;
                continue;
            }
            let entry = land_word(src, page + b.x + 4u * by + 16u * b.z);
            if ((entry & UNIFORM_BIT) != 0u) {
                if (roofs(entry & 0xFFFFu)) { return 0.0; }
                y = end;
                continue;
            }
            let rec = pool0 + entry - 1u;
            let head = land_word(src, rec);
            for (; y < end; y++) {
                let cy = u32(y) & 7u;
                if ((head & PACKED_FULL) == 0u && ((land_word(src, rec + 1u + 2u * v.z + (cy >> 2u)) >> (v.x + 8u * (cy & 3u))) & 1u) == 0u) { continue; }
                if (roofs(land_material(src, pool0, entry, v.x + 8u * cy + 64u * v.z))) { return 0.0; }
                // (a brick of one material has no other to find)
                if ((head & 0xFFu) == 0u) { break; }
            }
            y = end;
        }
    }
    return 1.0;
}

// The near exterior uses a separate brick pool. A vertical lookup needs
// neither a general ray walk nor the moving-body buffers used by lighting.
fn near_open_column(p: vec3<f32>) -> f32 {
    return column_open(0, vec3<i32>(floor(p)) - P.lod[0].xyz);
}

// Open sky straight up, on the box as well as on the land past it (and
// over what was built above the box or dug under it).
fn sky_column(p: vec3<f32>) -> f32 {
    let size = P.grid_dims.xyz * 8;
    let home = all(p.xz >= vec2<f32>(0.0)) && all(p.xz < vec2<f32>(size.xz));
    if (home && open_column(p) == 0.0) { return 0.0; }
    if (P.lod_head.y == 1) { return near_open_column(p); }
    return 1.0;
}

fn sky_above(p: vec3<f32>, steps: u32) -> f32 {
    if (sky_column(p) == 0.0) { return 0.0; }
    return select(1.0, 0.0, trace_body_materials(p, vec3<f32>(0,1,0), steps, INF, true, true).hit);
}

// ---- daylight under cover -------------------------------------------------
// How much daylight finds its way to a place with a roof over it: a field of
// points 40 cm apart in a window that goes with the camera. A point under
// the open sky holds the full light; from there it spreads from point to
// point wherever nothing solid stands between two of them, and fades on the
// way. So a room is lit by its windows, a cave dims behind its mouth, and a
// place closed on all sides goes dark. The window wraps around (the point at
// w is kept at w mod N), and points are looked at again in turn, so an edit
// shows within a quarter of a second.
// A point: bits 0-2 the way to the next along +x +y +z is shut, 3 inside
// something solid, 4 under the open sky, 5-13 which lap of the window it
// belongs to (0 with bit 14 unset: none yet), 16-31 its light.
@group(0) @binding(38) var<storage, read_write> daylight: array<atomic<u32>>;
const DAY_N = vec3<i32>(96, 48, 96); // papinvox_render::DAYLIGHT_N
const DAY_U = vec3<u32>(96u, 48u, 96u);
const DAY_FULL: f32 = 65535.0;

// Cells between two points.
fn day_step() -> i32 { return 4 * i32(max(P.resolution.w, 1u)); }

// Lowest point of the window.
fn day_origin() -> vec3<i32> {
    return vec3<i32>(floor(P.cam_pos.xyz / f32(day_step()))) - DAY_N / 2;
}

// (shifted above zero first: the remainder of a negative integer is
// undefined in Vulkan)
fn day_lap(w: vec3<i32>) -> vec3<u32> { return vec3<u32>(w + DAY_N * 65536) / DAY_U; }
fn day_tag(w: vec3<i32>) -> u32 {
    let lap = day_lap(w) & vec3<u32>(7u);
    return (lap.x << 5u) | (lap.y << 8u) | (lap.z << 11u) | 0x4000u;
}
fn day_slot(w: vec3<i32>) -> u32 {
    let k = vec3<u32>(w + DAY_N * 65536) % DAY_U;
    return k.x + u32(DAY_N.x) * (k.y + u32(DAY_N.y) * k.z);
}

// The fine cell c of the box or of the land past it (air past both).
fn day_mat(c: vec3<i32>) -> u32 {
    let dims = P.grid_dims.xyz;
    if (all(c >= vec3<i32>(0)) && all(c < dims * 8)) { return mat_at(c, dims, 0u); }
    if (P.lod_head.y == 1) { return lod_mat(0, c - P.lod[0].xyz); }
    return 0u;
}

// Leaves, water and glass let daylight on.
fn stops_daylight(m: u32) -> bool {
    return blocks_ray(m) && (u32(palette[m].w) & MAT_FLAG_FOLIAGE) == 0u && !(HAS_GLASS && is_glass(m));
}

// Nothing solid between two points a few cells apart.
fn day_clear(a: vec3<f32>, b: vec3<f32>) -> bool {
    let v = b - a;
    let len = length(v);
    if (len < 1e-3) { return true; }
    let d = v / len;
    let step = select(vec3<i32>(-1), vec3<i32>(1), d >= vec3<f32>(0.0));
    let inv = 1.0 / max(abs(d), vec3<f32>(1e-6));
    var c = vec3<i32>(floor(a));
    let edge = vec3<f32>(c + max(step, vec3<i32>(0)));
    var next = abs(edge - a) * inv;
    // The brick a cell is in is looked up once for all its cells on the
    // way (day_mat for each cell went through the whole index each time).
    let dims = P.grid_dims.xyz;
    let near = P.lod_head.y == 1;
    var held = vec3<i32>(1 << 30);
    var held_in = -1;
    var entry = 0u;
    for (var i = 0; i < 96; i++) {
        // 0: the box, 1: the land past it in fine cells, 2: air past both
        var at = 2;
        var lc = c;
        if (all(c >= vec3<i32>(0)) && all(c < dims * 8)) {
            at = 0;
        } else if (near) {
            at = 1;
            lc = c - P.lod[0].xyz;
        }
        var m = 0u;
        if (at < 2) {
            let b = lc >> vec3<u32>(3u);
            if (at != held_in || any(b != held)) {
                held_in = at;
                held = b;
                if (at == 0) { entry = brick_entry(b, dims, 0u); } else { entry = lod_brick(0, b); }
            }
            if (entry != 0u) {
                if (at == 0) { m = cell_mat(entry, lc & vec3<i32>(7)); } else { m = lod_cell(0, entry, lc & vec3<i32>(7)); }
            }
        }
        if (stops_daylight(m)) { return false; }
        let t = min(next.x, min(next.y, next.z));
        if (t >= len) { return true; }
        if (next.x <= next.y && next.x <= next.z) { c.x += step.x; next.x += inv.x; }
        else if (next.y <= next.z) { c.y += step.y; next.y += inv.y; }
        else { c.z += step.z; next.z += inv.z; }
    }
    return true;
}

fn day_point(w: vec3<i32>) -> vec3<f32> {
    let s = day_step();
    return vec3<f32>(w * s + vec3<i32>(s / 2)) + 0.5;
}

// What point w holds, 0 when it has not been looked at yet.
fn day_get(w: vec3<i32>) -> u32 {
    let v = atomicLoad(&daylight[day_slot(w)]);
    return select(0u, v, (v & 0x7FE0u) == day_tag(w));
}

// Every other point takes its light from the ones between, in turns from frame
// to frame (both one after the other when twice as deep a block is asked for).
@compute @workgroup_size(4, 4, 4)
fn spread_daylight(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = DAY_U;
    let turn = u32(P.object_size.w) & 31u;
    let recheck = (u32(P.object_size.w) & 32u) != 0u;
    let z = gid.z % n.z;
    let at = vec3<u32>(gid.x * 2u + ((gid.y + z + turn + gid.z / n.z) & 1u), gid.y, z);
    let i = at.x + n.x * (at.y + n.y * at.z);
    let k = vec3<i32>(at);
    // the point of the window kept in this slot
    let origin = day_origin();
    let base = vec3<i32>(vec3<u32>(origin + DAY_N * 65536) % n);
    let w = origin + select(k - base, k - base + DAY_N, k < base);
    let tag = day_tag(w);
    let held = atomicLoad(&daylight[i]);
    var v = held;
    let fresh = (v & 0x7FE0u) != tag;
    var light = f32(v >> 16u);
    // While the land has changed of late (`recheck`), an eighth of the
    // points look again for walls built or dug each frame, every point once
    // in any 16 frames in a row (0.6 ms a frame on a laptop GPU, for nothing
    // when nothing changed). Not on a jump: the light spreads many times in
    // that frame and the same eighth would look again each time (40 times,
    // 33 ms on a laptop GPU).
    let due = recheck && ((gid.x + at.y * 3u + at.z * 5u + turn / 2u) & 7u) == 0u;
    if (fresh || due) {
        let p = day_point(w);
        let s = f32(day_step());
        var shut = 8u;
        if (!stops_daylight(day_mat(vec3<i32>(floor(p))))) {
            shut = select(1u, 0u, day_clear(p, p + vec3<f32>(s, 0.0, 0.0)))
                | select(2u, 0u, day_clear(p, p + vec3<f32>(0.0, s, 0.0)))
                | select(4u, 0u, day_clear(p, p + vec3<f32>(0.0, 0.0, s)))
                | select(0u, 16u, sky_column(p) > 0.0);
        }
        v = tag | shut;
        if (fresh) { light = 0.0; }
    }
    if ((v & 16u) != 0u) {
        light = DAY_FULL;
    } else if ((v & 8u) != 0u) {
        light = 0.0;
    } else {
        var most = 0.0;
        var sum = 0.0;
        for (var a = 0u; a < 3u; a++) {
            var e = vec3<i32>(0);
            e[a] = 1;
            let up = day_get(w + e);
            if ((v & (1u << a)) == 0u && (up & 8u) == 0u) {
                let l = f32(up >> 16u);
                most = max(most, l);
                sum += l;
            }
            let down = day_get(w - e);
            if ((down & (8u | (1u << a))) == 0u) {
                let l = f32(down >> 16u);
                most = max(most, l);
                sum += l;
            }
        }
        // the brightest way in, and how wide it is open all around
        light = floor(0.94 * (0.55 * most + 0.45 / 6.0 * sum));
    }
    let now = (v & 0xFFFFu) | (u32(light) << 16u);
    if (now != held) { atomicStore(&daylight[i], now); }
}

// The daylight reaching a covered place (0..1), from the points around it
// that it can see.
fn daylight_at(p: vec3<f32>, n: vec3<f32>) -> f32 {
    let s = f32(day_step());
    let q = (p + n * 0.25 * s - day_point(vec3<i32>(0))) / s;
    let base = vec3<i32>(floor(q));
    let origin = day_origin();
    // past the window: dim, as under a distant roof
    if (any(base < origin) || any(base + 1 >= origin + DAY_N)) { return 0.4; }
    let f = fract(q);
    let eye = p + n * 0.02;
    var total = 0.0;
    var weight = 0.0;
    // Where the points around hold about the same light (deep in a cave, in
    // the middle of a room) a point hidden behind a wall changes little:
    // their blend is used as it is, without the walks to them.
    var lo = DAY_FULL;
    var hi = 0.0;
    for (var i = 0; i < 8; i++) {
        let corner = vec3<i32>(i & 1, (i >> 1u) & 1, i >> 2u);
        let v = day_get(base + corner);
        if (v == 0u || (v & 8u) != 0u) { continue; }
        let l = f32(v >> 16u);
        lo = min(lo, l);
        hi = max(hi, l);
        let b = select(1.0 - f, f, corner == vec3<i32>(1));
        let share = b.x * b.y * b.z + 1e-3;
        total += share * l;
        weight += share;
    }
    if (weight == 0.0) { return 0.0; }
    if (hi - lo <= 0.08 * hi) { return total / (DAY_FULL * weight); }
    total = 0.0;
    weight = 0.0;
    for (var i = 0; i < 8; i++) {
        let corner = vec3<i32>(i & 1, (i >> 1u) & 1, i >> 2u);
        let w = base + corner;
        let v = day_get(w);
        if (v == 0u || (v & 8u) != 0u) { continue; }
        let b = select(1.0 - f, f, corner == vec3<i32>(1));
        let share = b.x * b.y * b.z + 1e-3;
        if (!day_clear(eye, day_point(w))) { continue; }
        total += share * f32(v >> 16u);
        weight += share;
    }
    return select(0.0, total / (DAY_FULL * max(weight, 1e-6)), weight > 0.0);
}

// Whether p is under a roof, from the daylight points around it: none of
// them under the open sky, all of them looked at. Off the window: not known.
fn day_covered(p: vec3<f32>) -> bool {
    let s = f32(day_step());
    let base = vec3<i32>(floor((p - day_point(vec3<i32>(0))) / s));
    let origin = day_origin();
    if (any(base < origin) || any(base + 1 >= origin + DAY_N)) { return false; }
    for (var i = 0; i < 8; i++) {
        let v = day_get(base + vec3<i32>(i & 1, (i >> 1u) & 1, i >> 2u));
        if (v == 0u || (v & 16u) != 0u) { return false; }
    }
    return true;
}

// Skylight on a covered place of the open sky's 1.
const DAY_INDOORS: f32 = 0.8;

// x: distance, y: the sky's light there (1 = open above)
@group(0) @binding(28) var<storage, read_write> sky_samples: array<vec2<f32>>;

fn view_direction(px: vec2<u32>, offset: vec2<f32>) -> vec3<f32> {
    return view_dir_at(vec2<f32>(px) + vec2<f32>(0.5) + offset);
}

// The camera ray through a point of the view (pixels).
fn view_dir_at(p: vec2<f32>) -> vec3<f32> {
    let uv = p / vec2<f32>(P.resolution.xy) * 2.0 - vec2<f32>(1.0);
    return normalize(P.cam_fwd.xyz + P.cam_right.xyz * (uv.x * P.cam_pos.w * P.cam_fwd.w) - P.cam_up.xyz * (uv.y * P.cam_pos.w));
}

// The sky's light on what a coarse grid of pixels sees, shared by the pixels
// around each.
@compute @workgroup_size(8, 8, 1)
fn sample_skylight(@builtin(global_invocation_id) gid: vec3<u32>) {
    pass_glass = true;
    let stride = u32(P.cam_right.w);
    let dims = (P.resolution.xy + stride - 1u) / stride;
    if (any(gid.xy >= dims)) { return; }
    // A single probe supplies many pixels. Jittering its receiver would
    // make their shared lighting flip at silhouettes even with a still eye.
    let dir = view_direction(min(gid.xy * stride + stride / 2u, P.resolution.xy - 1u), vec2<f32>(0.0));
    let o = P.cam_pos.xyz;
    let steps = u32(P.grid_dims.w);
    let dm = f32(max(P.resolution.w, 1u));
    // the box, and the land past it in fine cells round the eye
    let r = trace_landscape(o, dir, camera_reach(), steps, 3.0 * dm, 400.0 * dm);
    let h = r.h;
    var t = select(INF, h.t, h.hit && (r.k < 0 || (r.k == 0 && P.lod_head.y == 1)));
    var n = vec3<f32>(h.normal);
    let bh = trace_bodies(o, dir, steps, t, false);
    if (bh.hit) { t = bh.h.t; n = to_world_dir(bodies[bh.idx], vec3<f32>(bh.h.normal)); }
    if (h.water_t > 0.001 && h.water_t < t) {
        t = h.water_t;
        n = water_face(o + dir * t, dir);
    }
    var fill = 1.0;
    if (t < INF) {
        let p = o + dir * t + n * 0.02;
        // under cover: the daylight there is blended by cover_skylight
        if (sky_above(p, steps) == 0.0) { fill = -1.0 - f32(pack_normal(n)); }
    }
    sky_samples[gid.x + gid.y * dims.x] = vec2<f32>(t, fill);
}

// A normal in 24 bits (8 a component), exact in an f32.
fn pack_normal(n: vec3<f32>) -> u32 {
    let u = vec3<u32>(round(clamp(n * 0.5 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0));
    return u.x | (u.y << 8u) | (u.z << 16u);
}

fn unpack_normal(k: u32) -> vec3<f32> {
    let u = vec3<u32>(k & 255u, (k >> 8u) & 255u, (k >> 16u) & 255u);
    return normalize(vec3<f32>(u) / 255.0 * 2.0 - 1.0);
}

// The daylight on the probes that sample_skylight found under cover. A pass
// of its own: few probes need it, and inlined there its walks made every
// probe's trace slower (the open land's probes went from 1.9 to 0.9 ms).
@compute @workgroup_size(8, 8, 1)
fn cover_skylight(@builtin(global_invocation_id) gid: vec3<u32>) {
    let stride = u32(P.cam_right.w);
    let dims = (P.resolution.xy + stride - 1u) / stride;
    if (any(gid.xy >= dims)) { return; }
    let i = gid.x + gid.y * dims.x;
    let s = sky_samples[i];
    if (s.y >= 0.0) { return; }
    let n = unpack_normal(u32(-s.y - 1.0 + 0.5));
    let dir = view_direction(min(gid.xy * stride + stride / 2u, P.resolution.xy - 1u), vec2<f32>(0.0));
    let p = P.cam_pos.xyz + dir * s.x + n * 0.02;
    sky_samples[i] = vec2<f32>(s.x, DAY_INDOORS * daylight_at(p, n));
}

// Interpolate sky visibility on the same surface. Across silhouettes, prefer
// probes whose depth agrees with the pixel to avoid bleeding sky onto walls.
fn surface_sky(px: vec2<u32>, t: f32, receiver: vec3<f32>) -> f32 {
    let stride = u32(P.cam_right.w);
    let dims = (P.resolution.xy + stride - 1u) / stride;
    let pos = (vec2<f32>(px) + P.jitter.xy - vec2<f32>(f32(stride / 2u))) / f32(stride);
    let base = vec2<i32>(floor(pos));
    let frac = fract(pos);
    var weight = 0.0;
    var total = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2<u32>(i & 1u, i >> 1u);
        let q = vec2<u32>(clamp(base + vec2<i32>(corner), vec2<i32>(0), vec2<i32>(dims) - 1));
        let probe = sky_samples[q.x + q.y * dims.x];
        let delta = abs(probe.x - t) / max(1.0, t * 0.02);
        let blend = select(1.0 - frac, frac, corner != vec2<u32>(0));
        let w = blend.x * blend.y / (1.0 + delta * delta);
        total += w * probe.y;
        weight += w;
    }
    // A narrow branch or wall can fall between all four probes. Check
    // overhead cover at that receiver. Side lighting comes from nearby
    // probes only, so a silhouette never borrows it from a distant wall.
    let coarse = total / max(weight, 1e-12);
    if (weight >= 0.10) { return coarse; }
    var local = kept_column(receiver, px);
    if (local > 0.0 && trace_body_materials(receiver, vec3<f32>(0.0, 1.0, 0.0), u32(P.grid_dims.w), INF, true, true).hit) { local = 0.0; }
    return mix(local, coarse, smoothstep(0.015, 0.10, weight));
}

// ---- kept places -----------------------------------------------------------
// What a ray from a cell of the land found, kept from frame to frame
// (renderer.rs `places`): whether the sun reaches a face past the sun map,
// whether the sky is open above a cell. The land stands still, so a walker's
// view asks for the same million cells again each frame. An entry is found
// by the cell in world coordinates: a tag, and what was found under the epoch
// it was found in (upper 16 bits). When the sun has turned a little or the
// land changed (P.lod_head.w counts), an old entry serves until its pixel's
// turn to look again comes: all of them within 8 frames.
@group(0) @binding(41) var<storage, read_write> places: array<vec2<u32>>;

const PLACE_SUN: u32 = 0u;  // 1: the sun is hidden from the face
const PLACE_LEAF: u32 = 1u; // 1: something hides the sun 4 m on from a leaf
const PLACE_SKY: u32 = 2u;  // 1: a roof above the cell

struct Place {
    slot: u32,
    tag: u32,
    known: bool, // `blocked` holds
    blocked: bool,
};

// `cell` in fine cells of the grid; `what`: a PLACE_, the level and the face.
fn find_place(cell: vec3<i32>, what: u32, px: vec2<u32>) -> Place {
    let key = vec4<u32>(bitcast<vec3<u32>>(cell + L.origin.xyz), what);
    let epoch = u32(P.lod_head.w) & 0xFFFFu;
    var r: Place;
    r.slot = relief_key(key, 0x2545f491u) & (arrayLength(&places) - 1u);
    r.tag = relief_key(key, 0x7f4a7c15u) | 1u;
    let a = places[r.slot];
    let b = places[r.slot ^ 1u];
    var found = a;
    if (a.x != r.tag) {
        if (b.x == r.tag) {
            r.slot ^= 1u;
            found = b;
        } else {
            // the place of the one unused for longer
            let age_a = (epoch - (a.y >> 16u)) & 0xFFFFu;
            let age_b = (epoch - (b.y >> 16u)) & 0xFFFFu;
            if (a.x != 0u && (b.x == 0u || age_b > age_a || (age_a == age_b && (r.tag & 2u) != 0u))) { r.slot ^= 1u; }
            return r;
        }
    }
    let turn = ((px.x + 3u * px.y + P.resolution.z) & 7u) == 0u;
    r.known = (found.y >> 16u) == epoch || !turn;
    r.blocked = (found.y & 1u) != 0u;
    return r;
}

fn keep_place(r: Place, blocked: bool) {
    places[r.slot] = vec2<u32>(r.tag, (u32(P.lod_head.w) << 16u) | select(0u, 1u, blocked));
}

// Whether the sun is hidden from a face (`cell`, `normal`) of level `lvl`;
// or, for `leaf`, from 4 m on towards it.
fn sun_hidden(px: vec2<u32>, cell: vec3<i32>, normal: vec3<i32>, lvl: i32, leaf: bool, max_steps: u32) -> bool {
    var s = 1.0;
    var corner = vec3<f32>(0.0);
    if (lvl >= 0) {
        s = lod_scale(lvl);
        corner = lod_corner(lvl);
    }
    let base = (vec3<f32>(cell) + corner) * s;
    let side = vec3<u32>(normal + vec3<i32>(1));
    let what = select(PLACE_SUN, PLACE_LEAF, leaf) | (u32(lvl + 1) << 2u) | (side.x << 6u) | (side.y << 8u) | (side.z << 10u);
    let place = find_place(vec3<i32>(base), what, px);
    if (place.known) { return place.blocked; }
    let sun = normalize(P.sun_dir.xyz);
    // from over a cell out, clear of the steps of a slope (a cell is about a
    // pixel here: a step's own shadow would only crawl)
    let dm = f32(max(P.resolution.w, 1u));
    let p = base + 0.5 * s + vec3<f32>(normal) * (1.6 * s) + sun * select(1.5 * s, 40.0 * dm, leaf);
    let hidden = lod_occluded(p, sun, lvl, max_steps);
    keep_place(place, hidden);
    return hidden;
}

// 0 under a roof, 1 under the open sky.
fn kept_column(p: vec3<f32>, px: vec2<u32>) -> f32 {
    let place = find_place(vec3<i32>(floor(p)), PLACE_SKY, px);
    if (place.known) { return select(1.0, 0.0, place.blocked); }
    let open = sky_column(p);
    keep_place(place, open == 0.0);
    return open;
}

// Whether a cell belongs to the highlighted object.
fn in_highlight(c: vec3<i32>) -> bool {
    let l = c - P.object.xyz;
    let d = P.object_size.xyz;
    if (any(l < vec3<i32>(0)) || any(l >= d)) { return false; }
    let i = u32(l.x + d.x * (l.y + d.y * l.z));
    return (highlight[i / 32u] & (1u << (i % 32u))) != 0u;
}

fn heat(x: f32) -> vec3<f32> {
    let t = clamp(x, 0.0, 1.0);
    return clamp(vec3<f32>(t * 3.0, t * 3.0 - 1.0, t * 3.0 - 2.0), vec3<f32>(0.0), vec3<f32>(1.0)) + vec3<f32>(0.0, 0.0, 0.25 * (1.0 - t));
}

// Relief: a recipe may sink surface cells by whole cells. The ray goes on
// from the face through the sunken columns, so bricks and stones show their
// sides. World, collisions and the depth buffer keep the flat face.
const RELIEF_MAX: f32 = 4.0;

struct Relief {
    column: vec3<i32>, // surface cell whose colour shows
    n: vec3<f32>,      // face that was hit, in the hit frame
    tilt: vec3<f32>,   // slope of the relief around the column
    open: f32,         // skylight left by the neighbouring columns
    sun: f32,          // sunlight left by them
    below: f32,        // depth of the shown cell
};

// Depths worked out before, by a hash of what they depend on: the cell, its
// face and material, and the footprint in steps of 1/8 octave. A cell up
// close covers dozens of pixels and a ray asks for five to fifteen cells, so
// nearly every depth is here already. Per entry the upper 22 bits tell the
// keys of a slot apart, the lower 10 hold the depth + 1 in 1/255 cell (0:
// never written). Whole depths are exact, and a depth just worked out is
// rounded the same, so the picture does not depend on what was in the cache.
// L.flags.y counts the recipe sets: after a change no old key fits.
@group(0) @binding(31) var<storage, read_write> relief_cache: array<atomic<u32>>;

fn relief_key(a: vec4<u32>, seed: u32) -> u32 {
    var h = seed;
    for (var i = 0; i < 4; i++) {
        h = (h ^ a[i]) * 0x9e3779b1u;
        h ^= h >> 15u;
    }
    h = (h ^ (h >> 13u)) * 0x85ebca6bu;
    return h ^ (h >> 16u);
}

// Footprint of the cached depths near `fp`.
fn relief_step(fp: f32) -> f32 {
    return clamp(round(log2(max(fp, 0.03125)) * 8.0), -40.0, 0.0);
}

fn relief_at(m: u32, c: vec3<i32>, org: vec3<f32>, face: vec3<f32>, step: f32, fade: f32) -> f32 {
    let f = vec3<i32>(face);
    let what = m | (u32(f.x + f.y * 3 + f.z * 9 + 13) << 8u) | (u32(-step) << 13u) | (L.flags.y << 19u);
    let key = vec4<u32>(bitcast<vec3<u32>>(c + vec3<i32>(org)), what);
    let slot = relief_key(key, 0x2545f491u) & (arrayLength(&relief_cache) - 1u);
    let tag = relief_key(key, 0x7f4a7c15u) << 10u;
    var e = atomicLoad(&relief_cache[slot]);
    if (LOOK_RELIEF_LIVE || (e & 0xFFFFFC00u) != tag || (e & 1023u) == 0u) {
        let depth = clamp(look_relief(m, vec3<f32>(c) + 0.5 + org, face, exp2(step / 8.0)), 0.0, RELIEF_MAX);
        e = tag | (u32(round(depth * 255.0)) + 1u);
        atomicStore(&relief_cache[slot], e);
    }
    return f32((e & 1023u) - 1u) / 255.0 * fade;
}

fn relief_trace(m: u32, cell: vec3<i32>, face: vec3<i32>, p: vec3<f32>, d: vec3<f32>, sun: vec3<f32>, org: vec3<f32>, fp: f32, dims: vec3<i32>, ib: u32) -> Relief {
    let f = vec3<f32>(face);
    let flat_axis = abs(face) == vec3<i32>(1);
    let u = select(vec3<i32>(1, 0, 0), vec3<i32>(0, 1, 0), face.x != 0);
    let v = select(vec3<i32>(0, 0, 1), vec3<i32>(0, 1, 0), face.z != 0);
    let fade = 1.0 - smoothstep(0.45, 0.95, fp);
    let step = relief_step(fp);
    var r: Relief;
    r.column = cell;
    r.n = f;
    r.sun = 1.0;
    // columns the ray crosses
    let into = max(-dot(d, f), 1e-4);
    let stride = select(vec3<i32>(sign(d)), vec3<i32>(0), flat_axis);
    let inv = 1.0 / select(d, vec3<f32>(1e-6), abs(d) < vec3<f32>(1e-6));
    var c = cell;
    var t = 0.0;
    var floor_d = 0.0;
    var side_d: vec4<f32>; // depths beside the shown column: -u, +u, -v, +v
    // First the march: each turn asks for the depth of one more column. Then
    // four turns for its neighbours. One loop for both, as the recipes are
    // compiled into the place that asks for a depth.
    var q = cell;
    var move_by = vec3<i32>(0);
    var beside = -1;
    for (var i = 0; i < 15; i++) {
        let depth = relief_at(m, q, org, f, step, fade);
        if (beside >= 0) {
            side_d[beside] = depth;
        } else {
            var shown = i == 10;
            if (i > 0 && round(depth) < t * into - 1e-3) {
                r.n = -vec3<f32>(move_by);
                shown = true;
            }
            c = q;
            if (!shown) {
                floor_d = round(depth);
                let edge = (vec3<f32>(c + max(stride, vec3<i32>(0))) - p) * inv;
                let next = select(edge, vec3<f32>(1e9), stride == vec3<i32>(0));
                let t_edge = min(next.x, min(next.y, next.z));
                shown = floor_d / into <= t_edge;
                t = min(floor_d / into, t_edge);
                let side = next == vec3<f32>(t_edge);
                move_by = vec3<i32>(0);
                if (side.x) { move_by.x = stride.x; } else if (side.y) { move_by.y = stride.y; } else { move_by.z = stride.z; }
                q = c + move_by;
                // The lip and the riser of a slope's step end the relief. They keep
                // the light of the face: as walls they would show as grain.
                shown = shown || mat_at(q, dims, ib) != m || blocks_ray(mat_at(q + face, dims, ib));
            }
            if (!shown) { continue; }
        }
        beside++;
        if (beside == 4) { break; }
        let by = select(u, v, beside >= 2);
        q = c + select(-by, by, (beside & 1) == 1);
    }
    r.column = c;
    r.below = min(floor(t * into + 1e-3), 4.0);
    // slope and shade from the four neighbours
    r.tilt = vec3<f32>(u) * (side_d.y - side_d.x) * 0.5 + vec3<f32>(v) * (side_d.w - side_d.z) * 0.5;
    let level = t * into;
    let cover = max(vec4<f32>(level) - side_d, vec4<f32>(0.0));
    r.open = 1.0 / (1.0 + 0.16 * dot(cover, vec4<f32>(1.0)));
    // shadow of the neighbour towards the sun: the one column is at hand,
    // and looking farther costs more than it shows
    let up = dot(sun, f);
    if (up > 0.02) {
        let su = dot(sun, vec3<f32>(u));
        let sv = dot(sun, vec3<f32>(v));
        let run = max(abs(su), abs(sv));
        let lip = select(select(side_d.z, side_d.w, sv > 0.0), select(side_d.x, side_d.y, su > 0.0), abs(su) >= abs(sv));
        // how far up the column beside it the light of the cell centre goes
        let rise = level - round(lip) - 0.5 * up / max(run, 1e-3);
        r.sun = 1.0 - smoothstep(0.0, 0.75, rise);
    }
    return r;
}

// The camera's rays run apart from the shading. `main_hit` finds what each
// pixel sees and leaves it in `hits`; `main` shades it. Apart, the walk through
// the land keeps far fewer registers than beside the shading, whose
// shadow and relief rays hold the whole surface state.
@group(0) @binding(34) var<storage, read_write> hits: array<vec4<u32>>;

// hits[2i + 1].z of a pixel `main_hit` finished itself (heat map, step limit).
const HIT_DONE: u32 = 0xFFFFFFFFu;
// ... and of one it left to `main_leaf`.
const HIT_LEAF: u32 = 0xFFFFFFFEu;

// A hit cell in two words, 21 bits a coordinate.
fn pack_cell(c: vec3<i32>) -> vec2<u32> {
    let u = vec3<u32>(c) & vec3<u32>(0x1FFFFFu);
    return vec2<u32>(u.x | (u.y << 21u), (u.y >> 11u) | (u.z << 10u));
}

fn unpack_cell(w: vec2<u32>) -> vec3<i32> {
    let u = vec3<u32>(w.x, (w.x >> 21u) | (w.y << 11u), w.y >> 10u);
    return (bitcast<vec3<i32>>(u << vec3<u32>(11u))) >> vec3<u32>(11u);
}

// ---------------------------------------------------------------------------
// Beam prepass. One ray a tile of beam_tile() pixels square finds, in the
// fine grid and in each coarse level, how far all of the tile's camera rays
// can go before they may meet anything there: a group or brick is crossed
// only when the box around the ray's way through it, widened by the tile's
// spread at that distance, overlaps no group or brick holding anything
// (water included). The tile's rays then skip that stretch: most of a
// camera ray's steps were on its way to the surface (a 1080p view of the
// woods took 10 ms, 3 ms with each ray started next to its hit).

// Tiles of about the same angle at any trace resolution (renderer.rs
// beam_tile), none below 600 lines: too few pixels a beam to pay for it.
fn beam_tile() -> u32 {
    return select(select(0u, 8u, P.resolution.y >= 600u), 16u, P.resolution.y >= 1400u);
}
// A tile's distances: how far the fine grid is clear, then for each level
// (at most MAX_LEVELS + 1) from where and to where.
const BEAM_SLOTS: u32 = 20u;

// The tile's first distance, after the pixels' hits.
fn beam_base(tile: vec2<u32>) -> u32 {
    let tiles_x = (P.resolution.x + beam_tile() - 1u) / beam_tile();
    return 8u * P.resolution.x * P.resolution.y + (tile.y * tiles_x + tile.x) * BEAM_SLOTS;
}

// The beam of the tile this workgroup's pixels are in, read once for all.
fn read_beam(px: vec2<u32>, li: u32) {
    if (beam_tile() != 0u && li < BEAM_SLOTS) {
        let i = beam_base((px & vec2<u32>(~7u)) / max(beam_tile(), 1u)) + li;
        tile_beam[li] = bitcast<f32>(hits[i >> 2u][i & 3u]);
    }
    workgroupBarrier();
}

// The fine grid (k < 0) or a coarse level.
fn beam_dims(k: i32) -> vec3<i32> {
    if (k < 0) { return P.grid_dims.xyz; }
    return P.lod[3 * k + 1].xyz;
}

fn beam_group(k: i32, q: vec3<i32>) -> u32 {
    if (k < 0) { return group_entry(q, P.grid_dims.xyz); }
    let gd = (P.lod[3 * k + 1].xyz + vec3<i32>(3)) / 4;
    return lw(k, u32(P.lod[3 * k + 1].w) + u32(q.x + q.y * gd.x + q.z * gd.x * gd.y));
}

fn beam_brick(k: i32, b: vec3<i32>) -> u32 {
    if (k < 0) { return page_entry(group_entry(b >> vec3<u32>(2), P.grid_dims.xyz), b); }
    return lod_brick(k, b);
}

// Are all groups (scale 32) or bricks (scale 8) the box [lo, hi] overlaps
// empty? No when there are more than `most` of them to look at.
fn beam_box_clear(k: i32, lo: vec3<f32>, hi: vec3<f32>, scale: f32, most: i32) -> bool {
    let dims = beam_dims(k);
    let groups = scale > 8.0;
    let lim = select(dims, (dims + vec3<i32>(3)) / 4, groups);
    let a = max(vec3<i32>(floor(lo / scale)), vec3<i32>(0));
    let b = min(vec3<i32>(floor(hi / scale)), lim - vec3<i32>(1));
    if (any(b < a)) { return true; } // outside the grid
    let n = b - a + vec3<i32>(1);
    if (n.x * n.y * n.z > most) { return false; }
    for (var z = a.z; z <= b.z; z++) {
        for (var y = a.y; y <= b.y; y++) {
            for (var x = a.x; x <= b.x; x++) {
                let c = vec3<i32>(x, y, z);
                if (groups) {
                    if (beam_group(k, c) != 0u) { return false; }
                } else if (beam_brick(k, c) != 0u) {
                    return false;
                }
            }
        }
    }
    return true;
}

// How far from `t_from` towards `to` (the grid's cells, from o along d)
// every ray within spread * t of this one (at the same t) is clear of the
// grid's contents. `t_from` itself when this ray is outside the grid there.
fn beam_clear(k: i32, o: vec3<f32>, d: vec3<f32>, t_from: f32, to: f32, spread: f32, max_steps: u32) -> f32 {
    let dims = beam_dims(k);
    let span = grid_span(o, d, vec3<f32>(dims * 8));
    if (span.x > t_from || span.y <= t_from || to <= t_from) { return t_from; }
    let zero = d == vec3<f32>(0.0);
    let safe = select(d, vec3<f32>(1.0), zero);
    let inv = select(vec3<f32>(1.0) / safe, vec3<f32>(INF), zero);
    let step = vec3<i32>(sign(d));
    var t = t_from;
    var bcell = clamp(cell_at((o + d * t) / 8.0, step), vec3<i32>(0), dims - vec3<i32>(1));
    for (var i = 0u; i < max_steps; i++) {
        let pa = o + d * t;
        // the whole group of 4x4x4 bricks, else the brick
        let group = bcell >> vec3<u32>(2);
        let tg = next_t(group, 32, step, o, inv);
        let mg = min(tg.x, min(tg.y, tg.z));
        let pg = o + d * mg;
        let rg = spread * mg + 0.05;
        if (beam_group(k, group) == 0u && beam_box_clear(k, min(pa, pg) - rg, max(pa, pg) + rg, 32.0, 8)) {
            let gmask = tg == vec3<f32>(mg);
            t = mg;
            let glo = (group + step * select(vec3<i32>(0), vec3<i32>(1), gmask)) * 4;
            bcell = clamp(cell_at((o + d * t) / 8.0, step), glo, glo + vec3<i32>(3));
        } else {
            let tb = next_t(bcell, 8, step, o, inv);
            let mb = min(tb.x, min(tb.y, tb.z));
            let pb = o + d * mb;
            let rb = spread * mb + 0.05;
            let blo = min(pa, pb) - rb;
            let bhi = max(pa, pb) + rb;
            if (!beam_box_clear(k, blo, bhi, 32.0, 1) && !beam_box_clear(k, blo, bhi, 8.0, 27)) { return t; }
            t = mb;
            bcell += step * select(vec3<i32>(0), vec3<i32>(1), tb == vec3<f32>(mb));
        }
        if (any(vec3<u32>(bcell) >= vec3<u32>(dims)) || t >= to) { return t; }
    }
    return t;
}

// How far the camera's rays trace the fine grid (and the near level) before
// the coarse levels take over.
// Whether coarse levels past the near land are drawn: the fine grid hands
// over to them at the camera's reach. Until they are built (a new world, a
// far jump) the fine grid is traced to its end, or past the reach the box
// would show the sky through its own ground.
fn coarse_levels() -> bool {
    return P.lod_head.x > P.lod_head.y;
}

fn camera_reach() -> f32 {
    // A stationary surface crosses a level at the same distance each frame.
    // Keep fine detail at building distance. At high pixel counts the
    // world-space range would otherwise grow with the display height.
    // At the default bias protect twelve metres even during adaptive scaling.
    let dm = f32(max(P.resolution.w, 1u)); // cells per 10 cm
    return clamp(f32(P.resolution.y) / (2.0 * P.cam_pos.w), 150.0 * dm, 200.0 * max(dm, 4.0)) * P.lod_f.x;
}

@compute @workgroup_size(8, 8, 1)
fn main_beam(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = P.resolution.xy;
    let tile = beam_tile();
    let tiles = (res + vec2<u32>(tile - 1u)) / tile;
    if (any(gid.xy >= tiles)) { return; }
    // the tile's first and last pixel centres, as main_hit jitters them
    let lo = vec2<f32>(gid.xy * tile) + vec2<f32>(0.5) + P.jitter.xy;
    let hi = lo + vec2<f32>(f32(tile - 1u));
    let d = view_dir_at((lo + hi) * 0.5);
    // a rectangle's rays are furthest from its centre's at a corner
    var spread = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let c = select(lo, hi, vec2<bool>((k & 1u) != 0u, (k & 2u) != 0u));
        spread = max(spread, length(view_dir_at(c) - d));
    }
    spread = spread * 1.001 + 1e-6;
    let o = P.cam_pos.xyz;
    let max_steps = u32(P.grid_dims.w);
    let reach = camera_reach();
    let base = beam_base(gid.xy);
    let n = P.lod_head.x;
    let fine_end = select(INF, reach, coarse_levels());
    let fine_clear = beam_clear(-1, o, d, 0.0, fine_end, spread, max_steps);
    hits[base >> 2u][base & 3u] = bitcast<u32>(fine_clear);
    // each level from where this ray would begin tracing it (trace_landscape),
    // a little sooner for the tile's other rays
    let size = vec3<f32>(P.grid_dims.xyz * 8);
    var fine = grid_span(o, d, size);
    fine.y = min(fine.y, select(INF, reach, coarse_levels()));
    if (fine.y <= fine.x) { fine = vec2<f32>(INF, 0.0); }
    var covered = vec2<f32>(INF, 0.0);
    // Once the beam meets something most of the tile's rays end there; the
    // others trace the further levels in full (from INF: no skip).
    var blocked = fine_clear < min(fine.y, fine_end) && fine.x <= 0.0;
    for (var k = 0; k < n; k++) {
        let i = base + 1u + 2u * u32(k);
        if (blocked) {
            hits[i >> 2u][i & 3u] = bitcast<u32>(INF);
            continue;
        }
        let scale = lod_scale(k);
        let origin = o / scale - lod_corner(k);
        let end = select(reach * scale, INF, k == n - 1);
        let bounds = grid_span(origin, d, vec3<f32>(P.lod[3 * k + 1].xyz * 8)) * scale;
        var t = bounds.x;
        for (var r = 0; r < 2; r++) {
            if (t >= fine.x && t < fine.y) { t = fine.y; }
            if (t >= covered.x && t < covered.y) { t = covered.y; }
        }
        let t_from = t * 0.97;
        let to = min(bounds.y, end);
        var clear = t_from;
        if (t_from < to) {
            clear = beam_clear(k, origin, d, t_from / scale, to / scale, spread, max_steps) * scale;
            blocked = clear < to * 0.999;
        }
        hits[i >> 2u][i & 3u] = bitcast<u32>(t_from);
        hits[(i + 1u) >> 2u][(i + 1u) & 3u] = bitcast<u32>(clear);
        covered = vec2<f32>(bounds.x, min(bounds.y, end));
    }
}

// A hit whose ray had met water (entry, exit) before it was looked for.
fn through_water(found: Hit, before: vec2<f32>) -> Hit {
    var h = found;
    if (before.y >= 0.0) {
        h.water_x = before.y;
    } else if (h.water_t < 0.0) {
        h.water_x = -1.0;
    }
    h.water_t = before.x;
    return h;
}

// What the camera's ray through pixel `px` meets, into `hits`. `sway`: with
// the leaves near the eye swaying; without, a pixel one may cover is left
// as HIT_LEAF. `from_t`: how far the ray is known to meet nothing.
fn see(px: vec2<u32>, sway: bool, from_t: f32) {
    let gi = (px.y * P.resolution.x + px.x) * 2u;
    let dir = view_direction(px, P.jitter.xy);
    let o = P.cam_pos.xyz;
    let max_steps = u32(P.grid_dims.w);
    let near = 3.0 * f32(max(P.resolution.w, 1u)); // 30 cm
    pass_glass = true;
    // A nearby loose object can cover the whole view. Bound the land
    // traversal, including the far windows, by the first body surface.
    // Keep terrain ties and any water between the eye and the body.
    var bh = trace_bodies(o, dir, max_steps, INF, false);
    let stop_at = select(INF, bh.h.t + max(0.001, bh.h.t * 1e-6), bh.hit);
    let land = trace_levels(o, dir, from_t, -1, P.lod_head.x, camera_reach(), max_steps, near, sway, stop_at, 0.0, !sway && beam_tile() != 0u);
    if (!sway && land.leaf) {
        // (water on the way there is not met again from there on)
        hits[gi] = vec4<u32>(bitcast<vec3<u32>>(vec3<f32>(land.h.t, land.h.water_t, land.h.water_x)), 0u);
        hits[gi + 1u] = vec4<u32>(0u, 0u, HIT_LEAF, 0u);
        return;
    }
    var h = land.h;
    var lvl = land.k;
    if (from_t > 0.0) {
        let before = bitcast<vec2<f32>>(hits[gi].yz);
        if (before.x >= 0.0) { h = through_water(h, before); }
    }
    // moving bodies: nearest hit wins; shading then runs in the body's frame
    if (h.hit && h.t <= bh.h.t) { bh.hit = false; }
    if (bh.hit) {
        lvl = -1;
        let wl = h.water_t;
        let wx = h.water_x;
        h = bh.h;
        h.water_t = wl;
        h.water_x = wx;
        if (wl > 0.001 && wl < h.t && dir.y < 0.0 && inside_hull(bodies[bh.idx], bh.lo + bh.ld * wl)) {
            h.water_t = -1.0;
            h.water_x = -1.0;
        }
    }
    if (P.misc.x == 1 || h.limit) {
        // ray step heatmap; magenta = step limit
        var col = heat(f32(h.steps) / 256.0);
        if (h.limit) { col = vec3<f32>(1.0, 0.0, 1.0); }
        textureStore(out_tex, vec2<i32>(px), vec4<f32>(col, 1.0));
        textureStore(depth_out, vec2<i32>(px), vec4<f32>(-1.0));
        textureStore(z_out, vec2<i32>(px), vec4<f32>(-1.0));
        hits[gi + 1u] = vec4<u32>(0u, 0u, HIT_DONE, 0u);
        return;
    }
    let nb = vec3<u32>(h.normal + vec3<i32>(1));
    let flags = (h.mat & 0xFFFFu) | (nb.x << 16u) | (nb.y << 18u) | (nb.z << 20u) | (u32(lvl + 1) << 22u)
        | (select(0u, 1u, h.hit) << 26u) | (select(0u, 1u, bh.hit) << 27u) | (select(0u, 1u, glass_seen != 0u) << 28u);
    // (halves: rounded outwards)
    let glass = pack2x16float(clamp(vec2<f32>(glass_from * 0.998 - 0.1, glass_to * 1.002 + 0.1), vec2<f32>(0.0), vec2<f32>(65000.0)));
    hits[gi] = vec4<u32>(bitcast<vec3<u32>>(vec3<f32>(h.t, h.water_t, h.water_x)), glass);
    hits[gi + 1u] = vec4<u32>(pack_cell(h.cell), flags, bh.idx & 0xFFFFFFu);
}

// Two passes find what the pixels see, each with only the code its pixels
// need: the walk through the land is quick while its loop is small and
// holds few registers (the leaves' code in it cost all pixels 1.2 ms at
// 1080p).
@compute @workgroup_size(8, 8, 1)
fn main_hit(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    read_beam(gid.xy, li);
    if (all(gid.xy < P.resolution.xy)) { see(gid.xy, false, 0.0); }
}

// The pixels `main_hit` left at a leaf near enough to be seen swaying, from
// that leaf on (with glass about from the eye: it notes the panes it meets).
@compute @workgroup_size(8, 8, 1)
fn main_leaf(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= P.resolution.xy)) { return; }
    let gi = (gid.y * P.resolution.x + gid.x) * 2u;
    if (hits[gi + 1u].z != HIT_LEAF) { return; }
    let at = bitcast<f32>(hits[gi].x);
    see(gid.xy, true, select(max(at * 0.99999 - 0.01, 0.0), 0.0, GLASS_NEAR));
}

// What the player aims at, on the voxel face a ray met: the editing brush,
// the object under the crosshair, a loose body. `n` is the face's normal in
// the world, `hp` the point on it, `hp_frame` the same in the cell's grid.
fn mark_edit(shown: vec3<f32>, cell: vec3<i32>, normal: vec3<i32>, n: vec3<f32>, hp: vec3<f32>, hp_frame: vec3<f32>, on_body: bool, body_i: u32, lvl: i32) -> vec3<f32> {
    var col = shown;
    // Editing tests voxel centres, including transformed loose pieces.
    if (P.selected.w != 0 && lvl < 0) {
        let sc = P.selected.xyz;
        let r = f32(P.sel_normal.w);
        var edit_cell = cell;
        if (on_body) {
            let b = bodies[body_i];
            edit_cell = vec3<i32>(floor(b.pos.xyz + to_world_dir(b, vec3<f32>(cell) + 0.5)));
        }
        let dc = abs(vec3<f32>(edit_cell - sc));
        let inside = select(dot(dc, dc) <= (r + 0.5) * (r + 0.5), max(dc.x, max(dc.y, dc.z)) <= r, P.selected.w == 2);
        if (all(edit_cell == sc)) {
            let f = fract(hp_frame);
            var e = 1.0;
            if (n.x == 0.0) { e = min(e, min(f.x, 1.0 - f.x)); }
            if (n.y == 0.0) { e = min(e, min(f.y, 1.0 - f.y)); }
            if (n.z == 0.0) { e = min(e, min(f.z, 1.0 - f.z)); }
            col = mix(col, vec3<f32>(1.0, 1.0, 1.0), select(0.12, 0.85, e < 0.08));
        } else if (r > 0.0 && inside) {
            col = mix(col, vec3<f32>(0.72, 1.0, 0.48), 0.28);
        }
    }
    // the object under the crosshair: lightened, outlined where it ends
    if (P.object.w == 1 && !on_body && lvl < 0 && in_highlight(cell)) {
        let f = fract(hp);
        var e = 1.0;
        for (var a = 0; a < 3; a++) {
            if (n[a] != 0.0) { continue; }
            var dn = vec3<i32>(0);
            dn[a] = 1;
            if (f[a] < 0.1 && !in_highlight(cell - dn)) { e = 0.0; }
            if (f[a] > 0.9 && !in_highlight(cell + dn)) { e = 0.0; }
        }
        col = mix(col, vec3<f32>(1.0, 0.92, 0.6), select(0.012, 0.55, e < 0.5));
    }
    if (P.object.w == 2 && on_body && i32(body_i) == P.object.x) {
        let f = fract(hp_frame);
        let b = bodies[body_i];
        let dims = b.dims.xyz;
        let ibase = u32(b.dims.w);
        // Trace only the exposed rim. Painting every cell edge masks
        // the grain on a whole hull as soon as the player aims at it.
        var rim = false;
        for (var a = 0; a < 3; a++) {
            if (normal[a] != 0 || abs(f[a] - 0.5) < 0.38) { continue; }
            var dn = vec3<i32>(0);
            dn[a] = select(-1, 1, f[a] > 0.5);
            if (mat_at(cell + dn, dims, ibase) == 0u) { rim = true; }
        }
        col = mix(col, vec3<f32>(1.0, 0.86, 0.55), select(0.008, 0.6, rim));
    }
    return col;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = P.resolution.xy;
    if (gid.x >= res.x || gid.y >= res.y) { return; }
    let gi = (gid.y * res.x + gid.x) * 2u;
    let g1 = hits[gi + 1u];
    if (g1.z == HIT_DONE) { return; }
    pass_glass = true;
    let g0 = bitcast<vec4<f32>>(hits[gi]);
    let tanf = P.cam_pos.w;
    let dir = view_direction(gid.xy, P.jitter.xy);
    let o = P.cam_pos.xyz;
    let max_steps = u32(P.grid_dims.w);
    let dm = f32(max(P.resolution.w, 1u)); // cells per 10 cm
    let sun = normalize(P.sun_dir.xyz);
    let time = P.sun_dir.w;
    let mode = P.misc.x;

    var h: Hit;
    h.t = g0.x;
    h.water_t = g0.y;
    h.water_x = g0.z;
    h.cell = unpack_cell(g1.xy);
    h.mat = g1.z & 0xFFFFu;
    h.normal = vec3<i32>(vec3<u32>(g1.z >> 16u, g1.z >> 18u, g1.z >> 20u) & vec3<u32>(3u)) - vec3<i32>(1);
    var lvl = i32((g1.z >> 22u) & 15u) - 1;
    h.hit = ((g1.z >> 26u) & 1u) != 0u;
    h.limit = false;
    h.steps = 0u;
    // A free sheet has a visible front at every camera pitch.
    let water_front = select(-1.0, h.water_t, mode == 0 && h.water_t > 1e-3 && (!h.hit || h.water_t < h.t));
    let on_body = ((g1.z >> 27u) & 1u) != 0u;
    let body_i = g1.w & 0xFFFFFFu;
    var n_body = vec3<f32>(0.0);
    var hp_frame = o + dir * h.t;      // hit point in the frame of the hit grid
    var ao_dims = P.grid_dims.xyz;
    var ao_base = 0u;
    var body_ld = dir;
    // a coarse level's hit: its cells, its frame
    var lod_s = 1.0;
    if (lvl >= 0) {
        lod_s = lod_scale(lvl);
        hp_frame = hp_frame / lod_s - lod_corner(lvl);
    }
    if (on_body) {
        let b = bodies[body_i];
        body_ld = to_local(b, dir);
        n_body = to_world_dir(b, vec3<f32>(h.normal));
        hp_frame = to_local(b, o - b.pos.xyz) + body_ld * h.t;
        ao_dims = b.dims.xyz;
        ao_base = u32(b.dims.w);
    }
    var defer_rd = vec3<f32>(0.0);
    var defer_w = 0.0; // weight of the reflection left to the reflection pass

    var col = vec3<f32>(0.0);
    var sky_amount = 1.0;
    var ground_visibility = -1.0;
    var scene_t = select(INF, h.t, h.hit);
    if (water_front > 0.0) { scene_t = water_front; }
    if (h.hit) {
        var n = vec3<f32>(h.normal);
        if (on_body) { n = n_body; }
        if (all(h.normal == vec3<i32>(0))) { n = -dir; }
        // a swaying leaf is shaded where its cell is (only its outline moves)
        var hp = o + dir * h.t;
        if (!on_body && lvl < 0 && sways(h.mat, 1.0)) {
            let cell = vec3<f32>(h.cell);
            hp = clamp(hp, cell, cell + 1.0);
            hp = select(hp, cell + max(n, vec3<f32>(0)), n != vec3<f32>(0));
            hp_frame = hp;
        } else if (!on_body && lvl == 0 && P.lod_head.y == 1 && sways(h.mat, 1.0)) {
            // the same on the near land (its cells are fine cells)
            let cell = vec3<f32>(h.cell);
            hp_frame = clamp(hp_frame, cell, cell + 1.0);
            hp_frame = select(hp_frame, cell + max(n, vec3<f32>(0)), n != vec3<f32>(0));
            hp = hp_frame + lod_corner(0);
        }
        if (mode == 2) {
            col = n * 0.5 + vec3<f32>(0.5);
        } else if (mode == 3) {
            col = vec3<f32>(fract(h.t / 100.0));
        } else {
            // distant hits: a voxel covers less than a pixel, so per-voxel
            // detail (which face of a terrace step, per-cell tint,
            // corner AO) turns into grain and moiré. Fade it towards a
            // pre-filtered surface with a smooth normal.
            let footprint = h.t * 2.0 * tanf / f32(res.y); // pixel size in cells
            // Colour and silhouette only below a pixel (`lod`): up to there
            // the cells stay crisp (fading them sooner blurs trees a few
            // metres away into blobs). The lighting of a face (`light_lod`)
            // goes sooner where the surface is seen at a slant: a slope's
            // terrace steps then squeeze into thin rows of lit risers and
            // shaded treads that crawl as the camera moves, though the
            // distance alone says a cell still covers a pixel or more.
            var lod = 0.0;
            var light_lod = 0.0;
            var smooth_v = 0.5;
            var ns = n;
            var far = false; // a smooth surface is known here
            let fl = footprint / lod_s;
            // under water: the hit lies past the view ray's water entry and
            // before its exit (the exit is the hit itself on the bottom)
            let submerged = h.water_t >= 0.0 && h.water_t < h.t && (h.water_x < 0.0 || h.water_x >= h.t - 0.01);
            let stone = h.mat == 1u || h.mat == 41u;
            let terrain = stone || h.mat == 2u || h.mat == 3u || h.mat == 4u || h.mat == 8u || h.mat == 19u || h.mat == 25u;
            // Leaf lighting uses only lod until a cell becomes subpixel.
            let foliage = (u32(palette[h.mat].w) & MAT_FLAG_FOLIAGE) != 0u;
            if (!on_body && P.jitter.z > 0.5 && (fl > 0.5 || lvl >= 0 || terrain) && (!foliage || fl > 1.0)) {
                // Sample the bank at the voxel centre, keeping a single
                // lighting value across the face even at arm's length.
                var ss: vec4<f32>;
                if (terrain && fl < 1.0 && h.t < 60.0 * dm) {
                    ss = bank_surface(vec3<f32>(h.cell) + 0.5, lvl);
                } else {
                    // Beyond six metres use eight density taps instead of 27.
                    ss = smooth_surface(select(hp_frame, vec3<f32>(h.cell) + 0.5, terrain && fl < 1.0), lvl);
                }
                // Opposite faces of a thin slab share the same density
                // samples. Never light the floor with its underside normal.
                let facing = dot(ss.xyz, n);
                let slab = terrain && (facing < -0.1 || (ss.w < 0.24 && facing < 0.4));
                if (!slab && dot(ss.xyz, ss.xyz) > 0.5) {
                    ns = ss.xyz;
                    smooth_v = ss.w;
                    lod = smoothstep(1.0, 3.0, fl);
                    let along = fl / max(abs(dot(ns, dir)), 0.2);
                    light_lod = max(smoothstep(0.5, 1.5, along), lod);
                    if (lvl >= 0) { light_lod = max(light_lod, smoothstep(0.12, 0.65, along)); }
                    // leaves and needles keep their cells' own light until
                    // the cells are under a pixel: a crown's smoothed density
                    // field shades it as one soft blob (a watercolour look)
                    if ((u32(palette[h.mat].w) & MAT_FLAG_FOLIAGE) != 0u) { light_lod = lod; }
                    // Share incident light across steps on a sloping bank.
                    // Cover vertical and overhanging cuts as well as hills.
                    if (terrain && !submerged) {
                        light_lod = max(light_lod, 0.97);
                    }
                    if (terrain && submerged) {
                        light_lod = max(light_lod, smoothstep(0.0, 2.0 * dm, h.t - h.water_t));
                    }
                    far = lvl < 0 && fl > 1.0;
                }
            }
            // An unresolved terrace receives sunlight in proportion to its
            // projected area towards the sun. Averaging only the faces seen
            // by the camera lights back-facing slopes and stretches the
            // contrast of tree shadows across a whole hillside.
            var ndl = mix(max(dot(n, sun), 0.0), max(dot(ns, sun), 0.0), light_lod);
            // skylight follows the relief too, or it vanishes in the shade
            var relief_sky = 1.0;
            // Temporal upscaling resolves several samples per trace pixel.
            // Keep the plank grain and notches it can reconstruct, even
            // when the adaptive scale has stepped down.
            let pal = palette[h.mat];
            let detail_fp = footprint * select(1.0, P.lod_f.z, (u32(pal.w) & MAT_FLAG_TIMBER) != 0u);
            var rel: Relief;
            rel.column = h.cell;
            rel.open = 1.0;
            rel.sun = 1.0;
            if (L.flags.x != 0u && lvl < 0 && detail_fp < 0.95 && any(h.normal != vec3<i32>(0)) && look_raised(h.mat)) {
                var d_in = dir;
                var sun_in = sun;
                var org = vec3<f32>(L.origin.xyz);
                if (on_body) {
                    let bb = bodies[body_i];
                    d_in = body_ld;
                    sun_in = to_local(bb, sun);
                    org = vec3<f32>(bb.r0.w, bb.r1.w, bb.r2.w);
                }
                // no shadow to look for on a face turned from the sun
                sun_in = select(vec3<f32>(0.0), sun_in, ndl > 0.0);
                rel = relief_trace(h.mat, h.cell, h.normal, hp_frame, d_in, sun_in, org, detail_fp, ao_dims, ao_base);
                // Light the shown face, leaning with the relief around it.
                var turn = rel.n - vec3<f32>(h.normal);
                var tilt = rel.tilt;
                if (on_body) {
                    turn = to_world_dir(bodies[body_i], turn);
                    tilt = to_world_dir(bodies[body_i], tilt);
                }
                let lean = turn * 0.8 + tilt * 0.58;
                let lit = normalize(mix(n, ns, light_lod) + lean);
                relief_sky = rel.open * clamp(1.0 + 0.34 * dot(lean, vec3<f32>(0.35, 0.85, 0.4)), 0.55, 1.4);
                ndl = select(0.0, max(dot(lit, sun), 0.0) * rel.sun, ndl > 0.0);
            }
            let up = mix(n.y, ns.y, light_lod) * 0.5 + 0.5;
            let down = mix(max(-n.y, 0.0), max(-ns.y, 0.0), light_lod);
            var shadow = 1.0;
            var sun_path = -1.0; // sunlight's path through water, cells
            if (P.misc.y != 0 && ndl > 0.0) {
                // pre-filtered: start clear of the terrace steps, which would
                // shade each other's risers
                let bank = terrain && !on_body && !submerged && light_lod > 0.9 && fl < 1.0;
                let receiver = select(hp, hp + (vec3<f32>(h.cell) + 0.5 - hp_frame) * lod_s, bank);
                let sp = receiver + n * 0.002 + ns * select(light_lod * min(1.5 * footprint + 1.0, 8.0), 1.65 * lod_s, bank);
                var cached = -1.0;
                // The map holds the first solid towards the sun and lets
                // water through, so a river bed reads it as dry ground does
                // (a shadow ray from each bed pixel cost 15 ms of a 1080p
                // view into a stream). Light's path through the water is
                // then taken from the surface overhead.
                if (on_body && !submerged && sun.y > 0.15) {
                    // The map contains only terrain. Sample in world space,
                    // then test the moving occluders separately below.
                    cached = face_sun(hp, n);
                } else if (terrain && !on_body && lvl < 0 && light_lod > 0.34 && sun.y > 0.15) {
                    cached = face_sun(receiver + ns * select(0.7, 1.25, bank), ns);
                } else if (lvl < 0 && !on_body && h.normal.y == 1 && sun.y > 0.15 && (u32(palette[h.mat].w) & MAT_FLAG_FOLIAGE) == 0u) {
                    cached = ground_sun(hp);
                } else if (lvl < 0 && !on_body && sun.y > 0.15 && !all(h.normal == vec3<i32>(0))) {
                    // any other face of the fine grid (sides, leaves): the
                    // sun map too, compared with the plane of the face
                    cached = face_sun(hp, vec3<f32>(h.normal));
                } else if (lvl >= 0 && all(hp >= vec3<f32>(0)) && all(hp < vec3<f32>(P.grid_dims.xyz * 8)) && !submerged && max(f32(h.normal.y), ns.y) > 0.5 && sun.y > 0.15 && (u32(palette[h.mat].w) & MAT_FLAG_FOLIAGE) == 0u) {
                    // the sun map of the fine grid, near the eye: a level's
                    // ground may sit up to a cell of it below the fine one,
                    // so the receiver is raised that much towards the sun
                    cached = ground_sun(hp + sun * (1.5 * lod_s));
                } else if (lvl >= 0 && foliage && !submerged && sun.y > 0.15) {
                    // Project a coarse crown onto the sun map. Use the
                    // regular ray fallback for missing or stale texels.
                    cached = face_sun(hp + sun * (1.5 * lod_s), sun);
                } else if (lvl >= 0 && !foliage && !submerged && sun.y > 0.15 && !all(h.normal == vec3<i32>(0))) {
                    cached = face_sun(hp + sun * (1.5 * lod_s), vec3<f32>(h.normal));
                }
                if (cached >= 0.0) {
                    shadow = cached;
                } else if (MAP_LIGHTING) {
                    // Outside the map use diffuse sky instead of a long shadow ray.
                    shadow = 0.8;
                } else if (lvl >= 0) {
                    if (sun_hidden(gid.xy, h.cell, h.normal, lvl, false, max_steps)) { shadow = 0.0; }
                } else if (far && footprint > 8.0 && !submerged) {
                    // A brick spans eight cells. Preserve the shadows of thin
                    // branches until a whole brick fits inside a traced pixel.
                    let cp = hp + ns * 12.0 + sun * 4.0;
                    if (occluded_coarse(cp, sun, max_steps)) { shadow = 0.0; }
                } else {
                    let past = select(P.lod_head.x, 0, on_body || submerged);
                    let met = trace_levels(sp, sun, 0.0, -1, past, INF, max_steps, 0.0, false, INF, 2.5, false);
                    let sh = met.h;
                    if (sh.hit) {
                        shadow = 0.0;
                        // A distant crown represents many leaves and gaps.
                        // Let a portion of the sunlight through when the rest
                        // of the path to the sun is clear of wood and terrain.
                        if (far && met.k < 0 && !submerged && (u32(palette[sh.mat].w) & MAT_FLAG_FOLIAGE) != 0u) {
                            let transmission = 0.5 * smoothstep(0.5, 3.0, sh.t * 0.1 / dm) * smoothstep(1.0, 2.0, footprint);
                            if (transmission > 0.0) {
                                // the sun map knows, off it a ray from that leaf on
                                var open = wood_sun(sp);
                                if (open < 0.0) {
                                    let solid = trace_grid(sp + sun * sh.t, sun, max_steps, P.grid_dims.xyz, 0u, INF);
                                    open = select(1.0, 0.0, solid.hit || solid.limit);
                                }
                                shadow = transmission * open;
                            }
                        }
                    }
                    if (submerged && sh.water_t >= 0.0 && sh.water_x >= 0.0) { sun_path = sh.water_x - sh.water_t; }
                }
                if (shadow > 0.0 && trace_bodies(sp, sun, max_steps, INF, true).hit) { shadow = 0.0; }
                if (cached >= 0.0 && !on_body && h.normal.y == 1) { ground_visibility = shadow; }
            }
            var sun_tint = vec3<f32>(1.0);
            // sunlight that came through glass takes its colour
            if (glass_near() && shadow > 0.0 && ndl > 0.0) { sun_tint = glass_sun(hp); }
            if (submerged) {
                // depth below the surface the view ray entered through
                let surf_y = o.y + dir.y * h.water_t;
                let vd = max(surf_y - hp.y, 0.0);
                if (sun_path < 0.0) { sun_path = vd / max(sun.y, 0.2); }
                let sd = sun_path / dm; // 10 cm units
                sun_tint *= exp(-sd * vec3<f32>(0.045, 0.018, 0.014));
                // caustics: sample the pattern where this sunbeam crossed the surface
                let q = hp + sun * sun_path;
                // A continuous light field across adjacent bed voxels.
                let c = caustics(q.xz / dm, time);
                let near = clamp(sd * 1.5, 0.0, 1.0) * exp(-sd * 0.025);
                sun_tint *= 0.86 + 4.2 * c * near;
            }
            var ao = 1.0;
            // (fully pre-filtered pixels skip the per-face AO: it is not seen)
            if (light_lod < 0.96 && P.misc.z != 0 && (P.lod_f.w == 0.0 || on_body || (lvl < 0 && h.t < 60.0 * dm)) && !all(h.normal == vec3<i32>(0))) {
                if (on_body) { ao = face_ao(h.cell, h.normal, ao_dims, ao_base); } else { ao = land_face_ao(lvl, h.cell, h.normal); }
            }
            // pre-filtered AO: more solid around the hit than a flat surface has = a crease
            ao = mix(ao, clamp(1.0 - (smooth_v - 0.45) * 1.5, 0.4, 1.0), light_lod);
            // (the sky probes see the land in fine cells: open sky past it)
            let sampled_sky = mode == 0 && P.misc.y != 0 && (ndl <= 0.0 || shadow < 1.0) && (lvl < 0 || (lvl == 0 && P.lod_head.y == 1));
            if (sampled_sky) {
                sky_amount = surface_sky(gid.xy, h.t, hp + n * 0.02);
            } else if (mode == 0 && lvl >= 0 && (ndl <= 0.0 || shadow < 1.0)) {
                // A coarse face past the probes is lit as they light the
                // box: under a roof only by the daylight that finds its way
                // in, so a tunnel stays dark past the fine cells. (The far
                // land's coarse levels hold no caves: open sky there.)
                let roof_p = hp + n * (1.1 * lod_s);
                if (day_covered(roof_p)) { sky_amount = DAY_INDOORS * daylight_at(roof_p, n); }
            }
            // (sunlight through the leaves below needs it too: worked out once)
            let leaf_through = foliage && mode == 0 && sun.y > 0.0 && !submerged;
            let clouds = select(1.0, cloud_shadow(hp), shadow > 0.0 || leaf_through);
            shadow *= clouds;
            let bounce = vec3<f32>(0.27, 0.16, 0.085) * (0.24 + 0.76 * down) * day_amount();
            // Under cover a low neutral light goes round corners with what
            // daylight there is. Where none gets in, only a trace is left.
            // (a cluster's underside stays darker than its top)
            let diffuse_up = select(up, mix(up, 0.6, 0.25), foliage);
            // (under cover the light comes through leaves and off the ground: warm, green-gold, dim)
            let canopy = select(vec3<f32>(0.076, 0.083, 0.116), vec3<f32>(0.096, 0.080, 0.069), stone) * (0.6 + 0.4 * day_amount())
                * mix(0.2, 1.0, smoothstep(0.0, 0.42, sky_amount));
            let ambient = mix(canopy, sky_fill(diffuse_up) + bounce, sky_amount);
            var light = sun_light(sun) * sun_tint * ndl * shadow + ambient * ao * relief_sky * 1.1;
            // Sunlight through the leaves: a crown lit from behind glows in
            // its own deepened colour, most near its sunlit side and when
            // looking towards the sun (added once the colour is known).
            var through = vec3<f32>(0.0);
            if (leaf_through) {
                let fwd = pow(max(dot(dir, sun), 0.0), 2.0);
                var pass_through = leaf_sun(hp);
                // (looking away from the sun the glow is too faint for rays of its own)
                if (pass_through < 0.0) { pass_through = exp(-LEAF_PER_M * leaf_depth(gid.xy, h.cell, lvl, ndl * shadow > 0.0, select(0u, max_steps, fwd > 0.05))); }
                let lit_face = ndl * shadow;
                // (the creases between the leaf clusters stay darker, so a
                // glowing crown keeps its shape)
                through = sun_light(sun) * pass_through * (LEAF_GLOW_ALL + LEAF_GLOW_FWD * fwd) * (1.0 - 0.6 * lit_face) * ao * ao * clouds;
            }
            // light from glowing cells nearby (not on the glowing cells themselves)
            let emits = (u32(palette[h.mat].w) & MAT_FLAG_EMIT) != 0u;
            // (on the box, or on the near land past it)
            if (!emits && P.lights.w > 0 && (lvl < 0 || (lvl == 0 && P.lod_head.y == 1))) {
                let gn = select(n, ns, light_lod > 0.5);
                light += glow_light(hp, gn, hp + n * 0.01 + gn * (light_lod * min(footprint, 4.0)), gid.xy, max_steps, 0.03 * dot(light, vec3<f32>(0.2126, 0.7152, 0.0722)));
            }
            // surface colour last: it is not needed by the shadow and AO
            // walks above, so it holds no registers through them
            var albedo = pal.rgb;
            var emission = vec3<f32>(0.0);
            var gloss = 1.0;
            if ((u32(pal.w) & MAT_FLAG_LOOK) != 0u && L.flags.x != 0u) {
                // the recipe, at the cell centre in world cells (a body's
                // cells keep the place they had in the world)
                var pc = vec3<f32>(h.cell) + vec3<f32>(0.5);
                if (on_body) {
                    let bb = bodies[body_i];
                    pc += vec3<f32>(bb.r0.w, bb.r1.w, bb.r2.w);
                } else if (lvl >= 0) {
                    pc = (pc + lod_corner(lvl)) * lod_s + vec3<f32>(L.origin.xyz);
                } else {
                    pc += vec3<f32>(L.origin.xyz);
                }
                // Custom recipes can also access the exact local hit point.
                let face = vec3<f32>(h.normal);
                let delta = clamp(hp_frame - vec3<f32>(h.cell), vec3<f32>(0.0), vec3<f32>(1.0)) - 0.5;
                let surface = pc + delta * select(1.0, lod_s, lvl >= 0);
                let shown = vec3<f32>(rel.column - h.cell);
                var filter_size = select(detail_fp, max(footprint, lod_s), lvl >= 0);
                if (lvl >= 0 && (u32(pal.w) & MAT_FLAG_JOINERY) != 0u) {
                    // At hand-over a ray can still resolve individual plank
                    // cells. Shade the original cell inside the coarse face,
                    // with the projected pixel footprint. Using the LOD cell
                    // width as a blur radius erased grain on half a wall.
                    let local = clamp(floor((delta + 0.5) * lod_s), vec3<f32>(0.0), vec3<f32>(lod_s - 1.0));
                    pc += local + (0.5 - 0.5 * lod_s);
                    filter_size = detail_fp;
                }
                let lk = look_eval(h.mat, pc + shown, surface + shown, face, n, pal.rgb, filter_size);
                albedo = lk.albedo;
                emission = lk.emission;
                gloss = lk.gloss;
            } else {
                albedo *= mix(0.88 + 0.24 * hash3(h.cell), 1.0, lod);
                // strata tint for stone / dirt by height
                let cy = select(f32(h.cell.y), (f32(h.cell.y) + lod_corner(max(lvl, 0)).y) * lod_s, lvl >= 0);
                albedo *= 0.94 + 0.06 * sin(cy / dm * 0.21);
            }
            if (h.mat == 3u && P.lod_f.y > 0.0 && !on_body && !submerged && mode == 0) {
                // Match the mean blade-tip colour as individual blades end.
                // Preserve the underlying meadow pattern and bare cut faces.
                let dist_m = length(hp.xz - o.xz) * 0.1 / dm;
                let cover = smoothstep(P.lod_f.y * 0.55, P.lod_f.y, dist_m) * max(ns.y, 0.0);
                albedo = mix(albedo, pal.rgb * vec3<f32>(1.11, 1.16, 1.02), 0.30 * cover);
            }
            // Moisture darkens a thin irregular rim at the waterline.
            // Read the actual neighbouring water so pools dug by the
            // player behave the same as generated shores.
            if (terrain && !submerged && lvl < 0 && !on_body && fl < 1.1) {
                let probe = h.cell + h.normal;
                let wet_cell = mat_at(probe - vec3<i32>(0, i32(dm), 0), ao_dims, 0u);
                if (wet_cell == MAT_WATER) {
                    let wet = 1.0 - smoothstep(0.5, 1.1, fl);
                    albedo *= 1.0 - 0.32 * wet;
                    let sheen = pow(1.0 - clamp(dot(n, -dir), 0.0, 1.0), 3.0);
                    emission += vec3<f32>(0.046, 0.085, 0.102) * wet * sky_amount * sheen;
                }
            }
            // Accumulation belongs to a voxel, independent of the camera,
            // sun direction and the lighting probes behind a blade.
            // Wrap the exposed edge of the top terrain cell too,
            // otherwise every step on a snowy hillside has a bare stripe.
            let terrain_edge = terrain && n.y == 0.0;
            if (P.snow.x > 0.0 && (n.y > 0.5 || terrain_edge || foliage) && !emits && !submerged && !on_body) {
                var snow_cell = vec3<f32>(h.cell) + 0.5;
                if (lvl >= 0) { snow_cell = (snow_cell + lod_corner(lvl)) * lod_s; }
                let amount = P.snow.x * cold_belt(snow_cell.xz);
                if (amount > 0.0) {
                    var exposed = 1.0;
                    pass_glass = false; // no snow falls through a glass roof
                    let main_grid = all(hp >= vec3<f32>(0)) && all(hp < vec3<f32>(P.grid_dims.xyz * 8));
                    let roof_probe = snow_cell + vec3<f32>(0.0, 0.5 * lod_s + 0.02, 0.0);
                    if (!foliage && main_grid) {
                        exposed = open_column(roof_probe);
                    } else if (!foliage && lvl >= 0 && P.lod_head.y == 1) {
                        exposed = near_open_column(roof_probe);
                    }
                    pass_glass = true;
                    let drift_noise = 0.72 * look_noise(snow_cell, 4.5 * dm, footprint) + 0.28 * look_flecks(snow_cell, 0.4 * dm, footprint);
                    let coat = smoothstep(drift_noise*0.76,drift_noise*0.76+0.24,amount) * exposed;
                    let cap = select(1.0,0.21 * step(0.0,n.y) + 0.76 * max(n.y,0.0),foliage);
                    albedo = mix(albedo,vec3<f32>(0.76,0.84,0.94)*(0.83+0.28*drift_noise),coat*cap);
                    gloss *= 1.0 - coat;
                    through *= 1.0 - 0.7 * coat;
                }
            }
            // Rain wets what is open to the sky and faces up.
            if (P.lights_f.w > 0.0 && n.y > 0.5 && !emits && !submerged && footprint < 4.0 && lvl < 0) {
                pass_glass = false;
                let up_ray = trace(hp + n * 0.01, vec3<f32>(0.0, 1.0, 0.0), min(max_steps, 160u));
                pass_glass = true;
                if (!up_ray.hit) {
                    let wet = smoothstep(0.0, 0.4, P.lights_f.w) * (1.0 - smoothstep(2.0, 4.0, footprint));
                    albedo *= 1.0 - 0.35 * wet;
                    let fres = 0.03 + 0.5 * pow(1.0 - max(dot(-dir, n), 0.0), 5.0);
                    emission += sky_base(reflect(dir, n)) * fres * wet * 0.6;
                }
            }
            // Light that bounced about inside a crown took on the leaves'
            // colour on the way: a shaded leaf is deep red or deep green, not grey.
            if (foliage) {
                let own = albedo / max(max(albedo.r, max(albedo.g, albedo.b)), 0.02);
                light += ambient * ao * (own - vec3<f32>(0.5)) * 0.35 * (1.0 - 0.5 * sky_amount);
            }
            glow_span *= dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
            col = albedo * light + emission;
            // (twice through leaf: the colour deepens, the brightest channel stays)
            col += albedo * (albedo / max(max(albedo.r, max(albedo.g, albedo.b)), 0.02)) * through;
            if (emits) {
                // a glowing cell shows its own light, a little of the light on it
                // (a recipe's own emission, if it gives one, in place of the catalog's)
                let own = select(palette[256u + h.mat].rgb, emission, dot(emission, emission) > 0.0);
                col = albedo * light * 0.3 + own;
            }
            // a polished surface: the finish pass adds its mirror image
            if (HAS_POLISH && mode == 0 && !submerged && is_polished(h.mat)) {
                let shine = clamp(gloss, 0.0, 1.0) * (1.0 - smoothstep(1.5, 5.0, fl));
                hits[gi + 1u].z = g1.z | (u32(round(shine * 7.0)) << 29u);
            }
            // debug view: surface colour only (what the recipes give)
            if (mode == 4) { col = albedo + emission; }
        }
        col = mark_edit(col, h.cell, h.normal, n, hp, hp_frame, on_body, body_i, lvl);
    } else {
        col = sky(o, dir);
    }

    // water: clear turquoise body (absorption + in-scatter along the
    // submerged segment), a rippled surface with fresnel sky reflection
    // and sun glints, and a foam line where the water is very shallow
    if (h.water_t >= 0.0 && mode == 0 && (!h.hit || h.water_t < h.t)) {
        if (P.misc.y != 0 && scene_t < INF) {
            sky_amount = surface_sky(gid.xy, scene_t, o + dir * (scene_t - 0.02));
        }
        var t_end = select(h.water_t + 400.0 * dm, h.t, h.hit);
        if (h.water_x >= 0.0) { t_end = min(t_end, h.water_x); } // camera under water: up to the exit surface
        let depth = max(t_end - h.water_t, 0.0) / dm;
        // Preserve the bank colour through a few centimetres of water.
        // A long path loses red first and then green, leaving blue pools.
        let absorb = exp(-depth * vec3<f32>(0.095, 0.033, 0.019));
        let ext = 1.0 - exp(-depth * 0.057);
        // Diffuse light reaches the water column from adjacent surface
        // patches too. Keep a solid roof dark and reject distant banks.
        if (P.misc.y != 0 && sky_amount < 0.98 && water_front > 0.0) {
            let stride = u32(P.cam_right.w);
            let dims = (P.resolution.xy + stride - 1u) / stride;
            let centre = vec2<i32>(gid.xy / stride);
            var incoming = 0.0;
            for (var i = 0; i < 9; i++) {
                let q = clamp(centre + vec2<i32>(i % 3 - 1, i / 3 - 1), vec2<i32>(0), vec2<i32>(dims) - 1);
                let probe = sky_samples[u32(q.x) + u32(q.y) * dims.x];
                let delta = abs(probe.x - scene_t) / max(dm * 4.0, scene_t * 0.12);
                incoming += probe.y / (1.0 + delta * delta);
            }
            sky_amount = max(sky_amount, sqrt(incoming / 9.0) * 0.88);
        }
        let deep = vec3<f32>(0.002, 0.080, 0.185);
        let shallow = vec3<f32>(0.026, 0.54, 0.62);
        let scatter = mix(shallow, deep, smoothstep(3.0, 26.0, depth));
        // Integrate light into the water where the surface sees the sun.
        // Use the same canopy depth as the shafts above the water.
        let entry = o + dir * h.water_t;
        var sun_access = 1.0;
        var column_light = 1.0;
        if (P.misc.y != 0 && SJ.direction.w != 0.0) {
            let frame = sun_frame();
            let across = frame.u * frame.texel;
            sun_access = (2.0 * sun_lit(frame, entry) + sun_lit(frame, entry + across) + sun_lit(frame, entry - across)) * 0.25;
            // Trace light through the first two metres. Nearby receivers
            // matter most. Stagger the taps to break up shadow-map bands.
            let path = dir * min(depth, 20.0) * dm;
            let seed = hash3(vec3<i32>(floor(entry)));
            column_light = 0.0;
            for (var i = 0; i < 6; i++) {
                let t = (f32(i) + seed) / 6.0;
                let point = entry + path * (t * t);
                column_light += sun_lit(frame, point + across * (fract(t * 4.5) - 0.5));
            }
            column_light /= 6.0;
        }
        sun_access *= sky_amount * day_amount();
        // Skylight in shade is much cooler than light scattered in a sunbeam.
        let skylight = sky_amount * vec3<f32>(0.14, 0.19, 0.33) * (0.14 + 0.86 * day_amount());
        let pool_light = skylight + column_light * sky_amount * day_amount() * vec3<f32>(1.56, 1.68, 1.86);
        col = col * absorb * (1.0 - ext * 0.56) + scatter * ext * pool_light;
        let sn = water_face(entry, dir);
        if (water_front > 0.0 && sn.y >= 0.0) {
            let sp = entry;
            let side = sn.y == 0.0;
            // Sample waves at the centre of each top face. The side
            // of a jet has its geometric voxel normal.
            let wcell = vec2<i32>(floor(sp.xz - sn.xz * 0.5 + dir.xz * 1e-4));
            let wlod = smoothstep(0.35, 1.0, water_front * 2.0 * tanf / f32(res.y));
            let cc = (vec2<f32>(wcell) + vec2<f32>(0.5));
            let surface_cell = mix(cc, sp.xz, wlod);
            let current = surface_cell / dm;
            let curl = vec2<f32>(sin(dot(current, vec2<f32>(0.63, 0.35)) + time),
                cos(dot(current, vec2<f32>(-0.31, 0.81)) - time * 0.72));
            let fq = surface_cell + curl * (0.58 * dm);
            let slope = ripple_slope(surface_cell);
            let agitation = smoothstep(0.012, 0.095, length(slope));
            let rs = slope * (4.5 / (1.0 + length(slope) * 10.0));
            var wn = normalize(water_normal(fq / dm, time, h.water_t / dm) + vec3<f32>(-rs.x, 0.0, -rs.y));
            let r = hash3(vec3<i32>(wcell.x, 3, wcell.y));
            let a = r * 6.2831 + time * (1.2 + 0.8 * r);
            wn = normalize(wn + vec3<f32>(cos(a), 0.0, sin(a)) * ((0.046 + 0.042 * agitation) * (1.0 - wlod)));
            if (side) { wn = sn; }
            let cosi = clamp(-dot(dir, wn), 0.0, 1.0);
            let fres = 0.032 + 0.968 * pow(1.0 - cosi, 3.8);
            var rd = reflect(dir, wn);
            // steep facets would mirror the ground colour below the horizon
            rd = normalize(vec3<f32>(rd.x, max(rd.y, 0.03), rd.z));
            // Preserve the ray even looking straight down: the second
            // pass uses it to refract the bed under moving wave facets.
            defer_rd = rd;
            defer_w = fres * sky_amount;
            // Broad reflected light and small animated glints under the canopy.
            let hv = normalize(sun - dir);
            let alignment = clamp(dot(wn, hv), 0.0, 1.0);
            // Individual sun-facing squares flash to ivory. Integrate
            // their highlights into a broad streak below pixel size.
            let flash = smoothstep(0.988 + r * 0.006, 0.996, alignment);
            let glint = mix(flash * (5.0 + 9.0 * r), 3.2 * pow(alignment, 105.0), wlod);
            let spec = (glint + pow(alignment, 30.0) * 0.72) * sun_access;
            col = col * (1.0 - fres) + vec3<f32>(1.0, 0.90, 0.69) * spec;
            if (side) {
                // a wall of water: its body seen side-on, in the light there is
                let ls = (0.55 + 0.45 * max(dot(wn, sun), 0.0)) * max(sun.y, 0.0) * sun_access;
                col = mix(col, vec3<f32>(0.10, 0.48, 0.44) * (skylight * 1.6 + vec3<f32>(ls)), 0.7);
                defer_w *= 0.3;
            }
            // Waterline foam needs a shallow horizontal surface.
            if (h.hit && !side) {
                let vdepth = (t_end - h.water_t) * -dir.y / dm; // 10 cm units
                let foam_n = caustic_layer(fq / dm * 1.7, time * 0.6);
                let wash = 1.0 - smoothstep(0.025, 0.44 + agitation * 0.6, vdepth);
                let froth = agitation * smoothstep(0.38, 0.79, r * 0.55 + foam_n);
                let f = wash * (0.13 + 0.78 * foam_n) + froth * 0.85;
                let lit = vec3<f32>(0.95, 0.97, 1.0) * (0.55 + 0.6 * max(sun.y, 0.0)) * sky_amount
                    * (0.06 + 0.94 * day_amount());
                col = mix(col, lit, clamp(f, 0.0, 0.85));
                defer_w *= 1.0 - clamp(f, 0.0, 0.85);
            }
        }
    }

    // The visible surface ends the air path, including water in front of
    // a distant bank. The sky and clouds already include their own haze.
    if (mode == 0 && scene_t < INF) {
        let metres = scene_t * 0.1 / dm;
        let mid_height = (o.y + 0.5 * dir.y * scene_t) * 0.1 / dm;
        let scatter = air_scatter(metres, mid_height) * sky_amount;
        col = mix(col, air_colour(dir), scatter);
        // a warm, gold-green haze in the middle distance (pollen and dust in
        // the summer air, lit by the sun); far off the air turns blue again
        let forward = pow(max(dot(dir, sun), 0.0), 8.0);
        let warm = smoothstep(3.0, 29.0, metres) * (1.0 - smoothstep(100.0, 500.0, metres))
            * (0.012 + 0.045 * forward) * sky_amount * day_amount();
        // (late in the day: deeper gold, towards orange)
        let late = 1.0 - smoothstep(0.12, 0.6, sun.y);
        let haze = mix(vec3<f32>(0.94, 0.54, 0.32), vec3<f32>(1.0, 0.43, 0.19), late) * (0.45 + 0.6 * max(sun.y, 0.0));
        col = mix(col, haze, warm);
        defer_w *= (1.0 - dot(scatter, vec3<f32>(0.2126, 0.7152, 0.0722))) * (1.0 - warm);
    }

    // hotbar: material swatches at the bottom centre
    let slots = (P.hotbar.w >> 8u) & 0xFFu;
    if (slots > 0u) {
        let sel = P.hotbar.w & 0xFFu;
        let sz = max(i32(res.y / 18u), 12);
        let gap = max(sz / 6, 2);
        let total = i32(slots) * (sz + gap) - gap;
        let x0 = i32(res.x) / 2 - total / 2;
        let y0 = i32(res.y) - sz - sz / 2;
        let px = vec2<i32>(gid.xy);
        if (px.y >= y0 - 3 && px.y < y0 + sz + 3 && px.x >= x0 - 3 && px.x < x0 + total + 3) {
            col = col * 0.35;
            scene_t = -1.0;
            let k = (px.x - x0) / (sz + gap);
            let lx = (px.x - x0) - k * (sz + gap);
            let ly = px.y - y0;
            if (k >= 0 && k < i32(slots) && lx < sz && ly >= 0 && ly < sz) {
                let word = P.hotbar[u32(k) / 4u];
                let id = (word >> ((u32(k) % 4u) * 8u)) & 0xFFu;
                var c = palette[id].rgb * 1.6;
                if (id == MAT_GLOW) { c = palette[id].rgb * 3.0; }
                // simple bevel
                let e = min(min(lx, ly), min(sz - 1 - lx, sz - 1 - ly));
                if (e < 2) { c *= select(0.6, 1.4, lx < 2 || ly < 2); }
                if (u32(k) == sel && e < 3) { c = vec3<f32>(6.0); }
                col = c;
            }
        }
    }

    // crosshair (internal resolution)
    let dpx = abs(vec2<i32>(gid.xy) - vec2<i32>(res / 2u));
    let arm = max(i32(res.y / 90u), 4);
    if ((P.hotbar.w & 0x80000000u) == 0u && ((dpx.x <= arm && dpx.y == 0) || (dpx.y <= arm && dpx.x == 0))) {
        col = select(vec3<f32>(6.0), vec3<f32>(0.0), dot(col, vec3<f32>(0.33)) > 0.8);
        scene_t = -1.0;
    }

    // (alpha, for taa.wgsl: 1..2 = the spread of the light's random samples)
    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(col, 1.0 + clamp(glow_span * 0.25, 0.0, 1.0)));
    let solid_t = select(select(INF, h.t, h.hit), -1.0, scene_t < 0.0);
    // z: reflection weight (8 bits) * 4 + rd.x + 1, w: rd.z (rd.y > 0 follows)
    var rz = 0.0;
    let q = round(clamp(defer_w, 0.0, 1.0) * 255.0);
    if (q > 0.0 && scene_t > 0.0) { rz = q * 4.0 + clamp(defer_rd.x, -1.0, 1.0) + 1.0; }
    if (ground_visibility >= 0.0 && scene_t == solid_t && scene_t > 0.0) { rz = -1.0 - ground_visibility; }
    // Pixels without deferred reflections share their sky fill with surface effects.
    textureStore(depth_out, vec2<i32>(gid.xy), vec4<f32>(scene_t, solid_t, rz, select(sky_amount, defer_rd.z, rz > 0.0)));
    textureStore(z_out, vec2<i32>(gid.xy), vec4<f32>(scene_t));
}

// ---------------------------------------------------------------------------
// Water reflections in screen space, after the trace. A grazing water pixel
// left its reflection ray and weight in the depth texture; the ray is walked
// in growing steps, each point projected to the screen and compared with the
// depth there. The first point that lies just behind the visible surface
// takes that pixel's colour; a ray that leaves the screen sees the sky.
fn ssr_pixel(q: vec3<f32>) -> vec3<f32> {
    // pixel (xy) of a grid-local point and its distance (z); z < 0 = behind
    let v = q - P.cam_pos.xyz;
    let z = dot(v, P.cam_fwd.xyz);
    if (z <= 0.01) { return vec3<f32>(-1.0); }
    let tanf = P.cam_pos.w;
    let aspect = P.cam_fwd.w;
    let ux = dot(v, P.cam_right.xyz) / (z * tanf * aspect);
    let uy = -dot(v, P.cam_up.xyz) / (z * tanf);
    let res = vec2<f32>(P.resolution.xy);
    let px = (vec2<f32>(ux, uy) + vec2<f32>(1.0)) * 0.5 * res - vec2<f32>(0.5) - P.jitter.xy;
    return vec3<f32>(px, length(v));
}

// ---------------------------------------------------------------------------
// Light shafts. `sun_depth` traces rays straight down the sun direction on a
// square around the camera and keeps how far each got: a sun-space depth map.
// The map is anchored to the world and wraps around (texel k is stored at
// k mod N), so as the camera moves only the strips that come into view are
// traced, plus a band per frame after edits or small sun changes. The composite pass
// then walks every view ray through the air in a few jittered steps and asks
// the map whether each point sees the sun: the lit stretches scatter warm
// light towards the eye, the shadowed ones (under trunks and leaves) do not.
// TAA averages the jitter over frames.
@group(0) @binding(22) var sun_map_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(23) var sun_map: texture_2d<f32>;
// Glass on the way to the sun, in the same texels: x = height of the first
// pane (-INF: none), y = what the light keeps of its colour (8 bits a channel).
@group(0) @binding(37) var sun_glass_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(35) var sun_glass: texture_2d<f32>;
struct SunJobs {
    window: vec4<i32>,          // xy = the map's low corner (texels), z = rects, w = texels in them
    rects: array<vec4<i32>, 4>, // texels to trace: x0, y0, width, height
    direction: vec4<f32>,      // basis shared by all resident texels
};
@group(0) @binding(24) var<uniform> SJ: SunJobs;

const SUN_MAP_N: i32 = 1024;      // papinvox_render::SUN_MAP_N
const SUN_MAP_M: f32 = 72.0;      // metres across (7 cm a texel), papinvox_render::SUN_MAP_M
// The map holds, per texel, how far along the sun's direction its first
// blocker lies (cells, from the grid's origin): below everything where the
// ray meets nothing, SUN_MAP_UNKNOWN where it ran out of steps. Its second
// channel holds the same for the first blocker of the grid that is no leaf,
// in every other texel of every other row: that ray goes through the whole
// crown, and what it finds only dims far leaves.
const SUN_MAP_UNKNOWN: f32 = INF;
const SUN_MAP_UP_M: f32 = 400.0;  // its rays start this far up-sun of the eye
const SHAFT_STEPS: i32 = 12;
const SHAFT_RANGE_M: f32 = 56.0;  // shafts end here; the aerial fog takes over
const SHAFT_MAX: f32 = 0.47;      // the most light the haze adds
const HAZE_PER_M: f32 = 0.019;    // sunlit haze: scattering and extinction along a shaft, 1/m

struct SunFrame {
    u: vec3<f32>,
    v: vec3<f32>,
    s: vec3<f32>,     // towards the sun
    texel: f32,       // cells
};

fn sun_frame() -> SunFrame {
    var f: SunFrame;
    let s = SJ.direction.xyz;
    let helper = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(s.z) > 0.9);
    f.u = normalize(cross(s, helper));
    f.v = cross(s, f.u);
    f.s = s;
    let dm = f32(max(P.resolution.w, 1u));
    f.texel = SUN_MAP_M * 10.0 * dm / f32(SUN_MAP_N);
    return f;
}

fn wrap_texel(k: vec2<i32>) -> vec2<i32> {
    // Power-of-two torus, including negative coordinates.
    return k & vec2<i32>(SUN_MAP_N - 1);
}

// Twelve points of a unit disc, the rim first.
const SUN_DISC = array<vec2<f32>, 12>(
    vec2<f32>(1.0, 0.0), vec2<f32>(-1.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(0.0, -1.0),
    vec2<f32>(0.55, 0.55), vec2<f32>(-0.55, 0.55), vec2<f32>(0.55, -0.55), vec2<f32>(-0.55, -0.55),
    vec2<f32>(0.35, 0.1), vec2<f32>(-0.35, -0.1), vec2<f32>(-0.1, 0.35), vec2<f32>(0.1, -0.35),
);
// A blocker this far off (a hill, the trees on its crest) blurs its shadow's
// edge over SUN_SOFT_M each way, as the width of the sun's disc does.
const SUN_FAR_M: f32 = 40.0;
const SUN_SOFT_M: f32 = 0.8;

// The share of the sun that far blockers leave at p (cells): 1 all of it.
fn far_sun(f: SunFrame, p: vec3<f32>) -> f32 {
    let cells = 10.0 * f32(max(P.resolution.w, 1u));
    let uv = vec2<f32>(dot(p, f.u), dot(p, f.v));
    let limit = dot(p, f.s) + SUN_FAR_M * cells;
    var open = 0.0;
    for (var i = 0; i < 12; i++) {
        let k = vec2<i32>(floor((uv + SUN_DISC[i] * (SUN_SOFT_M * cells)) / f.texel));
        let d = k - SJ.window.xy;
        var blocker = -INF;
        if (all(d >= vec2<i32>(0)) && all(d < vec2<i32>(SUN_MAP_N))) { blocker = textureLoad(sun_map, wrap_texel(k), 0).x; }
        open += select(1.0, 0.0, blocker > limit && blocker != SUN_MAP_UNKNOWN);
        // the rim agrees: no edge near
        if (i == 3 && (open == 0.0 || open == 4.0)) { return open * 0.25; }
    }
    return open / 12.0;
}

// Bilinear percentage-closer filtering on a horizontal voxel face. Compare
// each sample with the receiver plane at that texel's centre. This keeps
// slanting sun rays from casting the ground's own shadow back onto it.
fn ground_sun(p: vec3<f32>) -> f32 {
    if (SJ.direction.w == 0.0) { return -1.0; }
    let f = sun_frame();
    let uv = vec2<f32>(dot(p, f.u), dot(p, f.v)) / f.texel - 0.5;
    let base = vec2<i32>(floor(uv));
    let local = base - SJ.window.xy;
    if (any(local < vec2<i32>(0)) || any(local >= vec2<i32>(SUN_MAP_N - 1))) { return -1.0; }
    let frac = fract(uv);
    let receiver = dot(p, f.s);
    let far = SUN_FAR_M * 10.0 * f32(max(P.resolution.w, 1u));
    var lit: array<f32, 4>;
    for (var i = 0u; i < 4u; i++) {
        let k = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        let delta = (vec2<f32>(k) - frac) * f.texel;
        let height = receiver - dot(delta, vec2<f32>(f.u.y, f.v.y)) / max(f.s.y, 0.1);
        let blocker = textureLoad(sun_map, wrap_texel(base + k), 0).x;
        if (blocker == SUN_MAP_UNKNOWN) { return -1.0; }
        lit[i] = select(0.0, 1.0, height >= blocker - 0.035 || blocker > height + far);
    }
    // Interpolating differences preserves exactly 1 on uniformly lit ground.
    // That also skips the sky-visibility lookup for an unshadowed receiver.
    let lower = lit[0] + frac.x * (lit[1] - lit[0]);
    let upper = lit[2] + frac.x * (lit[3] - lit[2]);
    let near = lower + frac.y * (upper - lower);
    if (near <= 0.0) { return 0.0; }
    return near * far_sun(f, p);
}

// The sun map's light on any voxel face of normal `n` facing the sun:
// like ground_sun, each sample compared with the face's plane at its
// texel. A texel spans a few cells, so the plane is allowed more slack the
// more steeply it slants away from the sun's view.
fn face_sun(p: vec3<f32>, n: vec3<f32>) -> f32 {
    if (SJ.direction.w == 0.0) { return -1.0; }
    let f = sun_frame();
    let ns = dot(f.s, n);
    if (ns <= 0.05) { return -1.0; }
    let uv = vec2<f32>(dot(p, f.u), dot(p, f.v)) / f.texel - 0.5;
    let base = vec2<i32>(floor(uv));
    let local = base - SJ.window.xy;
    if (any(local < vec2<i32>(0)) || any(local >= vec2<i32>(SUN_MAP_N - 1))) { return -1.0; }
    let frac = fract(uv);
    let receiver = dot(p, f.s);
    let slope = vec2<f32>(dot(f.u, n), dot(f.v, n)) / ns;
    let far = SUN_FAR_M * 10.0 * f32(max(P.resolution.w, 1u));
    let slack = 0.035 + 0.5 * f.texel * min(length(slope), 3.0);
    var lit: array<f32, 4>;
    for (var i = 0u; i < 4u; i++) {
        let k = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        let delta = (vec2<f32>(k) - frac) * f.texel;
        let height = receiver - dot(delta, slope);
        let blocker = textureLoad(sun_map, wrap_texel(base + k), 0).x;
        if (blocker == SUN_MAP_UNKNOWN) { return -1.0; }
        lit[i] = select(0.0, 1.0, height >= blocker - slack || blocker > height + far);
    }
    let lower = lit[0] + frac.x * (lit[1] - lit[0]);
    let upper = lit[2] + frac.x * (lit[3] - lit[2]);
    let near = lower + frac.y * (upper - lower);
    if (near <= 0.0) { return 0.0; }
    return near * far_sun(f, p);
}

@compute @workgroup_size(64, 1, 1)
fn sun_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    var i = i32(gid.x);
    if (i >= SJ.window.w) { return; }
    var k = vec2<i32>(0);
    var found = false;
    for (var j = 0; j < min(SJ.window.z, 4); j++) {
        let r = SJ.rects[j];
        let n = r.z * r.w;
        if (i < n) {
            k = r.xy + vec2<i32>(i % r.z, i / r.z);
            // Scroll strips, edits and refresh bands can overlap. Only
            // the first rectangle writes each physical texel.
            for (var prior = 0; prior < j; prior++) {
                let earlier = SJ.rects[prior];
                let q = k - earlier.xy;
                if (all(q >= vec2<i32>(0)) && all(q < earlier.zw)) { return; }
            }
            found = true;
            break;
        }
        i -= n;
    }
    if (!found) { return; }
    let f = sun_frame();
    let q = (vec2<f32>(k) + vec2<f32>(0.5)) * f.texel;
    // the land past the grid too: a hill there shades what is inside
    let top = dot(P.cam_pos.xyz, f.s) + SUN_MAP_UP_M * 10.0 * f32(max(P.resolution.w, 1u));
    let o = f.u * q.x + f.v * q.y + f.s * top;
    pass_glass = true;
    let land = trace_landscape(o, -f.s, INF, u32(P.grid_dims.w), 0.0, INF);
    let h = land.h;
    if (HAS_GLASS) {
        var pane = vec2<f32>(-INF, 0.0);
        if (glass_seen != 0u) {
            let tint = glass_path(o, -f.s, select(INF, h.t, h.hit), u32(P.grid_dims.w));
            pane = vec2<f32>(top - tint.w, pack_tint(tint.rgb));
        }
        textureStore(sun_glass_out, wrap_texel(k), vec4<f32>(pane, 0.0, 0.0));
    }
    let first = select(select(-INF, top - h.t, h.hit), SUN_MAP_UNKNOWN, h.limit);
    var wood = first;
    if (h.hit && all((k & vec2<i32>(1)) == vec2<i32>(0)) && (land.k >= 0 || (u32(palette[h.mat].w) & MAT_FLAG_FOLIAGE) != 0u)) {
        // nothing but leaves and air before this hit: go on from there
        let w = trace_grid(o - f.s * h.t, -f.s, u32(P.grid_dims.w), P.grid_dims.xyz, 0u, INF);
        wood = select(select(-INF, top - h.t - w.t, w.hit), SUN_MAP_UNKNOWN, w.limit);
    }
    textureStore(sun_map_out, wrap_texel(k), vec4<f32>(first, wood, 0.0, 0.0));
}

// Colours in 24 bits, exact in a float.
fn pack_tint(c: vec3<f32>) -> f32 {
    let q = vec3<u32>(round(clamp(sqrt(c), vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0));
    return f32(q.x | (q.y << 8u) | (q.z << 16u));
}

fn unpack_tint(v: f32) -> vec3<f32> {
    let q = u32(v);
    let c = vec3<f32>(vec3<u32>(q, q >> 8u, q >> 16u) & vec3<u32>(255u)) / 255.0;
    return c * c;
}

// What glass leaves of the sunlight at grid-local point `p`: white where
// none is in the way or the map does not reach.
fn glass_tint(f: SunFrame, k: vec2<i32>, height: f32) -> vec3<f32> {
    let d = k - SJ.window.xy;
    if (any(d < vec2<i32>(0)) || any(d >= vec2<i32>(SUN_MAP_N))) { return vec3<f32>(1.0); }
    let pane = textureLoad(sun_glass, wrap_texel(k), 0).xy;
    if (pane.x < height + f.texel) { return vec3<f32>(1.0); }
    return unpack_tint(pane.y);
}

fn glass_sun(p: vec3<f32>) -> vec3<f32> {
    let f = sun_frame();
    let uv = vec2<f32>(dot(p, f.u), dot(p, f.v)) / f.texel - 0.5;
    let base = vec2<i32>(floor(uv));
    let frac = fract(uv);
    let height = dot(p, f.s);
    let a = mix(glass_tint(f, base, height), glass_tint(f, base + vec2<i32>(1, 0), height), frac.x);
    let b = mix(glass_tint(f, base + vec2<i32>(0, 1), height), glass_tint(f, base + vec2<i32>(1, 1), height), frac.x);
    return mix(a, b, frac.y);
}

// The share of the sun that wood and ground leave at grid-local point `p`,
// whatever leaves are in the way; -1 where the map does not know.
fn wood_sun(p: vec3<f32>) -> f32 {
    if (SJ.direction.w == 0.0) { return -1.0; }
    let f = sun_frame();
    let uv = (vec2<f32>(dot(p, f.u), dot(p, f.v)) / f.texel - 0.5) * 0.5;
    let base = vec2<i32>(floor(uv)) * 2;
    let local = base - SJ.window.xy;
    if (any(local < vec2<i32>(0)) || any(local >= vec2<i32>(SUN_MAP_N - 2))) { return -1.0; }
    let height = dot(p, f.s) + 0.5 * f.texel;
    var lit: array<f32, 4>;
    for (var i = 0u; i < 4u; i++) {
        let blocker = textureLoad(sun_map, wrap_texel(base + 2 * vec2<i32>(i32(i & 1u), i32(i >> 1u))), 0).y;
        if (blocker == SUN_MAP_UNKNOWN) { return -1.0; }
        lit[i] = select(0.0, 1.0, height >= blocker);
    }
    let frac = fract(uv);
    return mix(mix(lit[0], lit[1], frac.x), mix(lit[2], lit[3], frac.x), frac.y);
}

// 1 where grid-local point `p` sees the sun, 0 in shadow; outside the map lit.
fn sun_lit(f: SunFrame, p: vec3<f32>) -> f32 {
    let k = vec2<i32>(floor(vec2<f32>(dot(p, f.u), dot(p, f.v)) / f.texel));
    let d = k - SJ.window.xy;
    if (any(d < vec2<i32>(0)) || any(d >= vec2<i32>(SUN_MAP_N))) { return 1.0; }
    let blocker = textureLoad(sun_map, wrap_texel(k), 0).x;
    return select(0.0, 1.0, blocker == SUN_MAP_UNKNOWN || dot(p, f.s) > blocker - f.texel);
}

// Sunlight passing through leaves: what a metre of crown takes (1/m), and
// how bright the rest is seen from any side and, on top, towards the sun.
const LEAF_PER_M: f32 = 0.9;
const LEAF_GLOW_ALL: f32 = 0.39;
const LEAF_GLOW_FWD: f32 = 1.05;

// The share of the sunlight that reaches the leaf at grid-local point `p`
// through what is in front of it, averaged over the width of the sun's blur
// (a hill's shadow then ends softly across a crown); -1 off the map.
// (A map still catching up with an edit or a moving sun serves: leaves
// that lost their shade until it has would flash.)
fn leaf_sun(p: vec3<f32>) -> f32 {
    if (P.misc.y == 0) { return -1.0; }
    let f = sun_frame();
    let cells = 10.0 * f32(max(P.resolution.w, 1u));
    let uv = vec2<f32>(dot(p, f.u), dot(p, f.v));
    let height = dot(p, f.s);
    var sum = 0.0;
    // Four outer and four inner points capture broad transmission.
    for (var i = 0; i < 8; i++) {
        let k = vec2<i32>(floor((uv + SUN_DISC[select(i, i+4, i>=4)] * (SUN_SOFT_M * cells)) / f.texel));
        let d = k - SJ.window.xy;
        if (any(d < vec2<i32>(0)) || any(d >= vec2<i32>(SUN_MAP_N))) { return -1.0; }
        let blocker = textureLoad(sun_map, wrap_texel(k), 0).x;
        if (blocker == SUN_MAP_UNKNOWN) { return -1.0; }
        sum += exp(-LEAF_PER_M * max(blocker - height, 0.0) / cells);
    }
    return sum / 8.0;
}

// How deep a leaf off the map lies in what is in front of it towards the
// sun, in metres and roughly: none on a sunlit
// face, some where the sun is clear a few metres on (the leaf lies in its
// own crown), a lot where more is in the way (a hill, the woods). Without
// steps to spend the leaf is taken to lie in its own crown.
fn leaf_depth(px: vec2<u32>, cell: vec3<i32>, lvl: i32, sunlit: bool, max_steps: u32) -> f32 {
    if (P.misc.y == 0 || sunlit) { return 0.0; }
    if (MAP_LIGHTING || max_steps == 0u) { return 2.0; }
    return select(2.0, 8.0, sun_hidden(px, cell, vec3<i32>(0), lvl, true, max_steps));
}

// Henyey-Greenstein phase function.
fn phase_hg(c: f32, g: f32) -> f32 {
    let k = 1.0 + g * g - 2.0 * g * c;
    return (1.0 - g * g) / (12.566371 * k * sqrt(k));
}

// Haze along the view ray up to `scene_t` (cells): the light it scatters
// towards the eye. It dims nothing behind it: the haze is thin, only its
// sunlit stretches show (no grey veil over the distance).
fn light_shafts(px: vec2<i32>, o: vec3<f32>, dir: vec3<f32>, scene_t: f32) -> vec3<f32> {
    let dm = f32(max(P.resolution.w, 1u));
    let cell_m = 0.1 / dm;
    let t_end = min(scene_t, SHAFT_RANGE_M / cell_m);
    let d_m = t_end * cell_m;
    let f = sun_frame();
    let sun = P.sun_dir.xyz;
    let cs = dot(dir, sun);
    // a sharp glow round the sun on a narrower forward lobe
    let phase = 0.03 * 0.0795775 + 0.8 * phase_hg(cs, 0.85) + 0.17 * phase_hg(cs, 0.4);
    // (pollen and dust in the woods: a golden haze; late in the day the
    // low light crosses more of it on its way down, the shafts stand out)
    let late = 1.0 - smoothstep(0.12, 0.6, sun.y);
    let scatter = sun_light(sun) * mix(vec3<f32>(1.0, 0.86, 0.46), vec3<f32>(1.0, 0.74, 0.36), late) * phase * HAZE_PER_M * d_m * (1.0 + 1.3 * late);
    // the most the shafts could add (lit all the way): looking away from the
    // sun that is too little to see, and the walk is skipped
    let most = scatter.r;
    if (most < 0.012) { return vec3<f32>(0.0); }
    // interleaved gradient noise, moved on every frame (TAA averages it)
    let pf = vec2<f32>(px) + vec2<f32>(f32(P.resolution.z % 64u) * 5.588238);
    let jit = fract(52.982918 * fract(dot(pf, vec2<f32>(0.06711056, 0.00583715))));
    var lit = vec3<f32>(0.0);
    let stained = glass_near();
    // Faint shafts converge with fewer jittered samples.
    let full = select(SHAFT_STEPS / 2, SHAFT_STEPS, most > 0.12);
    let count = select(full, full / 2, P.lod_f.w > 0.0);
    let n = f32(count);
    for (var i = 0; i < count; i++) {
        // denser near the eye, where the shafts are largest on screen
        let x = (f32(i) + jit) / n;
        let t = t_end * x * x;
        let p = o + dir * t;
        // the haze gathers low, near the ground under the trees, and thins
        // overhead (the eye stands about 1.7 m up)
        let above = (p.y - o.y) * cell_m;
        let dense = clamp(exp(-above / 6.0), 0.35, 1.8);
        let w = exp(-HAZE_PER_M * t * cell_m) * 2.0 * x / n * dense;
        let open = sun_lit(f, p) * w;
        if (stained && open > 0.0) {
            lit += open * glass_tint(f, vec2<i32>(floor(vec2<f32>(dot(p, f.u), dot(p, f.v)) / f.texel)), dot(p, f.s));
        } else {
            lit += open;
        }
    }
    let add = scatter * lit * smoothstep(0.012, 0.04, most) * cloud_shadow(o + dir * (0.5 * t_end));
    // Near the sun the lobe is tens of times the land's own light. Faint
    // shafts keep their strength, the glow stops at SHAFT_MAX: the hills and
    // trees in front of a low sun stay visible through it.
    let over = add.r / SHAFT_MAX;
    return add / sqrt(1.0 + over * over);
}

// Pair opposite samples so the two slopes of a plane cancel. A concave
// pair occludes the receiver. A nearby lit face returns diffuse colour.
// Distances are in decimetres, with a small bias for the voxel staircase.
fn forest_light(px: vec2<i32>, depth: f32, colour: vec3<f32>) -> vec3<f32> {
    let dm = f32(max(P.resolution.w, 1u));
    let metres = depth * 0.1 / dm;
    let pixel = 2.0 * P.cam_pos.w * depth / f32(P.resolution.y);
    let limit = vec2<i32>(P.resolution.xy) - 1;
    let reach = clamp(5.0 * dm / pixel, 3.0, 32.0);
    var occlusion = 0.0;
    var bounced = vec3<f32>(0.0);
    var axis = vec2<f32>(0.924, 0.383);
    // Alternate the two sample pairs in the fast profile. Each frame
    // still covers the full radius rather than just its inner rings.
    let fast = P.lod_f.w > 0.0;
    let axes = select(5, 2, fast);
    if (fast && (P.resolution.z & 1u) != 0u) { axis = vec2<f32>(-axis.y,axis.x); }
    for (var i = 0; i < axes; i++) {
        let ring = select(i,i*3,fast);
        let radius = 1.5 + reach * (0.08 + 0.055 * f32(ring * ring));
        let step_px = vec2<i32>(round(axis * radius));
        let span = length(vec2<f32>(step_px)) * pixel;
        var horizon = 0.0;
        for (var j = -1; j <= 1; j += 2) {
            let q = clamp(px + j * step_px, vec2<i32>(0), limit);
            let z = textureLoad(z_in, q, 0).x;
            let dz = depth - z;
            let falloff = 1.0 - smoothstep(3.0 * dm, 12.0 * dm, abs(dz));
            let cosine = (dz - 0.38) * inverseSqrt(span * span + dz * dz);
            horizon += cosine * falloff;
            let source = min(textureLoad(scene_in, q, 0).rgb, vec3<f32>(2.5));
            bounced += source * max(cosine, 0.0) * falloff;
        }
        occlusion += max(horizon, 0.0);
        axis = vec2<f32>(0.309 * axis.x - 0.951 * axis.y, 0.951 * axis.x + 0.309 * axis.y);
    }
    let weight = 5.0 / f32(axes);
    let contact = exp(-0.145 * weight * occlusion);
    let indirect = bounced * weight * 0.085 * sqrt(max(colour, vec3<f32>(0.0)));
    return mix(colour * contact + indirect, colour, smoothstep(14.0, 32.0, metres));
}

@compute @workgroup_size(8, 8, 1)
fn reflect_ssr(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = P.resolution.xy;
    if (gid.x >= res.x || gid.y >= res.y) { return; }
    let px = vec2<i32>(gid.xy);
    let dd = textureLoad(depth_in, px, 0);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5) + P.jitter.xy) / vec2<f32>(res) * 2.0 - vec2<f32>(1.0);
    let tanf = P.cam_pos.w;
    let aspect = P.cam_fwd.w;
    let dir = normalize(P.cam_fwd.xyz + P.cam_right.xyz * (uv.x * tanf * aspect) - P.cam_up.xyz * (uv.y * tanf));
    var haze = vec3<f32>(0.0);
    // (not with the eye under water)
    let eye_cell = vec3<i32>(floor(P.cam_pos.xyz));
    let dry = any(eye_cell < vec3<i32>(0)) || any(eye_cell >= P.grid_dims.xyz * 8) || mat_at(eye_cell, P.grid_dims.xyz, 0u) != MAT_WATER;
    if (P.jitter.w > 0.5 && dd.x > 0.0 && dry) {
        haze = light_shafts(px, P.cam_pos.xyz, dir, dd.x);
    }
    let qw = floor(dd.z / 4.0);
    if (qw < 1.0) {
        let contact = P.misc.z != 0 && dd.x == dd.y && dd.x > 0.0 && dd.x < 320.0 * f32(P.resolution.w);
        if (contact || any(haze > vec3<f32>(0.0))) {
            let seen = textureLoad(scene_in, px, 0);
            var c = seen.rgb;
            if (contact) { c = forest_light(px, dd.x, c); }
            textureStore(out_tex, px, vec4<f32>(c + haze, seen.a));
        }
        return;
    }
    let w = qw / 255.0;
    let rx = dd.z - qw * 4.0 - 1.0;
    let rz = dd.w;
    let rd = vec3<f32>(rx, sqrt(max(1.0 - rx * rx - rz * rz, 0.0)), rz);
    let p0 = P.cam_pos.xyz + dir * dd.x;
    let dm = f32(max(P.resolution.w, 1u));
    let rf = vec2<f32>(res);
    // first step about two pixels at the surface's distance
    let pix = dd.x * 2.0 * tanf / rf.y;
    var t = max(2.0 * pix, 0.5);
    var t_prev = 0.0;
    var found = false;
    var hit_px = vec2<f32>(0.0);
    var edge = 1.0;
    var last = vec2<f32>(-1.0); // last point on screen, for rays that leave it
    // Very weak reflections use the sky, but still refract below.
    for (var k = 0; k < 24 && w >= 0.05; k++) {
        let s = ssr_pixel(p0 + rd * t);
        if (s.z < 0.0 || any(s.xy < vec2<f32>(0.0)) || any(s.xy > rf - vec2<f32>(1.0))) { break; }
        last = s.xy;
        let sd = textureLoad(z_in, vec2<i32>(s.xy + vec2<f32>(0.5)), 0).x;
        let thick = max(t - t_prev, 2.0 * dm) * 1.5;
        if (sd > 0.0 && s.z > sd + 0.05 * dm && s.z < sd + thick) {
            // refine between the last point in front and this one
            var a = t_prev;
            var b = t;
            for (var j = 0; j < 4; j++) {
                let m = 0.5 * (a + b);
                let sm = ssr_pixel(p0 + rd * m);
                let dm2 = textureLoad(z_in, vec2<i32>(sm.xy + vec2<f32>(0.5)), 0).x;
                if (dm2 > 0.0 && sm.z > dm2) { b = m; } else { a = m; }
            }
            let sb = ssr_pixel(p0 + rd * b);
            hit_px = clamp(sb.xy, vec2<f32>(0.0), rf - vec2<f32>(1.0));
            found = true;
            // fade out towards the screen border
            let bd = min(min(hit_px.x, rf.x - 1.0 - hit_px.x), min(hit_px.y, rf.y - 1.0 - hit_px.y));
            edge = smoothstep(0.0, rf.y * 0.06, bd);
            break;
        }
        t_prev = t;
        t = t * 1.35 + 2.0 * pix;
    }
    // a ray that leaves the screen through the sides or the bottom most
    // likely meets the bank there: take the colour at the border; through
    // the top it sees what is above the horizon (the sky)
    var refl = vec3<f32>(0.0);
    if (!found || edge < 1.0) {
        var sky_weight = 1.0;
        if (last.x >= 0.0) {
            let lp = vec2<i32>(last + vec2<f32>(0.5));
            let ld = textureLoad(z_in, lp, 0).x;
            if (ld > 0.0 && ld < 1e29) {
                sky_weight = 1.0 - smoothstep(rf.y * 0.05, rf.y * 0.2, last.y);
                refl = textureLoad(scene_in, lp, 0).rgb;
            }
        }
        if (sky_weight > 0.0) {
            if (w < 0.05) {
                refl = sky_base(rd);
            } else {
                refl = mix(refl, sky(P.cam_pos.xyz, rd), sky_weight);
            }
        }
    }
    if (found) {
        let c = textureLoad(scene_in, vec2<i32>(hit_px + vec2<f32>(0.5)), 0).rgb;
        refl = mix(refl, c, edge);
    }
    // Sample the same gas voxels before the primary fire draw.
    if (w >= 0.05) {
        refl = mirror_flames(p0, rd, select(INF, t, found), refl);
    }
    var base = textureLoad(scene_in, px, 0).rgb;
    // Recover the wave normal from the incident and reflected rays. Trace
    // through the surface to the estimated depth of the bed. Reject taps
    // across shorelines or on a hull above the water.
    if (dd.y > dd.x && dd.y < INF && dir.y < -0.01) {
        let wave = normalize(rd - dir);
        let below = refract(dir, wave, 0.7519);
        let depth = min((dd.y - dd.x) * -dir.y, 15.0 * dm);
        let through = ssr_pixel(p0 + below * (depth / max(-below.y, 0.1)));
        let delta = through.xy - vec2<f32>(px);
        let q = px + vec2<i32>(round(delta * min(0.40, 0.04 * rf.y / max(length(delta), 0.01))));
        if (all(q >= vec2<i32>(0)) && all(q < vec2<i32>(res))) {
            let other = textureLoad(depth_in, q, 0);
            if (other.x > 0.0 && other.y > other.x && other.y < INF) {
                let confidence = 1.0 - smoothstep(1.0, 9.0, abs(dd.y - other.y) / dm);
                let bent = textureLoad(scene_in, q, 0).rgb;
                base = mix(base, bent, confidence * 0.84 * (1.0 - w));
            }
        }
    }
    textureStore(out_tex, px, vec4<f32>(base + refl * w + haze, 1.0));
}

// ---------------------------------------------------------------------------
// Ray probe: trace a list of rays and write raw hit records for readback.
// rays[2i] = origin (grid-local), rays[2i+1] = direction
// out[2i]  = (cell.xyz, mat | -1 miss | -2 step limit), out[2i+1] = (normal.xyz, bitcast t)
@group(0) @binding(5) var<storage, read> rays: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> probe_out: array<vec4<i32>>;

@compute @workgroup_size(64, 1, 1)
fn probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = arrayLength(&rays) / 2u;
    let i = gid.x;
    if (i >= n) { return; }
    let h = trace(rays[2u * i].xyz, rays[2u * i + 1u].xyz, u32(P.grid_dims.w));
    var code = -1;
    if (h.hit) { code = i32(h.mat); }
    if (h.limit) { code = -2; }
    probe_out[2u * i] = vec4<i32>(h.cell, code);
    probe_out[2u * i + 1u] = vec4<i32>(h.normal, bitcast<i32>(h.t));
}

// Water probe: water segment and hit distance per ray.
// out[i] = (bitcast water entry, bitcast water exit, bitcast t, mat | -1 miss | -2 limit)
@compute @workgroup_size(64, 1, 1)
fn probe_water(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = arrayLength(&rays) / 2u;
    let i = gid.x;
    if (i >= n) { return; }
    let h = trace(rays[2u * i].xyz, rays[2u * i + 1u].xyz, u32(P.grid_dims.w));
    var code = -1;
    if (h.hit) { code = i32(h.mat); }
    if (h.limit) { code = -2; }
    probe_out[i] = vec4<i32>(bitcast<i32>(h.water_t), bitcast<i32>(h.water_x), bitcast<i32>(h.t), code);
}

// Bodies probe: nearest body hit per ray (local cell, local normal, t).
// out[2i].w = material + 65536 * body index, -1 miss.
@compute @workgroup_size(64, 1, 1)
fn probe_bodies(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = arrayLength(&rays) / 2u;
    let i = gid.x;
    if (i >= n) { return; }
    let bh = trace_bodies(rays[2u * i].xyz, rays[2u * i + 1u].xyz, u32(P.grid_dims.w), INF, false);
    var code = -1;
    if (bh.hit) { code = i32(bh.h.mat) + i32(bh.idx) * 65536; }
    probe_out[2u * i] = vec4<i32>(bh.h.cell, code);
    probe_out[2u * i + 1u] = vec4<i32>(bh.h.normal, bitcast<i32>(bh.h.t));
}
