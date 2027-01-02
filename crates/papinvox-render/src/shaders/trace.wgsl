// Direct voxel ray tracing in a compute pass.
// Units: 1.0 = one cell, grid-local coordinates (params.wgsl).

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> bindex: array<u32>;
@group(0) @binding(2) var<storage, read> pool: array<u32>;
@group(0) @binding(3) var<storage, read> palette: array<vec4<f32>>;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba16float, write>;
// distance to the first opaque thing along each ray (cells; water surface
// counts when seen from above), and in y to the first solid one (water never counts); effects test them
@group(0) @binding(8) var depth_out: texture_storage_2d<rgba32float, write>;
// the reflection pass (reflect_ssr) reads the depth and a copy of the image
@group(0) @binding(16) var depth_in: texture_2d<f32>;
// The scene distance alone: depth_out's x again, for neighbour taps.
@group(0) @binding(32) var z_out: texture_storage_2d<r32float, write>;
@group(0) @binding(33) var z_in: texture_2d<f32>;
@group(0) @binding(17) var scene_in: texture_2d<f32>;
// surface ripples (ripple.wgsl): r = height, toroidal window
@group(0) @binding(9) var ripples: texture_2d<f32>;
@group(0) @binding(43) var currents: texture_2d<f32>;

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
const MAT_FLAG_EARTH: u32 = 32u;    // ground: smoothed and lit as a bank
const MAT_FLAG_STONE: u32 = 64u;    // bare rock
const MAT_FLAG_SWAYS: u32 = 128u;   // part of a plant: the wind moves it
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
// (grid-local cells), size in cells + where its bricks begin in `bindex`.
struct Body {
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    pos: vec4<f32>,
    dims: vec4<i32>,
};
@group(0) @binding(7) var<storage, read> bodies: array<Body>;

const UNIFORM_BIT: u32 = 0x80000000u;
const MAT_GRASS: u32 = 3u;
const MAT_WATER: u32 = 9u;
const MAT_FALL: u32 = 48u;
const MAT_WHITE: u32 = 49u;
const MAT_GLOW: u32 = 11u;
override TRACE_BODIES: bool = true;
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
    return m != 0u && m != MAT_WATER && !falls(m);
}

// Water that falls is seen as cubes that come down through its cells
// (papinvox_core::water::Nappe): the clear body in long strands, some a
// little faster than others, and round it lumps of white water, which roll
// over one another. What casts light goes through both.
var<private> see_falls: bool = false;
const FALL_SPEED: f32 = 34.0; // 10 cm units a second

fn falls(m: u32) -> bool {
    return m == MAT_FALL || m == MAT_WHITE;
}

// The middle of cell c of level k, in 10 cm units.
fn fall_place(c: vec3<i32>, k: i32) -> vec3<f32> {
    return (vec3<f32>(c + vec3<i32>(lod_corner(k))) + 0.5) * lod_scale(k) / DM;
}

// How much of the body of the fall passes cell c of level k now, 0..1.
fn fall_strand(c: vec3<i32>, k: i32) -> f32 {
    let p = fall_place(c, k);
    let down = P.sun_dir.w * FALL_SPEED;
    let strand = look_noise(vec3<f32>(p.x, (p.y + down) / 9.0, p.z), 0.7, 0.0);
    return 0.45 * strand + 0.55 * look_noise(vec3<f32>(p.x + 40.0, (p.y + down * 0.93) / 7.0, p.z), 2.4, 0.0);
}

// How much white water there is in cell c of level k now, 0..1. Where a
// lot comes over the ledge it stays so.
fn fall_lump(c: vec3<i32>, k: i32) -> f32 {
    let p = fall_place(c, k);
    let down = P.sun_dir.w * FALL_SPEED;
    let vein = look_noise(vec3<f32>(p.x, p.y / 14.0, p.z), 3.4, 0.0);
    let big = look_noise(vec3<f32>(p.x, (p.y + down * 0.8) / 2.2, p.z), 1.9, 0.0);
    let small = look_noise(vec3<f32>(p.x, (p.y + down) / 1.8, p.z + 17.0), 0.6, 0.0);
    return 0.22 * vein + 0.42 * big + 0.36 * small;
}

const LUMPS: f32 = 0.53;

// Is there a cube of falling water in cell c of level k, which holds m?
fn fall_cube(m: u32, c: vec3<i32>, k: i32) -> bool {
    if (m == MAT_WHITE) { return fall_lump(c, k) > LUMPS; }
    return m == MAT_FALL && fall_strand(c, k) > 0.36;
}

// Its colour: the body is clear, and white where air is in it. A lump is
// the darker the deeper it lies among the others.
fn fall_look(h: Hit, k: i32) -> vec3<f32> {
    let r = hash3(h.cell);
    let far = i32(max(DM / lod_scale(k) * 0.4, 1.0));
    var open = 1.0;
    for (var i = 0; i < 3; i++) {
        var way = h.normal;
        if (i == 1) { way += vec3<i32>(0, 1, 0); }
        if (i == 2) { way = 2 * way + vec3<i32>(0, 2, 0); }
        let c = h.cell + way * far;
        let m = land_mat(k, c);
        if (blocks_ray(m) || fall_cube(m, c, k)) { open -= 0.25; }
    }
    var air = smoothstep(0.40, 0.66, fall_strand(h.cell, k) + 0.08 * r);
    if (h.mat == MAT_WHITE) { air = 0.62 + 0.38 * smoothstep(LUMPS, LUMPS + 0.12, fall_lump(h.cell, k)); }
    let silt = P.cloud_frame.w;
    let body = mix(vec3<f32>(0.13, 0.40, 0.50), vec3<f32>(0.33, 0.23, 0.13), silt);
    let white = mix(vec3<f32>(0.86, 0.92, 0.94), vec3<f32>(0.72, 0.62, 0.48), silt);
    return mix(body, white, air) * (0.84 + 0.16 * r) * mix(vec3<f32>(0.42, 0.56, 0.64), vec3<f32>(1.0), open);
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

// The panes the camera's ray goes through on its way, kept for the pass that
// draws them (finish.wgsl) while the ray is in them anyway: walking to them
// again took that pass half its time. PANES a pixel, those nearest the eye,
// in no order; x: where the ray enters one (0xFFFFFFFF: there are no more),
// y: PaneAt.
@group(0) @binding(44) var<storage, read_write> panes: array<vec2<u32>>;
const PANES: u32 = 4u;
const NO_PANE: u32 = 0xFFFFFFFFu;
// PaneAt: the glass (8 bits), the face the ray enters by (3: `face_code`),
// whether it is a body's (PANE_BODY), then for the land's the level (4 bits,
// one up) and how far the ray runs in it, cells (a half), for a body's its
// index (12 bits) and that length (8 bits of its logarithm).
const PANE_BODY: u32 = 0x800u;
const PANE_BODIES: u32 = 4096u;

var<private> note_panes: bool = false;
var<private> noted: array<vec2<u32>, 4>;
var<private> pane_count: u32;
var<private> pane_at: u32;          // the one the ray is in: PaneAt, its run
var<private> pane_in: f32;          // still to come, from here
var<private> pane_out: f32 = -1.0;  // to here (less than 0: in none)

fn begin_panes() {
    note_panes = HAS_GLASS && GLASS_NEAR;
    pane_count = 0u;
    pane_out = -1.0;
}

// A face's normal in three bits: 0 none, then -x, +x, -y ...
fn face_code(n: vec3<i32>) -> u32 {
    let a = abs(n);
    return select(0u, u32(2 * (a.y + 2 * a.z) + (n.x + n.y + n.z + 1) / 2 + 1), any(n != vec3<i32>(0)));
}

fn face_normal(code: u32) -> vec3<i32> {
    if (code == 0u) { return vec3<i32>(0); }
    let axis = vec3<u32>(0u, 1u, 2u) == vec3<u32>((code - 1u) >> 1u);
    return select(vec3<i32>(0), vec3<i32>(select(-1, 1, ((code - 1u) & 1u) != 0u)), axis);
}

// The ray goes through a cell of glass from `t` to `out`. The next cell of the
// same pane begins where the last one ended.
fn meet_glass(at: u32, t: f32, out: f32) {
    if (((at ^ pane_at) & ~0x700u) != 0u || t > pane_out * 1.00001 + 0.01) {
        keep_pane();
        pane_at = at;
        pane_in = t;
    }
    pane_out = out;
}

// The pane the ray was in, among those noted: in a free place, else in that
// of the farthest.
fn keep_pane() {
    if (pane_out < 0.0) { return; }
    var slot = pane_count;
    if (slot == PANES) {
        var most = pane_in;
        for (var i = 0u; i < PANES; i++) {
            let t = bitcast<f32>(noted[i].x);
            if (t > most) {
                most = t;
                slot = i;
            }
        }
    } else {
        pane_count += 1u;
    }
    if (slot < PANES) {
        let run = max(pane_out - pane_in, 0.0);
        let size = select(pack2x16float(vec2<f32>(0.0, min(run, 65000.0))), u32(clamp(round(12.0 * log2(run + 0.03) + 64.0), 0.0, 255.0)) << 24u, (pane_at & PANE_BODY) != 0u);
        noted[slot] = vec2<u32>(bitcast<u32>(pane_in), pane_at | size);
    }
    pane_out = -1.0;
}

fn end_panes(px: vec2<u32>) {
    if (!note_panes) { return; }
    note_panes = false;
    keep_pane();
    let slot = (px.y * P.resolution.x + px.x) * PANES;
    for (var i = 0u; i < pane_count; i++) { panes[slot + i] = noted[i]; }
    if (pane_count < PANES) { panes[slot + pane_count].x = NO_PANE; }
}

fn glass_near() -> bool {
    return HAS_GLASS && GLASS_NEAR && (u32(P.lights_o.w) & 1u) != 0u;
}

// The cells of the land are in grids of bricks: the box (k = -1), the far land
// in fine cells around the eye (level 0 when lod_head.y is 1) and the coarse
// levels (papinvox_core::lod), level k with cells 2^shift fine cells wide.
// A grid is a table with an entry per group of 4x4x4 bricks (0 = all empty,
// UNIFORM | mat = all of one material, else page + 1) and a pool with 64-entry
// pages of brick entries and brick records. A brick's entry is 0, UNIFORM |
// mat, or one more than where its record is, with whether that is ENTRY_FULL
// and ENTRY_WET. A record (papinvox_core::packed::rays): a header (bits |
// palette_len << 8 ...), 16 words of what is not air unless FULL, 16 of what
// is neither air nor water if WET, the palette (u16 pairs), dense indices.
const ENTRY_FULL: u32 = 0x40000000u;
const ENTRY_WET: u32 = 0x20000000u;
const ENTRY_AT: u32 = 0x1FFFFFFFu;

@group(0) @binding(29) var<storage, read> lod_data: array<u32>;
@group(0) @binding(30) var<storage, read> near_data: array<u32>;

struct Grid {
    src: u32,         // buffer: 0 the box's, 1 the near land's, 2 the coarse levels'
    table: u32,       // where in it its group table begins,
    pool: u32,        // and its pool
    dims: vec3<i32>,  // bricks
};

fn grid_of(k: i32) -> Grid {
    if (k < 0) { return Grid(0u, 0u, 0u, P.grid_dims.xyz); }
    let row = P.lod[3 * k + 1];
    return Grid(select(2u, 1u, k < P.lod_head.y), u32(row.w), u32(P.lod[3 * k + 2].x), row.xyz);
}

// Of a level (none: the box): its cells' size in fine cells, and its corner
// in its own cells.
fn lod_scale(k: i32) -> f32 {
    if (k < 0) { return 1.0; }
    return f32(1u << u32(P.lod[3 * k].w));
}

fn lod_corner(k: i32) -> vec3<f32> {
    if (k < 0) { return vec3<f32>(0.0); }
    return vec3<f32>(P.lod[3 * k].xyz);
}

// A point in the cells of level k.
fn land_frame(p: vec3<f32>, k: i32) -> vec3<f32> {
    return p / lod_scale(k) - lod_corner(k);
}

fn land_word(src: u32, i: u32) -> u32 {
    if (src == 0u) { return pool[i]; }
    if (src == 1u) { return near_data[i]; }
    return lod_data[i];
}

fn land_pair(src: u32, i: u32) -> vec2<u32> {
    if (src == 0u) { return vec2<u32>(pool[i], pool[i + 1u]); }
    if (src == 1u) { return vec2<u32>(near_data[i], near_data[i + 1u]); }
    return vec2<u32>(lod_data[i], lod_data[i + 1u]);
}

// Four at once.
fn land_words(src: u32, i: vec4<u32>) -> vec4<u32> {
    if (src == 0u) { return vec4<u32>(pool[i.x], pool[i.y], pool[i.z], pool[i.w]); }
    if (src == 1u) { return vec4<u32>(near_data[i.x], near_data[i.y], near_data[i.z], near_data[i.w]); }
    return vec4<u32>(lod_data[i.x], lod_data[i.y], lod_data[i.z], lod_data[i.w]);
}

// The entry of group q.
fn group_of(g: Grid, q: vec3<i32>) -> u32 {
    let gd = (g.dims + 3) >> vec3<u32>(2u);
    let i = g.table + u32(q.x + gd.x * (q.y + gd.y * q.z));
    if (g.src == 0u) { return bindex[i]; }
    return land_word(g.src, i);
}

fn has_brick(g: Grid, b: vec3<i32>) -> bool {
    return all(bitcast<vec3<u32>>(b) < bitcast<vec3<u32>>(g.dims));
}

// The entry of brick b, whose group has the entry `group`, and one less than
// the cells across the cube it holds for: the brick or the whole group.
fn brick_in(g: Grid, group: u32, b: vec3<i32>) -> vec2<u32> {
    if (group == 0u || (group & UNIFORM_BIT) != 0u) { return vec2<u32>(group, 31u); }
    let l = b & vec3<i32>(3);
    return vec2<u32>(land_word(g.src, g.pool + group - 1u + u32(l.x + l.y * 4 + l.z * 16)), 7u);
}

// The same of a brick the grid has.
fn brick_of(g: Grid, b: vec3<i32>) -> vec2<u32> {
    return brick_in(g, group_of(g, b >> vec3<u32>(2u)), b);
}

// A ray and the water: it has yet to come to the first, is in it, or has
// come out of it.
const WET_BEFORE: u32 = 0u;
const WET_IN: u32 = 1u;
const WET_PAST: u32 = 2u;
// What a ray asks of water: nothing (it goes through as through air), where
// it goes in and out (Hit.water_t, water_x), or to end on it, unless it
// begins under it.
const WATER_PASSED: u32 = 0u;
const WATER_NOTED: u32 = 1u;
const WATER_ENDS: u32 = 2u;

// The entry of brick b (nothing past the grid's window).
fn entry_at(g: Grid, b: vec3<i32>) -> u32 {
    if (!has_brick(g, b)) { return 0u; }
    return brick_of(g, b).x;
}

// Where the record of a brick's entry is, and what comes before its palette.
fn record_of(pool0: u32, entry: u32) -> u32 {
    return pool0 + (entry & ENTRY_AT) - 1u;
}

fn masks_end(entry: u32) -> u32 {
    return select(17u, 1u, (entry & ENTRY_FULL) != 0u) + select(0u, 16u, (entry & ENTRY_WET) != 0u);
}

// Which words of a mask are block `h`'s (0 or 1 each way), of 4x4x4 cells:
// the first of its layers z = 0 and 1, the next of 2 and 3, a bit a cell,
// x + 8y + 4(z & 1).
fn block_words(h: vec3<u32>) -> u32 {
    return 2u * h.x + 4u * h.y + 8u * h.z;
}

// The cells of block `h` of a brick with a record that matter to such a ray:
// those not air, those not water, or those neither.
fn block_of(src: u32, pool0: u32, entry: u32, h: vec3<u32>, wet: u32) -> vec2<u32> {
    let full = (entry & ENTRY_FULL) != 0u;
    let watery = (entry & ENTRY_WET) != 0u;
    let filled = record_of(pool0, entry) + 1u + block_words(h);
    let neither = filled + select(16u, 0u, full);
    if (select(full, !watery, wet == WET_IN) && !(wet == WET_PAST && watery)) { return vec2<u32>(0xFFFFFFFFu); }
    let bits = land_pair(src, select(filled, neither, wet != WET_BEFORE && watery));
    if (wet != WET_IN || full) { return bits; }
    return bits | ~land_pair(src, filled);
}

// Is cell l of a block with these `bits` one of them?
fn in_block(bits: vec2<u32>, l: vec3<u32>) -> bool {
    return ((select(bits.x, bits.y, l.z > 1u) >> (l.x + 8u * l.y + 4u * (l.z & 1u))) & 1u) != 0u;
}

// One less than the cells across the empty cube around such a cell that is
// none of them: the block, an eighth of it or the cell (or a slab of layers).
fn empty_round(bits: vec2<u32>, l: vec3<u32>) -> vec3<i32> {
    // (its layers, 8 bits each)
    let layers = bits.x | bits.y;
    if (((layers >> (8u * l.y)) & 0xFFu) == 0u) {
        return vec3<i32>(3, select(select(0, 1, ((layers >> (8u * (l.y & 2u))) & 0xFFFFu) == 0u), 3, layers == 0u), 3);
    }
    let word = select(bits.x, bits.y, l.z > 1u);
    return vec3<i32>(select(0, 1, (word & (0x3333u << ((l.x & 2u) + 8u * (l.y & 2u)))) == 0u));
}

// Material of cell v of a brick known not to be air there.
fn filled_cell(src: u32, pool0: u32, entry: u32, v: vec3<u32>) -> u32 {
    if ((entry & UNIFORM_BIT) != 0u) { return entry & 0xFFFFu; }
    let rec = record_of(pool0, entry);
    let head = land_word(src, rec);
    let base = rec + masks_end(entry);
    let b = head & 0xFFu;
    var pair = 0u;
    if (b != 0u) {
        let bit = (v.x + 8u * v.y + 64u * v.z) * b;
        let idx = (land_word(src, base + (((head >> 8u) & 0x1FFu) + 1u) / 2u + (bit >> 5u)) >> (bit & 31u)) & ((1u << b) - 1u);
        if (b == 16u) { return idx; }
        pair = idx;
    }
    return (land_word(src, base + (pair >> 1u)) >> ((pair & 1u) * 16u)) & 0xFFFFu;
}

// Material of cell v of a brick.
fn cell_of(src: u32, pool0: u32, entry: u32, v: vec3<u32>) -> u32 {
    if (entry == 0u) { return 0u; }
    if ((entry & (UNIFORM_BIT | ENTRY_FULL)) == 0u) {
        let l = v & vec3<u32>(3u);
        let word = land_word(src, record_of(pool0, entry) + 1u + block_words(v >> vec3<u32>(2u)) + (l.z >> 1u));
        if (((word >> (l.x + 8u * l.y + 4u * (l.z & 1u))) & 1u) == 0u) { return 0u; }
    }
    return filled_cell(src, pool0, entry, v);
}

// What cell c of a grid holds (air past its window).
fn land_mat(k: i32, c: vec3<i32>) -> u32 {
    let g = grid_of(k);
    return cell_of(g.src, g.pool, entry_at(g, c >> vec3<u32>(3u)), vec3<u32>(c & vec3<i32>(7)));
}

// The fine cell c of the box or of the land past it (air past both).
fn fine_mat(c: vec3<i32>) -> u32 {
    if (P.lod_head.y == 0 || has_brick(grid_of(-1), c >> vec3<u32>(3u))) { return land_mat(-1, c); }
    return land_mat(0, c - P.lod[0].xyz);
}

// The entry of the brick with cell c of a body: they are in the box's pool
// behind an index of the body's own.
fn body_brick(b: Body, c: vec3<i32>) -> u32 {
    let q = c >> vec3<u32>(3u);
    let across = (b.dims.xy + 7) >> vec2<u32>(3u);
    return bindex[u32(b.dims.w + q.x + across.x * (q.y + across.y * q.z))];
}

// What cell c of a body holds.
fn body_mat(b: Body, c: vec3<i32>) -> u32 {
    if (any(bitcast<vec3<u32>>(c) >= bitcast<vec3<u32>>(b.dims.xyz))) { return 0u; }
    return cell_of(0u, 0u, body_brick(b, c), vec3<u32>(c & vec3<i32>(7)));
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
    let p = vec3<f32>(c) / (10.0 * DM); // metres
    let w = P.sway.zw;
    let along = dot(p.xz, w);
    let gust = 0.35 + 0.65 * gust_over(vec3<f32>(c));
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

// The first solid cell of the box along a ray.
fn trace(o: vec3<f32>, d: vec3<f32>, max_steps: u32) -> Hit {
    return trace_levels(course(o, d, -1, 0, max_steps)).h;
}

// Preserve motion on large leaf voxels whose outline remains visible
// farther away: it fades from five to eight metres.
fn sway_range() -> f32 {
    return 80.0 * DM;
}

// Skip the three neighbour reads and box test when motion has faded.
fn sway_visible(t: f32) -> bool {
    return t < sway_range() && t * 2.0 * P.cam_pos.w < 0.5 * f32(P.resolution.y);
}

// (`t`: distance, cells): a sway of part of a pixel only makes the outline
// flicker.
fn leaf_sway_at(cell: vec3<i32>, t: f32) -> vec3<f32> {
    let px_cells = t * 2.0 * P.cam_pos.w / f32(P.resolution.y);
    let range = sway_range();
    return leaf_sway(cell) * (1.0 - smoothstep(0.25, 0.5, px_cells)) * (1.0 - smoothstep(0.625 * range, range, t));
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
    moves: bool, // stopped at a cell that moves (trace_levels)
};

// What the beam of this workgroup's tile found (read_beam).
var<workgroup> tile_beam: array<BeamRun, BEAM_RUNS>;

struct Box {
    lo: vec3<f32>,
    hi: vec3<f32>,
};

// A leaf cell of the fine grid (k < 0) or the near land, swayed: its exposed
// faces bend into the cell. Faces shared with another solid stay joined,
// including across bricks.
fn sway_box(k: i32, cell: vec3<i32>, t: f32) -> Box {
    var place = cell;
    place += vec3<i32>(lod_corner(k));
    let sway = leaf_sway_at(place, t);
    var s: Box;
    s.lo = vec3<f32>(cell);
    s.hi = s.lo + 1.0;
    for (var a = 0u; a < 3u; a++) {
        let axis = vec3<u32>(0u, 1u, 2u) == vec3<u32>(a);
        let side = select(vec3<i32>(0), select(vec3<i32>(1), vec3<i32>(-1), sway > vec3<f32>(0.0)), axis);
        if (!blocks_ray(land_mat(k, cell + side))) {
            let bend = select(vec3<f32>(0.0), sway, axis);
            s.lo += max(bend, vec3<f32>(0.0));
            s.hi += min(bend, vec3<f32>(0.0));
        }
    }
    return s;
}

// A ray through the land and what it is for. Distances are in fine cells.
struct Course {
    o: vec3<f32>,
    d: vec3<f32>,
    k0: i32,        // the levels it goes through: from k0, -1 the fine grid,
    k1: i32,        // to k1 - 1
    max_steps: u32, // of a stretch
    from_t: f32,    // nothing before it is looked at,
    stop_at: f32,   // and nothing past it matters
    // Everywhere along the ray the finest level drawn there answers: the
    // fine grid to `reach`, each coarser one twice as far as the one before,
    // the last to the end of its window (at INF: all of them). So a ray that
    // comes in from outside goes from coarse to fine and out again.
    reach: f32,
    // Levels coarser than the first begin this many of their own cells out,
    // clear of the ground under the receiver of a shadow, which their fatter
    // cells may hold.
    lift: f32,
    // Leaves entered closer than this are passed through (a player walking
    // through them); 0 for all but the camera's rays.
    near: f32,
    // Whether it meets what moves as it is now, leaves in the wind and
    // falling water; else the first such cell ends it (`LodHit.moves`).
    moving: bool,
    sways: bool,    // whether it meets the trees where the wind has them
                    // (sway.wgsl), not where they stand at rest
    beam: bool,     // whether to skip what the tile's beam found clear
    water: u32,     // WATER_*
};

// A ray through levels k0 to k1 - 1 that stops at the first solid cell.
fn course(o: vec3<f32>, d: vec3<f32>, k0: i32, k1: i32, max_steps: u32) -> Course {
    return Course(o, d, k0, k1, max_steps, 0.0, INF, INF, 0.0, 0.0, false, false, false, WATER_PASSED);
}

// A direction mirrored to go up all three axes.
struct Mirrored {
    down: vec3<bool>,
    sg: vec3<f32>,
    ad: vec3<f32>,
    inv: vec3<f32>,
};

// The part of a ray that a level answers for.
struct Reach {
    k: i32,
    scale: f32,
    ol: vec3<f32>, // where the ray begins, mirrored, in cells of the level
    end: f32,
    behind: i32,   // the levels before this one lie behind the ray
};

// The level that answers from `at` on, or from the first place past it where
// one does: that place, INF past them all. A level answers up to where it
// ends or a finer one begins.
fn next_reach(w: Course, m: Mirrored, from_at: f32, s: ptr<function, Reach>) -> f32 {
    var at = from_at;
    while (at < INF) {
        var next = INF;
        for (var j = (*s).behind; j < w.k1; j++) {
            let scale = lod_scale(j);
            let last = select(select(w.reach * scale, INF, j == P.lod_head.x - 1), select(INF, w.reach, coarse_levels()), j < 0);
            let ol = (w.o / scale - lod_corner(j)) * m.sg;
            let across = vec3<f32>(grid_of(j).dims * 8);
            let a = (select(vec3<f32>(0.0), -across, m.down) - ol) * m.inv;
            let b = (select(across, vec3<f32>(0.0), m.down) - ol) * m.inv;
            let lo = max(max(a.x, max(a.y, a.z)) * scale, select(0.0, w.lift * scale, j > max(w.k0, 0)));
            let hi = min(min(b.x, min(b.y, b.z)) * scale, min(last, w.stop_at));
            if (lo <= at && at < hi) {
                (*s).k = j;
                (*s).scale = scale;
                (*s).ol = ol;
                (*s).end = min(hi, next);
                return at;
            }
            if (hi <= max(at, lo)) {
                if (j == (*s).behind) { (*s).behind++; }
            } else if (lo > at) {
                next = min(next, lo);
            }
        }
        at = next;
    }
    return at;
}

// The first solid along a ray. In water and out of it other cells matter,
// and how far along it is in it goes into the hit.
//
// Where the trees sway the ray goes through the land at rest all the same:
// it is the ray that is moved, by as much as the group of bricks it is in is
// shown off its place, the other way. Two groups side by side are not off by
// quite the same, so into the next one it comes a cell or so beside where it
// left the last; it is held inside the group, which so has no gaps to the
// next.
fn trace_levels(w: Course) -> LodHit {
    var r: LodHit;
    r.k = -1;
    r.h.t = INF;
    r.h.water_t = -1.0;
    r.h.water_x = -1.0;
    let down = w.d < vec3<f32>(0.0);
    let flip = select(vec3<i32>(0), vec3<i32>(-1), down);
    let ad = max(abs(w.d), vec3<f32>(1e-12));
    let inv = 1.0 / ad;
    let mirrored = Mirrored(down, select(vec3<f32>(1.0), vec3<f32>(-1.0), down), ad, inv);
    var wet = select(WET_BEFORE, WET_PAST, w.water == WATER_PASSED);

    // The stretch being walked goes to `to`, all its level answers for or up
    // to what the beam found clear; the rest of it is in the level's cells.
    var part = Reach(w.k0, 1.0, vec3<f32>(0.0), w.from_t, w.k0);
    var to = w.from_t;
    var start = 0.0;
    var stop = 0.0;
    var g: Grid;
    var ol = vec3<f32>(0.0); // where it begins, as the trees here sway
    var swaying = vec4<i32>(0, 0, 0, -1); // (sway.wgsl `sway_walk`)

    var t = 0.0;
    var cell = vec3<i32>(0);
    var moved = 32;          // which bits of the cell the last step changed
    var room = 0;            // one less than the empty cube known round it
    var group = 0u;          // the entry of its group of bricks
    var entry = 0u;          // its brick, and that one's cells (block_of)
    var bits = vec2<u32>(0u);
    var steps = 0u;
    loop {
        if (t >= stop) {
            var at = to;
            if (at >= part.end) {
                at = next_reach(w, mirrored, at, &part);
                if (at >= INF) { break; }
            }
            to = part.end;
            if (w.beam) {
                // past the runs it is in, and only up to the next one
                for (var i = 0u; i < BEAM_RUNS; i++) {
                    let run = tile_beam[i];
                    if (run.k != part.k || run.end <= at) { continue; }
                    if (run.begin > at) {
                        to = min(to, run.begin);
                        break;
                    }
                    if (run.wet == 1u && wet == WET_BEFORE) {
                        r.h.water_t = at;
                        wet = WET_IN;
                    } else if (run.wet == 0u && wet == WET_IN) {
                        r.h.water_x = at;
                        wet = WET_PAST;
                    }
                    at = run.end;
                }
                if (at >= to) { continue; }
            }
            g = grid_of(part.k);
            start = at / part.scale;
            stop = to / part.scale;
            t = start;
            // (rounding must not put it a cell outside the window)
            let first = select(vec3<i32>(0), -g.dims * 8, down);
            ol = part.ol;
            if (w.sways) {
                swaying = sway_walk(part.k);
                let at = clamp(vec3<i32>(floor(ol + ad * t)), first, first + g.dims * 8 - 1) ^ flip;
                ol -= walk_sway(swaying, at >> vec3<u32>(5u)) * mirrored.sg / part.scale;
            }
            cell = clamp(vec3<i32>(floor(ol + ad * t)), first, first + g.dims * 8 - 1);
            moved = 32;
            steps = 0u;
        }
        steps++;
        if (steps > w.max_steps) {
            r.h.steps = steps;
            r.h.limit = part.k < 0;
            if (r.h.limit) { break; }
            t = stop;
            continue;
        }
        if (moved >= 32) {
            let at = (cell ^ flip) >> vec3<u32>(3u);
            if (!has_brick(g, at)) {
                t = stop;
                continue;
            }
            group = group_of(g, at >> vec3<u32>(2u));
            // (where nothing is there is nothing to sway)
            if (swaying.w >= 0 && group != 0u) {
                ol = part.ol - walk_sway(swaying, at >> vec3<u32>(2u)) * mirrored.sg / part.scale;
                cell = clamp(vec3<i32>(floor(ol + ad * t)), cell & vec3<i32>(~31), cell | vec3<i32>(31));
            }
        }
        let c = cell ^ flip;
        if (moved >= 4) {
            if (moved >= 8) {
                let e = brick_in(g, group, c >> vec3<u32>(3u));
                entry = e.x;
                let one = entry & 0xFFFFu;
                room = select(0, i32(e.y), entry == 0u || ((entry & UNIFORM_BIT) != 0u && (one == MAT_WATER || lets_through(one))));
            }
            if (room == 0) {
                bits = vec2<u32>(0xFFFFFFFFu);
                if ((entry & UNIFORM_BIT) == 0u) {
                    bits = block_of(g.src, g.pool, entry, vec3<u32>(c >> vec3<u32>(2u)) & vec3<u32>(1u), wet);
                }
            }
        }
        var free = vec3<i32>(room);
        var m = entry & 0xFFFFu;
        var dry = m != MAT_WATER;
        if (room == 0) {
            m = 0u;
            let l = vec3<u32>(c & vec3<i32>(3));
            dry = in_block(bits, l);
            if (!dry) {
                free = empty_round(bits, l);
            } else if (wet != WET_IN) {
                m = filled_cell(g.src, g.pool, entry, vec3<u32>(c & vec3<i32>(7)));
            }
        }
        // into the water and out of it: other cells matter from here on
        if (select(wet == WET_BEFORE && m == MAT_WATER, dry, wet == WET_IN)) {
            if (wet == WET_IN) {
                r.h.water_x = t * part.scale;
            } else {
                r.h.water_t = t * part.scale;
                if (w.water == WATER_ENDS && r.h.water_t > 1e-3) { break; }
            }
            wet += 1u;
            if (room == 0) {
                moved = 4;
                continue;
            }
        }
        let came = t;
        var pane = 0u;
        if (m != 0u && m != MAT_WATER && (part.k >= 0 || t >= w.near || (u32(palette[m].w) & MAT_FLAG_FOLIAGE) == 0u)) {
            // the face it came in through, none if it began inside
            let back = (vec3<f32>(cell) - ol) * inv;
            var ht = max(back.x, max(back.y, back.z));
            var side = back == vec3<f32>(ht);
            var hit = true;
            if (falls(m)) {
                r.moves = see_falls && !w.moving;
                hit = see_falls && w.moving && fall_cube(m, c, part.k);
            } else if (lets_through(m)) {
                hit = false;
                let face = select(vec3<i32>(0), first_axis_normal(side, vec3<i32>(mirrored.sg)), ht >= start && ht > 0.0);
                pane = m | (face_code(face) << 8u) | (u32(part.k + 1) << 12u);
            } else if (part.k < P.lod_head.y && sways(m, w.near) && sway_visible(t)) {
                r.moves = !w.moving;
                if (w.moving) {
                    let s = sway_box(part.k, c, t);
                    // mirrored, a box's lower corner is its upper one's
                    let ta = (select(s.lo, -s.hi, down) - ol) * inv;
                    let tb = (select(s.hi, -s.lo, down) - ol) * inv;
                    ht = max(ta.x, max(ta.y, ta.z));
                    side = ta == vec3<f32>(ht);
                    let least = select(start, w.near, part.k < 0);
                    let out = min(tb.x, min(tb.y, tb.z));
                    hit = ht <= out && out > least;
                    t = select(t, max(ht, least), hit);
                }
            }
            if (r.moves) {
                r.h.t = t * part.scale;
                break;
            }
            if (hit) {
                r.k = part.k;
                r.h.hit = true;
                r.h.cell = c;
                if (ht >= start && ht > 0.0) { r.h.normal = first_axis_normal(side, vec3<i32>(mirrored.sg)); }
                r.h.t = t * part.scale;
                r.h.mat = m;
                r.h.steps = steps;
                // (it was in the water up to there)
                if (r.h.water_x == came * part.scale) { r.h.water_x = -1.0; }
                break;
            }
        }
        // out of the box through its nearest far face
        let top = cell | free;
        let far = (vec3<f32>(top + 1) - ol) * inv;
        let edge = min(far.x, min(far.y, far.z));
        t = max(t, edge);
        if (note_panes && pane != 0u) { meet_glass(pane, came * part.scale, t * part.scale); }
        let next = select(clamp(vec3<i32>(floor(ol + ad * t)), cell, top), top + 1, far == vec3<f32>(edge));
        let changed = cell ^ next;
        moved = changed.x | changed.y | changed.z;
        cell = next;
    }
    return r;
}

// Fine grid and levels as the camera sees them (trace_levels).
fn trace_landscape(o: vec3<f32>, d: vec3<f32>, reach: f32, max_steps: u32, near: f32, stop_at: f32, water: u32) -> LodHit {
    var w = course(o, d, -1, P.lod_head.x, max_steps);
    w.reach = reach;
    w.near = near;
    w.moving = true;
    w.stop_at = stop_at;
    w.water = water;
    return trace_levels(w);
}

// Is p (fine cells) in the shade along d, through level k and the coarser ones?
fn lod_occluded(p: vec3<f32>, d: vec3<f32>, k0: i32, max_steps: u32) -> bool {
    var w = course(p, d, k0, P.lod_head.x, max_steps);
    w.lift = 2.5;
    return trace_levels(w).h.hit;
}

// Shade from the land past the fine grid: for a ray from p (fine cells) that
// met nothing inside the grid, from where it leaves the grid on.
fn land_occluded(p: vec3<f32>, d: vec3<f32>, max_steps: u32) -> bool {
    let out = grid_span(p, d, vec3<f32>(P.grid_dims.xyz * 8)).y;
    return lod_occluded(p + d * (out + 0.01), d, 0, max_steps);
}

// The two axes across a face.
struct Across {
    u: vec3<i32>,
    v: vec3<i32>,
};

fn across_face(n: vec3<i32>) -> Across {
    return Across(select(vec3<i32>(1, 0, 0), vec3<i32>(0, 1, 0), n.x != 0), select(vec3<i32>(0, 0, 1), vec3<i32>(0, 1, 0), n.z != 0));
}

// Ambient occlusion of a face, of a body (`body` >= 0) or of level k: how
// many of the eight cells around the one in front of it are solid. Evaluated
// for the whole face: a neighbouring step must not paint a dark border
// inside the receiving voxel. Where `all` is false the four that share an edge
// with that one stand for all eight.
fn face_ao(body: i32, k: i32, cell: vec3<i32>, n: vec3<i32>, all: bool) -> f32 {
    let axes = across_face(n);
    let g = grid_of(k);
    // most of the eight share a brick: it is looked up once
    var held = vec3<i32>(-1);
    var entry = 0u;
    var occ = 0.0;
    for (var i = 0; i < 9; i++) {
        if (i == 4 || (!all && (i & 1) == 0)) { continue; }
        let a = vec2<i32>(i % 3, i / 3) - 1;
        let c = cell + n + axes.u * a.x + axes.v * a.y;
        var m = 0u;
        if (body >= 0) {
            m = body_mat(bodies[body], c);
        } else {
            let b = c >> vec3<u32>(3u);
            if (any(b != held)) {
                held = b;
                entry = entry_at(g, b);
            }
            m = cell_of(g.src, g.pool, entry, vec3<u32>(c & vec3<i32>(7)));
        }
        occ += select(select(0.15, 0.25, a.x == 0 || a.y == 0), 0.40, !all) * shades(m);
    }
    return clamp(1.0 - occ * 0.32, 0.35, 1.0);
}

// (which body trace_body is in, for its panes)
var<private> traced_body: u32;

// The first solid cell of body b along a ray in its frame, if it is nearer
// than `t_max`. The ray is mirrored and crosses empty cubes as in
// trace_levels.
fn trace_body(b: Body, o: vec3<f32>, d: vec3<f32>, max_steps: u32, t_max: f32, skip_foliage: bool) -> Hit {
    var h: Hit;
    h.water_t = -1.0;
    h.water_x = -1.0;
    h.t = INF;
    let size = b.dims.xyz;
    let down = d < vec3<f32>(0.0);
    let flip = select(vec3<i32>(0), vec3<i32>(-1), down);
    let sg = select(vec3<f32>(1.0), vec3<f32>(-1.0), down);
    let ad = max(abs(d), vec3<f32>(1e-12));
    let inv = 1.0 / ad;
    let ol = o * sg;
    let first = select(vec3<i32>(0), -size, down);
    let into = (vec3<f32>(first) - ol) * inv;
    let out = (vec3<f32>(first + size) - ol) * inv;
    let stop = min(min(out.x, min(out.y, out.z)), t_max);
    var t = max(max(into.x, max(into.y, into.z)), 0.0);
    var cell = clamp(vec3<i32>(floor(ol + ad * t)), first, first + size - 1);
    var moved = 8;           // which bits of the cell the last step changed
    var room = 0;            // 7 in an empty brick
    var entry = 0u;          // its brick, and that one's cells (block_of)
    var bits = vec2<u32>(0u);
    while (t < stop) {
        h.steps += 1u;
        if (h.steps > max_steps) {
            h.limit = true;
            break;
        }
        let c = cell ^ flip;
        let v = vec3<u32>(c & vec3<i32>(7));
        if (moved >= 8) {
            if (any(bitcast<vec3<u32>>(c) >= bitcast<vec3<u32>>(size))) { break; }
            entry = body_brick(b, c);
            room = select(0, 7, entry == 0u);
        }
        if (moved >= 4 && room == 0) {
            bits = vec2<u32>(0xFFFFFFFFu);
            if ((entry & UNIFORM_BIT) == 0u) { bits = block_of(0u, 0u, entry, v >> vec3<u32>(2u), WET_BEFORE); }
        }
        var free = vec3<i32>(room);
        var pane = 0u;
        if (room == 0) {
            let l = v & vec3<u32>(3u);
            if (!in_block(bits, l)) {
                free = empty_round(bits, l);
            } else {
                let m = filled_cell(0u, 0u, entry, v);
                if (blocks_ray(m) && !(skip_foliage && (u32(palette[m].w) & MAT_FLAG_FOLIAGE) != 0u)) {
                    // the face it came in through, none if it began inside
                    let back = (vec3<f32>(cell) - ol) * inv;
                    let ht = max(back.x, max(back.y, back.z));
                    let face = select(vec3<i32>(0), first_axis_normal(back == vec3<f32>(ht), vec3<i32>(sg)), ht > 0.0);
                    if (!lets_through(m)) {
                        h.hit = true;
                        h.cell = c;
                        h.normal = face;
                        h.t = t;
                        h.mat = m;
                        break;
                    }
                    pane = m | (face_code(face) << 8u) | PANE_BODY | (traced_body << 12u);
                }
            }
        }
        let came = t;
        let top = cell | free;
        let far = (vec3<f32>(top + 1) - ol) * inv;
        t = min(far.x, min(far.y, far.z));
        if (note_panes && pane != 0u && traced_body < PANE_BODIES) { meet_glass(pane, came, t); }
        let next = select(clamp(vec3<i32>(floor(ol + ad * t)), cell, top), top + 1, far == vec3<f32>(t));
        let changed = cell ^ next;
        moved = changed.x | changed.y | changed.z;
        cell = next;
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

// How far the cells of a surface `dist` away run into one another in the
// picture: 0 where each has pixels of its own, 1 where it has none.
fn cells_blend(dist: f32) -> f32 {
    return smoothstep(0.35, 1.0, dist * 2.0 * P.cam_pos.w / f32(P.resolution.y));
}

// How much the wind ruffles still water at p (cells): 0 where it lies like
// glass, 1 in a gust. The gusts are some metres across and go with the wind.
fn gust_at(p: vec2<f32>, t: f32) -> f32 {
    let q = p - P.sway.zw * (t * 7.0 * DM);
    let wide = look_noise(vec3<f32>(q.x, t * 0.6 * DM, q.y), 42.0 * DM, 0.0);
    let frayed = look_noise(vec3<f32>(q.y, t * 0.9 * DM, q.x), 11.0 * DM, 0.0);
    return smoothstep(0.44, 0.64, 0.72 * wide + 0.28 * frayed);
}

// The surface of still water at p (10 cm units): a slow swell all over, and
// in the gusts short waves across the wind.
fn lake_normal(p: vec2<f32>, t: f32, dist: f32, gust: f32) -> vec3<f32> {
    let wind = P.sway.zw;
    let across = vec2<f32>(-wind.y, wind.x);
    // (turn from the wind, wavenumber per 10 cm, slope, pace)
    let waves = array<vec4<f32>, 6>(
        vec4<f32>(0.35, 0.37, 0.020, 0.9),
        vec4<f32>(-0.80, 0.61, 0.022, 1.2),
        vec4<f32>(0.15, 1.27, 0.080, 1.9),
        vec4<f32>(-0.45, 1.93, 0.075, 2.5),
        vec4<f32>(0.70, 2.71, 0.065, 3.1),
        vec4<f32>(-0.10, 3.90, 0.050, 3.9),
    );
    // from afar the small ones are under a pixel
    let far = vec2<f32>(1.0 / (1.0 + dist * 0.008), 1.0 / (1.0 + dist * 0.035));
    // (crests that never quite repeat)
    let bend = 5.0 * look_noise(vec3<f32>(p.x, t * 0.8, p.y) * DM, 14.0 * DM, 0.0);
    var g = vec2<f32>(0.0);
    for (var k = 0; k < 6; k++) {
        let w = waves[k];
        let d = normalize(wind + across * w.x);
        let much = select(far.y * (0.25 + 0.75 * gust), far.x, k < 2);
        g += d * (w.z * much * cos(dot(p, d) * w.y - t * w.w + bend * (0.4 + 0.2 * f32(k))));
    }
    return normalize(vec3<f32>(-g.x, 1.0, -g.y));
}

// How near the bank is to surface cell c, 0..1: 1 beside something solid.
fn bank_at(c: vec3<i32>) -> f32 {
    for (var k = 0; k < 3; k++) {
        let r = array<i32, 3>(3, 8, 16)[k];
        for (var i = 0; i < 4; i++) {
            let side = array<vec3<i32>, 4>(vec3<i32>(1, 0, 0), vec3<i32>(0, 0, 1), vec3<i32>(-1, 0, 0), vec3<i32>(0, 0, -1))[i];
            let m = fine_mat(c + side * r);
            if (m != 0u && m != MAT_WATER && !falls(m)) { return array<f32, 3>(1.0, 0.8, 0.55)[k]; }
        }
    }
    return 0.0;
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

// What the water does in the column of a surface cell: its speed (cells/s)
// and how much of it is froth.
fn current_at(c: vec2<i32>) -> vec3<f32> {
    let n = i32(textureDimensions(currents).x);
    for (var k = 0; k < 3; k++) {
        let place = P.current[k];
        if (place.z == 0.0) { break; }
        let q = vec2<i32>(floor((vec2<f32>(c) + 0.5 - place.xy) / place.z));
        if (all(q >= vec2<i32>(0)) && all(q < vec2<i32>(n))) {
            let e = textureLoad(currents, q + vec2<i32>(0, k * n), 0).xyz;
            return vec3<f32>(e.xy * place.w, e.z);
        }
    }
    return vec3<f32>(0.0);
}

// The cell whose water is at cell c now: what is on the surface goes along
// with the current. A pattern carried for long is torn apart where one place
// runs faster than the next, so each cell takes one of two that start again
// in turn, and cells change over one by one.
fn running(c: vec2<i32>, speed: vec2<f32>, t: f32) -> vec2<i32> {
    if (dot(speed, speed) < 4.0) { return c; }
    let turn = t / 2.4;
    let a = fract(turn);
    let first = hash3(vec3<i32>(c.x, 21, c.y)) < 1.0 - abs(2.0 * a - 1.0);
    let since = select(fract(turn + 0.5), a, first) - 0.5;
    let tag = i32(floor(turn + select(0.5, 0.0, first))) * 977;
    return c - vec2<i32>(round(speed * (since * 2.4))) + vec2<i32>(tag, select(tag, -tag, first));
}

// How much of the day is left: 1 in daylight, 0 at night.
fn day_amount() -> f32 {
    return 1.0 - P.key_light.w;
}

// The sky without clouds (also the colour of the far haze).
fn sky_base(d: vec3<f32>) -> vec3<f32> {
    let sun = normalize(P.sky_sun.xyz);
    let up = clamp(d.y, -1.0, 1.0);
    // pale over the land, a clear blue a hand's breadth up, deep overhead
    var c = mix(vec3<f32>(0.78, 0.94, 1.08), vec3<f32>(0.25, 0.54, 1.06), smoothstep(-0.02, 0.34, up));
    c = mix(c, vec3<f32>(0.085, 0.27, 0.80), smoothstep(0.20, 1.0, up));
    // below the horizon: far haze, not a floor (the world ends there)
    c = mix(c, vec3<f32>(0.50, 0.62, 0.78), clamp(-up * 3.0, 0.0, 1.0));
    let s = max(dot(d, sun), 0.0);
    // the sun's disc and glow, gone once it has set
    let up_sun = smoothstep(-0.06, 0.02, sun.y);
    c += vec3<f32>(1.0, 0.85, 0.6) * (pow(s, 900.0) * 12.0 + pow(s, 12.0) * 0.25) * up_sun;
    // a low sun warms the horizon on its side
    let low = 1.0 - smoothstep(0.1, 0.6, sun.y);
    let toward = pow(max(dot(normalize(vec2<f32>(d.x, d.z) + vec2<f32>(1e-5)), normalize(sun.xz + vec2<f32>(1e-5))), 0.0), 3.0);
    let h = pow(1.0 - abs(up), 6.0) * toward;
    c = mix(c, vec3<f32>(1.15, 0.78, 0.42), h * low * 0.75);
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
    return mix(out, grey, P.lights_f.w * 0.75) + vec3<f32>(0.30, 0.34, 0.46) * P.lights_f.z;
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
        sh = trace_landscape(sp, dir, dist, steps, 0.0, INF, WATER_PASSED).h;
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

// Ray-blocking fraction (0..1) of a world brick: GPU records carry their
// solid-cell count in header bits 21..30; uniform bricks are 0 or 1.
fn brick_density(b: vec3<i32>, k: i32) -> f32 {
    let g = grid_of(k);
    if (!has_brick(g, b)) { return 0.0; }
    let e = brick_of(g, b).x;
    if (e == 0u) { return 0.0; }
    if ((e & UNIFORM_BIT) != 0u) { return select(0.0, 1.0, blocks_ray(e & 0xFFFFu)); }
    return f32((land_word(g.src, record_of(g.pool, e)) >> 21u) & 0x3FFu) / 512.0;
}

// A word from four, for the tables kept by what their entries are of.
fn hash_of(a: vec4<u32>, seed: u32) -> u32 {
    var h = seed;
    for (var i = 0; i < 4; i++) {
        h = (h ^ a[i]) * 0x9e3779b1u;
        h ^= h >> 15u;
    }
    h = (h ^ (h >> 13u)) * 0x85ebca6bu;
    return h ^ (h >> 16u);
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

// Where the slices of the bricks around `b` are kept, and the mark on them if
// they are still those.
fn density_key(b: vec3<i32>, k: i32) -> vec2<u32> {
    let key = vec4<u32>(bitcast<vec3<u32>>(b), u32(k + 1) | (u32(P.lod_head.z) << 4u));
    let slot = 3u * (hash_of(vec4<u32>(key.xyz, u32(k + 1)), 0x2545f491u) & (SURFACE_SLOTS - 1u));
    return vec2<u32>(slot, hash_of(vec4<u32>(key.xyz, key.w ^ (region_mark(b) * 0x9e3779b1u)), 0x7f4a7c15u) | 1u);
}

// Slice z (0 to 2) of the bricks around `b` in level k (-1 the fine grid).
fn density_slice(b: vec3<i32>, k: i32, z: i32, key: vec2<u32>) -> vec3<u32> {
    let slot = key.x + u32(z);
    let kept = surfaces[slot];
    if (kept.w == key.y) { return kept.xyz; }
    var rows = vec3<u32>(0u);
    for (var i = 0u; i < 9u; i++) {
        let d = brick_density(b + vec3<i32>(vec3<u32>(i % 3u, i / 3u, u32(z))) - 1, k);
        rows |= select(vec3<u32>(0u), vec3<u32>(u32(d * 512.0) << (10u * (i % 3u))), vec3<u32>(0u, 1u, 2u) == vec3<u32>(i / 3u));
    }
    surfaces[slot] = vec4<u32>(rows, key.y);
    return rows;
}

// Four bricks of a slice from `at` (0 or 1 each way) on: x, x + 1, then y + 1.
fn density_square(slice: vec3<u32>, at: vec2<i32>) -> vec4<f32> {
    let row = select(slice.yyzz, slice.xxyy, at.y == 0) >> (vec4<u32>(0u, 10u, 0u, 10u) + 10u * u32(at.x));
    return vec4<f32>(row & vec4<u32>(1023u)) / 512.0;
}

// The surface at p (cells of level k) without its steps: its normal (none: 0),
// and how much around it is solid (0.5 = flat, more in a hollow).
//
// What a brick holds says how high the ground stands in it only as long as
// the ground ends within that brick. So the normal is not the slope of what
// the bricks hold: that wavers by ten degrees and more along an even hill,
// wherever the ground goes from one brick into the next, and a low sun draws
// the hill in stripes. Three bricks on top of each other hold all of it:
// their sum is the height of the ground, and the normal is the slope of that
// (smoothed by a quadratic B-spline, whose derivative is continuous from
// brick to brick). It is done along each axis, and the one that the surface
// faces counts.
fn bank_surface(p: vec3<f32>, k: i32) -> vec4<f32> {
    let q = p / 8.0;
    let c = vec3<i32>(floor(q));
    let f = fract(q);
    // what each of three bricks in a row counts for, and for the slope
    let lo = (1.0 - f) * (1.0 - f) * 0.5;
    let hi = f * f * 0.5;
    let mid = 1.0 - lo - hi;
    let wx = vec3<f32>(lo.x, mid.x, hi.x);
    let wy = vec3<f32>(lo.y, mid.y, hi.y);
    let wz = vec3<f32>(lo.z, mid.z, hi.z);
    let dx = vec3<f32>(f.x - 1.0, 1.0 - 2.0 * f.x, f.x);
    let dy = vec3<f32>(f.y - 1.0, 1.0 - 2.0 * f.y, f.y);
    let dz = vec3<f32>(f.z - 1.0, 1.0 - 2.0 * f.z, f.z);
    // by heights along x, y and z: the slope, with the heights' own axis what
    // lies between the two ends, and the height (w)
    var gx = vec4<f32>(0.0);
    var gy = vec4<f32>(0.0);
    var gz = vec4<f32>(0.0);
    var held = 0.0;
    let key = density_key(c, k);
    for (var z = 0; z < 3; z++) {
        // (a column each of the three along x)
        let slice = density_slice(c, k, z, key);
        let a = vec3<f32>(slice & vec3<u32>(1023u)) / 512.0;
        let b = vec3<f32>((slice >> vec3<u32>(10u)) & vec3<u32>(1023u)) / 512.0;
        let e = vec3<f32>((slice >> vec3<u32>(20u)) & vec3<u32>(1023u)) / 512.0;
        let row = a + b + e;
        let v = a * wx.x + b * wx.y + e * wx.z;
        let u = a * dx.x + b * dx.y + e * dx.z;
        let over_x = dot(row, wy);
        let over_y = v.x + v.y + v.z;
        let over_z = dot(v, wy);
        gx += vec4<f32>(dot(e - a, wy) * wz[z], dot(row, dy) * wz[z], over_x * dz[z], over_x * wz[z]);
        gy += vec4<f32>((u.x + u.y + u.z) * wz[z], (v.z - v.x) * wz[z], over_y * dz[z], over_y * wz[z]);
        gz += vec4<f32>(dot(u, wy), dot(v, dy), over_z * f32(z - 1), over_z);
        held += over_z * wz[z];
    }
    let ends = vec3<f32>(gx.x, gy.y, gz.z);
    let w = ends * ends * ends * ends;
    let sum = w.x + w.y + w.z;
    if (sum < 1e-5) { return vec4<f32>(0.0, 0.0, 0.0, held); }
    let g = (gx.xyz * w.x + gy.xyz * w.y + gz.xyz * w.z) / sum;
    // how far the ground around stands above p (bricks; p is the middle of a
    // cell of the surface)
    let over = vec3<f32>(gx.w, gy.w, gz.w) - select(1.0 + f, 2.0 - f, ends > vec3<f32>(0.0)) - 0.0625;
    let solid = clamp(0.5 + 0.55 * dot(over, w) / sum, 0.25, 0.76);
    return vec4<f32>(-g * inverseSqrt(max(dot(g, g), 1e-8)), select(solid, held, held < 0.24));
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
    let key = density_key(mid, k);
    let a = density_square(density_slice(mid, k, at.z, key), at.xy);
    let b = density_square(density_slice(mid, k, at.z + 1, key), at.xy);
    let xy = mix(a, b, f.z);
    let y = mix(xy.xz, xy.yw, f.x);
    let dz = b - a;
    let g = vec3<f32>(mix(xy.y - xy.x, xy.w - xy.z, f.y), y.y - y.x,
        mix(mix(dz.x, dz.y, f.x), mix(dz.z, dz.w, f.x), f.y));
    return vec4<f32>(-g * inverseSqrt(max(dot(g,g), 1e-8)), mix(y.x, y.y, f.y));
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
        traced_body = i;
        let h = trace_body(b, lo, ld, max_steps, best.h.t, skip_foliage);
        if (h.hit) {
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

// Does this keep the sky off what is under it?
fn roofs(m: u32) -> bool {
    return blocks_ray(m) && (u32(palette[m].w) & MAT_FLAG_FOLIAGE) == 0u && !lets_through(m);
}

// 1 when nothing roofs cell c of level k (-1 the fine grid) up to the top of
// its window. Empty groups and bricks are passed whole, and of a brick only
// the cells that are not air are looked up.
fn column_open(k: i32, c: vec3<i32>) -> f32 {
    let g = grid_of(k);
    if (any(c.xz < vec2<i32>(0)) || any(c.xz >= g.dims.xz * 8)) { return 1.0; }
    let b = vec3<u32>(c >> vec3<u32>(3u)) & vec3<u32>(3u);
    let v = vec3<u32>(c & vec3<i32>(7));
    var y = max(c.y, 0);
    while (y < g.dims.y * 8) {
        let e = group_of(g, vec3<i32>(c.x, y, c.z) >> vec3<u32>(5u));
        let group_end = (y | 31) + 1;
        if (e == 0u || (e & UNIFORM_BIT) != 0u) {
            if (e != 0u && roofs(e & 0xFFFFu)) { return 0.0; }
            y = group_end;
            continue;
        }
        let page = g.pool + e - 1u;
        let filled = land_word(g.src, page - 2u + (b.z >> 1u)) >> (b.x + 4u * (b.z & 1u));
        while (y < group_end) {
            let by = u32(y >> 3u) & 3u;
            let end = (y | 7) + 1;
            if (((filled >> (8u * by)) & 1u) == 0u) {
                y = end;
                continue;
            }
            let entry = land_word(g.src, page + b.x + 4u * by + 16u * b.z);
            for (; y < end; y++) {
                let m = cell_of(g.src, g.pool, entry, vec3<u32>(v.x, u32(y) & 7u, v.z));
                if (m == 0u) { continue; }
                if (roofs(m)) { return 0.0; }
                // (a brick of one material has no other to find)
                if ((entry & UNIFORM_BIT) != 0u || (land_word(g.src, record_of(g.pool, entry)) & 0xFFu) == 0u) { break; }
            }
            y = end;
        }
    }
    return 1.0;
}

// Open sky straight up, on the box as well as on the land past it (and
// over what was built above the box or dug under it).
fn sky_column(p: vec3<f32>) -> f32 {
    let c = vec3<i32>(floor(p));
    // (one walk in a loop, not two: a copy of it wherever it is called is
    // what makes a pipeline too large for the card's fast path)
    let last = select(0, -1, P.lod_head.y == 0);
    for (var k = -1; k <= last; k++) {
        if (column_open(k, select(c, c - P.lod[0].xyz, k == 0)) == 0.0) { return 0.0; }
    }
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
fn day_step() -> i32 { return 4 * i32(DM); }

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
    // way (fine_mat for each cell went through the whole index each time).
    var g = grid_of(-1);
    var held = vec3<i32>(1 << 30);
    var entry = 0u;
    var corner = vec3<i32>(0);
    for (var i = 0; i < 160; i++) {
        let b = c >> vec3<u32>(3u);
        if (any(b != held)) {
            held = b;
            g = grid_of(-1);
            corner = vec3<i32>(0);
            if (P.lod_head.y == 1 && !has_brick(g, b)) {
                g = grid_of(0);
                corner = P.lod[0].xyz;
            }
            entry = entry_at(g, (c - corner) >> vec3<u32>(3u));
        }
        let m = cell_of(g.src, g.pool, entry, vec3<u32>((c - corner) & vec3<i32>(7)));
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
    let turn = u32(P.work.x);
    let recheck = P.work.y != 0;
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
        if (!stops_daylight(fine_mat(vec3<i32>(floor(p))))) {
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

// The i-th corner of a cube.
fn corner_of(i: u32) -> vec3<i32> {
    return vec3<i32>((vec3<u32>(i) >> vec3<u32>(0u, 1u, 2u)) & vec3<u32>(1u));
}

// The light at `eye` where none of the points of its cube (from `base`) has
// any for it, as in the wedge between a slope and a deck on it, where all of
// them are in the ground or the wood: that of the brightest in sight among
// the next ones out.
fn daylight_beyond(base: vec3<i32>, eye: vec3<f32>) -> f32 {
    var most = 0u;
    for (var i = 0u; i < 24u; i++) {
        let corner = corner_of(i & 7u);
        var w = base + corner;
        w[i >> 3u] += 2 * corner[i >> 3u] - 1;
        let v = day_get(w);
        if ((v & 8u) == 0u && (v >> 16u) > most && day_clear(eye, day_point(w))) { most = v >> 16u; }
    }
    return 0.94 * f32(most) / DAY_FULL;
}

// The daylight reaching a covered place (0..1), from the points around it
// that light comes to it from.
fn daylight_at(p: vec3<f32>, n: vec3<f32>) -> f32 {
    let s = f32(day_step());
    let q = (p + n * 0.25 * s - day_point(vec3<i32>(0))) / s;
    let base = vec3<i32>(floor(q));
    let origin = day_origin();
    // past the window: dim, as under a distant roof
    if (any(base < origin) || any(base + 1 >= origin + DAY_N)) { return 0.4; }
    let f = fract(q);
    let eye = p + n * 0.02;
    // Where the points around hold about the same light (deep in a cave, in
    // the middle of a room) a point hidden behind a wall changes little:
    // their blend is used as it is, without a walk to one of them.
    var lo = DAY_FULL;
    var hi = 0.0;
    var held: array<u32, 8>;
    // the points there are, a bit each, and those with the way to the next
    // along each axis open
    var there = 0u;
    var open = vec3<u32>(0u);
    for (var i = 0u; i < 8u; i++) {
        let v = day_get(base + corner_of(i));
        held[i] = v;
        if (v == 0u || (v & 8u) != 0u) { continue; }
        there |= 1u << i;
        open |= select(vec3<u32>(1u << i), vec3<u32>(0u), (vec3<u32>(v) & vec3<u32>(1u, 2u, 4u)) != vec3<u32>(0u));
        let l = f32(v >> 16u);
        lo = min(lo, l);
        hi = max(hi, l);
    }
    if (hi == 0.0 || hi - lo > 0.08 * hi) {
        // One of them in sight from here, the nearest with any light, and
        // those that light goes to from it without leaving their cube.
        let nearest = dot(vec3<u32>(round(f)), vec3<u32>(1u, 2u, 4u));
        var seen_from = 0u;
        for (var i = 0u; i < 8u && seen_from == 0u; i++) {
            let k = nearest ^ i;
            if ((there & (1u << k)) != 0u && (held[k] >> 16u) != 0u && day_clear(eye, day_point(base + corner_of(k)))) { seen_from = 1u << k; }
        }
        if (seen_from == 0u) { return daylight_beyond(base, eye); }
        open &= vec3<u32>(0x55u, 0x33u, 0x0Fu) & vec3<u32>(there) & (vec3<u32>(there) >> vec3<u32>(1u, 2u, 4u));
        for (var i = 0; i < 3; i++) {
            seen_from |= ((seen_from & open.x) << 1u) | ((seen_from >> 1u) & open.x);
            seen_from |= ((seen_from & open.y) << 2u) | ((seen_from >> 2u) & open.y);
            seen_from |= ((seen_from & open.z) << 4u) | ((seen_from >> 4u) & open.z);
        }
        there = seen_from;
    }
    var total = 0.0;
    var weight = 0.0;
    for (var i = 0u; i < 8u; i++) {
        if ((there & (1u << i)) == 0u) { continue; }
        let b = select(1.0 - f, f, corner_of(i) == vec3<i32>(1));
        let share = b.x * b.y * b.z + 1e-3;
        total += share * f32(held[i] >> 16u);
        weight += share;
    }
    return total / (DAY_FULL * weight);
}

// Whether the window has points on every side of p.
fn day_window(p: vec3<f32>) -> bool {
    let base = vec3<i32>(floor((p - day_point(vec3<i32>(0))) / f32(day_step())));
    let origin = day_origin();
    return all(base >= origin) && all(base + 1 < origin + DAY_N);
}

// Whether p, inside the window, is under a roof: none of the points around
// it is under the open sky, and all of them were looked at.
fn day_covered(p: vec3<f32>) -> bool {
    let base = vec3<i32>(floor((p - day_point(vec3<i32>(0))) / f32(day_step())));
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
    see_falls = true;
    let stride = u32(P.cam_right.w);
    let dims = (P.resolution.xy + stride - 1u) / stride;
    if (any(gid.xy >= dims)) { return; }
    // A single probe supplies many pixels. Jittering its receiver would
    // make their shared lighting flip at silhouettes even with a still eye.
    let dir = view_direction(min(gid.xy * stride + stride / 2u, P.resolution.xy - 1u), vec2<f32>(0.0));
    let o = P.cam_pos.xyz;
    let steps = u32(P.grid_dims.w);
    // the box, and the land past it in fine cells round the eye
    let r = trace_landscape(o, dir, camera_reach(), steps, EYE_CLEARS, 400.0 * DM, WATER_ENDS);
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
    let n = unpack_normal(u32(-s.y - 1.0)); // (a whole number: nothing to round)
    let dir = view_direction(min(gid.xy * stride + stride / 2u, P.resolution.xy - 1u), vec2<f32>(0.0));
    let p = P.cam_pos.xyz + dir * s.x + n * 0.02;
    sky_samples[i] = vec2<f32>(s.x, DAY_INDOORS * daylight_at(p, n));
}

// Interpolate sky visibility on the same surface. Across silhouettes, prefer
// probes whose depth agrees with the pixel to avoid bleeding sky onto walls
// (y: how well they do: a narrow branch or wall can fall between all four).
fn probed_sky(px: vec2<u32>, t: f32) -> vec2<f32> {
    let stride = u32(P.cam_right.w);
    let dims = (P.resolution.xy + stride - 1u) / stride;
    let pos = (vec2<f32>(px) + P.jitter.xy - vec2<f32>(f32(stride / 2u))) / f32(stride);
    let base = vec2<i32>(floor(pos));
    let frac = fract(pos);
    // (open sky where none of them is near: they look 40 m far)
    var weight = 1e-6;
    var total = 1e-6;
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
    return vec2<f32>(total / weight, weight);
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
};

// What cell c holds in the frame of a hit: of a body, or of level `lvl`.
fn mat_in(body: i32, lvl: i32, c: vec3<i32>) -> u32 {
    if (body >= 0) { return body_mat(bodies[body], c); }
    return land_mat(lvl, c);
}

// The depths of the surface, worked out once and kept, in patches of 4x4
// cells of a face: of the world's cells and as they are from close by, so
// that neither a step nor a turn of the camera asks for them again (`fade`
// takes them out of sight in the distance). A cell up close covers dozens
// of pixels, and a pixel looks at five to fifteen cells, nearly all in the
// patch it has at hand. An entry has the depths in RELIEF_UNIT, the low four
// bits of each in x and y and the high two in z, and w tells whose they are,
// and that they were written together. A patch has two places it may be in:
// with one, two patches in view that shared it would drive each other out in
// every frame; with two, one of them soon settles in the other.
// The recipes are long, and in the walk they would weigh on every step of
// it: a pixel that misses a patch draws it flat and works it out behind the
// walk, for the next frame.
@group(0) @binding(31) var<storage, read_write> relief_cache: array<vec4<u32>>;
const RELIEF_UNIT: f32 = 1.0 / 15.0;

// A pixel's face, all of it in one plane: what names a patch of it besides
// where it is in the plane, the patch at hand, and one that was not there.
var<private> relief_of: u32;
var<private> relief_at: vec2<i32>;
var<private> relief_depths: vec3<u32>;
var<private> relief_missed: bool;
var<private> relief_lacks: vec2<i32>;

// Of the patch at `corner` in the plane. (Its places: the lowest bits, and
// those of its name turned about.)
fn relief_name(corner: vec2<i32>) -> u32 {
    let h = bitcast<vec2<u32>>(corner) * vec2<u32>(0x9e3779b1u, 0x85ebca6bu);
    var n = relief_of ^ h.x ^ ((h.y >> 15u) | (h.y << 17u));
    n = (n ^ (n >> 15u)) * 0x2c1b3c6du;
    n = (n ^ (n >> 12u)) * 0x297a2d39u;
    return n ^ (n >> 15u);
}

fn relief_place(name: u32, second: bool) -> u32 {
    return select(name, (name >> 16u) | (name << 16u), second) & (arrayLength(&relief_cache) - 1u);
}

fn relief_seal(depths: vec3<u32>) -> u32 {
    let h = depths * vec3<u32>(0x9e3779b1u, 0x85ebca6bu, 0xc2b2ae35u);
    return (h.x ^ h.y ^ h.z) + 1u;
}

// How deep the cell at w in the plane is sunk, in cells.
fn relief_depth(w: vec2<i32>) -> f32 {
    let corner = w & vec2<i32>(~3);
    if (any(corner != relief_at)) {
        relief_at = corner;
        let name = relief_name(corner);
        var kept = relief_cache[relief_place(name, false)];
        if (kept.w != (name ^ relief_seal(kept.xyz))) { kept = relief_cache[relief_place(name, true)]; }
        let found = kept.w == (name ^ relief_seal(kept.xyz));
        relief_depths = select(vec3<u32>(0u), kept.xyz, found);
        if (!found || LOOK_RELIEF_LIVE) {
            relief_missed = true;
            relief_lacks = corner;
        }
    }
    let n = u32(w.x & 3) + 4u * u32(w.y & 3);
    let low = (select(relief_depths.x, relief_depths.y, n > 7u) >> (4u * (n & 7u))) & 15u;
    return f32(low | (((relief_depths.z >> (2u * n)) & 3u) << 4u)) * RELIEF_UNIT;
}

// Work out the patch missed, that of material m around the cell `origin` is
// the plane's zero from.
fn relief_fill(m: u32, face: vec3<i32>, axes: Across, zero: vec3<i32>) {
    var now = vec3<u32>(0u);
    for (var i = 0u; i < 16u; i++) {
        let w = relief_lacks + vec2<i32>(vec2<u32>(i & 3u, i >> 2u));
        let c = zero + axes.u * w.x + axes.v * w.y;
        let depth = look_relief(m, vec3<f32>(c) + 0.5, vec3<f32>(face), 0.03);
        let d = u32(round(clamp(depth, 0.0, RELIEF_MAX) / RELIEF_UNIT));
        now[i >> 3u] |= (d & 15u) << (4u * (i & 7u));
        now.z |= (d >> 4u) << (2u * i);
    }
    let name = relief_name(relief_lacks);
    relief_cache[relief_place(name, ((name ^ P.resolution.z) & 1u) != 0u)] = vec4<u32>(now, name ^ relief_seal(now));
}

// The relief of the face `seen` along the ray `d`, lit by `sun`, both in the
// cells it belongs to, which are `org` off the world's.
fn relief_trace(d: vec3<f32>, sun: vec3<f32>, org: vec3<f32>, fp: f32) -> Relief {
    let m = seen.h.mat;
    let cell = seen.h.cell;
    let face = seen.h.normal;
    let f = vec3<f32>(face);
    let axes = across_face(face);
    let u = vec3<f32>(axes.u);
    let v = vec3<f32>(axes.v);
    let fade = 1.0 - smoothstep(0.45, 0.95, fp);
    // the cell's place in the world, in the plane and off it
    let world = cell + vec3<i32>(org);
    let home = vec2<i32>(dot(world, axes.u), dot(world, axes.v));
    let zero = world - axes.u * home.x - axes.v * home.y;
    // (L.flags.y counts the sets of recipes)
    relief_of = hash_of(vec4<u32>(bitcast<vec3<u32>>(zero), m | (face_code(face) << 16u) | (L.flags.y << 19u)), 0x7f4a7c15u);
    relief_at = vec2<i32>(0x7FFFFFFF);
    relief_missed = false;

    // Down into the face, by the depth below it: how far the ray goes across
    // for each cell down, and the depths at which it leaves a column by u
    // and by v.
    let across = vec2<f32>(dot(d, u), dot(d, v)) / max(-dot(d, f), 1e-4);
    let way = select(vec2<i32>(1), vec2<i32>(-1), across < vec2<f32>(0.0));
    let every = 1.0 / max(abs(across), vec2<f32>(1e-6));
    let off = seen.local - vec3<f32>(cell);
    let within = vec2<f32>(dot(off, u), dot(off, v));
    var leave = select(1.0 - within, within, way < vec2<i32>(0)) * every;
    var at = vec2<i32>(0);  // the column, from the cell
    var level = 0.0;
    var side = vec2<i32>(0); // the wall that ends it, else the floor of a column
    let g = grid_of(seen.lvl);
    var brick_at = vec3<i32>(-1);
    var own = 0u;
    var front = 0u;
    for (var i = 0; i < 10; i++) {
        let ground = round(relief_depth(home + at) * fade);
        let by_u = leave.x < leave.y;
        let edge = min(leave.x, leave.y);
        if (ground <= edge) {
            level = max(ground, level);
            break;
        }
        // The lip and the riser of a slope's step end the relief. They keep
        // the light of the face: as walls they would show as grain.
        let turn = select(vec2<i32>(0, way.y), vec2<i32>(way.x, 0), by_u);
        let q = cell + axes.u * (at.x + turn.x) + axes.v * (at.y + turn.y);
        var on = false;
        if (seen.body >= 0) {
            on = body_mat(bodies[seen.body], q) == m && !blocks_ray(body_mat(bodies[seen.body], q + face));
        } else {
            let b = q >> vec3<u32>(3u);
            if (any(b != brick_at)) {
                brick_at = b;
                own = entry_at(g, b);
                front = entry_at(g, (q + face) >> vec3<u32>(3u));
            }
            on = cell_of(g.src, g.pool, own, vec3<u32>(q & vec3<i32>(7))) == m
                && !blocks_ray(cell_of(g.src, g.pool, front, vec3<u32>((q + face) & vec3<i32>(7))));
        }
        level = edge;
        if (!on) { break; }
        at += turn;
        if (round(relief_depth(home + at) * fade) < level - 1e-3) {
            side = -turn;
            break;
        }
        leave += select(vec2<f32>(0.0, every.y), vec2<f32>(every.x, 0.0), by_u);
    }

    var r: Relief;
    r.column = cell + axes.u * at.x + axes.v * at.y;
    r.n = select(f, u * f32(side.x) + v * f32(side.y), any(side != vec2<i32>(0)));
    // slope and shade from the four neighbours: -u, +u, -v, +v
    let here = home + at;
    let beside = fade * vec4<f32>(relief_depth(here - vec2<i32>(1, 0)), relief_depth(here + vec2<i32>(1, 0)),
        relief_depth(here - vec2<i32>(0, 1)), relief_depth(here + vec2<i32>(0, 1)));
    r.tilt = u * (beside.y - beside.x) * 0.5 + v * (beside.w - beside.z) * 0.5;
    r.open = 1.0 / (1.0 + 0.16 * dot(max(vec4<f32>(level) - beside, vec4<f32>(0.0)), vec4<f32>(1.0)));
    // shadow of the neighbour towards the sun: the one column is at hand,
    // and looking farther costs more than it shows
    r.sun = 1.0;
    let up = dot(sun, f);
    if (up > 0.02) {
        let along = vec2<f32>(dot(sun, u), dot(sun, v));
        let run = max(abs(along.x), abs(along.y));
        let lip = select(select(beside.z, beside.w, along.y > 0.0), select(beside.x, beside.y, along.x > 0.0), abs(along.x) >= abs(along.y));
        // how far up the column beside it the light of the cell centre goes
        r.sun = 1.0 - smoothstep(0.0, 0.75, level - round(lip) - 0.5 * up / max(run, 1e-3));
    }
    if (relief_missed) { relief_fill(m, face, axes, zero); }
    return r;
}

// The camera's rays run apart from the shading. `main_hit` finds what each
// pixel sees and leaves it in `hits`; `main` shades it. Apart, the walk through
// the land keeps far fewer registers than beside the shading, whose
// shadow and relief rays hold the whole surface state.
@group(0) @binding(34) var<storage, read_write> hits: array<vec4<u32>>;

// hits[2i + 1].z of a pixel `main_hit` finished itself (heat map, step limit).
const HIT_DONE: u32 = 0xFFFFFFFFu;
// ... and of one it left to `main_moving`.
const HIT_MOVES: u32 = 0xFFFFFFFEu;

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
// Beam prepass. One ray a tile of beam_tile() pixels square finds the runs
// of its way, in the fine grid and in each coarse level, on which none of
// the tile's camera rays can meet anything: there the box around the ray's
// way through a group or brick, widened by the tile's spread at that
// distance, overlaps only empty ones, or only ones full of water. The
// tile's rays pass such a run at once: most of a camera ray's steps were on
// its way to the surface (a 1080p view of the woods took 10 ms, 3 ms with
// each ray started next to its hit). The beam goes on past what is in the
// way of some of them, and starts as well in the water or among leaves.

// Tiles of about the same angle at any trace resolution (renderer.rs
// beam_tile), none below 600 lines: too few pixels a beam to pay for it.
fn beam_tile() -> u32 {
    return select(select(0u, 8u, P.resolution.y >= 600u), 16u, P.resolution.y >= 1400u);
}
// The runs a tile can have, the finest level's first.
const BEAM_RUNS: u32 = 10u;
// How many bricks holding something a beam goes through before it gives up:
// by then it is among leaves or along the ground.
const BEAM_BLOCKED: u32 = 24u;
// Runs shorter than this (cells of their level) cost more than they save.
const BEAM_SHORT: f32 = 48.0;

struct BeamRun {
    begin: f32,  // distances along the ray (fine cells)
    end: f32,
    k: i32,      // the level it is in, -2 for none
    wet: u32,    // whether it is in water
};
// Beside that of a tile's first run: some body may be in the way.
const BEAM_BODIES: u32 = 2u;

// Where a tile's runs are, after the pixels' hits.
fn beam_base(tile: vec2<u32>) -> u32 {
    let tiles_x = (P.resolution.x + beam_tile() - 1u) / beam_tile();
    return 2u * P.resolution.x * P.resolution.y + (tile.y * tiles_x + tile.x) * BEAM_RUNS;
}

// The beam of the tile this workgroup's pixels are in, read once for all.
fn read_beam(px: vec2<u32>, li: u32) {
    if (beam_tile() != 0u && li < BEAM_RUNS) {
        let e = hits[beam_base((px & vec2<u32>(~7u)) / max(beam_tile(), 1u)) + li];
        tile_beam[li] = BeamRun(bitcast<f32>(e.x), bitcast<f32>(e.y), bitcast<i32>(e.z), e.w & 1u);
    }
    workgroupBarrier();
}

// Whether pixel `px` may see a body: its tile's beam meets the box of one.
fn body_ahead(px: vec2<u32>) -> bool {
    let tile = beam_tile();
    return TRACE_BODIES && (tile == 0u || (hits[beam_base(px / max(tile, 1u))].w & BEAM_BODIES) != 0u);
}

// Does a ray within spread * t of this one meet the box of a body? (Down the
// tree of them as in `trace_body_materials`.)
fn beam_bodies(o: vec3<f32>, d: vec3<f32>, spread: f32) -> bool {
    let n = u32(P.misc.w);
    if (!TRACE_BODIES || n == 0u) { return false; }
    let inv = 1.0 / select(d, vec3<f32>(1e-20), d == vec3<f32>(0.0));
    let count = 2u * n - 1u;
    var k = 0u;
    while (k < count) {
        let nd = bodies[n + k];
        // (as wide all along as at the far end of the box)
        let wide = spread * length(max(abs(nd.r0.xyz - o), abs(nd.r1.xyz - o)));
        if (aabb_enter(o, inv, nd.r0.xyz - wide, nd.r1.xyz + wide) >= INF) {
            k = u32(nd.r1.w);
            continue;
        }
        if (nd.r0.w >= 0.0) { return true; }
        k += 1u;
    }
    return false;
}

// The entries a run can lead through, and what stands for all others.
const BEAM_WATER: u32 = UNIFORM_BIT | MAT_WATER;
const BEAM_MIXED: u32 = 0xFFFFFFFFu;

// The entries of the 2 x 2 x 2 groups between two of them, x first, then y,
// then z. Read at once: a beam waits for the memory at each step.
struct Eight {
    a: vec4<u32>,
    b: vec4<u32>,
};

fn eight_groups(g: Grid, lo: vec3<i32>, hi: vec3<i32>) -> Eight {
    let gd = (g.dims + 3) >> vec3<u32>(2u);
    let i = vec4<u32>(vec4<i32>(lo.x, hi.x, lo.x, hi.x) + gd.x * vec4<i32>(lo.yy, hi.yy)) + g.table;
    let a = i + u32(gd.x * gd.y * lo.z);
    let b = i + u32(gd.x * gd.y * hi.z);
    var e: Eight;
    if (g.src == 0u) {
        e.a = vec4<u32>(bindex[a.x], bindex[a.y], bindex[a.z], bindex[a.w]);
        e.b = vec4<u32>(bindex[b.x], bindex[b.y], bindex[b.z], bindex[b.w]);
    } else {
        e.a = land_words(g.src, a);
        e.b = land_words(g.src, b);
    }
    return e;
}

// What the box [lo, hi] holds: 0 nothing, BEAM_WATER only water, BEAM_MIXED
// anything else or more than can be looked at. By whole groups:
fn beam_groups(g: Grid, lo: vec3<f32>, hi: vec3<f32>) -> u32 {
    let last = ((g.dims + 3) >> vec3<u32>(2u)) - 1;
    let a = max(vec3<i32>(floor(lo / 32.0)), vec3<i32>(0));
    let b = min(vec3<i32>(floor(hi / 32.0)), last);
    if (any(b < a)) { return 0u; } // outside the grid
    if (any(b > a + 1)) { return BEAM_MIXED; }
    let e = eight_groups(g, a, b);
    let any_of = e.a | e.b;
    let all_of = e.a & e.b;
    let some = any_of.x | any_of.y | any_of.z | any_of.w;
    let every = all_of.x & all_of.y & all_of.z & all_of.w;
    return select(BEAM_MIXED, some, some == 0u || (some == BEAM_WATER && every == BEAM_WATER));
}

// ... and by bricks, from the masks of their pages (raycast.rs `PAGE_MASK`).
fn beam_bricks(g: Grid, lo: vec3<f32>, hi: vec3<f32>) -> u32 {
    let a = max(vec3<i32>(floor(lo / 8.0)), vec3<i32>(0));
    let b = min(vec3<i32>(floor(hi / 8.0)), g.dims - 1);
    if (any(b < a)) { return 0u; }
    let ga = a >> vec3<u32>(2u);
    let gb = b >> vec3<u32>(2u);
    if (any(gb > ga + 1)) { return BEAM_MIXED; }
    // the box's bricks in the nearer and the farther group each way, a bit
    // each of four (none in the farther one where they are the same)
    let from_a = vec3<u32>(15u) << vec3<u32>(a & vec3<i32>(3));
    let to_b = vec3<u32>(15u) >> vec3<u32>(3 - (b & vec3<i32>(3)));
    let one = ga == gb;
    let m0 = from_a & select(vec3<u32>(15u), to_b, one);
    let m1 = select(to_b, vec3<u32>(0u), one);
    // as page_bit has them: x + 8y + 4(z & 1) of word z / 2
    let x = vec4<u32>(m0.x, m1.x, m0.x, m1.x);
    let y4 = vec4<u32>(m0.yy, m1.yy);
    let xy = x * ((y4 & vec4<u32>(1u)) | ((y4 & vec4<u32>(2u)) << vec4<u32>(7u)) | ((y4 & vec4<u32>(4u)) << vec4<u32>(14u)) | ((y4 & vec4<u32>(8u)) << vec4<u32>(21u)));
    let z = vec4<u32>(m0.z, m0.z >> 2u, m1.z, m1.z >> 2u) & vec4<u32>(3u);
    let zs = (z & vec4<u32>(1u)) | ((z & vec4<u32>(2u)) << vec4<u32>(3u));
    let e = eight_groups(g, ga, gb);
    let in_a = xy * select(0u, 1u, m0.z != 0u);
    let in_b = xy * select(0u, 1u, m1.z != 0u);
    // whole groups: of water, of anything else, or with a page
    let none = vec4<u32>(0u);
    let wet = (e.a == vec4<u32>(BEAM_WATER) & in_a != none) | (e.b == vec4<u32>(BEAM_WATER) & in_b != none);
    let page_a = e.a != none & e.a < vec4<u32>(UNIFORM_BIT) & in_a != none;
    let page_b = e.b != none & e.b < vec4<u32>(UNIFORM_BIT) & in_b != none;
    if (any((e.a >= vec4<u32>(UNIFORM_BIT) & e.a != vec4<u32>(BEAM_WATER) & in_a != none) | (e.b >= vec4<u32>(UNIFORM_BIT) & e.b != vec4<u32>(BEAM_WATER) & in_b != none))) {
        return BEAM_MIXED;
    }
    var filled = any(wet);
    var open = any((e.a == none & in_a != none) | (e.b == none & in_b != none));
    if (any(page_a | page_b)) {
        // (the first page stands in for those that are not there)
        var at = 0u;
        for (var i = 0; i < 4; i++) {
            if (page_a[i]) { at = e.a[i]; }
            if (page_b[i]) { at = e.b[i]; }
        }
        let pa = select(vec4<u32>(at), e.a, page_a) + g.pool - 1u;
        let pb = select(vec4<u32>(at), e.b, page_b) + g.pool - 1u;
        let box_a = select(none, in_a, page_a);
        let box_b = select(none, in_b, page_b);
        let some = (land_words(g.src, pa - 2u) & (box_a * zs.x)) | (land_words(g.src, pa - 1u) & (box_a * zs.y))
            | (land_words(g.src, pb - 2u) & (box_b * zs.z)) | (land_words(g.src, pb - 1u) & (box_b * zs.w));
        if (any(some != none)) {
            let solid = (land_words(g.src, pa - 6u) & (box_a * zs.x)) | (land_words(g.src, pa - 5u) & (box_a * zs.y))
                | (land_words(g.src, pb - 6u) & (box_b * zs.z)) | (land_words(g.src, pb - 5u) & (box_b * zs.w));
            let gaps = (~land_words(g.src, pa - 2u) & (box_a * zs.x)) | (~land_words(g.src, pa - 1u) & (box_a * zs.y))
                | (~land_words(g.src, pb - 2u) & (box_b * zs.z)) | (~land_words(g.src, pb - 1u) & (box_b * zs.w));
            if (any(solid != none)) { return BEAM_MIXED; }
            filled = true;
            open = open || any(gaps != none);
        } else {
            open = true;
        }
    }
    return select(select(BEAM_WATER, BEAM_MIXED, open), 0u, !filled);
}

// The runs found so far, and the bricks in the way it may still go through.
var<private> beam_runs: u32;
var<private> beam_left: u32;

// The runs from `t_from` towards `to` (cells of level `k`, `scale` fine ones
// each; from o along d) of the rays within spread * t of this one.
fn beam_walk(base: u32, k: i32, o: vec3<f32>, d: vec3<f32>, t_from: f32, to: f32, scale: f32, spread: f32, max_steps: u32) {
    let g = grid_of(k);
    let dims = g.dims;
    let span = grid_span(o, d, vec3<f32>(dims * 8));
    if (span.x > t_from || span.y <= t_from || to <= t_from) { return; }
    let zero = d == vec3<f32>(0.0);
    let safe = select(d, vec3<f32>(1.0), zero);
    let inv = select(vec3<f32>(1.0) / safe, vec3<f32>(INF), zero);
    let step = vec3<i32>(sign(d));
    var t = t_from;
    var bcell = clamp(cell_at((o + d * t) / 8.0, step), vec3<i32>(0), dims - vec3<i32>(1));
    var begin = t;
    var within = BEAM_MIXED;
    var swayed = vec3<i32>(-1);   // the group these are of:
    var shift = vec3<f32>(0.0);   // how far off its place it is shown
    var apart = vec3<f32>(0.05);  // and by how much more or less those round it
    for (var i = 0u; i <= max_steps; i++) {
        // the whole group of 4x4x4 bricks, else the brick
        let group = bcell >> vec3<u32>(2);
        if (any(group != swayed)) {
            swayed = group;
            let round = sway_round(k, group);
            shift = round.off / scale;
            apart = 0.05 + round.apart / scale;
        }
        let pa = o + d * t - shift;
        let tg = next_t(group, 32, step, o, inv);
        var next = min(tg.x, min(tg.y, tg.z));
        let pg = o + d * next - shift;
        let rg = spread * next + apart;
        var what = beam_groups(g, min(pa, pg) - rg, max(pa, pg) + rg);
        var after = bcell;
        if (what != BEAM_MIXED) {
            let gmask = tg == vec3<f32>(next);
            let glo = (group + step * select(vec3<i32>(0), vec3<i32>(1), gmask)) * 4;
            after = clamp(cell_at((o + d * next) / 8.0, step), glo, glo + vec3<i32>(3));
        } else {
            let tb = next_t(bcell, 8, step, o, inv);
            next = min(tb.x, min(tb.y, tb.z));
            let pb = o + d * next - shift;
            let rb = spread * next + apart;
            what = beam_bricks(g, min(pa, pb) - rb, max(pa, pb) + rb);
            after = bcell + step * select(vec3<i32>(0), vec3<i32>(1), tb == vec3<f32>(next));
        }
        let done = any(vec3<u32>(bcell) >= vec3<u32>(dims)) || t >= to || i == max_steps || beam_left == 0u;
        if (done) { what = BEAM_MIXED; }
        if (what != within) {
            if (within != BEAM_MIXED && (t - begin >= BEAM_SHORT || begin == t_from)) {
                hits[base + beam_runs] = vec4<u32>(bitcast<u32>(begin * scale), bitcast<u32>(t * scale), bitcast<u32>(k), select(0u, 1u, within == BEAM_WATER));
                beam_runs++;
            }
            begin = t;
            within = what;
        }
        if (done || beam_runs == BEAM_RUNS) { return; }
        if (what == BEAM_MIXED) { beam_left--; }
        t = next;
        bcell = after;
    }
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
    return clamp(f32(P.resolution.y) / (2.0 * P.cam_pos.w), 150.0 * DM, 200.0 * DM) * P.lod_f.x;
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
    beam_runs = 0u;
    beam_left = BEAM_BLOCKED;
    beam_walk(base, -1, o, d, 0.0, fine_end, 1.0, spread, max_steps);
    // each level from where this ray would begin tracing it (trace_landscape),
    // a little sooner for the tile's other rays
    let size = vec3<f32>(P.grid_dims.xyz * 8);
    var fine = grid_span(o, d, size);
    fine.y = min(fine.y, fine_end);
    if (fine.y <= fine.x) { fine = vec2<f32>(INF, 0.0); }
    var covered = vec2<f32>(INF, 0.0);
    for (var k = 0; k < n && beam_left != 0u && beam_runs < BEAM_RUNS; k++) {
        let scale = lod_scale(k);
        let origin = o / scale - lod_corner(k);
        let end = select(reach * scale, INF, k == n - 1);
        let bounds = grid_span(origin, d, vec3<f32>(P.lod[3 * k + 1].xyz * 8)) * scale;
        var t = bounds.x;
        for (var r = 0; r < 2; r++) {
            if (t >= fine.x && t < fine.y) { t = fine.y; }
            if (t >= covered.x && t < covered.y) { t = covered.y; }
        }
        let to = min(bounds.y, end);
        beam_walk(base, k, origin, d, t * 0.97 / scale, to / scale, scale, spread, max_steps);
        covered = vec2<f32>(bounds.x, to);
    }
    for (; beam_runs < BEAM_RUNS; beam_runs++) { hits[base + beam_runs] = vec4<u32>(0u, 0u, bitcast<u32>(-2), 0u); }
    if (beam_bodies(o, d, spread)) { hits[base].w |= BEAM_BODIES; }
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

// What the camera's ray through pixel `px` meets, into `hits`. `moving`:
// with leaves and falling water as they move now; without, a pixel that may
// show one is left as HIT_MOVES. `from_t`: how far the ray is known to meet
// nothing.
fn see(px: vec2<u32>, moving: bool, from_t: f32) {
    let gi = (px.y * P.resolution.x + px.x) * 2u;
    let dir = view_direction(px, P.jitter.xy);
    let o = P.cam_pos.xyz;
    let max_steps = u32(P.grid_dims.w);
    let near = EYE_CLEARS;
    pass_glass = true;
    see_falls = true;
    begin_panes();
    // A nearby loose object can cover the whole view. Bound the land
    // traversal, including the far windows, by the first body surface.
    // Keep terrain ties and any water between the eye and the body.
    var bh: BodyHit;
    if (body_ahead(px)) { bh = trace_bodies(o, dir, max_steps, INF, false); }
    let stop_at = select(INF, bh.h.t + max(0.001, bh.h.t * 1e-6), bh.hit);
    var w = course(o, dir, -1, P.lod_head.x, max_steps);
    w.from_t = from_t;
    w.reach = camera_reach();
    w.near = near;
    w.moving = moving;
    w.sways = P.gale.z > 0.0;
    w.stop_at = stop_at;
    w.beam = !moving && beam_tile() != 0u;
    w.water = WATER_NOTED;
    let land = trace_levels(w);
    end_panes(px);
    if (land.moves) {
        // (water on the way there is not met again from there on)
        hits[gi] = vec4<u32>(bitcast<vec3<u32>>(vec3<f32>(land.h.t, land.h.water_t, land.h.water_x)), 0u);
        hits[gi + 1u] = vec4<u32>(0u, 0u, HIT_MOVES, 0u);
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
    hits[gi] = vec4<u32>(bitcast<vec3<u32>>(vec3<f32>(h.t, h.water_t, h.water_x)), 0u);
    hits[gi + 1u] = vec4<u32>(pack_cell(h.cell), flags, bh.idx & 0xFFFFFFu);
}

// Two passes find what the pixels see, each with only the code its pixels
// need: the walk through the land is quick while its loop is small and
// holds few registers (the leaves' code in it cost all pixels 1.2 ms at
// 1080p, that of falling water 0.6 ms).
@compute @workgroup_size(8, 8, 1)
fn main_hit(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    read_beam(gid.xy, li);
    if (all(gid.xy < P.resolution.xy)) { see(gid.xy, false, 0.0); }
}

// The pixels `main_hit` left at something that moves, from there on (with
// glass about from the eye: it notes the panes it meets).
@compute @workgroup_size(8, 8, 1)
fn main_moving(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= P.resolution.xy)) { return; }
    let gi = (gid.y * P.resolution.x + gid.x) * 2u;
    if (hits[gi + 1u].z != HIT_MOVES) { return; }
    let at = bitcast<f32>(hits[gi].x);
    see(gid.xy, true, select(max(at * 0.99999 - 0.01, 0.0), 0.0, GLASS_NEAR));
}

// What a pixel sees: a face of a cell of the land or of a body.
struct Face {
    px: vec2<u32>,
    h: Hit,
    lvl: i32,          // the land's level (-1 the box's fine cells, and for a body)
    coarse: bool,      // that level's cells are larger than the world's
    body: i32,         // -1 = the land
    scale: f32,        // its cells' size in fine cells
    dir: vec3<f32>,    // the camera's ray
    p: vec3<f32>,      // the point on it,
    local: vec3<f32>,  // the same in the cells it belongs to,
    n: vec3<f32>,      // and its normal in the world
    pixel: f32,        // size of a pixel there, in fine cells
    wide: f32,         // and in the cells it belongs to
    flags: u32,        // MAT_FLAG_*
    submerged: bool,   // seen through water
};
// (the pixel's own, not handed from function to function by value)
var<private> seen: Face;
// How far off its place at rest it is shown (sway.wgsl; fine cells). All else
// of a face is where it stands at rest, as the land is that lights it.
var<private> seen_sway: vec3<f32>;
var<private> seen_give: f32;       // and how much it gives way to the wind there

fn has(flag: u32) -> bool { return (seen.flags & flag) != 0u; }

fn is_terrain() -> bool { return has(MAT_FLAG_EARTH | MAT_FLAG_STONE); }

// Where the origin of a face's cells is in the world, in those cells.
fn face_origin() -> vec3<f32> {
    if (seen.body >= 0) {
        let b = bodies[seen.body];
        return vec3<f32>(b.r0.w, b.r1.w, b.r2.w);
    }
    return lod_corner(seen.lvl) + vec3<f32>(L.origin.xyz) / seen.scale;
}

// Whether a ray set out in water: it is in it from its start on.
fn starts_in_water(h: Hit) -> bool { return h.water_t >= 0.0 && h.water_t <= 1e-3; }

// The face `main_hit` left for a pixel.
fn face_of(px: vec2<u32>, g0: vec4<f32>, g1: vec4<u32>, dir: vec3<f32>) {
    seen.px = px;
    seen.dir = dir;
    seen.h.t = g0.x;
    seen.h.water_t = g0.y;
    seen.h.water_x = g0.z;
    seen.h.cell = unpack_cell(g1.xy);
    seen.h.mat = g1.z & 0xFFFFu;
    seen.h.normal = vec3<i32>(vec3<u32>(g1.z >> 16u, g1.z >> 18u, g1.z >> 20u) & vec3<u32>(3u)) - vec3<i32>(1);
    seen.h.hit = ((g1.z >> 26u) & 1u) != 0u;
    seen.lvl = i32((g1.z >> 22u) & 15u) - 1;
    seen.coarse = seen.lvl >= P.lod_head.y;
    seen.body = select(-1, i32(g1.w & 0xFFFFFFu), ((g1.z >> 27u) & 1u) != 0u);
    seen.scale = lod_scale(seen.lvl);
    if (!seen.h.hit) { return; }
    let o = P.cam_pos.xyz;
    let t = seen.h.t;
    seen.p = o + dir * t;
    seen.n = vec3<f32>(seen.h.normal);
    seen.flags = u32(palette[seen.h.mat].w);
    seen.pixel = t * 2.0 * P.cam_pos.w / f32(P.resolution.y);
    seen.wide = seen.pixel / seen.scale;
    // the hit lies past the ray's way into water and before its way out
    // (on the bottom the way out is the hit itself)
    seen.submerged = seen.h.water_t >= 0.0 && seen.h.water_t < t && (seen.h.water_x < 0.0 || seen.h.water_x >= t - 0.01);
    if (seen.body >= 0) {
        let b = bodies[seen.body];
        seen.n = to_world_dir(b, seen.n);
        seen.local = to_local(b, o - b.pos.xyz) + to_local(b, dir) * t;
    } else {
        let sway = cell_sway(seen.lvl, seen.h.cell);
        seen_sway = sway.xyz;
        seen_give = sway.w;
        seen.p -= seen_sway;
        seen.local = land_frame(seen.p, seen.lvl);
        if (any(seen_sway != vec3<f32>(0.0)) || (!seen.coarse && sways(seen.h.mat, 1.0))) {
            // a swaying leaf is shaded where its cell is (only its outline moves)
            let cell = vec3<f32>(seen.h.cell);
            seen.local = select(clamp(seen.local, cell, cell + 1.0), cell + max(seen.n, vec3<f32>(0.0)), seen.n != vec3<f32>(0.0));
            seen.p = (seen.local + lod_corner(seen.lvl)) * seen.scale;
        }
    }
    // (the eye is in the cell)
    if (all(seen.h.normal == vec3<i32>(0))) { seen.n = -dir; }
}

// What the player aims at, on the voxel face a ray met: the editing brush,
// the object under the crosshair, a loose body. `n` is the face's normal in
// the world, `p` the point on it, `local` the same in the cells it is in.
fn mark_edit(shown: vec3<f32>, cell: vec3<i32>, normal: vec3<i32>, n: vec3<f32>, p: vec3<f32>, local: vec3<f32>, body: i32, lvl: i32) -> vec3<f32> {
    var col = shown;
    let on_body = body >= 0;
    // Editing tests voxel centres, including transformed loose pieces.
    if (P.selected.w != 0 && lvl < 0) {
        let sc = P.selected.xyz;
        let r = f32(P.sel_normal.w);
        var edit_cell = cell;
        if (on_body) {
            let b = bodies[body];
            edit_cell = vec3<i32>(floor(b.pos.xyz + to_world_dir(b, vec3<f32>(cell) + 0.5)));
        }
        let dc = abs(vec3<f32>(edit_cell - sc));
        let inside = select(dot(dc, dc) <= (r + 0.5) * (r + 0.5), max(dc.x, max(dc.y, dc.z)) <= r, P.selected.w == 2);
        if (all(edit_cell == sc)) {
            let at = fract(local);
            var e = 1.0;
            if (n.x == 0.0) { e = min(e, min(at.x, 1.0 - at.x)); }
            if (n.y == 0.0) { e = min(e, min(at.y, 1.0 - at.y)); }
            if (n.z == 0.0) { e = min(e, min(at.z, 1.0 - at.z)); }
            col = mix(col, vec3<f32>(1.0, 1.0, 1.0), select(0.12, 0.85, e < 0.08));
        } else if (r > 0.0 && inside) {
            col = mix(col, vec3<f32>(0.72, 1.0, 0.48), 0.28);
        }
    }
    // the object under the crosshair: lightened, outlined where it ends
    if (P.object.w == 1 && !on_body && lvl < 0 && in_highlight(cell)) {
        let at = fract(p);
        var e = 1.0;
        for (var a = 0; a < 3; a++) {
            if (n[a] != 0.0) { continue; }
            var dn = vec3<i32>(0);
            dn[a] = 1;
            if (at[a] < 0.1 && !in_highlight(cell - dn)) { e = 0.0; }
            if (at[a] > 0.9 && !in_highlight(cell + dn)) { e = 0.0; }
        }
        col = mix(col, vec3<f32>(1.0, 0.92, 0.6), select(0.012, 0.55, e < 0.5));
    }
    if (P.object.w == 2 && on_body && body == P.object.x) {
        let at = fract(local);
        let b = bodies[body];
        // Trace only the exposed rim. Painting every cell edge masks
        // the grain on a whole hull as soon as the player aims at it.
        var rim = false;
        for (var a = 0; a < 3; a++) {
            if (normal[a] != 0 || abs(at[a] - 0.5) < 0.38) { continue; }
            var dn = vec3<i32>(0);
            dn[a] = select(-1, 1, at[a] > 0.5);
            if (body_mat(b, cell + dn) == 0u) { rim = true; }
        }
        col = mix(col, vec3<f32>(1.0, 0.86, 0.55), select(0.008, 0.6, rim));
    }
    return col;
}

// Distant hits: a voxel covers less than a pixel, so per-voxel detail (which
// face of a terrace step, per-cell tint, corner AO) turns into grain and
// moiré. It fades towards a pre-filtered surface with a smooth normal.
struct Smooth {
    n: vec3<f32>,  // normal of the surface without its steps
    solid: f32,    // how much around the hit is solid (0.5 = a flat surface)
    // Colour and silhouette fade only below a pixel (`colour`): up to there
    // the cells stay crisp (fading them sooner blurs trees a few metres away
    // into blobs). The lighting of a face (`light`) goes sooner where the
    // surface is seen at a slant: a slope's terrace steps then squeeze into
    // thin rows of lit risers and shaded treads that crawl as the camera
    // moves, though the distance alone says a cell still covers a pixel or
    // more.
    colour: f32,
    light: f32,
    known: bool,   // there is a smooth surface
};

fn smooth_face() -> Smooth {
    var s = Smooth(seen.n, 0.5, 0.0, 0.0, false);
    let terrain = is_terrain();
    let foliage = has(MAT_FLAG_FOLIAGE);
    if (seen.body >= 0 || P.jitter.z <= 0.5 || (foliage && seen.wide <= 1.0) || (!foliage && !terrain && !seen.coarse && seen.wide <= 0.5)) { return s; }
    // Sample a bank at the voxel centre, keeping a single lighting value
    // across the face even at arm's length.
    let centre = vec3<f32>(seen.h.cell) + 0.5;
    let close = terrain && seen.wide < 1.0;
    var around: vec4<f32>;
    if (foliage) {
        around = smooth_surface(seen.local, seen.lvl);
    } else {
        around = bank_surface(select(seen.local, centre, close), seen.lvl);
    }
    // Opposite faces of a thin slab share the same density samples. Never
    // light the floor with its underside normal.
    let facing = dot(around.xyz, seen.n);
    let slab = terrain && (facing < -0.1 || (around.w < 0.24 && facing < 0.4));
    if (slab || dot(around.xyz, around.xyz) <= 0.5) { return s; }
    s.known = true;
    s.n = around.xyz;
    s.solid = around.w;
    s.colour = smoothstep(1.0, 3.0, seen.wide);
    s.light = s.colour;
    // leaves and needles keep their cells' own light until the cells are
    // under a pixel: a crown's smoothed density field shades it as one soft
    // blob (a watercolour look)
    if (foliage) { return s; }
    let along = seen.wide / max(abs(dot(s.n, seen.dir)), 0.2);
    s.light = max(s.light, smoothstep(0.5, 1.5, along));
    if (seen.coarse) { s.light = max(s.light, smoothstep(0.12, 0.65, along)); }
    // Share incident light across steps on a sloping bank. Cover vertical
    // and overhanging cuts as well as hills.
    if (terrain) { s.light = max(s.light, select(0.97, smoothstep(0.0, 2.0 * DM, seen.h.t - seen.h.water_t), seen.submerged)); }
    return s;
}

// How sunlight and skylight fall on a face whose recipe sinks some of its cells.
struct Raised {
    column: vec3<i32>, // the cell whose colour shows
    ndl: f32,          // the sun's share of the face
    sky: f32,          // skylight left by the relief
};

fn raise(s: Smooth, fp: f32, sun: vec3<f32>) -> Raised {
    // An unresolved terrace receives sunlight in proportion to its projected
    // area towards the sun. Averaging only the faces seen by the camera
    // lights back-facing slopes and stretches the contrast of tree shadows
    // across a whole hillside.
    var r = Raised(seen.h.cell, mix(max(dot(seen.n, sun), 0.0), max(dot(s.n, sun), 0.0), s.light), 1.0);
    if (L.flags.x == 0u || seen.coarse || fp >= 0.95 || all(seen.h.normal == vec3<i32>(0)) || !look_raised(seen.h.mat)) { return r; }
    var dir = seen.dir;
    var to_sun = sun;
    if (seen.body >= 0) {
        dir = to_local(bodies[seen.body], dir);
        to_sun = to_local(bodies[seen.body], sun);
    }
    // no shadow to look for on a face turned from the sun
    to_sun = select(vec3<f32>(0.0), to_sun, r.ndl > 0.0);
    let relief = relief_trace(dir, to_sun, face_origin(), fp);
    // Light the shown face, leaning with the relief around it.
    var lean = (relief.n - vec3<f32>(seen.h.normal)) * 0.8 + relief.tilt * 0.58;
    if (seen.body >= 0) { lean = to_world_dir(bodies[seen.body], lean); }
    let lit = normalize(mix(seen.n, s.n, s.light) + lean);
    r.column = relief.column;
    r.sky = relief.open * clamp(1.0 + 0.34 * dot(lean, vec3<f32>(0.35, 0.85, 0.4)), 0.55, 1.4);
    r.ndl = select(0.0, max(dot(lit, sun), 0.0) * relief.sun, r.ndl > 0.0);
    return r;
}

struct Sunlight {
    lit: f32,     // 1: the sun reaches the face
    ground: f32,  // `lit` of flat ground, else -1
};

fn sun_on(s: Smooth, sun: vec3<f32>, max_steps: u32) -> Sunlight {
    let on_body = seen.body >= 0;
    let terrain = is_terrain() && !on_body;
    // pre-filtered: from the middle of the cell and clear of the terrace
    // steps, which would shade each other's risers
    let bank = terrain && !seen.submerged && s.light > 0.9 && seen.wide < 1.0;
    let receiver = select(seen.p, seen.p + (vec3<f32>(seen.h.cell) + 0.5 - seen.local) * seen.scale, bank);
    // The maps hold the first solid towards the sun and let water through,
    // so a river bed reads them as dry ground does. A body holds no place in
    // them: the moving shadows are added below.
    var r = Sunlight(0.0, -1.0);
    if (seen.coarse) {
        // a level's surface lies up to a cell of it off the fine one, and a
        // hillside of its cells is stairs
        var slant = seen.n;
        if (s.known) { slant = s.n; }
        if (has(MAT_FLAG_FOLIAGE)) { slant = sun; }
        r.lit = face_sun(seen.p + (sun + slant) * (0.75 * seen.scale), slant);
    } else if (terrain && s.light > 0.34) {
        r.lit = face_sun(receiver + s.n * select(0.7, 1.25, bank), s.n);
    } else {
        r.lit = face_sun(seen.p, seen.n);
    }
    if (r.lit > 0.0) {
        let start = receiver + seen.n * 0.002 + s.n * select(s.light * min(1.5 * seen.pixel + 1.0, 8.0), 1.65 * seen.scale, bank);
        if (trace_bodies(start, sun, max_steps, INF, true).hit) { r.lit = 0.0; }
    }
    if (!on_body && seen.h.normal.y == 1) { r.ground = r.lit; }
    return r;
}

// What water leaves of the sunlight on its bed, with the caustics.
fn sun_in_water(sun: vec3<f32>) -> vec3<f32> {
    // depth below the surface: the one over the eye, or where the view ray
    // entered through it
    let surface = P.cam_pos.y + select(seen.dir.y * seen.h.water_t, P.lights_f.y, starts_in_water(seen.h));
    let way = max(surface - seen.p.y, 0.0) / max(sun.y, 0.2);
    let d = way / DM; // 10 cm units
    // Sample the pattern where this sunbeam crossed the surface: a
    // continuous light field across adjacent bed voxels.
    // Each cell of the bed takes one light, so the net of light has steps.
    var bed = seen.p;
    if (seen.body < 0 && !seen.coarse) {
        let centre = floor(seen.p - seen.n * 0.5) + 0.5 + seen.n * 0.5;
        bed = mix(centre, seen.p, cells_blend(seen.h.t));
    }
    let crossed = (bed + sun * way).xz;
    let c = caustics(crossed / DM, P.sun_dir.w) * (0.75 + 0.45 * gust_at(crossed, P.sun_dir.w));
    let near = clamp(d * 1.5, 0.0, 1.0) * exp(-d * 0.025);
    return exp(-d * vec3<f32>(0.045, 0.018, 0.014)) * (0.86 + 4.2 * c * near);
}

// Skylight on a face the sun does not light fully (1 = the open sky).
fn sky_on() -> f32 {
    var near = vec2<f32>(1.0, 0.0);
    // (the probes see the land in fine cells)
    if (!seen.coarse) {
        if (P.misc.y == 0) { return 1.0; }
        near = probed_sky(seen.px, seen.h.t);
    }
    let p = seen.p + seen.n * select(0.02, 1.1 * seen.scale, seen.coarse);
    if (near.y >= 0.10 || !day_window(p)) { return near.x; }
    // No probe on this surface: what the daylight points around it say, under
    // a roof only what finds its way in. A sliver never borrows its light
    // from a distant wall, and a tunnel stays dark past the fine cells.
    // (The far land's coarse levels hold no caves: open sky past the window.)
    var own = 1.0;
    if (day_covered(p)) { own = DAY_INDOORS * daylight_at(p, seen.n); }
    return mix(own, near.x, smoothstep(0.015, 0.10, near.y));
}

// Colour, light of its own and shine of a face, from its recipe if it has one.
fn face_look(s: Smooth, column: vec3<i32>, fp: f32) -> LookOut {
    let base = palette[seen.h.mat].rgb;
    let cell = vec3<f32>(seen.h.cell);
    let origin = face_origin();
    if (falls(seen.h.mat)) { return LookOut(fall_look(seen.h, seen.lvl), vec3<f32>(0.0), 1.0); }
    if (!has(MAT_FLAG_LOOK) || L.flags.x == 0u) {
        // a tint a cell, and strata by height
        let y = (cell.y + lod_corner(seen.lvl).y) * seen.scale;
        return LookOut(base * mix(0.88 + 0.24 * hash3(seen.h.cell), 1.0, s.colour) * (0.94 + 0.06 * sin(y / DM * 0.21)), vec3<f32>(0.0), 1.0);
    }
    // the recipe, at the cell centre in world cells (a body's cells keep the
    // place they had in the world)
    var centre = (cell + 0.5 + origin) * seen.scale;
    // Custom recipes can also access the exact local hit point.
    let off = clamp(seen.local - cell, vec3<f32>(0.0), vec3<f32>(1.0)) - 0.5;
    let surface = centre + off * seen.scale;
    let shown = vec3<f32>(column - seen.h.cell);
    var blur = fp;
    if (seen.coarse) {
        if (has(MAT_FLAG_JOINERY)) {
            // At hand-over a ray can still resolve individual plank cells.
            // Shade the original cell inside the coarse face, with the
            // projected pixel footprint. Using the coarse cell's width as a
            // blur radius erased grain on half a wall.
            centre += clamp(floor((off + 0.5) * seen.scale), vec3<f32>(0.0), vec3<f32>(seen.scale - 1.0)) + (0.5 - 0.5 * seen.scale);
        } else {
            blur = max(seen.pixel, seen.scale);
        }
    }
    return look_eval(seen.h.mat, centre + shown, surface + shown, vec3<f32>(seen.h.normal), seen.n, base, blur);
}

// The middle of a face's cell, in fine cells.
fn cell_middle() -> vec3<f32> {
    return (vec3<f32>(seen.h.cell) + 0.5 + lod_corner(seen.lvl)) * seen.scale;
}

// How much snow lies about where a face is, were the sky open above it. It
// belongs to a voxel, independent of the camera, sun direction and the
// lighting probes behind a blade, and wraps the exposed edge of the top
// cell too, otherwise every step of a snowy hillside or roof has a bare
// stripe.
fn snowfall() -> f32 {
    if (P.snow.x <= 0.0 || seen.body >= 0 || !(seen.n.y >= 0.0 || has(MAT_FLAG_FOLIAGE))) { return 0.0; }
    return P.snow.x * cold_belt(cell_middle().xz);
}

// How wet rain makes it: what faces up.
fn rainfall() -> f32 {
    if (seen.n.y <= 0.5 || seen.coarse) { return 0.0; }
    return smoothstep(0.0, 0.4, P.lights_f.w) * (1.0 - smoothstep(2.0, 4.0, seen.pixel));
}

// Whether snow or rain comes down on a face.
fn weather_on() -> bool {
    if (has(MAT_FLAG_EMIT) || seen.submerged || (snowfall() <= 0.0 && rainfall() <= 0.0)) { return false; }
    let above = select(cell_middle() + vec3<f32>(0.0, 0.5 * seen.scale + 0.02, 0.0), seen.p + seen.n * 0.01, seen.body >= 0);
    pass_glass = false; // neither falls through a glass roof
    let open = sky_column(above) > 0.0;
    pass_glass = true;
    return open || has(MAT_FLAG_FOLIAGE);
}

// A gust passes over leaves and grass as a wave of light: they lie over and
// turn their paler sides up, each bunch of leaves a little before or after
// the next one.
fn wind_sheen(leaves: bool) -> vec3<f32> {
    let gust = gust_over(seen.p);
    var turned = (gust - 0.30) * min(0.35 + 0.65 * P.sway.y, 1.6);
    if (leaves) {
        let bunch = vec3<i32>(floor(cell_middle() / (1.5 * DM))) + L.origin.xyz / i32(1.5 * DM);
        let pick = hash3(bunch);
        let near = 1.0 - smoothstep(0.5, 2.0, seen.pixel / (1.5 * DM));
        turned += near * (0.14 + 0.5 * gust) * sin(P.gale.w * (2.6 + 3.1 * pick) + 40.0 * pick);
        return max(vec3<f32>(1.0) + turned * vec3<f32>(0.34, 0.30, 0.26), vec3<f32>(0.6));
    }
    return max(vec3<f32>(1.0) + turned * vec3<f32>(0.36, 0.30, 0.16), vec3<f32>(0.6));
}

struct Shaded {
    colour: vec3<f32>,
    sky: f32,          // skylight on it (1 = the open sky)
    ground: f32,       // Sunlight.ground
    shine: f32,        // of a polished surface: its share of a mirror's
};

fn shade(sun: vec3<f32>, max_steps: u32) -> Shaded {
    let foliage = has(MAT_FLAG_FOLIAGE);
    let terrain = is_terrain();
    let emits = has(MAT_FLAG_EMIT);
    let plain = P.misc.x == 0; // no debug view
    // (before anything else is known, so that nothing else is held in
    // registers while it looks up the column)
    let weather = weather_on();
    let s = smooth_face();
    // Temporal upscaling resolves several samples per trace pixel. Keep the
    // plank grain and notches it can reconstruct, even when the adaptive
    // scale has stepped down.
    let fp = seen.pixel * select(1.0, P.lod_f.z, has(MAT_FLAG_TIMBER));
    let raised = raise(s, fp, sun);
    // (falling water takes in light on every side)
    let ndl = select(raised.ndl, 0.16 + 0.60 * raised.ndl, falls(seen.h.mat) && sun.y > 0.0);
    var sunlit = Sunlight(1.0, -1.0);
    if (P.misc.y != 0 && ndl > 0.0) { sunlit = sun_on(s, sun, max_steps); }
    // sunlight that came through glass takes its colour
    var sun_tint = vec3<f32>(1.0);
    if (glass_near() && sunlit.lit > 0.0 && ndl > 0.0) { sun_tint = glass_sun(seen.p); }
    if (seen.submerged) { sun_tint *= sun_in_water(sun); }
    // debug view: how much of the sun gets here
    if (P.misc.x == 5) { return Shaded(sun_tint * select(0.0, sunlit.lit, ndl > 0.0), 1.0, -1.0, 0.0); }
    // Ambient occlusion: of the face (fully pre-filtered pixels skip it: it
    // is not seen), and pre-filtered: more solid around the hit than a flat
    // surface has = a crease.
    var ao = 1.0;
    // (a leaf farther off than about five metres is two pixels or less across)
    if (s.light < 0.96 && P.misc.z != 0 && any(seen.h.normal != vec3<i32>(0))) { ao = face_ao(seen.body, seen.lvl, seen.h.cell, seen.h.normal, !foliage || seen.pixel < 0.5); }
    ao = mix(ao, clamp(1.0 - (s.solid - 0.45) * 1.5, 0.4, 1.0), s.light);
    var sky_amount = 1.0;
    if (plain && (ndl <= 0.0 || sunlit.lit < 1.0)) { sky_amount = sky_on(); }

    // (sunlight through the leaves below needs the clouds too)
    let leaf_through = foliage && plain && sun.y > 0.0 && !seen.submerged;
    let clouds = select(1.0, cloud_shadow(seen.p), sunlit.lit > 0.0 || leaf_through);
    let direct = ndl * sunlit.lit * clouds;
    let up = mix(seen.n.y, s.n.y, s.light) * 0.5 + 0.5;
    let down = mix(max(-seen.n.y, 0.0), max(-s.n.y, 0.0), s.light);
    let bounce = vec3<f32>(0.25, 0.185, 0.085) * (0.24 + 0.76 * down) * day_amount();
    // (a cluster's underside stays darker than its top)
    let diffuse_up = select(up, mix(up, 0.6, 0.25), foliage);
    // Under cover a low light goes round corners with what daylight there
    // is: through leaves and off the ground, or off bare rock. Where none
    // gets in, only a trace is left.
    let canopy = select(vec3<f32>(0.076, 0.083, 0.116), vec3<f32>(0.096, 0.080, 0.069), has(MAT_FLAG_STONE)) * (0.6 + 0.4 * day_amount())
        * mix(0.2, 1.0, smoothstep(0.0, 0.42, sky_amount));
    let ambient = mix(canopy, sky_fill(diffuse_up) + bounce, sky_amount) * ao;
    var light = sun_light() * sun_tint * direct + ambient * raised.sky * 1.1;
    // Sunlight through the leaves: a crown lit from behind glows in its own
    // deepened colour, most near its sunlit side and when looking towards
    // the sun (added once the colour is known).
    var through = vec3<f32>(0.0);
    if (leaf_through) {
        let fwd = pow(max(dot(seen.dir, sun), 0.0), 2.0);
        let passed = leaf_sun(seen.p);
        // (the creases between the leaf clusters stay darker, so a glowing
        // crown keeps its shape)
        through = sun_light() * passed * (LEAF_GLOW_ALL + LEAF_GLOW_FWD * fwd) * (1.0 - 0.6 * direct) * ao * ao * clouds;
    }
    // light from glowing cells nearby (not on the glowing cells themselves)
    if (!emits && P.lights.w > 0 && !seen.coarse) {
        let gn = select(seen.n, s.n, s.light > 0.5);
        light += glow_light(seen.p, gn, seen.p + seen.n * 0.01 + gn * (s.light * min(seen.pixel, 4.0)), seen.px, max_steps, 0.03 * dot(light, vec3<f32>(0.2126, 0.7152, 0.0722)));
    }

    // surface colour last: it is not needed by the shadow and AO walks above,
    // so it holds no registers through them
    let look = face_look(s, raised.column, fp);
    var albedo = look.albedo;
    if (seen.body < 0 && !seen.submerged && P.sway.y > 0.0 && (foliage || seen.h.mat == MAT_GRASS)) { albedo *= wind_sheen(foliage); }
    var emission = look.emission;
    var gloss = look.gloss;
    if (seen.body < 0 && !seen.submerged) {
        // Moisture darkens a thin irregular rim at the waterline. Read the
        // actual neighbouring water so pools dug by the player behave the
        // same as generated shores.
        if (terrain && !seen.coarse && seen.wide < 1.1 && land_mat(seen.lvl, seen.h.cell + seen.h.normal - vec3<i32>(0, i32(DM), 0)) == MAT_WATER) {
            let wet = 1.0 - smoothstep(0.5, 1.1, seen.wide);
            albedo *= 1.0 - 0.32 * wet;
            let sheen = pow(1.0 - clamp(dot(seen.n, -seen.dir), 0.0, 1.0), 3.0);
            emission += vec3<f32>(0.046, 0.085, 0.102) * wet * sky_amount * sheen;
        }
    }
    if (weather) {
        let snow = snowfall();
        if (snow > 0.0) {
            let cell = cell_middle();
            let drift = 0.72 * look_noise(cell, 4.5 * DM, seen.pixel) + 0.28 * look_flecks(cell, 0.4 * DM, seen.pixel);
            let coat = smoothstep(drift * 0.76, drift * 0.76 + 0.24, snow) * select(1.0, 0.21 * step(0.0, seen.n.y) + 0.76 * max(seen.n.y, 0.0), foliage);
            albedo = mix(albedo, vec3<f32>(0.76, 0.84, 0.94) * (0.83 + 0.28 * drift), coat);
            gloss *= 1.0 - coat;
            through *= 1.0 - 0.7 * coat;
        }
        let wet = rainfall();
        if (wet > 0.0) {
            albedo *= 1.0 - 0.35 * wet;
            let fres = 0.03 + 0.5 * pow(1.0 - max(dot(-seen.dir, seen.n), 0.0), 5.0);
            emission += sky_base(reflect(seen.dir, seen.n)) * fres * wet * 0.6 * sky_amount;
        }
    }
    // the colour alone, its brightest channel at 1
    let hue = albedo / max(max(albedo.r, max(albedo.g, albedo.b)), 0.02);
    // Light that bounced about inside a crown took on the leaves' colour on
    // the way: a shaded leaf is deep red or deep green, not grey.
    if (foliage) { light += ambient * (hue - vec3<f32>(0.5)) * 0.35 * (1.0 - 0.5 * sky_amount); }
    glow_span *= dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    // (twice through leaf: the colour deepens, the brightest channel stays)
    var col = albedo * light + emission + albedo * hue * through;
    if (emits) {
        // a glowing cell shows its own light, a little of the light on it (a
        // recipe's own emission, if it gives one, in place of the catalog's)
        col = albedo * light * 0.3 + select(palette[256u + seen.h.mat].rgb, emission, dot(emission, emission) > 0.0);
    }
    // debug view: surface colour only (what the recipes give)
    if (P.misc.x == 4) { col = albedo + emission; }
    return Shaded(col, sky_amount, sunlit.ground, clamp(gloss, 0.0, 1.0) * (1.0 - smoothstep(1.5, 5.0, seen.wide)));
}

// A cube of a water surface, as the wind, the currents and what falls in
// ruffle it.
struct Ruffle {
    middle: vec2<f32>, // its middle; from afar, where the cubes run into one
    blend: f32,        // another (0..1), the point looked at
    stream: vec2<i32>, // the cube of the stream that is there now,
    foam: f32,         // how white that is
    rapid: f32,        // and how fast it runs (0..1)
    agitation: f32,
    gust: f32,
    pick: f32,         // a random number of that cube
    n: vec3<f32>,      // the way the surface looks, upwards
};

// The one in column `cell` of the surface at `at`, `dist` from the eye.
fn ruffle_at(cell: vec2<i32>, at: vec2<f32>, dist: f32) -> Ruffle {
    let time = P.sun_dir.w;
    var w: Ruffle;
    w.blend = cells_blend(dist);
    let flow = current_at(cell);
    // (from afar no single cell is seen to run)
    let near = hash3(vec3<i32>(cell.x, 23, cell.y)) >= w.blend;
    w.stream = running(cell, select(vec2<f32>(0.0), flow.xy, near), time);
    w.foam = flow.z;
    w.rapid = smoothstep(60.0, 200.0, length(flow.xy));
    // Sample waves at the centre of each top face.
    w.middle = mix(vec2<f32>(cell) + vec2<f32>(0.5), at, w.blend);
    let slope = ripple_slope(w.middle);
    w.agitation = smoothstep(0.012, 0.095, length(slope));
    let rs = slope * (4.5 / (1.0 + length(slope) * 10.0));
    w.gust = gust_at(w.middle, time);
    w.n = normalize(lake_normal(w.middle / DM, time, dist / DM, w.gust) + vec3<f32>(-rs.x, 0.0, -rs.y));
    w.pick = hash3(vec3<i32>(w.stream.x, 3, w.stream.y));
    let a = w.pick * 6.2831 + time * (1.2 + 0.8 * w.pick);
    w.n = normalize(w.n + vec3<f32>(cos(a), 0.0, sin(a)) * ((0.010 + 0.030 * w.gust + 0.042 * w.agitation + 0.06 * w.rapid) * (1.0 - w.blend)));
    return w;
}

// Whether a cube of the surface is froth: in flecks that go along with the
// water and close up where it falls in or runs fast. `y`: a cell of the
// water under it.
fn is_froth(w: Ruffle, cell: vec2<i32>, y: i32, dist: f32) -> bool {
    var white = max(max(w.foam, 0.55 * w.rapid), 0.5 * w.agitation);
    // it laps at the bank: a broken line of froth that comes and goes
    if (dist < 300.0 * DM) {
        let along = w.middle / DM;
        let lap = 0.5 + 0.5 * sin(P.sun_dir.w * 0.9 + 0.9 * sin(along.x * 0.31) + 1.1 * sin(along.y * 0.27) + 0.12 * (along.x + along.y));
        white = max(white, bank_at(vec3<i32>(cell.x, y, cell.y)) * (0.3 + 0.7 * lap));
    }
    if (white <= 0.0) { return false; }
    let fleck = hash3(vec3<i32>(w.stream.x >> 3u, 31, w.stream.y >> 3u));
    let lump = hash3(vec3<i32>(w.stream.x >> 1u, 37, w.stream.y >> 1u));
    return 0.45 * fleck + 0.35 * lump + 0.2 * w.pick < 0.85 * white;
}

fn froth_tone(w: Ruffle) -> vec3<f32> {
    return mix(vec3<f32>(0.80, 0.86, 0.88), vec3<f32>(0.70, 0.62, 0.50), P.cloud_frame.w) * (0.72 + 0.28 * w.pick);
}

// What is left of the colour behind `depth` (10 cm units) of water lit by
// `light`: red goes first and then green, which leaves blue pools, and the
// bank's colour stays through a few centimetres.
fn water_before(behind: vec3<f32>, depth: f32, light: vec3<f32>) -> vec3<f32> {
    let absorb = exp(-depth * vec3<f32>(0.095, 0.033, 0.019));
    let ext = 1.0 - exp(-depth * 0.057);
    let deep = vec3<f32>(0.002, 0.080, 0.185);
    let shallow = vec3<f32>(0.026, 0.54, 0.62);
    let scatter = mix(shallow, deep, smoothstep(3.0, 26.0, depth));
    let clear = behind * absorb * (1.0 - ext * 0.56) + scatter * ext * light;
    let silt = P.cloud_frame.w;
    if (silt <= 0.0) { return clear; }
    // water full of earth is brown, and nothing shows through half a metre
    // of it
    let thick = 1.0 - exp(-depth * 0.5);
    let muddy = behind * exp(-depth * vec3<f32>(0.30, 0.42, 0.62)) + vec3<f32>(0.205, 0.135, 0.072) * thick * light;
    return mix(clear, muddy, silt);
}

// The light in water that sees the sky (`sky`) and the sun (`sun`), 0..1:
// skylight in shade is much cooler than light scattered in a sunbeam.
fn water_skylight(sky: f32) -> vec3<f32> {
    return sky * vec3<f32>(0.14, 0.19, 0.33) * (0.14 + 0.86 * day_amount());
}

fn water_sunlight(sun: f32) -> vec3<f32> {
    return sun * day_amount() * vec3<f32>(1.56, 1.68, 1.86);
}

// The surface of the water the eye is in, where a ray goes out through it.
struct Ceiling {
    spot: vec3<f32>,  // the middle of the cube it meets
    look: vec3<f32>,  // the way there from the eye
    n: vec3<f32>,     // the cube's normal, towards the eye
    top: bool,        // not the side of a body of water
    mirrored: f32,    // how much of what it shows is a mirror image
    froth: vec4<f32>, // its colour in white light, and how much that hides
};

// It at `at`, `dist` along `dir`. Each cube is one flat mirror from this side
// too: overhead it is clear, and at a slant no light comes in from the air.
fn ceiling_at(at: vec3<f32>, dir: vec3<f32>, dist: f32) -> Ceiling {
    var r: Ceiling;
    r.n = water_face(at, dir);
    r.look = dir;
    r.spot = at;
    r.top = r.n.y != 0.0;
    if (r.top) {
        let cell = vec2<i32>(floor(at.xz + dir.xz * 1e-4));
        let ruffle = ruffle_at(cell, at.xz, dist);
        r.n = ruffle.n * r.n.y;
        r.spot = vec3<f32>(ruffle.middle.x, at.y, ruffle.middle.y);
        r.look = normalize(r.spot - P.cam_pos.xyz);
        if (is_froth(ruffle, cell, i32(floor(at.y - 0.5)), dist)) { r.froth = vec4<f32>(froth_tone(ruffle), 0.75); }
    }
    let c = clamp(-dot(r.look, r.n), 0.0, 1.0);
    // the cosine light comes in from the air at
    let bent = 1.0 - 1.7689 * (1.0 - c * c);
    r.mirrored = 1.0;
    if (bent > 0.0) { r.mirrored = 0.02 + 0.98 * pow(1.0 - sqrt(bent), 5.0); }
    return r;
}

struct Water {
    colour: vec3<f32>,
    mirrored: vec3<f32>, // the reflected ray left to the reflection pass,
    weight: f32,         // and how much of it shows
    sky: f32,            // skylight on the surface
};

// Skylight in the water of a pixel, whose surface is `t` away.
fn water_sky(px: vec2<u32>, t: f32, p: vec3<f32>) -> f32 {
    if (P.misc.y == 0) { return 1.0; }
    let near = probed_sky(px, t);
    var sky = near.x;
    if (near.y < 0.10 && day_window(p)) { sky = mix(select(1.0, 0.0, day_covered(p)), near.x, smoothstep(0.015, 0.10, near.y)); }
    if (sky >= 0.98) { return sky; }
    // Diffuse light reaches the water column from adjacent surface patches
    // too. Keep a solid roof dark and reject distant banks.
    let stride = u32(P.cam_right.w);
    let dims = (P.resolution.xy + stride - 1u) / stride;
    let centre = vec2<i32>(px / stride);
    var incoming = 0.0;
    for (var i = 0; i < 9; i++) {
        let q = clamp(centre + vec2<i32>(i % 3 - 1, i / 3 - 1), vec2<i32>(0), vec2<i32>(dims) - 1);
        let probe = sky_samples[u32(q.x) + u32(q.y) * dims.x];
        let delta = abs(probe.x - t) / max(DM * 4.0, t * 0.12);
        incoming += probe.y / (1.0 + delta * delta);
    }
    return max(sky, sqrt(incoming / 9.0) * 0.88);
}

// Water in front of what a pixel sees (`behind`): a clear turquoise body
// (absorption and in-scatter along the submerged segment), a surface of cubes
// that each mirror what is round them and flash in the sun, ruffled by gusts,
// and cubes of froth where it runs fast and along the bank. (The water the eye
// is in is laid over the picture last: dive.wgsl.)
fn water_over(behind: vec3<f32>, sun: vec3<f32>) -> Water {
    let o = P.cam_pos.xyz;
    let dir = seen.dir;
    let front = seen.h.water_t;
    let entry = o + dir * front;
    var w: Water;
    w.sky = water_sky(seen.px, front, o + dir * (front - 0.02));
    var t_end = select(front + 400.0 * DM, seen.h.t, seen.h.hit);
    if (seen.h.water_x >= 0.0) { t_end = min(t_end, seen.h.water_x); }
    let depth = max(t_end - front, 0.0) / DM;
    // Integrate light into the water where the surface sees the sun.
    // Use the same canopy depth as the shafts above the water.
    var sun_access = 1.0;
    var column_light = 1.0;
    if (P.misc.y != 0) {
        let across = SM.maps[SM.shown.y].u.xyz * sun_texel(0);
        sun_access = (2.0 * sun_open_smooth(entry) + sun_open_smooth(entry + across) + sun_open_smooth(entry - across)) * 0.25;
        // Trace light through the first two metres. Nearby receivers
        // matter most. Stagger the taps to break up shadow-map bands.
        let path = dir * min(depth, 20.0) * DM;
        let seed = hash3(vec3<i32>(floor(entry)));
        column_light = 0.0;
        for (var i = 0; i < 6; i++) {
            let t = (f32(i) + seed) / 6.0;
            let point = entry + path * (t * t);
            column_light += sun_open(point + across * (fract(t * 4.5) - 0.5), fract(seed * 7.0 + 0.618034 * f32(i)));
        }
        column_light /= 6.0;
    }
    sun_access *= w.sky * day_amount();
    let skylight = water_skylight(w.sky);
    var col = water_before(behind, depth, skylight + water_sunlight(column_light * w.sky));
    let sn = water_face(entry, dir);
    if (sn.y >= 0.0) {
        let side = sn.y == 0.0;
        let cell = vec2<i32>(floor(entry.xz - sn.xz * 0.5 + dir.xz * 1e-4));
        let ruffle = ruffle_at(cell, entry.xz, front);
        // Each cube of the surface is one flat mirror: it is seen, and
        // mirrors, as its middle does. The side of a jet has its geometric
        // voxel normal.
        var wn = ruffle.n;
        var look = normalize(vec3<f32>(ruffle.middle.x, entry.y, ruffle.middle.y) - o);
        if (side) {
            wn = sn;
            look = dir;
        }
        let cosi = clamp(-dot(look, wn), 0.0, 1.0);
        let fres = 0.032 + 0.968 * pow(1.0 - cosi, 3.8);
        var rd = reflect(look, wn);
        // steep facets would mirror the ground colour below the horizon
        rd = normalize(vec3<f32>(rd.x, max(rd.y, 0.03), rd.z));
        // Preserve the ray even looking straight down: the second
        // pass uses it to refract the bed under moving wave facets.
        w.mirrored = rd;
        w.weight = fres * w.sky;
        // Broad reflected light and small animated glints under the canopy.
        let hv = normalize(sun - look);
        let alignment = clamp(dot(wn, hv), 0.0, 1.0);
        // Individual sun-facing squares flash to ivory. Integrate
        // their highlights into a broad streak below pixel size.
        let flash = smoothstep(0.988 + ruffle.pick * 0.006, 0.996, alignment);
        let glint = mix(flash * (5.0 + 9.0 * ruffle.pick), 3.2 * pow(alignment, 105.0), ruffle.blend);
        let spec = (glint + pow(alignment, 30.0) * 0.72) * sun_access;
        col = col * (1.0 - fres) + vec3<f32>(1.0, 0.90, 0.69) * spec;
        if (side) {
            // a wall of water: its body seen side-on, in the light there is
            let ls = (0.55 + 0.45 * max(dot(wn, sun), 0.0)) * max(sun.y, 0.0) * sun_access;
            col = mix(col, mix(vec3<f32>(0.10, 0.48, 0.44), vec3<f32>(0.26, 0.18, 0.10), P.cloud_frame.w) * (skylight * 1.6 + vec3<f32>(ls)), 0.7);
            w.weight *= 0.3;
        } else if (is_froth(ruffle, cell, i32(floor(entry.y - 0.5)), front)) {
            col = froth_tone(ruffle) * (skylight * vec3<f32>(2.3, 2.1, 1.75) + 0.85 * sun_light() * max(sun.y, 0.0) * sun_access);
            w.weight *= 0.12;
        }
    }
    w.colour = col;
    return w;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = P.resolution.xy;
    if (gid.x >= res.x || gid.y >= res.y) { return; }
    let gi = (gid.y * res.x + gid.x) * 2u;
    let g1 = hits[gi + 1u];
    if (g1.z == HIT_DONE) { return; }
    pass_glass = true;
    let mode = P.misc.x;
    let dir = view_direction(gid.xy, P.jitter.xy);
    let o = P.cam_pos.xyz;
    let sun = normalize(P.sun_dir.xyz);
    face_of(gid.xy, bitcast<vec4<f32>>(hits[gi]), g1, dir);
    let h = seen.h;

    var col = vec3<f32>(0.0);
    var sky_amount = 1.0;
    var ground = -1.0;
    let solid_t = select(INF, h.t, h.hit);
    // (what lies past the surface over the eye, where it only mirrors, is not
    // seen: dive.wgsl)
    let hidden = starts_in_water(h) && h.water_x >= 0.0 && h.water_x < solid_t && ceiling_at(o + dir * h.water_x, dir, h.water_x).mirrored == 1.0;
    if (hidden) {
        col = vec3<f32>(0.0);
    } else if (!h.hit) {
        col = sky(o, dir);
    } else if (mode == 2) {
        col = seen.n * 0.5 + vec3<f32>(0.5);
    } else if (mode == 3) {
        col = vec3<f32>(fract(h.t / 100.0));
    } else {
        let s = shade(sun, u32(P.grid_dims.w));
        col = s.colour;
        sky_amount = s.sky;
        ground = s.ground;
        // a polished surface: the finish pass adds its mirror image
        if (HAS_POLISH && mode == 0 && !seen.submerged && is_polished(h.mat)) {
            hits[gi + 1u].z = g1.z | (u32(round(s.shine * 7.0)) << 29u);
        }
    }
    if (h.hit) { col = mark_edit(col, h.cell, h.normal, seen.n, seen.p, seen.local, seen.body, seen.lvl); }

    var scene_t = solid_t;
    var mirrored = vec3<f32>(0.0);
    var weight = 0.0;
    // where the ray's way through the air begins
    var air_t = 0.0;
    if (starts_in_water(h)) {
        air_t = select(solid_t, h.water_x, h.water_x >= 0.0);
    } else if (mode == 0 && h.water_t >= 0.0 && h.water_t < solid_t) {
        scene_t = h.water_t;
        let w = water_over(col, sun);
        col = w.colour;
        sky_amount = w.sky;
        mirrored = w.mirrored;
        weight = w.weight;
    }

    // The visible surface ends the air path, including water in front of
    // a distant bank. The sky and clouds already include their own haze.
    if (mode == 0 && scene_t < INF) {
        let metres = max(scene_t - air_t, 0.0) * 0.1 / DM;
        let mid_height = (o.y + 0.5 * dir.y * (air_t + scene_t)) * 0.1 / DM;
        let scatter = air_scatter(metres, mid_height) * sky_amount;
        col = mix(col, air_colour(dir), scatter);
        weight *= 1.0 - dot(scatter, vec3<f32>(0.2126, 0.7152, 0.0722));
    }

    // (alpha, for taa.wgsl: 1..2 = the spread of the light's random samples)
    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(col, 1.0 + clamp(glow_span * 0.25, 0.0, 1.0)));
    // z: reflection weight (8 bits) * 4 + rd.x + 1, w: rd.z (rd.y > 0 follows)
    var rz = 0.0;
    let q = round(clamp(weight, 0.0, 1.0) * 255.0);
    if (q > 0.0) { rz = q * 4.0 + clamp(mirrored.x, -1.0, 1.0) + 1.0; }
    if (ground >= 0.0 && scene_t == solid_t) { rz = -1.0 - ground; }
    // ... or, below -16, how far a tree went in the wind since the last
    // frame: 7 bits a way, 32nds of a cell (taa.wgsl)
    if (any(seen_sway != vec3<f32>(0.0)) && scene_t == solid_t) {
        let swing = vec3<i32>(round(clamp(cell_swing(seen.lvl, h.cell, vec4<f32>(seen_sway, seen_give)) * 32.0 + 64.0, vec3<f32>(0.0), vec3<f32>(127.0))));
        rz = -16.0 - f32(swing.x | (swing.y << 7u) | (swing.z << 14u));
    }
    // Pixels without deferred reflections share their sky fill with surface effects.
    textureStore(depth_out, vec2<i32>(gid.xy), vec4<f32>(scene_t, solid_t, rz, select(sky_amount, mirrored.z, rz > 0.0)));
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
// Light shafts: every view ray is walked through the air in a few jittered
// steps, and the sun maps (sun.wgsl) say whether each point sees the sun. The
// lit stretches scatter warm light towards the eye, the shadowed ones (under
// trunks and leaves) do not. TAA averages the jitter over frames.
const SHAFT_STEPS: i32 = 12;
const SHAFT_RANGE_M: f32 = 56.0;  // shafts end here
const SHADE_AIR_M: f32 = 4.0;     // damp air drifts this far out of the shade
const HAZE_PER_M: f32 = 0.05;     // what a metre of air in full shade scatters

// Henyey-Greenstein phase function.
fn phase_hg(c: f32, g: f32) -> f32 {
    let k = 1.0 + g * g - 2.0 * g * c;
    return (1.0 - g * g) / (12.566371 * k * sqrt(k));
}

// Light shafts along the view ray up to `t_end` (cells): sunlight that the
// air scatters towards the eye. Damp, dusty air hangs where trees and walls
// keep the sun off, so its density at a point is the share of shade around
// it. A gap in a wood shows as a beam. Open land and the air over the
// crowns have none, and the distance stays clear with the sun ahead.
fn light_shafts(px: vec2<i32>, o: vec3<f32>, dir: vec3<f32>, t_end: f32) -> vec3<f32> {
    let cells = 10.0 * DM; // a metre
    let sun = P.sun_dir.xyz;
    let scatter = sun_light() * vec3<f32>(1.0, 0.80, 0.42) * phase_hg(dot(dir, sun), 0.6);
    // looking away from the sun the shafts are too faint to see
    let reach = smoothstep(0.02, 0.05, phase_hg(dot(dir, sun), 0.6));
    if (reach <= 0.0) { return vec3<f32>(0.0); }
    // interleaved gradient noise, moved on every frame (TAA averages it)
    let pf = vec2<f32>(px) + vec2<f32>(f32(P.resolution.z % 64u) * 5.588238);
    let jit = fract(52.982918 * fract(dot(pf, vec2<f32>(0.06711056, 0.00583715))));
    let stained = glass_near();
    var depth = 0.0; // of the haze up to the sample
    var lit = vec3<f32>(0.0);
    for (var i = 0; i < SHAFT_STEPS; i++) {
        // closer together near the eye, where the shafts are largest on screen
        let x = (f32(i) + jit) / f32(SHAFT_STEPS);
        let p = o + dir * (t_end * x * x);
        let metres = 2.0 * x * t_end / (f32(SHAFT_STEPS) * cells);
        // two opposite points beside the sample, turning from step to step
        let turn = 6.2831853 * fract(jit + 0.618034 * f32(i));
        let side = vec3<f32>(cos(turn), 0.0, sin(turn)) * (SHADE_AIR_M * cells * sqrt(fract(jit + 0.754878 * f32(i))));
        let pick = fract(jit * 7.0 + 0.381966 * f32(i));
        let shade = 1.0 - 0.5 * (sun_open(p + side, pick) + sun_open(p - side, pick));
        let haze = shade * HAZE_PER_M * metres;
        depth += haze;
        let open = sun_open(p, pick) * haze * exp(-depth);
        if (stained && open > 0.0) {
            lit += open * air_tint(p, pick);
        } else {
            lit += open;
        }
    }
    return scatter * lit * reach * cloud_shadow(o + dir * (0.5 * t_end));
}

// Pair opposite samples so the two slopes of a plane cancel. A concave
// pair occludes the receiver. A nearby lit face returns diffuse colour.
// Distances are in decimetres, with a small bias for the voxel staircase.
fn forest_light(px: vec2<i32>, depth: f32, colour: vec3<f32>) -> vec3<f32> {
    let metres = depth * 0.1 / DM;
    let pixel = 2.0 * P.cam_pos.w * depth / f32(P.resolution.y);
    let limit = vec2<i32>(P.resolution.xy) - 1;
    let reach = clamp(5.0 * DM / pixel, 3.0, 32.0);
    var occlusion = 0.0;
    var bounced = vec3<f32>(0.0);
    var axis = vec2<f32>(0.924, 0.383);
    for (var i = 0; i < 5; i++) {
        let radius = 1.5 + reach * (0.08 + 0.055 * f32(i * i));
        let step_px = vec2<i32>(round(axis * radius));
        let span = length(vec2<f32>(step_px)) * pixel;
        var horizon = 0.0;
        for (var j = -1; j <= 1; j += 2) {
            let q = clamp(px + j * step_px, vec2<i32>(0), limit);
            let z = textureLoad(z_in, q, 0).x;
            let dz = depth - z;
            let falloff = 1.0 - smoothstep(3.0 * DM, 12.0 * DM, abs(dz));
            let cosine = (dz - 0.38) * inverseSqrt(span * span + dz * dz);
            horizon += cosine * falloff;
            let source = min(textureLoad(scene_in, q, 0).rgb, vec3<f32>(2.5));
            bounced += source * max(cosine, 0.0) * falloff;
        }
        occlusion += max(horizon, 0.0);
        axis = vec2<f32>(0.309 * axis.x - 0.951 * axis.y, 0.951 * axis.x + 0.309 * axis.y);
    }
    let contact = exp(-0.145 * occlusion);
    let indirect = bounced * 0.085 * sqrt(max(colour, vec3<f32>(0.0)));
    return mix(colour * contact + indirect, colour, smoothstep(14.0, 32.0, metres));
}

// The pixel of each square of 2x2 that works something out for all four this
// frame: each in its turn.
fn lending_turn() -> vec2<u32> {
    return vec2<u32>(P.resolution.z & 1u, ((P.resolution.z >> 1u) ^ P.resolution.z) & 1u);
}

// The light shafts change little from pixel to pixel: one of each square
// works them out, and how far it followed them, in a pass of its own.
@group(0) @binding(45) var half_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(46) var half_in: texture_2d<f32>;

fn shafts_reach(depth: f32) -> f32 {
    return min(depth, SHAFT_RANGE_M * 10.0 * DM);
}

@compute @workgroup_size(8, 8, 1)
fn shafts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let at = min(gid.xy * 2u + lending_turn(), P.resolution.xy - 1u);
    if (any(gid.xy * 2u >= P.resolution.xy)) { return; }
    let away = shafts_reach(textureLoad(depth_in, vec2<i32>(at), 0).x);
    var light = vec3<f32>(0.0);
    // (none with the eye under water)
    if (fine_mat(vec3<i32>(floor(P.cam_pos.xyz))) != MAT_WATER) {
        light = light_shafts(vec2<i32>(at), P.cam_pos.xyz, view_direction(at, P.jitter.xy), away);
    }
    textureStore(half_out, vec2<i32>(gid.xy), vec4<f32>(light, away));
}

// The shafts before what pixel `px` sees at `depth`: of the squares round it,
// those that looked about as far.
fn shafts_before(px: vec2<i32>, depth: f32) -> vec3<f32> {
    let away = shafts_reach(depth);
    let last = (vec2<i32>(P.resolution.xy) + 1) / 2 - 1;
    var sum = vec4<f32>(0.0);
    for (var i = 0; i < 5; i++) {
        let off = vec2<i32>(select(0, 2 * i - 3, i == 1 || i == 2), select(0, 2 * i - 7, i > 2));
        let one = textureLoad(half_in, clamp(px / 2 + off, vec2<i32>(0), last), 0);
        sum += vec4<f32>(one.rgb, 1.0) * max(1.0 - 8.0 * abs(one.w - away) / away, 1e-3);
    }
    return sum.rgb / sum.w;
}

// Is what a pixel sees over the height `y`? A mirrored ray only climbs: the
// water it left, which it passes close over at a slant, is nothing it meets.
fn sees_over(px: vec2<i32>, y: f32) -> bool {
    let far = textureLoad(z_in, px, 0).x;
    return P.cam_pos.y + view_direction(vec2<u32>(px), P.jitter.xy).y * far > y;
}

@compute @workgroup_size(8, 8, 1)
fn reflect_ssr(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= P.resolution.xy)) { return; }
    let px = vec2<i32>(gid.xy);
    let dir = view_direction(gid.xy, P.jitter.xy);
    let dd = textureLoad(depth_in, px, 0);
    var haze = vec3<f32>(0.0);
    if (P.jitter.w > 0.5) { haze = shafts_before(px, dd.x); }
    let tanf = P.cam_pos.w;
    let qw = floor(dd.z / 4.0);
    if (qw < 1.0) {
        let contact = P.misc.z != 0 && dd.x == dd.y && dd.x < 320.0 * DM;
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
    // (from the middle of the cube, as water_over took the ray)
    let at = P.cam_pos.xyz + dir * dd.x;
    let middle = floor(at.xz + dir.xz * 1e-4) + 0.5;
    let p0 = vec3<f32>(mix(middle, at.xz, cells_blend(dd.x)), at.y).xzy;
    let res = P.resolution.xy;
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
        let thick = max(t - t_prev, 2.0 * DM) * 1.5;
        if (s.z > sd + 0.05 * DM && s.z < sd + thick && sees_over(vec2<i32>(s.xy + vec2<f32>(0.5)), p0.y + 0.1)) {
            // refine between the last point in front and this one
            var a = t_prev;
            var b = t;
            for (var j = 0; j < 4; j++) {
                let m = 0.5 * (a + b);
                let sm = ssr_pixel(p0 + rd * m);
                let dm2 = textureLoad(z_in, vec2<i32>(sm.xy + vec2<f32>(0.5)), 0).x;
                if (sm.z > dm2) { b = m; } else { a = m; }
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
        if (last.x >= 0.0 && !sees_over(vec2<i32>(last + vec2<f32>(0.5)), p0.y + 0.1)) {
            // (still over the water: at the border where the ray is heading)
            let ahead = ssr_pixel(P.cam_pos.xyz + rd * 1e5);
            last = select(vec2<f32>(-1.0), clamp(ahead.xy, vec2<f32>(0.0), rf - vec2<f32>(1.0)), ahead.z > 0.0);
        }
        if (last.x >= 0.0) {
            let lp = vec2<i32>(last + vec2<f32>(0.5));
            let ld = textureLoad(z_in, lp, 0).x;
            if (ld < 1e29) {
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
        let depth = min((dd.y - dd.x) * -dir.y, 15.0 * DM);
        let through = ssr_pixel(p0 + below * (depth / max(-below.y, 0.1)));
        let delta = through.xy - vec2<f32>(px);
        let q = px + vec2<i32>(round(delta * min(0.40, 0.04 * rf.y / max(length(delta), 0.01))));
        if (all(q >= vec2<i32>(0)) && all(q < vec2<i32>(res))) {
            let other = textureLoad(depth_in, q, 0);
            if (other.y > other.x && other.y < INF) {
                let confidence = 1.0 - smoothstep(1.0, 9.0, abs(dd.y - other.y) / DM);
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
    var w = course(rays[2u * i].xyz, rays[2u * i + 1u].xyz, -1, 0, u32(P.grid_dims.w));
    w.water = WATER_NOTED;
    let h = trace_levels(w).h;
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
