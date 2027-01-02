// The sun's light on the land (papinvox_render::sun): which points it
// reaches, read off maps of the land as the sun sees it.
//
// A map holds, for every texel of a lattice square to the sun's rays, how far
// up the ray the first thing in its way lies. It has several cascades round
// the eye, each twice as wide as the one before and with texels twice as
// large. A lattice is fixed to the world and wraps round (texel k is stored
// at k mod N), so an eye that moves only has the strips that come into view
// traced.
//
// The sun turns all day. Each map is of one moment: while the day goes on
// the next one is traced a few tiles a frame, and the light on the land goes
// over from one whole map to the next bit by bit. So nothing ever jumps, a
// shadow's edge is as soft as the way it goes between two maps, and a frame
// costs the same whatever the sun does.

struct SunMap {
    s: vec4<f32>,      // towards the sun
    u: vec4<f32>,      // the lattice's axes
    v: vec4<f32>,
    anchor: vec4<f32>, // the point it is measured from (grid-local cells)
    corners: array<vec4<i32>, 7>, // of each cascade's window, texels
};
struct Suns {
    maps: array<SunMap, 3>,
    // the light goes over from the first of them to the second; tiles to trace
    shown: vec4<i32>,
    blend: vec4<f32>, // x: how far it has gone, 0..1
};
@group(0) @binding(24) var<uniform> SM: Suns;
// a layer for each cascade of each map
@group(0) @binding(23) var sun_map: texture_2d_array<f32>;
@group(0) @binding(22) var sun_map_out: texture_storage_2d_array<r32float, write>;
// Glass on the way to the sun, in the first cascade's texels: x = height of
// the first pane (-INF: none), y = what the light keeps of its colour (8 bits
// a channel).
@group(0) @binding(35) var sun_glass: texture_2d_array<f32>;
@group(0) @binding(37) var sun_glass_out: texture_storage_2d_array<rg32float, write>;
// what to trace: a tile's place in its lattice (tiles), its cascade and map
@group(0) @binding(41) var<storage, read> sun_tiles: array<vec4<i32>>;

const SUN_N: i32 = 1024;         // texels across a cascade (sun.rs MAP_N)
const SUN_CASCADES: i32 = 7;     // sun.rs CASCADES
const SUN_SPAN_M: f32 = 72.0;    // metres across the first one (sun.rs SPAN_M)
const SUN_TILE: i32 = 8;         // sun.rs TILE
const SUN_TILE_ROW: u32 = 1024u; // workgroups along x (sun.rs TILE_ROW)
const SUN_UP_M: f32 = 3000.0;    // its rays start this far up-sun of the eye
// Texels a lookup keeps from a window's edge: windows move by whole tiles.
const SUN_BORDER: f32 = 10.0;

fn sun_texel(c: i32) -> f32 {
    return SUN_SPAN_M * 10.0 * DM / f32(SUN_N) * f32(1u << u32(c));
}

fn sun_at_texel(m: i32, c: i32, k: vec2<i32>) -> f32 {
    return textureLoad(sun_map, k & vec2<i32>(SUN_N - 1), m * SUN_CASCADES + c, 0).x;
}

// Point `p` in the lattice of map `m`: along its axes and towards the sun.
fn sun_place(m: i32, p: vec3<f32>) -> vec3<f32> {
    let d = p - SM.maps[m].anchor.xyz;
    return vec3<f32>(dot(d, SM.maps[m].u.xyz), dot(d, SM.maps[m].v.xyz), dot(d, SM.maps[m].s.xyz));
}

// How far out a place lies from the middle of the windows: up to 1 in the
// first cascade, to 2 in the second, to 4 in the third.
fn sun_reach(m: i32, at: vec2<f32>) -> f32 {
    let texel = sun_texel(0);
    let middle = (vec2<f32>(SM.maps[m].corners[0].xy) + 0.5 * f32(SUN_N)) * texel;
    let off = abs(at - middle);
    return max(off.x, off.y) / ((0.5 * f32(SUN_N) - SUN_BORDER) * texel);
}

// ---------------------------------------------------------------------------
// Tracing them

// The land's level whose cells suit a cascade's texels (six across one).
fn sun_level(c: i32) -> i32 {
    for (var k = P.lod_head.x - 1; k >= 0 && c > 0; k--) {
        let scale = lod_scale(k);
        if (scale > 1.0 && scale <= f32(1u << u32(c))) { return k; }
    }
    return -1;
}

@compute @workgroup_size(8, 8, 1)
fn sun_depth(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let i = group.x + group.y * SUN_TILE_ROW;
    if (i >= u32(SM.shown.z)) { return; }
    let tile = sun_tiles[i];
    let m = tile.w;
    let texel = sun_texel(tile.z);
    let k = tile.xy * SUN_TILE + vec2<i32>(local.xy);
    let s = SM.maps[m].s.xyz;
    let q = (vec2<f32>(k) + 0.5) * texel;
    let foot = SM.maps[m].anchor.xyz + SM.maps[m].u.xyz * q.x + SM.maps[m].v.xyz * q.y;
    let top = dot(P.cam_pos.xyz - SM.maps[m].anchor.xyz, s) + SUN_UP_M * 10.0 * DM;
    let o = foot + s * top;
    pass_glass = true;
    let land = trace_levels(course(o, -s, sun_level(tile.z), P.lod_head.x, 4096u));
    var height = select(-INF, top - land.h.t, land.h.hit);
    if (land.h.hit && any(land.h.normal != vec3<i32>(0))) {
        // (from the face it met: the ray's length has rounding of its own)
        let face = (vec3<f32>(land.h.cell + max(land.h.normal, vec3<i32>(0))) + lod_corner(land.k)) * lod_scale(land.k);
        let n = abs(vec3<f32>(land.h.normal));
        height = dot(face - foot, n) / dot(s, n);
    }
    let at = k & vec2<i32>(SUN_N - 1);
    textureStore(sun_map_out, at, m * SUN_CASCADES + tile.z, vec4<f32>(height, 0.0, 0.0, 0.0));
    if (HAS_GLASS && tile.z == 0) {
        var pane = vec2<f32>(-INF, 0.0);
        if (glass_seen != 0u) {
            let tint = glass_path(o, -s, select(INF, land.h.t, land.h.hit), 4096u);
            pane = vec2<f32>(top - tint.w, pack_tint(tint.rgb));
        }
        textureStore(sun_glass_out, at, m, vec4<f32>(pane, 0.0, 0.0));
    }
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

// ---------------------------------------------------------------------------
// The light on a face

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

// The share of the sun that far blockers leave at a place: 1 all of it.
fn far_sun(m: i32, c: i32, at: vec3<f32>) -> f32 {
    let cells = 10.0 * DM;
    let texel = sun_texel(c);
    let limit = at.z + SUN_FAR_M * cells;
    var open = 0.0;
    for (var i = 0; i < 12; i++) {
        let blocker = sun_at_texel(m, c, vec2<i32>(floor((at.xy + SUN_DISC[i] * (SUN_SOFT_M * cells)) / texel)));
        open += select(1.0, 0.0, blocker > limit);
        // the rim agrees: no edge near
        if (i == 3 && (open == 0.0 || open == 4.0)) { return open * 0.25; }
    }
    return open / 12.0;
}

// Cascade `c` on a face whose height goes down by `slope` along the lattice's
// axes. Bilinear percentage-closer filtering: each sample is compared with
// the face's plane at the centre of its texel, so slanting rays never cast a
// surface's own shadow back onto it. Level ground's plane is exact where a
// texel is no wider than a step of it. Other surfaces are stairs of cells
// round theirs, and get more slack the more steeply they slant from the sun.
//
// Where the sun shines along a wall the plane rises far up the ray within a
// texel: past the wall's end, and out of the room that it stands in. So the
// samples move away from the face, into the open, until it rises by no more
// than the samples are apart.
const SUN_APART: f32 = 1.4143;   // texels from a lookup to its farthest sample
fn cascade_sun(m: i32, c: i32, at: vec3<f32>, slope: vec2<f32>, level: bool) -> f32 {
    let texel = sun_texel(c);
    let steep = length(slope);
    let off = select(slope / max(steep, 1e-3) * (SUN_APART * texel * max(1.0 - 1.0 / max(steep, 1e-3), 0.0)), vec2<f32>(0.0), level);
    let uv = (at.xy + off) / texel - 0.5;
    let base = vec2<i32>(floor(uv));
    let frac = fract(uv);
    // (what casts the shadow is made of the cells of the cascade's level)
    let cell = f32(1u << u32(c)) - 1.0;
    let slack = 0.035 + 1.5 * cell + select(0.5 * texel * clamp(steep, 0.5, 3.0), 0.0, level && c == 0);
    // blockers past this are the far ones, while they can be told apart
    let near = c < 3;
    let far = select(INF, SUN_FAR_M * 10.0 * DM, near);
    var lit: array<f32, 4>;
    for (var i = 0u; i < 4u; i++) {
        let k = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        let down = dot((vec2<f32>(k) - frac) * texel + off, slope);
        // (what is lower than the face does not stand before it)
        let height = at.z - select(min(down, 0.0), down, level);
        let blocker = sun_at_texel(m, c, base + k);
        lit[i] = select(0.0, 1.0, height >= blocker - slack || blocker > height + far);
    }
    // Interpolating differences preserves exactly 1 on uniformly lit ground.
    // That also skips the sky-visibility lookup for an unshadowed receiver.
    let lower = lit[0] + frac.x * (lit[1] - lit[0]);
    let upper = lit[2] + frac.x * (lit[3] - lit[2]);
    let open = lower + frac.y * (upper - lower);
    if (open <= 0.0 || !near) { return open; }
    return open * far_sun(m, c, at);
}

fn map_sun(m: i32, p: vec3<f32>, n: vec3<f32>) -> f32 {
    let at = sun_place(m, p);
    let reach = sun_reach(m, at.xy);
    let c = max(i32(ceil(log2(max(reach, 1e-3)))), 0);
    if (c >= SUN_CASCADES) { return 1.0; }
    let ns = max(dot(SM.maps[m].s.xyz, n), 0.02);
    let slope = vec2<f32>(dot(SM.maps[m].u.xyz, n), dot(SM.maps[m].v.xyz, n)) / ns;
    let level = n.y == 1.0;
    let lit = cascade_sun(m, c, at, slope, level);
    // it goes over into the next cascade near its edge
    let edge = smoothstep(0.85, 1.0, reach / f32(1u << u32(c)));
    if (edge <= 0.0 || c + 1 == SUN_CASCADES) { return lit; }
    return mix(lit, cascade_sun(m, c + 1, at, slope, level), edge);
}

// What the cloths keep the sun from (papinvox_render::cloth): they move, and
// have small maps of their own, each just as large as the cloth is from there.
struct ClothShade {
    u: vec4<f32>, // the maps' axes (w: how many there are)
    v: vec4<f32>, // (w: the patches that they are made of)
    s: vec4<f32>, // towards the sun (w: those, and after them the ones in view)
    frames: array<ClothShadeFrame, 16>,
    depth: array<u32>, // how far it reaches towards the sun; 0: it is not there
};
@group(0) @binding(42) var<storage, read> cloth_shade: ClothShade;

fn cloth_sun(p: vec3<f32>) -> f32 {
    let n = u32(cloth_shade.u.w);
    if (n == 0u) { return 1.0; }
    let at = vec3<f32>(dot(p, cloth_shade.u.xyz), dot(p, cloth_shade.v.xyz), dot(p, cloth_shade.s.xyz));
    var open = 1.0;
    for (var i = 0u; i < n; i++) {
        let f = cloth_shade.frames[i];
        let q = (at.xy - f.lo.xy) / f.lo.z - 0.5;
        let size = vec2<f32>(f.size.yz);
        if (at.z > f.hi.z || any(q < vec2<f32>(0.0)) || any(q >= size - 1.0)) { continue; }
        let k = vec2<u32>(q);
        let limit = u32(max(at.z - f.lo.w + 2.2 * f.lo.z, 0.0) * CLOTH_DEPTH);
        let row = f.size.x + k.x + k.y * f.size.y;
        let over = vec4<u32>(cloth_shade.depth[row], cloth_shade.depth[row + 1u], cloth_shade.depth[row + f.size.y], cloth_shade.depth[row + f.size.y + 1u]);
        let covers = select(vec4<f32>(0.0), vec4<f32>(1.0), over > vec4<u32>(limit + 1u));
        let t = fract(q);
        open *= 1.0 - f.hi.w * mix(mix(covers.x, covers.y, t.x), mix(covers.z, covers.w, t.x), t.y);
    }
    return open;
}

// The maps hold the trees as they stand at rest, and the wind has them
// elsewhere (sway.wgsl). Where to look in the maps for what keeps the sun from
// `p` now: as far off it as the crown over it is off its place, so that its
// shadow sways on the ground as it does in the air. (A face that sways
// itself, by `seen_sway`, goes along with the branches round it.) Farther off
// a shadow moves by about a texel or less, and it costs 0.4 ms of a 1080p frame.
const SHADOW_SWAYS: f32 = 2.0;   // windows of the first cascade
fn swayed_shadow(p: vec3<f32>) -> vec3<f32> {
    if (P.gale.z <= 0.0) { return p; }
    let m = SM.shown.x;
    var at = sun_place(m, p);
    let reach = sun_reach(m, at.xy);
    if (reach > SHADOW_SWAYS) { return p; }
    let c = max(i32(ceil(log2(max(reach, 1e-3)))), 0);
    let texel = sun_texel(c);
    let clear = 6.0 * DM;
    var under = p;
    var over = sun_at_texel(m, c, vec2<i32>(floor(at.xy / texel))) - at.z;
    if (over < clear) {
        // nothing over it at rest: what the wind may have brought there
        under += seen_sway - 0.5 * place_tip(p);
        at = sun_place(m, under);
        over = sun_at_texel(m, c, vec2<i32>(floor(at.xy / texel))) - at.z;
        if (over < clear) { return p; }
    }
    let off = seen_sway - place_sway(under + SM.maps[m].s.xyz * over);
    return p + off * (1.0 - smoothstep(0.75 * SHADOW_SWAYS, SHADOW_SWAYS, reach));
}

// The share of the sun that reaches a face of normal `n` through `place`.
fn face_sun(place: vec3<f32>, n: vec3<f32>) -> f32 {
    let p = swayed_shadow(place);
    var lit = map_sun(SM.shown.x, p, n);
    if (SM.shown.x != SM.shown.y) { lit += SM.blend.x * (map_sun(SM.shown.y, p, n) - lit); }
    if (lit <= 0.0) { return lit; }
    return lit * cloth_sun(place);
}

// ---------------------------------------------------------------------------
// The light in the air, in water, in leaves and behind glass

// 1 where `p` sees the sun, 0 in shadow, by map `m`.
fn map_open(m: i32, p: vec3<f32>) -> f32 {
    let at = sun_place(m, p);
    let c = max(i32(ceil(log2(max(sun_reach(m, at.xy), 1e-3)))), 0);
    if (c >= SUN_CASCADES) { return 1.0; }
    let texel = sun_texel(c);
    let s = SM.maps[m].s.xyz;
    // (how far level ground rises across a texel)
    let slack = texel * max(length(s.xz) / max(s.y, 0.1), 1.0);
    return select(0.0, 1.0, at.z > sun_at_texel(m, c, vec2<i32>(floor(at.xy / texel))) - slack);
}

// The same by the map that `pick` (0..1) chooses: for what averages many
// points, whose picks are spread evenly.
fn sun_open(p: vec3<f32>, pick: f32) -> f32 {
    return map_open(select(SM.shown.x, SM.shown.y, pick < SM.blend.x), p);
}

fn sun_open_smooth(p: vec3<f32>) -> f32 {
    let lit = map_open(SM.shown.x, p);
    if (SM.shown.x == SM.shown.y) { return lit; }
    return lit + SM.blend.x * (map_open(SM.shown.y, p) - lit);
}

// Sunlight passing through leaves: what a metre of crown takes (1/m), and
// how bright the rest is seen from any side and, on top, towards the sun.
const LEAF_PER_M: f32 = 0.9;
const LEAF_GLOW_ALL: f32 = 0.36;
const LEAF_GLOW_FWD: f32 = 1.25;

fn map_leaf_sun(m: i32, p: vec3<f32>) -> f32 {
    let cells = 10.0 * DM;
    let at = sun_place(m, p);
    let c = max(i32(ceil(log2(max(sun_reach(m, at.xy), 1e-3)))), 0);
    if (c >= SUN_CASCADES) { return exp(-2.0 * LEAF_PER_M); }
    let texel = sun_texel(c);
    var sum = 0.0;
    // Four outer and four inner points capture broad transmission.
    for (var i = 0; i < 8; i++) {
        let k = vec2<i32>(floor((at.xy + SUN_DISC[select(i, i + 4, i >= 4)] * (SUN_SOFT_M * cells)) / texel));
        sum += exp(-LEAF_PER_M * max(sun_at_texel(m, c, k) - at.z, 0.0) / cells);
    }
    return sum / 8.0;
}

// The share of the sunlight that reaches the leaf at `p` through what is in
// front of it, averaged over the width of the sun's blur (a hill's shadow
// then ends softly across a crown).
fn leaf_sun(p: vec3<f32>) -> f32 {
    if (P.misc.y == 0) { return 1.0; }
    let lit = map_leaf_sun(SM.shown.x, p);
    if (SM.shown.x == SM.shown.y) { return lit; }
    return lit + SM.blend.x * (map_leaf_sun(SM.shown.y, p) - lit);
}

fn tint_at(m: i32, k: vec2<i32>, height: f32) -> vec3<f32> {
    let pane = textureLoad(sun_glass, k & vec2<i32>(SUN_N - 1), m, 0).xy;
    if (pane.x < height + sun_texel(0)) { return vec3<f32>(1.0); }
    return unpack_tint(pane.y);
}

// What glass leaves of the sunlight at `p`: white where none is in the way
// or the first cascade does not reach.
fn map_tint(m: i32, p: vec3<f32>) -> vec3<f32> {
    let at = sun_place(m, p);
    if (sun_reach(m, at.xy) > 1.0) { return vec3<f32>(1.0); }
    let uv = at.xy / sun_texel(0) - 0.5;
    let base = vec2<i32>(floor(uv));
    let frac = fract(uv);
    let a = mix(tint_at(m, base, at.z), tint_at(m, base + vec2<i32>(1, 0), at.z), frac.x);
    let b = mix(tint_at(m, base + vec2<i32>(0, 1), at.z), tint_at(m, base + vec2<i32>(1, 1), at.z), frac.x);
    return mix(a, b, frac.y);
}

fn glass_sun(p: vec3<f32>) -> vec3<f32> {
    let tint = map_tint(SM.shown.x, p);
    if (SM.shown.x == SM.shown.y) { return tint; }
    return mix(tint, map_tint(SM.shown.y, p), SM.blend.x);
}

// The same in the air, by the map `pick` chooses.
fn air_tint(p: vec3<f32>, pick: f32) -> vec3<f32> {
    let m = select(SM.shown.x, SM.shown.y, pick < SM.blend.x);
    let at = sun_place(m, p);
    if (sun_reach(m, at.xy) > 1.0) { return vec3<f32>(1.0); }
    return tint_at(m, vec2<i32>(floor(at.xy / sun_texel(0))), at.z);
}
