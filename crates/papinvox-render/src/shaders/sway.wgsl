// Trees in the wind (papinvox_render::sway).
//
// A whole tree leans and swings, from where it stands up to the tip of its
// crown, near by and far off, until it moves by about a pixel. The land is
// walked through as it stands at rest (trace.wgsl `trace_levels`): each group
// of bricks, 32 cells of a level, is only shown a little way off its place. So
// every cell stays a whole cube, square to the others, and a trunk bends in
// steps, as all that is round is made of steps here.
//
// How far a group goes is the product of two things. What the wind does over
// a column of groups is worked out anew for every frame (`sway_wind`). How
// much a group gives way to it grows with its way to the nearest thing that
// stands still, ground, rock or a house: next to those nothing moves, so no
// tree comes off its roots and no branch goes through a wall. That way is
// measured through the air too, group by group (`sway_across`, `sway_up`,
// `sway_along`): neighbours move a cell or two apart, in a storm a few, up at
// the tip of a tree. It is only measured again where the land or the place of
// the eye changed.
//
// There are windows of SWAY_N groups each way round the eye, one for the fine
// cells and one for each coarse level in which it shows. Towards the end of
// the last of them the trees come to rest (`column_tip`).

@group(0) @binding(59) var<storage, read> winds: array<u32>;
@group(0) @binding(60) var<storage, read_write> winds_out: array<u32>;

// Words of a window: its groups, a byte each, then three of every column
// (`pack_tip`): what the wind does there now, what it did a frame ago, and how
// much else it does now in the columns beside it.
const SWAY_GROUPS: u32 = u32(SWAY_N * SWAY_N * SWAY_N) / 4u;
const SWAY_WORDS: u32 = SWAY_GROUPS + 3u * u32(SWAY_N * SWAY_N);
const SWAY_GROUP_M: f32 = 3.2 / DM; // metres across a group of fine cells
const SWAY_FREE: u32 = 255u;
// What is this high over the ground goes as far as the wind can take it.
const SWAY_TOP_M: f32 = 9.0;

// Four groups along x are a word, and blocks of 4 x 4 x 4 lie together: a ray
// crosses a few groups of each, and the memory hands them over at once.
fn sway_word(s: i32, l: vec3<i32>) -> u32 {
    let b = l >> vec3<u32>(2u);
    return u32(s) * SWAY_WORDS + u32((l.y & 3) + 4 * (l.z & 3) + 16 * (b.x + (SWAY_N / 4) * (b.y + (SWAY_N / 4) * b.z)));
}

// The word for column x, z of window s: now (`was` 0), a frame ago (1), or how
// far off it those beside it are (2).
fn tip_word(s: i32, x: i32, z: i32, was: u32) -> u32 {
    let b = (x >> 2u) + (SWAY_N / 4) * (z >> 2u);
    return u32(s) * SWAY_WORDS + SWAY_GROUPS + was * u32(SWAY_N * SWAY_N) + u32((x & 3) + 4 * (z & 3) + 16 * b);
}

fn in_window(l: vec3<i32>) -> bool {
    return all(bitcast<vec3<u32>>(l) < vec3<u32>(u32(SWAY_N)));
}

// Where the tip of a tree is, in the farthest that any goes: 12 bits along x
// and z, 8 up.
const TIP_MOST: f32 = 1.3;
fn pack_tip(tip: vec3<f32>) -> u32 {
    let v = vec3<i32>(round(clamp(tip / TIP_MOST, vec3<f32>(-1.0), vec3<f32>(1.0)) * vec3<f32>(2047.0, 127.0, 2047.0)));
    return (u32(v.x) & 0xFFFu) | ((u32(v.z) & 0xFFFu) << 12u) | (u32(v.y) << 24u);
}

fn unpack_tip(word: u32) -> vec3<f32> {
    let v = vec3<i32>(i32(word << 20u) >> 20u, i32(word) >> 24u, i32(word << 8u) >> 20u);
    return vec3<f32>(v) * (TIP_MOST / vec3<f32>(2047.0, 127.0, 2047.0));
}

// How much group l of window s, from the window's corner, gives way to the
// wind, 0 to 1.
fn give_at(s: i32, l: vec3<i32>) -> f32 {
    return give_of(s, i32((winds[sway_word(s, l)] >> (8u * u32(l.x & 3))) & 255u));
}

// ... which is `way` groups of window s from the nearest thing that stands still.
fn give_of(s: i32, way: i32) -> f32 {
    let high = min(f32(way << u32(s)) * (SWAY_GROUP_M / SWAY_TOP_M), 1.0);
    return high * sqrt(high);
}

fn sway_give(s: i32, q: vec3<i32>) -> f32 {
    let at = P.sway_at[s];
    let l = q - at.xyz;
    if (at.w == 0 || !in_window(l)) { return 0.0; }
    return give_at(s, l);
}

fn tip_at(s: i32, l: vec3<i32>, was: u32) -> vec3<f32> {
    let word = winds[tip_word(s, l.x, l.z, was)];
    return unpack_tip(word) * select(P.gale.z, P.gale_before.z, was == 1u);
}

// What the wind does to the tip of a tree over the column of group q, now
// (`was` 0) or a frame ago (1), fine cells.
fn sway_tip(s: i32, q: vec3<i32>, was: u32) -> vec3<f32> {
    return tip_at(s, q - P.sway_at[s].xyz, was);
}

// How far off its place group q of window s is shown (fine cells), and how
// much it gives way.
fn group_sway(s: i32, q: vec3<i32>) -> vec4<f32> {
    let give = sway_give(s, q);
    if (give <= 0.0) { return vec4<f32>(0.0); }
    return vec4<f32>(sway_tip(s, q, 0u) * give, give);
}

// The window for the cells of level k (SWAY_LEVELS: none), and the group of
// its cell c there.
fn sway_window(k: i32) -> i32 {
    if (k < 0) { return 0; }
    return min(P.lod[3 * k].w, SWAY_LEVELS);
}

fn sway_group(k: i32, c: vec3<i32>) -> vec3<i32> {
    if (k < 0) { return c >> vec3<u32>(5u); }
    return (c + P.lod[3 * k].xyz) >> vec3<u32>(5u);
}

// The same for a walk through level k, which asks group by group: the window
// (-1: none), and how far the level's groups are from its corner.
fn sway_walk(k: i32) -> vec4<i32> {
    let s = sway_window(k);
    if (P.gale.z <= 0.0 || s >= SWAY_LEVELS || P.sway_at[s].w == 0) { return vec4<i32>(0, 0, 0, -1); }
    return vec4<i32>(sway_group(k, vec3<i32>(0)) - P.sway_at[s].xyz, s);
}

// How far off its place group q of the level is shown (fine cells).
fn walk_sway(at: vec4<i32>, q: vec3<i32>) -> vec3<f32> {
    let l = q + at.xyz;
    if (at.w < 0 || !in_window(l)) { return vec3<f32>(0.0); }
    let give = give_at(at.w, l);
    if (give <= 0.0) { return vec3<f32>(0.0); }
    return tip_at(at.w, l, 0u) * give;
}

fn cell_sway(k: i32, c: vec3<i32>) -> vec4<f32> {
    let s = sway_window(k);
    if (P.gale.z <= 0.0 || s >= SWAY_LEVELS) { return vec4<f32>(0.0); }
    return group_sway(s, sway_group(k, c));
}

// How far off its place a group is shown (fine cells), and at most how much
// more or less, each way, any is that touches it: one of those is up to three
// steps nearer to what stands still or farther from it, and the wind does
// something else there.
struct SwayRound {
    off: vec3<f32>,
    apart: vec3<f32>,
};

fn sway_round(k: i32, q: vec3<i32>) -> SwayRound {
    let still = SwayRound(vec3<f32>(0.0), vec3<f32>(0.0));
    let s = sway_window(k);
    if (P.gale.z <= 0.0 || s >= SWAY_LEVELS) { return still; }
    let l = sway_group(k, q * 32) - P.sway_at[s].xyz;
    if (P.sway_at[s].w == 0 || !in_window(l)) { return still; }
    let word = winds[sway_word(s, l)];
    let tip = unpack_tip(winds[tip_word(s, l.x, l.z, 0u)]) * P.gale.z;
    let unlike = unpack_tip(winds[tip_word(s, l.x, l.z, 2u)]) * P.gale.z;
    let way = i32((word >> (8u * u32(l.x & 3))) & 255u);
    let here = give_of(s, way);
    let more = give_of(s, way + 3);
    let less = give_of(s, max(way - 3, 0));
    return SwayRound(tip * here, max(more - here, here - less) * abs(tip) + more * unlike);
}

// How far that cell went since the last frame (fine cells), from what
// `cell_sway` says of it.
fn cell_swing(k: i32, c: vec3<i32>, sway: vec4<f32>) -> vec3<f32> {
    if (sway.w <= 0.0) { return vec3<f32>(0.0); }
    return sway.xyz - sway.w * sway_tip(sway_window(k), sway_group(k, c), 1u);
}

// How far what stands at `p` at rest (grid-local) is shown off it: by the
// finest window that has it.
fn place_sway(p: vec3<f32>) -> vec3<f32> {
    let c = vec3<i32>(floor(p / 32.0));
    for (var s = 0; s < SWAY_LEVELS; s++) {
        let q = c >> vec3<u32>(u32(s));
        if (P.sway_at[s].w != 0 && in_window(q - P.sway_at[s].xyz)) { return group_sway(s, q).xyz; }
    }
    return vec3<f32>(0.0);
}

// What the wind does to the tip of a tree at `p`.
fn place_tip(p: vec3<f32>) -> vec3<f32> {
    let c = vec3<i32>(floor(p / 32.0));
    for (var s = 0; s < SWAY_LEVELS; s++) {
        let q = c >> vec3<u32>(u32(s));
        if (P.sway_at[s].w != 0 && in_window(q - P.sway_at[s].xyz)) { return sway_tip(s, q, 0u); }
    }
    return vec3<f32>(0.0);
}

// How hard a gust blows at `p` (grid-local) now, 0 to 1.
fn gust_over(p: vec3<f32>) -> f32 {
    return wind_gust(p.xz / (10.0 * DM) + P.snow.zw, P.gale.xy, P.sway.zw);
}

// ---------------------------------------------------------------------------
// The way to what stands still

// Is there anything in group q of window s that the wind does not move?
fn stands_still(s: i32, q: vec3<i32>) -> bool {
    var g = grid_of(-1);
    var c = q;
    var there = s == 0 && all(bitcast<vec3<u32>>(c * 4) < bitcast<vec3<u32>>(g.dims));
    if (!there) {
        let k = P.lod_head.y - 1 + s;
        if (k < 0 || k >= P.lod_head.x || P.lod[3 * k].w != s) { return false; }
        g = grid_of(k);
        c = q - (P.lod[3 * k].xyz >> vec3<u32>(5u));
        there = all(bitcast<vec3<u32>>(c * 4) < bitcast<vec3<u32>>(g.dims));
    }
    if (!there) { return false; }
    let e = group_of(g, c);
    if (e == 0u) { return false; }
    if ((e & UNIFORM_BIT) != 0u) { return (u32(palette[e & 0xFFFFu].w) & MAT_FLAG_SWAYS) == 0u; }
    // (the first of its masks: raycast.rs `PAGE_MASK`)
    let masks = land_pair(g.src, g.pool + e - 1u - 8u);
    return (masks.x | masks.y) != 0u;
}

// The way known of place l of window s before any is measured. What lies past
// the window is known from the next, coarser one; past that all stands still.
fn way_from(s: i32, l: vec3<i32>) -> u32 {
    let q = l + P.sway_at[s].xyz;
    if (stands_still(s, q)) { return 0u; }
    var way = SWAY_FREE;
    if (any(l == vec3<i32>(0)) || any(l == vec3<i32>(SWAY_N - 1))) {
        way = 0u;
        if (s + 1 < SWAY_LEVELS && P.sway_at[s + 1].w != 0) {
            let far = (q >> vec3<u32>(1u)) - P.sway_at[s + 1].xyz;
            if (in_window(far)) { way = min(((winds_out[sway_word(s + 1, far)] >> (8u * u32(far.x & 3))) & 255u) * 2u, SWAY_FREE); }
        }
    }
    // Up in a crown the branches round the eye keep as still as they do for
    // who stands on them: as if the ground were a little way under it.
    if (s == 0 && all((q >> vec3<u32>(2u)) == P.eye_group.xyz)) { way = min(way, 4u); }
    return way;
}

// The window being measured: the last of the layers that were sent for.
fn measured(id: vec3<u32>, layers: u32, size: vec2<u32>) -> i32 {
    return select(-1, i32(id.z), id.z + 1u == layers && all(id.xy < size));
}

@compute @workgroup_size(8, 8, 1)
fn sway_across(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let s = measured(id, n.z, vec2<u32>(u32(SWAY_N)));
    if (s < 0) { return; }
    var way = SWAY_FREE;
    for (var x = 0; x < SWAY_N; x += 4) {
        var word = 0u;
        for (var j = 0; j < 4; j++) {
            way = min(way + 1u, way_from(s, vec3<i32>(x + j, vec2<i32>(id.xy))));
            word |= way << (8u * u32(j));
        }
        winds_out[sway_word(s, vec3<i32>(x, vec2<i32>(id.xy)))] = word;
    }
    for (var x = SWAY_N - 4; x >= 0; x -= 4) {
        let i = sway_word(s, vec3<i32>(x, vec2<i32>(id.xy)));
        let old = winds_out[i];
        var word = 0u;
        for (var j = 3; j >= 0; j--) {
            way = min(way + 1u, (old >> (8u * u32(j))) & 255u);
            word |= way << (8u * u32(j));
        }
        winds_out[i] = word;
    }
}

// Four rows of groups at once, from `first` of window s on, `step` from one
// to the next.
fn sway_sweep(s: i32, first: vec3<i32>, step: vec3<i32>) {
    let shift = vec4<u32>(0u, 8u, 16u, 24u);
    var way = vec4<u32>(SWAY_FREE);
    for (var i = 0; i < 2 * SWAY_N; i++) {
        let k = sway_word(s, first + step * min(i, 2 * SWAY_N - 1 - i));
        way = min(way + 1u, (vec4<u32>(winds_out[k]) >> shift) & vec4<u32>(255u));
        let out = way << shift;
        winds_out[k] = out.x | out.y | out.z | out.w;
    }
}

@compute @workgroup_size(8, 8, 1)
fn sway_up(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let s = measured(id, n.z, vec2<u32>(u32(SWAY_N) / 4u, u32(SWAY_N)));
    if (s < 0) { return; }
    sway_sweep(s, vec3<i32>(i32(id.x) * 4, 0, i32(id.y)), vec3<i32>(0, 1, 0));
}

@compute @workgroup_size(8, 8, 1)
fn sway_along(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let s = measured(id, n.z, vec2<u32>(u32(SWAY_N) / 4u, u32(SWAY_N)));
    if (s < 0) { return; }
    sway_sweep(s, vec3<i32>(i32(id.x) * 4, i32(id.y), 0), vec3<i32>(0, 0, 1));
}

// ---------------------------------------------------------------------------
// The wind in them

// A smooth random field, 0 to 1, with features a unit across.
fn soft_field(p: vec2<f32>) -> f32 {
    let c = floor(p);
    let f = p - c;
    let t = f * f * (3.0 - 2.0 * f);
    let i = vec2<i32>(c);
    let a = mix(hash3(vec3<i32>(i.x, 61, i.y)), hash3(vec3<i32>(i.x + 1, 61, i.y)), t.x);
    let b = mix(hash3(vec3<i32>(i.x, 61, i.y + 1)), hash3(vec3<i32>(i.x + 1, 61, i.y + 1)), t.x);
    return mix(a, b, t.y);
}

// Where the tip of a tree at `m` (metres in the world) is then, off its place,
// in parts of how far this wind takes one (`gale.z`): it leans with the gusts
// that pass and swings about that, every tree at its own time and pace.
fn tree_tip(m: vec2<f32>, gale: vec4<f32>) -> vec3<f32> {
    let w = P.sway.zw;
    let gust = wind_gust(m, gale.xy, w);
    let phase = 6.2832 * (1.9 * soft_field(m / 13.0) + 0.6 * soft_field(m / 31.0 + 7.3));
    let pace = gale.w * 2.2;
    let lean = 0.14 + 0.60 * gust;
    let along = (0.08 + 0.24 * gust) * sin(pace + phase) + (0.03 + 0.06 * gust) * sin(2.3 * pace + 1.9 * phase);
    let side = (0.07 + 0.18 * gust) * sin(0.77 * pace + 1.4 * phase + 2.0);
    let bob = (0.04 + 0.07 * gust) * sin(1.31 * pace + 1.2 * phase + 4.0) - 0.05 * lean;
    let across = vec2<f32>(-w.y, w.x);
    let off = w * (lean + along) + across * side;
    return vec3<f32>(off.x, bob, off.y);
}

// ... of a tree that stands so far off that the next level has it, it is at
// rest: a pixel there is as wide as it moves.
fn column_tip(m: vec2<f32>, gale: vec4<f32>) -> vec3<f32> {
    let eye = P.cam_pos.xz / (10.0 * DM) + P.snow.zw;
    let end = camera_reach() * f32(1 << u32(SWAY_LEVELS - 1)) / (10.0 * DM);
    return tree_tip(m, gale) * (1.0 - smoothstep(0.7, 1.0, distance(m, eye) / end));
}

@compute @workgroup_size(8, 8, 1)
fn sway_wind(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= vec2<u32>(u32(SWAY_N))) || id.z >= u32(SWAY_LEVELS)) { return; }
    let at = P.sway_at[id.z];
    if (at.w == 0) { return; }
    let across = SWAY_GROUP_M * f32(1u << id.z);
    let m = (vec2<f32>(at.xz + vec2<i32>(id.xy)) + 0.5) * across + P.snow.zw;
    let c = vec3<i32>(id);
    let here = column_tip(m, P.gale);
    var off = vec3<f32>(0.0);
    for (var i = 0; i < 9; i++) {
        if (i == 4) { continue; }
        let beside = m + (vec2<f32>(vec2<i32>(i % 3, i / 3)) - 1.0) * across;
        off = max(off, abs(column_tip(beside, P.gale) - here));
    }
    winds_out[tip_word(c.z, c.x, c.y, 0u)] = pack_tip(here);
    winds_out[tip_word(c.z, c.x, c.y, 1u)] = pack_tip(column_tip(m, P.gale_before));
    // (not less for being rounded, here or there)
    winds_out[tip_word(c.z, c.x, c.y, 2u)] = pack_tip(off + TIP_MOST / vec3<f32>(1000.0, 64.0, 1000.0));
}
