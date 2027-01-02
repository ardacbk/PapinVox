// Grass round the eye (papinvox_render::grass). The land is looked at in
// square tiles, 16 columns a side. `grass_scan` finds the blades of a tile
// from the land and keeps them; it runs for a tile that comes into the window
// round the eye or that changed. `grass_show` goes over the kept blades of the
// tiles in view each frame and lists those to draw (particles.wgsl
// `vs_grass`), with the light on them and what bends them. Compiled after
// trace.wgsl and effects.wgsl.

const GRASS_SIDE: i32 = 16;         // columns across a tile (grass.rs SIDE)
const GRASS_SPACING: i32 = i32(DM) / 2; // cells between two (grass.rs SPACING)
const TILE_BLADES: u32 = 256u;      // kept of a tile (grass.rs TILE_BLADES)
const GRASS_SPAN: i32 = 44 * 10 * i32(DM); // cells a scan goes down (grass.rs SPAN_M)

// A tile: xyz = its low corner (grid-local cells; y the lowest cell looked
// at), w = blades.
@group(0) @binding(48) var<storage, read_write> grass_tiles: array<vec4<i32>>;
// TILE_BLADES a tile. x = where the root is, from the corner (10 bits x, 10 z,
// both 64 too large, 12 y); y = its shape: how the ground falls along z and x
// (4 bits each, `ground_slope`), whether it is sheltered (1 bit),
// bears an ear (1), colour (4), curl (2), way it leans (3), height in cells
// (6), none (1), how far off it is drawn (6)
@group(0) @binding(15) var<storage, read_write> grass: array<vec2<u32>>;
// The tiles to scan: corner x, z (tiles), place in `grass_tiles`, lowest cell.
// After GRASS_JOBS of them the places of the tiles in view.
@group(0) @binding(49) var<storage, read> grass_jobs: array<vec4<i32>>;
@group(0) @binding(50) var<storage, read_write> grass_shown: array<ShownBlade>;
// Two draws: [0..4) whole blades, [4..8) far ones; [8] both
@group(0) @binding(12) var<storage, read_write> grass_args: array<atomic<u32>>;
@group(0) @binding(47) var<uniform> G: GrassParams;

// Air and leaves: what a blade can grow into.
fn lets_grow(m: u32) -> bool {
    return m == 0u || (u32(palette[m].w) & MAT_FLAG_FOLIAGE) != 0u;
}

// Whether a blade on the grass cell c would stand in water: beside it at its
// own height or just above, or over it across a thin gap of air (water
// settled on a slope finer than its own 10 cm grid).
fn grass_wet(k: i32, c: vec3<i32>) -> bool {
    for (var i = 0; i < 4; i++) {
        let d = select(select(vec3<i32>(0, 0, 1), vec3<i32>(0, 0, -1), i == 3), select(vec3<i32>(1, 0, 0), vec3<i32>(-1, 0, 0), i == 1), i < 2);
        if (land_mat(k, c + d) == MAT_WATER || land_mat(k, c + d + vec3<i32>(0, 1, 0)) == MAT_WATER) { return true; }
    }
    for (var i = 2; i <= 2 * i32(DM); i++) {
        let m = land_mat(k, c + vec3<i32>(0, i, 0));
        if (m == MAT_WATER) { return true; }
        if (!lets_grow(m)) { return false; }
    }
    return false;
}

// How much higher the ground beside the turf cell c is than c, `d` from it.
fn ground_rise(k: i32, c: vec3<i32>, d: vec3<i32>) -> i32 {
    for (var up = SLOPE_OVER; up > -SLOPE_OVER; up--) {
        if (!lets_grow(land_mat(k, c + d + vec3<i32>(0, up, 0)))) { return up; }
    }
    return -SLOPE_OVER;
}

// How the ground rises towards x and z at the turf cell c: 8 is level, one
// more or less is a sixth of a cell a cell. A blade that leans goes up and
// down with it (particles.wgsl `vs_grass`), not into a hillside.
const SLOPE_OVER: i32 = 6;
fn ground_slope(k: i32, c: vec3<i32>) -> u32 {
    let x = ground_rise(k, c, vec3<i32>(SLOPE_OVER, 0, 0)) - ground_rise(k, c, vec3<i32>(-SLOPE_OVER, 0, 0));
    let z = ground_rise(k, c, vec3<i32>(0, 0, SLOPE_OVER)) - ground_rise(k, c, vec3<i32>(0, 0, -SLOPE_OVER));
    return u32(x / 2 + 8) | (u32(z / 2 + 8) << 4u);
}

// How well grass does at a place: tufts stand where it is high, and where
// it is low the turf wears thin. The grass recipe in looks.txt goes by the
// same field, so the ground under a tuft has its colour.
fn lushness(at: vec2<f32>) -> f32 {
    let p = vec3<f32>(at.x, 0.0, at.y);
    return 0.62 * look_noise(p, 43.0 * DM, 1.0) + 0.38 * look_noise(p, 7.1 * DM, 1.0);
}

// A tuft: blades that fan out of one foot.
struct Tuft {
    foot: vec2<f32>,
    // how far out its blades begin to lean from, 0 = there is none
    spread: f32,
    lush: f32,
    seed: u32,
};

// The tuft column `p` gives a blade to. One may stand in each square of
// `TUFT` cells, and none reaches past half a square from its foot.
const TUFT: f32 = 3.4 * DM;
fn tuft_at(p: vec2<f32>) -> Tuft {
    var best = Tuft(p, 0.0, 0.0, 0u);
    var nearest = 1.0;
    let corner = vec2<i32>(round(p / TUFT));
    for (var i = 0; i < 4; i++) {
        let c = corner - vec2<i32>(i & 1, i >> 1u);
        var s = pcg(u32(c.x + 0x4000) * 19349663u ^ u32(c.y + 0x4000) * 83492791u);
        let foot = (vec2<f32>(c) + vec2<f32>(rnd(&s), rnd(&s))) * TUFT;
        let spread = TUFT * mix(0.28, 0.5, rnd(&s));
        let d = distance(p, foot) / spread;
        if (d >= nearest) { continue; }
        let lush = lushness(foot);
        if (rnd(&s) > 0.02 + smoothstep(0.42, 0.56, lush)) { continue; }
        nearest = d;
        best = Tuft(foot, spread, lush, s);
    }
    return best;
}

var<workgroup> tile_blades: atomic<u32>;

// The blades of a tile. Each column holds one of the tuft it belongs to, if
// any, on every grassy surface (an overhang and the ground below it).
@compute @workgroup_size(16, 16, 1)
fn grass_scan(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>, @builtin(local_invocation_index) index: u32) {
    let job = grass_jobs[group.x];
    let corner = vec3<i32>(job.x, 0, job.y) * (GRASS_SIDE * GRASS_SPACING) + vec3<i32>(0, job.w, 0);
    scan_column(corner, corner.xz + vec2<i32>(local.xy) * GRASS_SPACING, u32(job.z) * TILE_BLADES);
    workgroupBarrier();
    if (index == 0u) { grass_tiles[job.z] = vec4<i32>(corner, i32(min(atomicLoad(&tile_blades), TILE_BLADES))); }
}

fn scan_column(corner: vec3<i32>, col: vec2<i32>, to: u32) {
    // stable per world column, so blades stay put as the window moves
    var s = pcg(u32(col.x + 0x4000) * 73856093u ^ u32(col.y + 0x4000) * 19349663u);
    let own = vec2<f32>(col) + vec2<f32>(rnd(&s), rnd(&s)) * f32(GRASS_SPACING);
    let tuft = tuft_at(own);
    if (tuft.spread == 0.0) { return; }
    let out = own - tuft.foot;
    let base = vec2<i32>(floor(tuft.foot + out * 0.3));
    // the grid the column is in, and its cells' distance from the box's
    let size = P.grid_dims.xyz * 8;
    let k = select(-1, 0, any(base < vec2<i32>(0)) || any(base >= size.xz));
    if (k >= P.lod_head.y) { return; }
    let g = grid_of(k);
    let o = vec3<i32>(lod_corner(k));
    // Each tuft has its own draw distance, for all its blades.
    var t = tuft.seed;
    let reach = u32(mix(0.7, 1.0, rnd(&t)) * f32(GRASS_REACH));
    // The blades in the middle stand up, the outer ones are shorter and
    // arch over, each its own way out. Where the grass does best some of the
    // middle ones carry an ear.
    let edge = length(out) / tuft.spread;
    let grown = mix(0.45, 1.25, smoothstep(0.42, 0.68, tuft.lush)) * mix(0.75, 1.2, rnd(&t));
    let ear = tuft.lush > 0.54 && rnd(&t) > 0.75 && edge < 0.6 && rnd(&s) > 0.75;
    let h = DM * 2.6 * grown * (1.0 - 0.5 * edge * edge) * mix(0.75, 1.1, rnd(&s)) * select(1.0, 1.35, ear);
    let hue = u32(clamp(24.0 * (tuft.lush - 0.4) + 3.0 * rnd(&t), 0.0, 15.0));
    let way = u32(round(atan2(out.y, out.x) / 0.7853982) + 8.0) & 7u;
    let curl = select(u32(clamp(edge * 4.2 + rnd(&s) - 0.5, 0.0, 3.0)), 1u, ear);
    let shape = (u32(ear) << 22u) | (hue << 18u) | (curl << 16u) | (way << 13u) | (u32(clamp(round(h), 2.0, 63.0)) << 7u) | reach;

    // Down from the top: a group of the land says which of its bricks hold
    // turf, and only those are looked into.
    let c = vec3<i32>(base.x, corner.y + GRASS_SPAN, base.y) - o;
    if (c.x < 0 || c.z < 0 || c.x >= g.dims.x * 8 || c.z >= g.dims.z * 8) { return; }
    let place = vec2<u32>(base - corner.xz + 64);
    let bottom = max(corner.y - o.y, 0);
    var y = min(c.y, g.dims.y * 8 - 1);
    while (y >= bottom) {
        let e = group_of(g, vec3<i32>(c.x, y, c.z) >> vec3<u32>(5u));
        var turf = 0u;
        if ((e & UNIFORM_BIT) != 0u) {
            if ((e & 0xFFFFu) == MAT_GRASS) { turf = 0x01010101u; }
        } else if (e != 0u) {
            let b = vec2<u32>(c.xz >> vec2<u32>(3u)) & vec2<u32>(3u);
            turf = (land_word(g.src, g.pool + e - 5u + (b.y >> 1u)) >> (b.x + 4u * (b.y & 1u))) & 0x01010101u;
        }
        // (the bricks of the group at `y` and below it)
        turf &= 0xFFFFFFFFu >> (8u * (3u - (u32(y >> 3u) & 3u)));
        if (turf == 0u) {
            y = (y & ~31) - 1;
            continue;
        }
        let foot = (y & ~31) + i32(firstLeadingBit(turf));
        for (y = min(y, foot + 7); y >= max(foot, bottom); y--) {
            let at = vec3<i32>(c.x, y, c.z);
            if (land_mat(k, at) != MAT_GRASS || !lets_grow(land_mat(k, at + vec3<i32>(0, 1, 0))) || grass_wet(k, at)) { continue; }
            let i = atomicAdd(&tile_blades, 1u);
            if (i >= TILE_BLADES) { return; }
            let sheltered = column_open(k, at + vec3<i32>(0, 1, 0)) == 0.0;
            let up = u32(y + o.y + 1 - corner.y);
            grass[to + i] = vec2<u32>(place.x | (place.y << 10u) | (up << 20u), shape | (u32(sheltered) << 23u) | (ground_slope(k, at) << 24u));
        }
        y = foot - 1;
    }
}

// The blades of a tile that are in view.
@compute @workgroup_size(256, 1, 1)
fn grass_show(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let at = u32(grass_jobs[G.shown + group.x].z);
    let tile = grass_tiles[at];
    if (i >= u32(tile.w)) { return; }
    let blade = grass[at * TILE_BLADES + i];
    let bits = blade.y;
    let root = vec3<f32>(tile.xyz + vec3<i32>(vec3<u32>(blade.x, blade.x >> 20u, blade.x >> 10u) & vec3<u32>(1023u, 4095u, 1023u)) - vec3<i32>(64, 0, 64));
    // (it stays low where it does not see the sky)
    let sheltered = ((bits >> 23u) & 1u) != 0u;
    let h = f32((bits >> 7u) & 63u) * select(1.0, 0.6, sheltered);
    let offset = root - P.cam_pos.xyz;
    let depth = dot(offset, P.cam_fwd.xyz);
    let pad = h * 2.0 + 2.0; // includes the bent tip and its box
    let half_view = vec2<f32>(P.cam_fwd.w, 1.0) * P.cam_pos.w * max(depth + pad, 0.0) + vec2<f32>(pad);
    if (depth < -pad || abs(dot(offset, P.cam_right.xyz)) > half_view.x || abs(dot(offset, P.cam_up.xyz)) > half_view.y) { return; }
    // shrink away towards the edge of the grass
    let dist = length(offset);
    let reach = G.radius * f32(bits & GRASS_REACH) / f32(GRASS_REACH);
    let fade = 1.0 - smoothstep(reach - 20.0 * DM, reach, dist);
    if (fade <= 0.0) { return; }
    // trampled: pushed away from whatever walks or lies on it, and flattened
    var push = vec2<f32>(0.0);
    var flat = 0.0;
    for (var j = 0u; j < min(G.pusher_count, 16u); j++) {
        let q = G.pushers[j];
        let d = root.xz - q.xz;
        let dq = length(d);
        if (dq < q.w && abs(root.y - q.y) < q.w) {
            let a = smoothstep(0.0, 1.0, 1.0 - dq / q.w);
            push += d / max(dq, 1e-3) * a;
            flat = max(flat, a);
        }
    }
    let pl = length(push);
    if (pl > 1.0) { push /= pl; }
    var lit = 1.0;
    if (P.misc.y != 0) { lit = face_sun(root + vec3<f32>(0.5, 0.6, 0.5), vec3<f32>(0.0, 1.0, 0.0)); }
    // The two lists grow from opposite ends of the same buffer.
    let cap = arrayLength(&grass_shown);
    if (atomicAdd(&grass_args[8], 1u) >= cap) { return; }
    var slot: u32;
    if (dist > GRASS_NEAR_M * 10.0 * DM) {
        slot = cap - 1u - atomicAdd(&grass_args[5], 1u);
    } else {
        slot = atomicAdd(&grass_args[1], 1u);
    }
    grass_shown[slot] = ShownBlade(root, bits, push, flat, pack2x16unorm(vec2<f32>(lit, fade)));
}
