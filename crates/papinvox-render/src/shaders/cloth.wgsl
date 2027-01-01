// Cloth (papinvox_render::cloth). The simulation has the knots of a cloth, 10
// cm apart, and the cells that go with each of them, 8 by 8 with the knot in
// their middle. `cloth_cubes_of` makes a cube of each of those, upright like
// the cells of the land and as small where the eye is near, on a smooth surface
// through the knots; particles.wgsl `vs_cloth` draws them. `cloth_shadow` finds
// what the cloths keep the sun from (sun.wgsl `cloth_sun`). Compiled after
// trace.wgsl, effects.wgsl and grass.wgsl.

struct Hung {
    wide: u32,      // knots along the edge that the whole hangs by, and down
    high: u32,
    weave: u32,     // papinvox_core::cloth `Weave`
    spare: u32,
    colours: array<vec4<f32>, 2>,
    mesh: vec4<f32>, // xy: from one knot to the next, cells
};
// What goes with a knot.
struct ClothPatch {
    cloth: u32,
    at: u32,        // which knot of the whole: along, down << 16
    side: u32,      // cubes across it; or the map that its shadow goes into
    first: u32,     // where its cubes go
    knot: u32,      // the knot, among those two to every side of it
    row: u32,       // from a knot to the one below it
    cells: vec2<u32>, // the cubes that there are, row after row
};
// xyz: grid-local cells; w: how far it goes in a frame
@group(0) @binding(55) var<storage, read> cloth_knots: array<vec4<f32>>;
@group(0) @binding(56) var<storage, read> cloths: array<Hung>;
// those that throw a shadow, then those in view
@group(0) @binding(57) var<storage, read> cloth_patches: array<ClothPatch>;
@group(0) @binding(58) var<storage, read_write> cloth_cubes: array<ClothCube>;

struct ClothShadeOut {
    u: vec4<f32>,
    v: vec4<f32>,
    s: vec4<f32>,
    frames: array<ClothShadeFrame, 16>,
    depth: array<atomic<u32>>,
};
@group(0) @binding(54) var<storage, read_write> cloth_shade_out: ClothShadeOut;

const CLOTH_ROW: u32 = 1024u;   // workgroups along x (cloth.rs ROW)
const CLOTH_CELLS: f32 = 8.0;   // cells from knot to knot

// A knot so far from that of a patch.
fn cloth_knot(k: ClothPatch, i: i32, j: i32) -> vec4<f32> {
    return cloth_knots[i32(k.knot) + i + i32(k.row) * j];
}

fn cloth_has(k: ClothPatch, bit: u32) -> bool {
    return ((select(k.cells.x, k.cells.y, bit >= 32u) >> (bit & 31u)) & 1u) == 1u;
}

// How many of its cubes come before this one.
fn cloth_before(k: ClothPatch, bit: u32) -> u32 {
    let low = countOneBits(k.cells.x & select((1u << (bit & 31u)) - 1u, 0xFFFFFFFFu, bit >= 32u));
    return low + select(0u, countOneBits(k.cells.y & ((1u << (bit & 31u)) - 1u)), bit >= 32u);
}

// A smooth line through four points, from the second (t = 0) to the third.
fn through(t: f32) -> vec4<f32> {
    return 0.5 * vec4<f32>(t * (t * (2.0 - t) - 1.0), t * t * (3.0 * t - 5.0) + 2.0, t * (t * (4.0 - 3.0 * t) + 1.0), t * t * (t - 1.0));
}
fn through_slope(t: f32) -> vec4<f32> {
    return 0.5 * vec4<f32>(t * (4.0 - 3.0 * t) - 1.0, t * (9.0 * t - 10.0), t * (8.0 - 9.0 * t) + 1.0, t * (3.0 * t - 2.0));
}

// A direction in 32 bits.
fn pack_way(n: vec3<f32>) -> u32 {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    let folded = (1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    return pack2x16snorm(select(folded, p, n.z >= 0.0));
}

// The colour of a cell of the weave. `edge`: cells of it from the hem.
fn weave_colour(h: Hung, c: vec2<i32>, edge: i32) -> vec3<f32> {
    let one = h.colours[0].rgb;
    let two = h.colours[1].rgb;
    var out = one;
    switch h.weave {
        case 1u: { if (((c.x / 12) & 1) == 1) { out = two; } }
        case 2u: {
            let n = ((c.x / 6) & 1) + ((c.y / 6) & 1);
            if (n == 1) { out = mix(one, two, 0.5); }
            if (n == 2) { out = two; }
        }
        case 3u: { if ((edge >= 4 && edge < 9) || edge == 11) { out = two; } }
        default: {}
    }
    return out;
}

var<workgroup> cloth_day: array<f32, 4>;

// The daylight that a corner of a patch gets, half way to the knots there, from
// whichever side it gets more.
fn corner_daylight(k: ClothPatch, i: i32, j: i32) -> f32 {
    let a = cloth_knot(k, i - 1, j - 1).xyz;
    let b = cloth_knot(k, i, j - 1).xyz;
    let c = cloth_knot(k, i - 1, j).xyz;
    let d = cloth_knot(k, i, j).xyz;
    let p = (a + b + c + d) * 0.25;
    let across = cross(d - a, c - b);
    let n = across / max(length(across), 1e-4) * 2.0;
    var most = 0.0;
    for (var k = 0; k < 2; k++) {
        let side = select(n, -n, k == 1);
        let at = p + side;
        let c = vec3<i32>(floor(at));
        let inside = all(c >= vec3<i32>(0)) && all(c < P.grid_dims.xyz * 8);
        if (!inside || column_open(-1, c) > 0.0) { return 1.0; }
        most = max(most, daylight_at(at, normalize(side)));
    }
    return most;
}

@compute @workgroup_size(64)
fn cloth_cubes_of(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) index: u32) {
    let which = u32(cloth_shade.v.w) + group.x + group.y * CLOTH_ROW;
    if (which >= u32(cloth_shade.s.w)) { return; }
    let k = cloth_patches[which];
    let h = cloths[k.cloth];
    if (index < 4u) { cloth_day[index] = corner_daylight(k, i32(index & 1u), i32(index >> 1u)); }
    workgroupBarrier();
    if (index >= k.side * k.side || !cloth_has(k, index)) { return; }
    // from corner to corner of the patch, and between which knots that is
    let uv = (vec2<f32>(f32(index % k.side), f32(index / k.side)) + 0.5) / f32(k.side);
    let past = vec2<i32>(uv + 0.5);
    let t = fract(uv + 0.5);
    let wu = through(t.x);
    let wv = through(t.y);
    let du = through_slope(t.x);
    let dv = through_slope(t.y);
    var p = vec4<f32>(0.0);
    var along = vec3<f32>(0.0);
    var down = vec3<f32>(0.0);
    for (var j = 0; j < 4; j++) {
        for (var i = 0; i < 4; i++) {
            let q = cloth_knot(k, past.x + i - 2, past.y + j - 2);
            p += q * (wu[i] * wv[j]);
            along += q.xyz * (du[i] * wv[j]);
            down += q.xyz * (wu[i] * dv[j]);
        }
    }
    let flat = cross(along, down);
    let n = select(flat / max(length(flat), 1e-4), vec3<f32>(0.0, 0.0, 1.0), length(flat) < 1e-3);

    // its place in the weave: every other thread lies a little higher
    let corner = vec2<i32>(i32(k.at & 0xFFFFu), i32(k.at >> 16u));
    let cell = corner * i32(CLOTH_CELLS) + vec2<i32>(uv * CLOTH_CELLS) - i32(CLOTH_CELLS) / 2;
    let whole = vec2<i32>(i32(h.wide) - 1, i32(h.high) - 1) * i32(CLOTH_CELLS);
    let rim = min(cell, whole - 1 - cell);
    let edge = min(rim.x, rim.y);
    let size = max(h.mesh.x, h.mesh.y) / f32(k.side);
    let over = select(-1.0, 1.0, ((cell.x + cell.y) & 1) == 0);
    let fine = f32(k.side) / CLOTH_CELLS;
    // It lies in the layers of cells that the land has, seen from the side that
    // it faces most: a fold goes down in steps of a whole cell. Along the other
    // two it stays where the cloth is, and the more evenly it faces two sides
    // the less it is moved, as it goes in steps there by itself: where one of
    // them gives way to the other the cubes would part.
    let facing = abs(n);
    let most = max(facing.x, max(facing.y, facing.z));
    let next = max(min(facing.x, facing.y), min(max(facing.x, facing.y), facing.z));
    let sunk = select(vec3<f32>(0.0), vec3<f32>(1.0 - smoothstep(0.35, 0.95, next / most)), facing >= vec3<f32>(most));
    let layer = (floor(p.xyz / size) + 0.5) * size;
    let at = mix(p.xyz, layer, sunk) + n * (over * 0.03 * size * fine);
    // (and they are larger where it is drawn out round a fold, and by what one
    // lies above the next)
    let edge_of = clamp(max(length(along), length(down)) / f32(k.side), size, 1.3 * size) * 1.06;
    var s = pcg(u32(cell.x) * 73856093u ^ u32(cell.y) * 19349663u);
    var colour = weave_colour(h, cell, edge) * (1.0 + 0.045 * over * fine + (rnd(&s) - 0.5) * 0.12 * fine);
    if (edge < 2) { colour *= 0.8; }

    let sun = normalize(P.sun_dir.xyz);
    let lit_side = select(-n, n, dot(n, sun) >= 0.0);
    var lit = 1.0;
    if (P.misc.y != 0) {
        lit = face_sun(at + lit_side * 1.2, lit_side);
        if (lit > 0.0 && P.misc.w > 0 && trace_bodies(at + lit_side * 1.2, sun, u32(P.grid_dims.w), INF, true).hit) { lit = 0.0; }
    }
    let day = mix(mix(cloth_day[0], cloth_day[1], uv.x), mix(cloth_day[2], cloth_day[3], uv.x), uv.y);
    let passing = smoothstep(0.1, 1.4, abs(p.w) / size);
    cloth_cubes[k.first + cloth_before(k, index)] = ClothCube(
        at, pack4x8unorm(vec4<f32>(sqrt(clamp(colour, vec3<f32>(0.0), vec3<f32>(1.0))), 0.0)),
        pack_way(n), 0u, edge_of, pack4x8unorm(vec4<f32>(lit, day, passing, 0.0)));
}

// How far towards the sun the cloths reach, in texels of their own.
@compute @workgroup_size(64)
fn cloth_shadow(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) index: u32) {
    let which = group.x + group.y * CLOTH_ROW;
    if (which >= u32(cloth_shade_out.v.w)) { return; }
    let c = cloth_patches[which];
    if (!cloth_has(c, index)) { return; }
    let f = cloth_shade_out.frames[c.side];
    let uv = (vec2<f32>(f32(index & 7u), f32(index >> 3u)) + 0.5) / 8.0 + 0.5;
    let past = vec2<i32>(uv);
    let t = fract(uv);
    let top = mix(cloth_knot(c, past.x - 1, past.y - 1), cloth_knot(c, past.x, past.y - 1), t.x);
    let low = mix(cloth_knot(c, past.x - 1, past.y), cloth_knot(c, past.x, past.y), t.x);
    let p = mix(top, low, t.y).xyz;
    let k = vec2<u32>(max((vec2<f32>(dot(p, cloth_shade_out.u.xyz), dot(p, cloth_shade_out.v.xyz)) - f.lo.xy) / f.lo.z, vec2<f32>(0.0)));
    if (k.x >= f.size.y || k.y >= f.size.z) { return; }
    let up = max(dot(p, cloth_shade_out.s.xyz) - f.lo.w, 0.0);
    atomicMax(&cloth_shade_out.depth[f.size.x + k.x + k.y * f.size.y], 1u + u32(up * CLOTH_DEPTH));
}
