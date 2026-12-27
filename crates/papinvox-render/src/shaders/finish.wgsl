// What glass and polished surfaces add, after everything else is drawn (so
// grass, particles and flames show through a window and behind a mirror
// image too). Only the pixels main_hit and main marked are worked on:
//
// * Glass: the camera's ray went straight through it and kept the panes on
//   its way (trace.wgsl `panes`). From the front one on each tints what lies behind by how far the ray runs in
//   it, mirrors its surroundings (more at a slant) and, frosted, blurs what
//   is behind and catches the light.
// * Polished surfaces get a mirror image on top of their own colour.
//
// A mirror image is a traced ray. Where its end is in view the picture
// itself gives the colour, anywhere else it is shaded here, plainly.
//
// Nearly all of the images are faint (a window looked at straight on gives
// back a twelfth of the light). Those are worked out for one pixel in four,
// the very faint ones for one in sixteen, another one each frame, and lent to
// those beside it. Rays among pixels that have none would hold those up, so
// they are listed first and then followed: lend_ask lists what is to be lent
// and lend_make works it out, finish does the pixels that get by with it and
// lists the others, and finish_own does those.

@group(0) @binding(36) var fx_depth: texture_depth_2d;

const FX_NEAR: f32 = 0.05; // particles.wgsl NEAR

struct Pane {
    hit: bool,
    t: f32,          // where the ray enters it and
    through: f32,    // how far it goes in it, cells
    m: u32,
    n: vec3<f32>,    // the face it enters by, in the world
    normal: vec3<i32>,
    cell: vec3<i32>,
    p: vec3<f32>,    // the entry in the grid it is in
    lvl: i32,
    body: i32,       // -1 = the land
};

// A fractured edge exposes a complete voxel face beside the one
// facing the eye. Query in the pane's own frame so moving shards keep
// their edges. Shared faces in an unbroken pane stay clear.
fn same_glass(p: Pane, d: vec3<i32>) -> bool {
    return mat_in(p.body, p.lvl, p.cell + d) == p.m;
}

fn exposed_glass(p: Pane) -> vec4<f32> {
    let u = abs(p.normal.zxy);
    let v = abs(p.normal.yzx);
    let faces = vec4<bool>(same_glass(p, u), same_glass(p, -u), same_glass(p, v), same_glass(p, -v));
    let open = select(vec4<f32>(1.0), vec4<f32>(0.0), faces);
    let local = vec3<f32>(u) * (open.x - open.y) + vec3<f32>(v) * (open.z - open.w);
    var n = local / max(1.0, length(local));
    if (p.body >= 0) { n = to_world_dir(bodies[u32(p.body)], n); }
    return vec4<f32>(n, min(dot(open, vec4<f32>(1.0)), 2.0));
}
// Parallel interfaces leave the sightline parallel to its original
// direction, offset by the segment travelled inside the sheet. Project
// the shifted ray onto the background, rejecting foreground occluders.
fn pane_background(p:Pane,dir:vec3<f32>,t:f32,colour:vec3<f32>)->vec3<f32>{
    let cos_i=-dot(p.n,dir);
    if cos_i<=0.0 || cos_i>=0.99999 || t<=p.t || t>=INF*0.5{return colour;}
    let bent=refract(dir,p.n,1.0/1.51);
    let length_in=p.through*cos_i/max(-dot(bent,p.n),0.01);
    let displacement=bent*length_in-dir*p.through;
    let q=ssr_pixel(P.cam_pos.xyz+dir*t+displacement);
    let px=vec2<i32>(round(q.xy));
    if q.z<=0.0 || any(px<vec2<i32>(0)) || any(px>=vec2<i32>(P.resolution.xy)){return colour;}
    let z=textureLoad(depth_in,px,0).x;
    if z<=p.t{return colour;}
    return textureLoad(scene_in,px,0).rgb;
}

// The panes the camera's ray through a pixel went through (trace.wgsl
// `panes`): how far along each is entered, NO_PANE for none, and what it is.
// (Distances from 0 up are in the order of their bits.)
struct Crossed {
    t: vec4<u32>,
    what: vec4<u32>,
};

fn panes_crossed(px: vec2<u32>) -> Crossed {
    let slot = (px.y * P.resolution.x + px.x) * PANES;
    let a = panes[slot];
    let b = panes[slot + 1u];
    let c = panes[slot + 2u];
    let d = panes[slot + 3u];
    // (what follows the first that is none is left from another frame)
    let none = vec4<bool>(a.x == NO_PANE, b.x == NO_PANE, c.x == NO_PANE, d.x == NO_PANE);
    let past = vec4<bool>(false, none.x, none.x || none.y, none.x || none.y || none.z);
    return Crossed(select(vec4<u32>(a.x, b.x, c.x, d.x), vec4<u32>(NO_PANE), past), vec4<u32>(a.y, b.y, c.y, d.y));
}

// The nearest of them, taken out, if the ray enters it before `t_end`.
fn next_pane(crossed: ptr<function, Crossed>, o: vec3<f32>, d: vec3<f32>, t_end: f32) -> Pane {
    let all_t = (*crossed).t;
    let near = min(min(all_t.x, all_t.y), min(all_t.z, all_t.w));
    let at = all_t == vec4<u32>(near);
    let one = at & vec4<bool>(true, !at.x, !(at.x || at.y), !(at.x || at.y || at.z));
    (*crossed).t = select(all_t, vec4<u32>(NO_PANE), one);
    let of_it = select(vec4<u32>(0u), (*crossed).what, one);
    let v = vec2<u32>(near, of_it.x | of_it.y | of_it.z | of_it.w);
    var r: Pane;
    r.hit = false;
    r.body = -1;
    r.t = bitcast<f32>(v.x);
    if (v.x == NO_PANE || r.t >= t_end) { return r; }
    r.hit = true;
    r.m = v.y & 0xFFu;
    r.normal = face_normal((v.y >> 8u) & 7u);
    r.n = vec3<f32>(r.normal);
    var along = d;
    if ((v.y & PANE_BODY) != 0u) {
        r.body = i32((v.y >> 12u) & (PANE_BODIES - 1u));
        r.lvl = -1;
        r.through = max(exp2((f32(v.y >> 24u) - 64.0) / 12.0) - 0.03, 0.0);
        let b = bodies[r.body];
        along = to_local(b, d);
        r.p = to_local(b, o - b.pos.xyz) + along * r.t;
        r.n = to_world_dir(b, r.n);
    } else {
        r.lvl = i32((v.y >> 12u) & 15u) - 1;
        r.through = unpack2x16float(v.y).y;
        r.p = land_frame(o + d * r.t, r.lvl);
    }
    // the cell behind the face
    let on_face = vec3<i32>(round(r.p)) - max(r.normal, vec3<i32>(0));
    r.cell = select(vec3<i32>(floor(r.p + along * select(0.0, 0.01, all(r.normal == vec3<i32>(0))))), on_face, r.normal != vec3<i32>(0));
    return r;
}

// Sunlight on a surface seen in a mirror or on a pane.
fn mirror_sun(p: vec3<f32>, n: vec3<f32>, tinted: bool) -> vec3<f32> {
    let sun = normalize(P.sun_dir.xyz);
    let ndl = dot(n, sun);
    if (ndl <= 0.0) { return vec3<f32>(0.0); }
    var lit = 1.0;
    if (P.misc.y != 0) { lit = face_sun(p, n); }
    if (lit <= 0.0) { return vec3<f32>(0.0); }
    var c = sun_light() * (ndl * lit);
    if (tinted && glass_near()) { c *= glass_sun(p); }
    return c;
}

// The colour of what a mirror ray met, for what is not in the picture.
fn mirror_shade(h: Hit, p: vec3<f32>, d: vec3<f32>, lvl: i32, bh: BodyHit, rays: bool, px: vec2<u32>, max_steps: u32) -> vec3<f32> {
    var n = vec3<f32>(h.normal);
    var frame = land_frame(p, lvl);
    var cell = vec3<f32>(h.cell) + 0.5;
    let scale = select(lod_scale(lvl), 1.0, bh.hit);
    if (bh.hit) {
        let b = bodies[bh.idx];
        n = to_world_dir(b, n);
        frame = bh.lo + bh.ld * h.t;
        cell += vec3<f32>(b.r0.w, b.r1.w, b.r2.w);
    } else {
        cell = (cell + lod_corner(lvl)) * scale + vec3<f32>(L.origin.xyz);
    }
    if (all(h.normal == vec3<i32>(0))) { n = -d; }
    let pal = palette[h.mat];
    let flags = u32(pal.w);
    var albedo = pal.rgb;
    var emission = vec3<f32>(0.0);
    if ((flags & MAT_FLAG_LOOK) != 0u && L.flags.x != 0u) {
        let delta = clamp(frame - vec3<f32>(h.cell), vec3<f32>(0.0), vec3<f32>(1.0)) - 0.5;
        let lk = look_eval(h.mat, cell, cell + delta * scale, vec3<f32>(h.normal), n, pal.rgb, max(scale, 1.0));
        albedo = lk.albedo;
        emission = lk.emission;
    }
    let off = p + n * 0.05;
    let open = sky_column(off);
    let up = n.y * 0.5 + 0.5;
    let bounce = vec3<f32>(0.27, 0.16, 0.085) * (0.24 + 0.76 * max(-n.y, 0.0)) * day_amount();
    // (daylight under cover is not at hand here: half way to the dark)
    let indoors = vec3<f32>(0.076, 0.083, 0.116) * (0.3 + 0.2 * day_amount());
    var light = mirror_sun(off, n, true) + mix(indoors, sky_fill(up) + bounce, open * 0.85);
    if ((flags & MAT_FLAG_EMIT) != 0u) {
        return albedo * light * 0.3 + select(palette[256u + h.mat].rgb, emission, dot(emission, emission) > 0.0);
    }
    if (P.lights.w > 0) {
        light += glow_light(p, n, off, px, max_steps, select(1e9, 0.15 * dot(light, vec3<f32>(0.2126, 0.7152, 0.0722)), rays));
    }
    return albedo * light + emission;
}

// What a mirror at p shows along d, and how far off that is (INF: the sky).
// `rays`: strong enough that what it shows should have the shadows of the
// lights there too.
fn mirror(p: vec3<f32>, d: vec3<f32>, rough: f32, rays: bool, px: vec2<u32>, max_steps: u32) -> vec4<f32> {
    pass_glass = true;
    see_falls = true;
    glass_seen = 0u;
    if (rough > 0.25 && !rays) {
        // A faint image smeared by frost is no more than broad colours: the
        // sky above, the lit land below (lamps reach the pane by frost_light).
        let land_tone = vec3<f32>(0.16, 0.19, 0.11) * (sky_fill(1.0) + sun_light() * 0.35);
        return vec4<f32>(mix(land_tone, sky_base(d), smoothstep(-0.12, 0.3, d.y)) * sky_column(p), INF);
    }
    let reach = min(camera_reach(), 240.0 * DM);
    let steps = min(max_steps, 320u);
    var bh = trace_bodies(p, d, steps, INF, false);
    let land = trace_landscape(p, d, reach, steps, 0.0, select(INF, bh.h.t, bh.hit), WATER_ENDS);
    var h = land.h;
    if (h.hit && h.t <= bh.h.t) { bh.hit = false; }
    if (bh.hit) { h = bh.h; h.water_t = land.h.water_t; }
    let seen = glass_seen;
    var t = select(INF, h.t, h.hit);
    let wet = land.h.water_t >= 0.0 && !starts_in_water(land.h) && land.h.water_t < t;
    if (wet) { t = land.h.water_t; }
    var c: vec3<f32>;
    if (t >= INF) {
        c = sky(p, d);
    } else {
        let q = p + d * t;
        // in the picture already?
        var known = 0.0;
        let s = ssr_pixel(q);
        let res = vec2<f32>(P.resolution.xy);
        if (s.z > 0.0 && all(s.xy > vec2<f32>(0.0)) && all(s.xy < res - 1.0)) {
            let at = vec2<i32>(round(s.xy));
            let there = textureLoad(depth_in, at, 0).x;
            let scale = select(lod_scale(land.k), 1.0, bh.hit);
            if (there > 0.0 && abs(there - s.z) < max(1.2 * scale, 0.012 * s.z)) {
                let edge = min(s.xy, res - 1.0 - s.xy) / (0.06 * res.y);
                known = clamp(min(edge.x, edge.y), 0.0, 1.0);
                c = min(textureLoad(scene_in, at, 0).rgb, vec3<f32>(24.0));
            }
        }
        if (known < 1.0) {
            var made: vec3<f32>;
            if (wet) {
                let open = sky_column(q + vec3<f32>(0.0, 0.05, 0.0));
                let f = 0.04 + 0.96 * pow(1.0 - clamp(abs(d.y), 0.0, 1.0), 5.0);
                made = (vec3<f32>(0.02, 0.20, 0.26) * sky_fill(1.0) * 2.4 * (1.0 - f) + sky_base(vec3<f32>(d.x, abs(d.y), d.z)) * f) * open;
            } else {
                made = mirror_shade(h, q, d, land.k, bh, rays, px, steps);
            }
            made = mix(made, air_colour(d), air_scatter(t * 0.1 / DM, q.y * 0.1 / DM));
            c = mix(made, c, known);
        }
    }
    if (seen != 0u) { c *= palette[256u + seen].rgb; }
    return vec4<f32>(mirror_flames(p, d, t, c), t);
}

// A random number 0..1 for pixel `px`, this frame, draw `k`. (No
// frame may repeat an earlier one shifted by a few pixels: that would show
// as stripes in the temporal blend.)
fn noise_px(px: vec2<u32>, k: u32) -> f32 {
    var h = px.x * 0x9E3779B1u;
    h = ((h ^ (h >> 15u)) + px.y) * 0x85EBCA77u;
    h = ((h ^ (h >> 13u)) + P.resolution.z * 64u + k) * 0xC2B2AE3Du;
    h = (h ^ (h >> 16u)) * 0x27D4EB2Fu;
    h = h ^ (h >> 15u);
    return f32(h & 0xFFFFFFu) / 16777216.0;
}

// Reflected share of light meeting a surface at cosine c.
fn fresnel(f0: f32, c: f32) -> f32 {
    return f0 + (1.0 - f0) * pow(1.0 - clamp(c, 0.0, 1.0), 5.0);
}

// The mirror direction off normal n, scattered over a cone for a rough
// surface (the temporal blend averages it). Never into the surface.
fn mirror_dir(d: vec3<f32>, n: vec3<f32>, rough: f32, px: vec2<u32>) -> vec3<f32> {
    var r = reflect(d, n);
    if (rough > 0.0) {
        let a = noise_px(px, 41u) * 6.2832;
        let z = noise_px(px, 42u) * 2.0 - 1.0;
        let k = sqrt(max(1.0 - z * z, 0.0));
        r += vec3<f32>(k * cos(a), z, k * sin(a)) * (rough * rough * sqrt(noise_px(px, 43u)));
    }
    let into = dot(r, n);
    if (into < 0.02) { r += n * (0.02 - into); }
    return normalize(r);
}

// A cell's own slight tilt: hand-cast glass and laid stone are never flat
// from cell to cell, so a mirror image breaks up along the voxels.
fn cell_tilt(cell: vec3<f32>, n: vec3<f32>, amount: f32) -> vec3<f32> {
    let c = vec3<i32>(floor(cell));
    let v = vec3<f32>(hash3(c), hash3(c + vec3<i32>(31, 7, 13)), hash3(c + vec3<i32>(5, 43, 29))) - 0.5;
    return normalize(n + (v - n * dot(v, n)) * amount);
}

// Below this share of the light a mirror image is faint, below the next (a
// clean pane looked at squarely gives back 0.08) very faint, and below the
// last nobody sees it.
const FAINT: f32 = 0.3;
const VERY_FAINT: f32 = 0.15;
const UNSEEN: f32 = 0.005;
// Less frost than this gives no light of its own worth the rays.
const FROSTED: f32 = 0.1;

// What the pixels of each square are lent: for the two panes in front, then
// for the polished surface, how far away it is, its face and which of the
// two there are (LENT_*), its mirror image, and the light in its frost.
@group(0) @binding(39) var<storage, read_write> lent: array<vec4<u32>>;
const LENDS: u32 = 3u;
const LENT_IMAGE: u32 = 256u;
const LENT_GLOW: u32 = 512u;

// Rays wanted, and how many groups of RAY_GROUP there are of them. (Lanes of a
// group whose pixels want none would wait for those that do, so that a few
// rays strewn over the picture took as long as one for each pixel.) First
// those for what is lent, a pixel and a place (`lend_ask`), then the pixels
// that need rays of their own (`finish`).
struct Wanted {
    groups: atomic<u32>,
    count: atomic<u32>,
    rays: array<u32>,
};
@group(0) @binding(53) var<storage, read_write> wanted: Wanted;
const RAY_GROUP: u32 = 128u;

fn want(px: vec2<u32>, slot: u32) {
    let i = atomicAdd(&wanted.count, 1u);
    wanted.rays[i] = px.x | (px.y << 14u) | (slot << 28u);
    if (i % RAY_GROUP == 0u) { atomicAdd(&wanted.groups, 1u); }
}

// The pixel and the place of ray `i`.
fn wanted_ray(i: u32) -> vec3<u32> {
    let v = wanted.rays[i];
    return vec3<u32>(v & 0x3FFFu, (v >> 14u) & 0x3FFFu, v >> 28u);
}

fn squares() -> vec2<u32> { return (P.resolution.xy + 1u) / 2u; }

fn lent_by(square: vec2<u32>) -> u32 {
    return (square.y * squares().x + square.x) * LENDS;
}

// The square of each four (a block) that makes very faint images for all of
// them this frame: each in its turn, once each of its pixels had one.
fn block_turn() -> vec2<u32> {
    let round = P.resolution.z >> 2u;
    return vec2<u32>(round & 1u, ((round >> 1u) ^ round) & 1u);
}

// Whether what is lent is of the surface here.
fn is_lent(v: vec4<u32>, kind: u32, face: u32, t: f32) -> bool {
    return (v.y & (kind | 0xFFu)) == (kind | face) && abs(bitcast<f32>(v.x) - t) < 0.03 * t + 1.0;
}

// The image lent to pixel `px` in place `slot` for `m`, in w whether there is
// one. A very faint one is of any of the blocks close by, so that the blocks do
// not show. A rough surface scatters what it shows, each ray its own way: there
// neighbours that all took the same one would show as blotches, so each takes
// one from somewhere round it.
fn borrowed(px: vec2<u32>, slot: u32, m: Image) -> vec4<f32> {
    let swing = vec2<f32>(noise_px(px, 51u), noise_px(px, 52u)) * 2.0 - 1.0;
    let stray = 10.0 * m.rough;
    let much = brightest(m.share);
    for (var i = select(2, 0, much > VERY_FAINT); i < 8; i++) {
        // the square near by and its own, then the same of the blocks, then
        // the blocks beside it
        let beside = vec2<f32>(select(0.0, f32(2 * i - 9) * 4.0, i == 4 || i == 5), select(0.0, f32(2 * i - 13) * 4.0, i > 5));
        let away = select(select(beside, swing * (2.0 + stray), i == 2), swing * stray, i == 0);
        let from_px = vec2<f32>(px) + 0.5 + away;
        if (any(from_px < vec2<f32>(0.0)) || any(from_px >= vec2<f32>(P.resolution.xy))) { continue; }
        let square = select(vec2<u32>(from_px) / 4u * 2u + block_turn(), vec2<u32>(from_px) / 2u, i < 2);
        if (any(square >= squares())) { continue; }
        let loan = lent[lent_by(square) + slot];
        if (is_lent(loan, LENT_IMAGE, m.face, m.t)) { return vec4<f32>(unpack_light(loan.z), 1.0); }
    }
    return vec4<f32>(0.0);
}

// Whether the square `square` makes the image `m` for others.
fn lends(square: vec2<u32>, m: Image) -> bool {
    let much = brightest(m.share);
    return much > UNSEEN && much <= FAINT && (much > VERY_FAINT || all((square & vec2<u32>(1u)) == block_turn()));
}

// A colour in one word: nine bits each and an exponent for the three.
fn pack_light(c: vec3<f32>) -> u32 {
    let v = clamp(c, vec3<f32>(0.0), vec3<f32>(65000.0));
    let e = clamp(floor(log2(max(max(v.x, max(v.y, v.z)), 1e-9)) + 1.002), -15.0, 16.0);
    let k = vec3<u32>(min(round(v * exp2(9.0 - e)), vec3<f32>(511.0)));
    return k.x | (k.y << 9u) | (k.z << 18u) | (u32(e + 15.0) << 27u);
}

fn unpack_light(v: u32) -> vec3<f32> {
    return vec3<f32>(vec3<u32>(v, v >> 9u, v >> 18u) & vec3<u32>(511u)) * exp2(f32(v >> 27u) - 24.0);
}

fn brightest(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b));
}

// A face in seven bits: which way it looks in the grid it is in, and whether
// that is a body's.
fn face_name(n: vec3<i32>, of_body: bool) -> u32 {
    let side = vec3<u32>(n + vec3<i32>(1));
    return side.x | (side.y << 2u) | (side.z << 4u) | select(0u, 64u, of_body);
}

// The light a frosted pane catches, from either side.
fn frost_light(hp: vec3<f32>, dir: vec3<f32>, n: vec3<f32>, t: f32, through: f32, px: vec2<u32>, max_steps: u32) -> vec3<f32> {
    let sun = normalize(P.sun_dir.xyz);
    let side = select(-n, n, dot(n, sun) > 0.0);
    let back = hp + dir * (through + 0.05);
    let lit_at = select(back, hp + n * 0.05, dot(side, n) > 0.0);
    // (not tinted: the glass on the sun's way there is the pane)
    // (spread over a few cells, as the light is inside the glass)
    let across = cross(side, normalize(vec3<f32>(0.31, 0.83, 0.46)));
    let spot = across * (noise_px(px, 48u) * 8.0 - 4.0) + cross(side, across) * (noise_px(px, 49u) * 8.0 - 4.0);
    var light = mirror_sun(lit_at + spot, side, false) * 0.55;
    light += sky_fill(0.5) * 0.35 * max(sky_column(hp + n * 0.05), sky_column(back));
    if (P.lights.w > 0 && t < 120.0 * DM) {
        // one side a frame
        let rear = noise_px(px, 47u) < 0.5;
        light += 1.1 * glow_light(select(hp, back, rear), select(n, -n, rear), select(hp + n * 0.02, back, rear), px, max_steps, 0.1 * dot(light, vec3<f32>(0.2126, 0.7152, 0.0722)));
    }
    return light;
}

// What is seen through a pixel: where its ray ends, what it goes through and
// what is drawn in front.
struct Sight {
    dir: vec3<f32>,
    t: f32,         // the surface, INF for none
    surface: vec4<u32>, // (trace.wgsl `hits`, the second half)
    cell: vec3<i32>,
    depth: vec4<f32>,
    fx_t: f32,      // grass, particles and flames
    glassy: bool,
    shine: f32,     // of the surface, 0 for one behind something drawn
};

fn sight_of(px: vec2<u32>) -> Sight {
    var s: Sight;
    let gi = (px.y * P.resolution.x + px.x) * 2u;
    s.surface = hits[gi + 1u];
    if (s.surface.z == HIT_DONE) { return s; }
    s.glassy = HAS_GLASS && ((s.surface.z >> 28u) & 1u) != 0u;
    s.shine = f32(s.surface.z >> 29u) / 7.0;
    if (!s.glassy && s.shine == 0.0) { return s; }
    s.t = bitcast<f32>(hits[gi].x);
    s.cell = unpack_cell(s.surface.xy);
    s.depth = textureLoad(depth_in, vec2<i32>(px), 0);
    s.dir = view_direction(px, P.jitter.xy);
    let z = textureLoad(fx_depth, vec2<i32>(px), 0);
    s.fx_t = select(INF, FX_NEAR / max(z * dot(s.dir, P.cam_fwd.xyz), 1e-12), z > 0.0);
    if (s.fx_t <= s.t || s.depth.x < s.t - 0.01) { s.shine = 0.0; }
    return s;
}

// A mirror image wanted: the ray that shows it, and what it is a part of.
struct Image {
    p: vec3<f32>,
    d: vec3<f32>,
    rough: f32,
    lit: bool,         // worth the shadows of the lights in it
    share: vec3<f32>,  // of the light, in the pixel
    face: u32,
    t: f32,
};

fn trace_image(m: Image, px: vec2<u32>) -> vec3<f32> {
    return min(mirror(m.p, m.d, m.rough, m.lit, px, u32(P.grid_dims.w)).rgb, vec3<f32>(60000.0));
}

// The image in the polished surface at the end of the ray, over what is left
// of its own colour (1 less that share for a coat, less for metal).
struct Polish {
    image: Image,
    own: f32,
};

fn polish_of(s: Sight, px: vec2<u32>) -> Polish {
    var r: Polish;
    let mat = s.surface.z & 0xFFFFu;
    let normal = vec3<i32>(vec3<u32>(s.surface.z >> 16u, s.surface.z >> 18u, s.surface.z >> 20u) & vec3<u32>(3u)) - vec3<i32>(1);
    let of_body = ((s.surface.z >> 27u) & 1u) != 0u;
    var n = vec3<f32>(normal);
    if (of_body) { n = to_world_dir(bodies[s.surface.w & 0xFFFFFFu], n); }
    let finish_of = palette[256u + mat];
    let rough = finish_of.x;
    let tilted = cell_tilt(vec3<f32>(s.cell), n, 0.005 + 0.05 * rough);
    let c = -dot(s.dir, tilted);
    if (finish_of.y > 0.5) {
        let metal = palette[mat].rgb;
        let tint = metal / max(brightest(metal), 0.02) * 0.86;
        let k = s.shine * mix(0.82, 0.42, rough);
        r.own = 1.0 - k;
        r.image.share = mix(tint, vec3<f32>(1.0), fresnel(0.0, c)) * k;
    } else {
        // a rougher coat spreads the glancing glare out
        let f = fresnel(0.05, c) * mix(1.0, 0.45, rough) * s.shine;
        r.own = 1.0 - f;
        r.image.share = vec3<f32>(f);
    }
    r.image.p = P.cam_pos.xyz + s.dir * s.t + n * 0.02;
    r.image.d = mirror_dir(s.dir, tilted, rough, px);
    r.image.rough = rough;
    r.image.lit = s.t < 80.0 * DM && (finish_of.y > 0.5 || fresnel(0.05, c) * s.shine > 0.15);
    r.image.face = face_name(normal, of_body);
    r.image.t = s.t;
    return r;
}

// The way through the panes: how much of the light is left behind those
// passed, and where the last one ended.
struct Through {
    left: vec3<f32>,
    out_t: f32,
};

// What a pane gives back: the normal it does that by and the share of both
// its faces. No glare between two panes that touch, nor under water.
fn pane_glare(p: Pane, way: Through, s: Sight, frost: f32, fp: f32) -> vec4<f32> {
    if (p.t <= way.out_t + 0.05 || p.t >= s.depth.x || all(p.normal == vec3<i32>(0))) { return vec4<f32>(p.n, 0.0); }
    let n = cell_tilt(vec3<f32>(p.cell), p.n, (0.004 + 0.05 * frost) * (1.0 - smoothstep(0.7, 2.0, fp)));
    let one = fresnel(0.04, -dot(s.dir, n));
    return vec4<f32>(n, 2.0 * one / (1.0 + one));
}

// The image in pane `i` on the way, whose glare that is.
fn pane_image(p: Pane, i: i32, glare: vec4<f32>, left: vec3<f32>, frost: f32, s: Sight, px: vec2<u32>) -> Image {
    var r: Image;
    r.p = P.cam_pos.xyz + s.dir * p.t + p.n * 0.02;
    r.d = mirror_dir(s.dir, glare.xyz, 0.55 * frost, px);
    r.rough = 0.5 * frost;
    r.lit = i == 0 && glare.w > 0.15 && p.t < 60.0 * DM;
    r.share = left * glare.w;
    r.face = face_name(p.normal, p.body >= 0);
    r.t = p.t;
    return r;
}

// Whether a second pane shows the image of the one before again: a faint one
// in line with it.
fn shown_again(i: i32, m: Image, before: u32) -> bool {
    return i == 1 && brightest(m.share) < 0.15 && m.face == before;
}

fn behind_pane(way: Through, p: Pane, frost: f32, glare: f32) -> Through {
    return Through(way.left * glass_clear(p.m, p.through) * ((1.0 - glare) * (1.0 - 0.35 * frost)), p.t + p.through);
}

// What pixel `px` lends its square: ask for the rays that takes (`make` false),
// or follow the one for place `slot`.
fn lend(px: vec2<u32>, make: bool, slot: u32) {
    let square = px / 2u;
    let at = lent_by(square);
    if (!make) {
        for (var i = 0u; i < LENDS; i++) { lent[at + i] = vec4<u32>(0u); }
    }
    if (any(px >= P.resolution.xy)) { return; }
    let s = sight_of(px);
    if (s.shine > 0.0 && (!make || slot == 2u)) {
        let m = polish_of(s, px).image;
        if (make) {
            lent[at + 2u] = vec4<u32>(bitcast<u32>(m.t), m.face | LENT_IMAGE, pack_light(trace_image(m, px)), 0u);
            return;
        }
        if (lends(square, m)) { want(px, 2u); }
    }
    if (!s.glassy) { return; }
    let spread = 2.0 * P.cam_pos.w / f32(P.resolution.y);
    var crossed = panes_crossed(px);
    var way = Through(vec3<f32>(1.0), -INF);
    var before = 0xFFu;
    for (var i = 0; i < 2; i++) {
        let p = next_pane(&crossed, P.cam_pos.xyz, s.dir, min(s.depth.y, s.fx_t));
        if (!p.hit) { break; }
        let frost = palette[256u + p.m].w;
        let glare = pane_glare(p, way, s, frost, p.t * spread / lod_scale(p.lvl));
        if (glare.w > 0.0) {
            let m = pane_image(p, i, glare, way.left, frost, s, px);
            let image = lends(square, m) && !shown_again(i, m, before);
            if (!make) {
                if (image || frost > FROSTED) { want(px, u32(i)); }
            } else if (u32(i) == slot) {
                var v = vec4<u32>(bitcast<u32>(p.t), m.face, 0u, 0u);
                if (image) {
                    v.y |= LENT_IMAGE;
                    v.z = pack_light(trace_image(m, px));
                }
                if (frost > FROSTED) {
                    v.y |= LENT_GLOW;
                    v.w = pack_light(frost_light(P.cam_pos.xyz + s.dir * p.t, s.dir, p.n, p.t, p.through, px, u32(P.grid_dims.w)));
                }
                lent[at + slot] = v;
                return;
            }
            before = m.face;
        }
        way = behind_pane(way, p, frost, glare.w);
    }
}

@compute @workgroup_size(8, 8, 1)
fn lend_ask(@builtin(global_invocation_id) gid: vec3<u32>) {
    // the pixel whose turn it is
    if (all(gid.xy < squares())) { lend(gid.xy * 2u + lending_turn(), false, 0u); }
}

@compute @workgroup_size(128, 1, 1)
fn lend_make(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= atomicLoad(&wanted.count)) { return; }
    let ray = wanted_ray(gid.x);
    lend(ray.xy, true, ray.z);
}

// Finish pixel `px`. False, and nothing done, when it takes rays of its own
// and `own` does not allow them.
fn finish_pixel(px: vec2<u32>, own: bool) -> bool {
    let s = sight_of(px);
    if (!s.glassy && s.shine == 0.0) { return true; }
    let o = P.cam_pos.xyz;
    let at = vec2<i32>(px);
    let loans = lent_by(px / 2u);
    let scene = textureLoad(scene_in, at, 0);
    var col = scene.rgb;
    var mark = scene.a; // (for taa.wgsl)

    if (s.shine > 0.0) {
        let polish = polish_of(s, px);
        if (brightest(polish.image.share) > UNSEEN) {
            var image: vec3<f32>;
            var loan = vec4<f32>(0.0);
            if (brightest(polish.image.share) <= FAINT) { loan = borrowed(px, 2u, polish.image); }
            if (loan.w > 0.0) {
                image = loan.rgb;
            } else if (own) {
                image = trace_image(polish.image, px);
            } else {
                return false;
            }
            col = col * polish.own + image * polish.image.share;
        }
    }

    if (s.glassy) {
        let spread = 2.0 * P.cam_pos.w / f32(P.resolution.y); // pixel size at one cell
        var crossed = panes_crossed(px);
        var way = Through(vec3<f32>(1.0), -INF);
        var glare = vec3<f32>(0.0);
        var blur = 0.0;
        var blur_t = INF;
        var first: Pane;
        first.hit = false;
        // the image in the pane before, and that one's face
        var image = vec3<f32>(0.0);
        var before = 0xFFu;
        for (var i = 0; i < 4; i++) {
            let p = next_pane(&crossed, o, s.dir, min(s.depth.y, s.fx_t));
            if (!p.hit) { break; }
            if (i == 0) { first = p; }
            let frost = palette[256u + p.m].w;
            let fp = p.t * spread / lod_scale(p.lvl);
            let mirrors = pane_glare(p, way, s, frost, fp);
            if (mirrors.w > 0.0) {
                if (fp < 1.6) {
                    let edge = exposed_glass(p);
                    if (edge.w > 0.0) {
                        // Light entering a cut face follows a longer path
                        // through the sheet. Its orientation determines
                        // which lip catches the sun and which stays dark.
                        let area = edge.w * (1.0 - smoothstep(0.6, 1.6, fp));
                        let tint = glass_clear(p.m, 2.5 * DM);
                        let rim = min(0.72, 0.48 * area) * (1.0 - mirrors.w);
                        let daylight = sky_fill(0.5 + 0.5 * edge.y) + 0.55 * mirror_sun(o + s.dir * p.t, edge.xyz, false);
                        glare += way.left * rim * tint * daylight;
                        way.left *= mix(vec3<f32>(1.0), tint, 0.4 * area) * (1.0 - rim);
                    }
                }
                if (i < 2) {
                    let m = pane_image(p, i, mirrors, way.left, frost, s, px);
                    if (brightest(m.share) > UNSEEN) {
                        if (!shown_again(i, m, before)) {
                            var loan = vec4<f32>(0.0);
                            if (brightest(m.share) <= FAINT) { loan = borrowed(px, u32(i), m); }
                            if (loan.w > 0.0) {
                                image = loan.rgb;
                            } else if (own) {
                                image = trace_image(m, px);
                            } else {
                                return false;
                            }
                        }
                        let half_way = o.y + 0.5 * s.dir.y * p.t;
                        glare += m.share * mix(image, air_colour(s.dir), air_scatter(p.t * 0.1 / DM, half_way * 0.1 / DM));
                    }
                    if (frost > FROSTED) {
                        // the pane itself catches light, from either side
                        // (at its edge nobody lends that: the sky's share)
                        let loan = lent[loans + u32(i)];
                        var glow: vec3<f32>;
                        if (is_lent(loan, LENT_GLOW, m.face, p.t)) {
                            glow = unpack_light(loan.w);
                        } else {
                            glow = sky_fill(0.5) * 0.35 * sky_column(m.p);
                        }
                        glare += way.left * palette[p.m].rgb * glow * (frost * 0.7 * (1.0 - mirrors.w));
                    }
                    before = m.face;
                }
                if (frost > FROSTED) {
                    if (mark >= 1.0) { mark = max(mark, 1.0 + 0.5 * frost); }
                    if (blur == 0.0) { blur_t = p.t; }
                    blur = max(blur, frost);
                }
            }
            way = behind_pane(way, p, frost, mirrors.w);
        }
        if (first.hit) {
            var behind = pane_background(first, s.dir, min(s.fx_t, s.depth.x), col);
            if (blur > 0.05) { behind = frosted(px, blur, blur_t, s.depth.x, spread, col); }
            col = behind * way.left + glare;
            col = mark_edit(col, first.cell, first.normal, first.n, o + s.dir * first.t, first.p, first.body, first.lvl);
        }
    }
    textureStore(out_tex, at, vec4<f32>(col, mark));
    return true;
}

// What is seen through frost at `t`: what lies close behind the pane stays
// sharper than what is far.
fn frosted(px: vec2<u32>, blur: f32, t: f32, behind_t: f32, spread: f32, col: vec3<f32>) -> vec3<f32> {
    let gap = max(min(behind_t, 200.0 * DM) - t, 0.0);
    let r = blur * 0.16 * gap / (t + gap) / spread;
    let swing = noise_px(px, 44u) * 6.2832;
    var sum = col;
    var weight = 1.0;
    for (var i = 0; i < 10; i++) {
        let a = f32(i) * 2.39996 + swing;
        let q = vec2<i32>(px) + vec2<i32>(round(vec2<f32>(cos(a), sin(a)) * (r * sqrt((f32(i) + 0.7) / 10.0))));
        if (any(q < vec2<i32>(0)) || any(q >= vec2<i32>(P.resolution.xy))) { continue; }
        if (textureLoad(depth_in, q, 0).x < t) { continue; }
        sum += min(textureLoad(scene_in, q, 0).rgb, vec3<f32>(12.0));
        weight += 1.0;
    }
    return sum / weight;
}

@compute @workgroup_size(8, 8, 1)
fn finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= P.resolution.xy)) { return; }
    if (!finish_pixel(gid.xy, false)) { want(gid.xy, 0u); }
}

@compute @workgroup_size(128, 1, 1)
fn finish_own(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= atomicLoad(&wanted.count)) { return; }
    finish_pixel(wanted_ray(gid.x).xy, true);
}
