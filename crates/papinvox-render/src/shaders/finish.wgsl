// What glass and polished surfaces add, after everything else is drawn (so
// grass, particles and flames show through a window and behind a mirror
// image too). Only the pixels main_hit and main marked are worked on:
//
// * Glass: the camera's ray went straight through it. Walk the panes on it
//   from the front; each tints what lies behind by how far the ray runs in
//   it, mirrors its surroundings (more at a slant) and, frosted, blurs what
//   is behind and catches the light.
// * Polished surfaces get a mirror image on top of their own colour.
//
// A mirror image is a traced ray. Where its end is in view the picture
// itself gives the colour, anywhere else it is shaded here, plainly.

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
    let q=p.cell+d;
    if p.body<0 {return land_mat(q,p.lvl)==p.m;}
    let b=bodies[u32(p.body)];
    return mat_at(q,b.dims.xyz,u32(b.dims.w))==p.m;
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

fn body_glass(p: vec3<f32>, d: vec3<f32>, cell: vec3<i32>, m: u32, b: Body) -> f32 {
    let zero = d == vec3<f32>(0.0);
    let inv = select(vec3<f32>(1.0) / select(d, vec3<f32>(1.0), zero), vec3<f32>(INF), zero);
    let step = vec3<i32>(sign(d));
    var c = cell;
    var t = 0.0;
    for (var i = 0; i < 64; i++) {
        let tm = next_t(c, 1, step, p, inv);
        t = min(tm.x, min(tm.y, tm.z));
        c += step * select(vec3<i32>(0), vec3<i32>(1), tm == vec3<f32>(t));
        if (mat_at(c, b.dims.xyz, u32(b.dims.w)) != m) { break; }
    }
    return max(t, 0.0);
}

// The first pane on the camera's ray past `from_t`, before `t_end`.
fn next_pane(o: vec3<f32>, d: vec3<f32>, from_t: f32, t_end: f32, max_steps: u32) -> Pane {
    var r: Pane;
    r.hit = false;
    r.body = -1;
    let q = o + d * from_t;
    let reach = max(camera_reach() - from_t, 1.0);
    let near = max(3.0 * f32(max(P.resolution.w, 1u)) - from_t, 0.0);
    pass_glass = false;
    lod_sway = true;
    let left = t_end - from_t;
    let bh = trace_bodies(q, d, max_steps, left, false);
    let stop_at = select(left, bh.h.t, bh.hit);
    var land: LodHit;
    skip_air = true;
    land = trace_landscape(q, d, reach, max_steps, near, stop_at);
    skip_air = false;
    lod_sway = false;
    pass_glass = true;
    if (land.h.hit && land.h.t < stop_at) {
        if (!is_glass(land.h.mat)) { return r; }
        r.hit = true;
        r.t = from_t + land.h.t;
        r.m = land.h.mat;
        r.normal = land.h.normal;
        r.n = vec3<f32>(land.h.normal);
        r.cell = land.h.cell;
        r.lvl = land.k;
        r.p = land_frame(o + d * r.t, land.k);
        var scale = 1.0;
        if (land.k >= 0) { scale = lod_scale(land.k); }
        r.through = land_glass(r.p, d, r.cell, r.m, r.lvl) * scale;
    } else if (bh.hit && is_glass(bh.h.mat)) {
        let b = bodies[bh.idx];
        r.hit = true;
        r.t = from_t + bh.h.t;
        r.m = bh.h.mat;
        r.normal = bh.h.normal;
        r.n = to_world_dir(b, vec3<f32>(bh.h.normal));
        r.cell = bh.h.cell;
        r.lvl = -1;
        r.body = i32(bh.idx);
        r.p = bh.lo + bh.ld * bh.h.t;
        r.through = body_glass(r.p, bh.ld, r.cell, r.m, b);
    }
    return r;
}

// Sunlight on a surface seen in a mirror or on a pane: the sun map where it
// reaches, mostly sunlit land past it.
fn mirror_sun(p: vec3<f32>, n: vec3<f32>, tinted: bool) -> vec3<f32> {
    let sun = normalize(P.sun_dir.xyz);
    let ndl = dot(n, sun);
    if (ndl <= 0.0) { return vec3<f32>(0.0); }
    var lit = 0.0;
    if (sun.y > 0.15) { lit = face_sun(p, n); }
    if (lit < 0.0) { lit = 0.7; }
    if (P.misc.y == 0) { lit = 1.0; }
    if (lit <= 0.0) { return vec3<f32>(0.0); }
    var c = sun_light(sun) * (ndl * lit);
    if (tinted && glass_near()) { c *= glass_sun(p); }
    return c;
}

// How much of the sky a point in the land sees, plainly.
fn mirror_sky(p: vec3<f32>) -> f32 {
    if (all(p >= vec3<f32>(0.0)) && all(p < vec3<f32>(P.grid_dims.xyz * 8))) { return open_column(p); }
    if (P.lod_head.y == 1) { return near_open_column(p); }
    return 1.0;
}

// The colour of what a mirror ray met, for what is not in the picture.
fn mirror_shade(h: Hit, p: vec3<f32>, d: vec3<f32>, lvl: i32, bh: BodyHit, rays: bool, px: vec2<u32>, max_steps: u32) -> vec3<f32> {
    var n = vec3<f32>(h.normal);
    var frame = land_frame(p, lvl);
    var cell = vec3<f32>(h.cell) + 0.5;
    var scale = 1.0;
    if (bh.hit) {
        let b = bodies[bh.idx];
        n = to_world_dir(b, n);
        frame = bh.lo + bh.ld * h.t;
        cell += vec3<f32>(b.r0.w, b.r1.w, b.r2.w);
    } else {
        if (lvl >= 0) {
            scale = lod_scale(lvl);
            cell = (cell + lod_corner(lvl)) * scale;
        }
        cell += vec3<f32>(L.origin.xyz);
    }
    if (all(h.normal == vec3<i32>(0))) { n = -d; }
    let pal = palette[h.mat];
    let flags = u32(pal.w);
    var albedo = pal.rgb;
    var emission = vec3<f32>(0.0);
    if ((flags & MAT_FLAG_LOOK) != 0u && L.flags.x != 0u && !MAP_LIGHTING) {
        let delta = clamp(frame - vec3<f32>(h.cell), vec3<f32>(0.0), vec3<f32>(1.0)) - 0.5;
        let lk = look_eval(h.mat, cell, cell + delta * scale, vec3<f32>(h.normal), n, pal.rgb, max(scale, 1.0));
        albedo = lk.albedo;
        emission = lk.emission;
    }
    let off = p + n * 0.05;
    let open = mirror_sky(off);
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

// What a mirror at p shows along d. `rays`: strong enough that what it
// shows should have the shadows of the lights there too.
fn mirror(p: vec3<f32>, d: vec3<f32>, rough: f32, rays: bool, px: vec2<u32>, max_steps: u32) -> vec3<f32> {
    let dm = f32(max(P.resolution.w, 1u));
    pass_glass = true;
    glass_seen = 0u;
    if (rough > 0.25 && !rays) {
        // A faint image smeared by frost is no more than broad colours: the
        // sky above, the lit land below (lamps reach the pane by frost_light).
        let land_tone = vec3<f32>(0.16, 0.19, 0.11) * (sky_fill(1.0) + sun_light(normalize(P.sun_dir.xyz)) * 0.35);
        return mix(land_tone, sky_base(d), smoothstep(-0.12, 0.3, d.y)) * mirror_sky(p);
    }
    let reach = min(camera_reach(), 240.0 * dm);
    let steps = min(max_steps, 320u);
    var bh = trace_bodies(p, d, steps, INF, false);
    let land = trace_landscape(p, d, reach, steps, 0.0, select(INF, bh.h.t, bh.hit));
    var h = land.h;
    if (h.hit && h.t <= bh.h.t) { bh.hit = false; }
    if (bh.hit) { h = bh.h; h.water_t = land.h.water_t; }
    let seen = glass_seen;
    var t = select(INF, h.t, h.hit);
    let wet = land.h.water_t >= 0.0 && land.h.water_t < t;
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
            var scale = 1.0;
            if (land.k >= 0 && !bh.hit) { scale = lod_scale(land.k); }
            if (there > 0.0 && abs(there - s.z) < max(1.2 * scale, 0.012 * s.z)) {
                let edge = min(s.xy, res - 1.0 - s.xy) / (0.06 * res.y);
                known = clamp(min(edge.x, edge.y), 0.0, 1.0);
                c = min(textureLoad(scene_in, at, 0).rgb, vec3<f32>(24.0));
            }
        }
        if (known < 1.0) {
            var made: vec3<f32>;
            if (wet) {
                let open = mirror_sky(q + vec3<f32>(0.0, 0.05, 0.0));
                let f = 0.04 + 0.96 * pow(1.0 - clamp(abs(d.y), 0.0, 1.0), 5.0);
                made = (vec3<f32>(0.02, 0.20, 0.26) * sky_fill(1.0) * 2.4 * (1.0 - f) + sky_base(vec3<f32>(d.x, abs(d.y), d.z)) * f) * open;
            } else {
                made = mirror_shade(h, q, d, land.k, bh, rays && !MAP_LIGHTING, px, steps);
            }
            made = mix(made, air_colour(d), air_scatter(t * 0.1 / dm, q.y * 0.1 / dm));
            c = mix(made, c, known);
        }
    }
    if (seen != 0u) { c *= palette[256u + seen].rgb; }
    return mirror_flames(p, d, t, c);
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

// A faint mirror image (a window looked at straight on gives back a twelfth
// of the light) is traced for one pixel in four, another one each frame, and
// lent to the three beside it. Those rays are traced by a pass of their own
// (finish_lend), one invocation a square, before the one that finishes the
// pixels: traced among the rest of the finish, few of a tile's invocations
// had a ray and the others waited for them.
@group(0) @binding(39) var<storage, read_write> far: array<vec4<u32>>;
// Below this share of the light a pane's mirror image is faint.
const FAINT: f32 = 0.3;

// The rays the pixels of a tile need of their own are gathered first and then
// shared out among its invocations, so the GPU traces them side by side
// however few of the pixels need one.
struct MirrorRay {
    x: f32,
    y: f32,
    z: f32,
    dir: u32, // octahedral, two snorm16
    who: u32, // the pixel in its tile, its shadows (bit 8), the roughness (16..)
};
const MIRRORS: u32 = 400u;
const NO_MIRROR: u32 = 0xFFFFu;
var<workgroup> mirror_count: atomic<u32>;
var<workgroup> mirror_rays: array<MirrorRay, 400>;
var<workgroup> mirror_light: array<vec2<u32>, 400>;
// For both panes of the pixel that lends to its square: how far it is and
// its face and ray (NO_MIRROR: none; from MIRRORS on: the faint image
// finish_lend traced, in lent_light).
var<workgroup> lent_t: array<f32, 128>;
var<workgroup> lent_ray: array<u32, 128>;
var<workgroup> lent_light: array<vec2<u32>, 128>;
// The light caught in both panes when they are frosted, and what it takes to
// work it out: the pixel, the pane's place along its ray and how far the ray
// goes in it.
struct FrostJob {
    t: f32,
    through: f32,
    face: u32,
    who: u32, // the pixel in its tile, which pane (bit 8)
};
var<workgroup> frost_count: atomic<u32>;
var<workgroup> frost_jobs: array<FrostJob, 128>;
var<workgroup> lent_glow: array<vec2<u32>, 128>;
// Less frost than this gives no light of its own worth the rays.
const FROSTED: f32 = 0.1;

fn pack_dir(d: vec3<f32>) -> u32 {
    let k = d.xy / (abs(d.x) + abs(d.y) + abs(d.z));
    let fold = (1.0 - abs(k.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), k >= vec2<f32>(0.0));
    return pack2x16snorm(select(fold, k, d.z >= 0.0));
}

fn unpack_dir(v: u32) -> vec3<f32> {
    let k = unpack2x16snorm(v);
    var d = vec3<f32>(k, 1.0 - abs(k.x) - abs(k.y));
    let t = max(-d.z, 0.0);
    d.x += select(t, -t, d.x >= 0.0);
    d.y += select(t, -t, d.y >= 0.0);
    return normalize(d);
}

fn ask_mirror(p: vec3<f32>, d: vec3<f32>, rough: f32, rays: bool, pixel: u32) -> u32 {
    let i = atomicAdd(&mirror_count, 1u);
    if (i >= MIRRORS) { return NO_MIRROR; }
    mirror_rays[i] = MirrorRay(p.x, p.y, p.z, pack_dir(d), pixel | select(0u, 256u, rays) | (u32(clamp(rough, 0.0, 1.0) * 65535.0) << 16u));
    return i;
}

fn mirrored(i: u32) -> vec3<f32> {
    if (i >= MIRRORS + 128u) { return vec3<f32>(0.0); }
    var v: vec2<u32>;
    if (i >= MIRRORS) {
        v = lent_light[i - MIRRORS];
    } else {
        v = mirror_light[i];
    }
    return vec3<f32>(unpack2x16float(v.x), unpack2x16float(v.y).x);
}

// The light a frosted pane catches, from either side.
fn frost_light(hp: vec3<f32>, dir: vec3<f32>, n: vec3<f32>, t: f32, through: f32, px: vec2<u32>, max_steps: u32) -> vec3<f32> {
    let dm = f32(max(P.resolution.w, 1u));
    let sun = normalize(P.sun_dir.xyz);
    let side = select(-n, n, dot(n, sun) > 0.0);
    let back = hp + dir * (through + 0.05);
    let lit_at = select(back, hp + n * 0.05, dot(side, n) > 0.0);
    // (not tinted: the glass on the sun's way there is the pane)
    // (spread over a few cells, as the light is inside the glass)
    let across = cross(side, normalize(vec3<f32>(0.31, 0.83, 0.46)));
    let spot = across * (noise_px(px, 48u) * 8.0 - 4.0) + cross(side, across) * (noise_px(px, 49u) * 8.0 - 4.0);
    var light = mirror_sun(lit_at + spot, side, false) * 0.55;
    light += sky_fill(0.5) * 0.35 * max(mirror_sky(hp + n * 0.05), mirror_sky(back));
    if (P.lights.w > 0 && !MAP_LIGHTING && t < 120.0 * dm) {
        // one side a frame
        let rear = noise_px(px, 47u) < 0.5;
        light += 1.1 * glow_light(select(hp, back, rear), select(n, -n, rear), select(hp + n * 0.02, back, rear), px, max_steps, 0.1 * dot(light, vec3<f32>(0.2126, 0.7152, 0.0722)));
    }
    return light;
}

// Whether the pane lent (its face and ray, how far it is) is the one here.
fn same_pane(lent: u32, lent_at: f32, face: u32, t: f32) -> bool {
    return (lent >> 16u) == face && abs(lent_at - t) < 0.03 * t + 1.0;
}

// The panes on the camera's ray, for finish_lend: the two in front, how far
// and which way each faces, and the ray that shows its mirror image. (finish
// walks them the same way, and finishes the pixel on the way.)
struct Walk {
    t: vec2<f32>,
    face: vec2<u32>,
    ray_p: array<vec3<f32>, 2>,
    ray_d: array<vec3<f32>, 2>,
    rough: vec2<f32>,
    asks: vec2<bool>,
    shadows: vec2<bool>,
};

var<private> w: Walk;

// Into `w`.
fn walk_panes(o: vec3<f32>, dir: vec3<f32>, g0: vec4<u32>, depth: vec4<f32>, fx_t: f32, px: vec2<u32>) {
    let max_steps = u32(P.grid_dims.w);
    let dm = f32(max(P.resolution.w, 1u));
    let spread = 2.0 * P.cam_pos.w / f32(P.resolution.y);
    let span = unpack2x16float(g0.w);
    let t_end = min(min(depth.y, fx_t), span.y);
    var from_t = span.x;
    var out_t = -INF;
    var left = vec3<f32>(1.0);
    for (var i = 0; i < 4; i++) {
        if (from_t >= t_end) { break; }
        let p = next_pane(o, dir, from_t, t_end, max_steps);
        if (!p.hit || p.t >= t_end) { break; }
        let frost = palette[256u + p.m].w;
        var f = 0.0;
        if (p.t > out_t + 0.05 && p.t < depth.x && any(p.normal != vec3<i32>(0))) {
            var scale = 1.0;
            if (p.lvl >= 0) { scale = lod_scale(p.lvl); }
            let n = cell_tilt(vec3<f32>(p.cell), p.n, (0.004 + 0.05 * frost) * (1.0 - smoothstep(0.7, 2.0, p.t * spread / scale)));
            let one = fresnel(0.04, -dot(dir, n));
            f = 2.0 * one / (1.0 + one);
            if (i < 2) {
                w.t[i] = p.t;
                let side = vec3<u32>(p.normal + vec3<i32>(1));
                w.face[i] = side.x | (side.y << 2u) | (side.z << 4u) | select(0u, 64u, p.body >= 0);
                w.ray_p[i] = o + dir * p.t + p.n * 0.02;
                w.ray_d[i] = mirror_dir(dir, n, 0.55 * frost, px);
                w.rough[i] = 0.5 * frost;
                let much = f * max(left.r, max(left.g, left.b));
                let again = i == 1 && much < 0.15 && w.face[0] == w.face[1];
                w.asks[i] = much > 0.005 && !again;
                w.shadows[i] = i == 0 && f > 0.15 && p.t < 60.0 * dm;
            }
        }
        left *= glass_clear(p.m, p.through) * ((1.0 - f) * (1.0 - 0.35 * frost));
        out_t = p.t + p.through;
        from_t = out_t + 0.005;
    }
}

// The pixel of its square whose rays are lent out this frame.
fn lending_turn() -> vec2<u32> {
    return vec2<u32>(P.resolution.z & 1u, ((P.resolution.z >> 1u) ^ P.resolution.z) & 1u);
}

// The faint mirror images of both panes of the pixel that lends to its
// square, into `far`: how far the pane is, its face, the light.
@compute @workgroup_size(8, 8, 1)
fn finish_lend(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = P.resolution.xy;
    let half = (res + 1u) / 2u;
    if (any(gid.xy >= half)) { return; }
    let slot = (gid.y * half.x + gid.x) * 2u;
    let px = gid.xy * 2u + lending_turn();
    var out = array<vec4<u32>, 2>(vec4<u32>(0u, 0xFFFFFFFFu, 0u, 0u), vec4<u32>(0u, 0xFFFFFFFFu, 0u, 0u));
    let gi = (px.y * res.x + px.x) * 2u;
    // (most squares have no glass: they write that they lend nothing)
    let g1z = select(HIT_DONE, hits[gi + 1u].z, HAS_GLASS && all(px < res));
    if (g1z != HIT_DONE && ((g1z >> 28u) & 1u) != 0u) {
        let g0 = hits[gi];
        let depth = textureLoad(depth_in, vec2<i32>(px), 0);
        if (depth.x >= 0.0) {
            let o = P.cam_pos.xyz;
            let dir = view_direction(px, P.jitter.xy);
            let z = textureLoad(fx_depth, vec2<i32>(px), 0);
            let fx_t = select(INF, FX_NEAR / max(z * dot(dir, P.cam_fwd.xyz), 1e-12), z > 0.0);
            walk_panes(o, dir, g0, depth, fx_t, px);
            for (var i = 0u; i < 2u; i++) {
                if (!w.asks[i]) { continue; }
                let c = min(mirror(w.ray_p[i], w.ray_d[i], w.rough[i], w.shadows[i], px, u32(P.grid_dims.w)), vec3<f32>(60000.0));
                out[i] = vec4<u32>(bitcast<u32>(w.t[i]), w.face[i] << 16u, pack2x16float(c.rg), pack2x16float(vec2<f32>(c.b, 0.0)));
            }
        }
    }
    far[slot] = out[0];
    far[slot + 1u] = out[1];
}

@compute @workgroup_size(16, 16, 1)
fn finish(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) tile: vec3<u32>) {
    let res = P.resolution.xy;
    let at = vec2<i32>(gid.xy);
    let pixel = lid.x + lid.y * 16u;
    let gi = (gid.y * res.x + gid.x) * 2u;
    var g0 = vec4<u32>(0u);
    var g1 = vec4<u32>(0u);
    var depth = vec4<f32>(-1.0);
    let inside = all(gid.xy < res);
    if (inside) {
        g0 = hits[gi];
        g1 = hits[gi + 1u];
        depth = textureLoad(depth_in, at, 0);
    }
    // (below 0: the HUD)
    let work = inside && g1.z != HIT_DONE && depth.x >= 0.0;
    let glassy = work && HAS_GLASS && ((g1.z >> 28u) & 1u) != 0u;
    let shine = select(0.0, f32(g1.z >> 29u) / 7.0, work);
    let hit_t = bitcast<f32>(g0.x);
    let o = P.cam_pos.xyz;
    let dir = view_direction(gid.xy, P.jitter.xy);
    let max_steps = u32(P.grid_dims.w);
    let dm = f32(max(P.resolution.w, 1u));
    let spread = 2.0 * P.cam_pos.w / f32(res.y); // pixel size at one cell
    // the pixel of its square whose rays are lent out this frame
    let lender = all((lid.xy & vec2<u32>(1u)) == lending_turn());
    let square = ((lid.y / 2u) * 8u + lid.x / 2u) * 2u;
    var fx_t = INF;
    var col = vec3<f32>(0.0);
    var mark = 0.0; // (for taa.wgsl)
    if (glassy || shine > 0.0) {
        // grass, particles and flames in front
        let z = textureLoad(fx_depth, at, 0);
        fx_t = select(INF, FX_NEAR / max(z * dot(dir, P.cam_fwd.xyz), 1e-12), z > 0.0);
        let scene = textureLoad(scene_in, at, 0);
        col = scene.rgb;
        mark = scene.a;
    }

    // what a polished surface keeps of its own colour and shows of the mirror
    var polish_ray = NO_MIRROR;
    var polish_own = 1.0;
    var polish_tint = vec3<f32>(0.0);
    if (shine > 0.0 && fx_t > hit_t && depth.x >= hit_t - 0.01) {
        let mat = g1.z & 0xFFFFu;
        let normal = vec3<i32>(vec3<u32>(g1.z >> 16u, g1.z >> 18u, g1.z >> 20u) & vec3<u32>(3u)) - vec3<i32>(1);
        var n = vec3<f32>(normal);
        if (((g1.z >> 27u) & 1u) != 0u) { n = to_world_dir(bodies[g1.w & 0xFFFFFFu], n); }
        let hp = o + dir * hit_t;
        let finish_of = palette[256u + mat];
        let rough = finish_of.x;
        let metal = finish_of.y > 0.5;
        let tilted = cell_tilt(vec3<f32>(unpack_cell(g1.xy)), n, 0.005 + 0.05 * rough);
        let rd = mirror_dir(dir, tilted, rough, gid.xy);
        let c = -dot(dir, tilted);
        let strong = metal || fresnel(0.05, c) * shine > 0.15;
        polish_ray = ask_mirror(hp + n * 0.02, rd, rough, strong && hit_t < 80.0 * dm, pixel);
        if (polish_ray == NO_MIRROR) {
            // (out of rays)
        } else if (metal) {
            let own = palette[mat].rgb;
            let tint = own / max(max(own.r, max(own.g, own.b)), 0.02) * 0.86;
            let k = shine * mix(0.82, 0.42, rough);
            polish_own = 1.0 - k;
            polish_tint = mix(tint, vec3<f32>(1.0), fresnel(0.0, c)) * k;
        } else {
            // a rougher coat spreads the glancing glare out
            let f = fresnel(0.05, c) * mix(1.0, 0.45, rough) * shine;
            polish_own = 1.0 - f;
            polish_tint = vec3<f32>(f);
        }
    }

    var left = vec3<f32>(1.0); // of what is behind the panes so far
    var glare = vec3<f32>(0.0);
    var blur = 0.0;
    var blur_t = INF;
    var first: Pane;
    first.hit = false;
    // the two panes in front: what each shows of its mirror image, and whose
    // ray gives it
    var pane_tint: array<vec3<f32>, 2>;
    var pane_t = vec2<f32>(INF);
    var pane_ray = vec2<u32>(NO_MIRROR);
    var pane_face = vec2<u32>(0u);
    // a ray of its own when nobody lends it one
    var own_p: array<vec3<f32>, 2>;
    var own_d: array<vec3<f32>, 2>;
    var own_rough = vec2<f32>(0.0);
    var asks = vec2<bool>(false);
    var again = false;
    var glow_tint: array<vec3<f32>, 2>;
    var dim = vec2<bool>(false); // frosted
    if (glassy) {
        // where main_hit met the first and the last glass on the way
        let span = unpack2x16float(g0.w);
        let t_end = min(min(depth.y, fx_t), span.y);
        var from_t = span.x;
        var out_t = -INF;
        for (var i = 0; i < 4; i++) {
            if (from_t >= t_end) { break; }
            let p = next_pane(o, dir, from_t, t_end, max_steps);
            if (!p.hit || p.t >= t_end) { break; }
            if (i == 0) { first = p; }
            let hp = o + dir * p.t;
            let frost = palette[256u + p.m].w;
            let fp = p.t * spread;
            var scale = 1.0;
            if (p.lvl >= 0) { scale = lod_scale(p.lvl); }
            // no glare between two panes that touch, nor under water
            var f = 0.0;
            if (p.t > out_t + 0.05 && p.t < depth.x && any(p.normal != vec3<i32>(0))) {
                let n = cell_tilt(vec3<f32>(p.cell), p.n, (0.004 + 0.05 * frost) * (1.0 - smoothstep(0.7, 2.0, fp / scale)));
                let one = fresnel(0.04, -dot(dir, n));
                f = 2.0 * one / (1.0 + one); // both its faces
                if (fp < 1.6 * scale) {
                    let edge = exposed_glass(p);
                    if (edge.w > 0.0) {
                        // Light entering a cut face follows a longer path
                        // through the sheet. Its orientation determines
                        // which lip catches the sun and which stays dark.
                        let area = edge.w * (1.0 - smoothstep(0.6, 1.6, fp / scale));
                        let tint = glass_clear(p.m, 2.5 * dm);
                        let rim = min(0.72, 0.48 * area) * (1.0 - f);
                        let daylight = sky_fill(0.5 + 0.5 * edge.y) + 0.55 * mirror_sun(hp, edge.xyz, false);
                        glare += left * rim * tint * daylight;
                        left *= mix(vec3<f32>(1.0), tint, 0.4 * area) * (1.0 - rim);
                    }
                }
                if (i < 2) {
                    pane_tint[i] = left * f;
                    pane_t[i] = p.t;
                    let side = vec3<u32>(p.normal + vec3<i32>(1));
                    pane_face[i] = side.x | (side.y << 2u) | (side.z << 4u) | select(0u, 64u, p.body >= 0);
                    own_p[i] = hp + p.n * 0.02;
                    own_d[i] = mirror_dir(dir, n, 0.55 * frost, gid.xy);
                    own_rough[i] = 0.5 * frost;
                    let much = f * max(left.r, max(left.g, left.b));
                    // (under half a percent nobody sees; a faint second pane
                    // in line with the first shows the same image again)
                    again = i == 1 && much < 0.15 && pane_face[0] == pane_face[1];
                    asks[i] = much > 0.005 && !again;
                    if (asks[i] && much > FAINT) {
                        pane_ray[i] = ask_mirror(own_p[i], own_d[i], own_rough[i], i == 0 && f > 0.15 && p.t < 60.0 * dm, pixel);
                        asks[i] = false;
                    }
                }
                if (frost > FROSTED) {
                    // the pane itself catches light, from either side: soft,
                    // so one pixel of each square works it out
                    if (i < 2) {
                        glow_tint[i] = left * palette[p.m].rgb * (frost * 0.7 * (1.0 - f));
                        dim[i] = true;
                        if (lender) {
                            let k = atomicAdd(&frost_count, 1u); // (one a square and pane: there is room)
                            frost_jobs[k] = FrostJob(p.t, p.through, pack4x8snorm(vec4<f32>(p.n, 0.0)), pixel | (u32(i) << 8u));
                        }
                    }
                    if (mark >= 1.0) { mark = max(mark, 1.0 + 0.5 * frost); }
                    if (blur == 0.0) { blur_t = p.t; }
                    blur = max(blur, frost);
                }
            }
            left *= glass_clear(p.m, p.through) * ((1.0 - f) * (1.0 - 0.35 * frost));
            out_t = p.t + p.through;
            from_t = out_t + 0.005;
        }
    }
    if (lender) {
        // what finish_lend traced for the square, from this pixel
        let sq = ((gid.y / 2u) * ((res.x + 1u) / 2u) + gid.x / 2u) * 2u;
        for (var i = 0u; i < 2u; i++) {
            let v = far[sq + i];
            var ray = pane_ray[i];
            if (ray == NO_MIRROR && same_pane(v.y, bitcast<f32>(v.x), pane_face[i], pane_t[i])) {
                ray = MIRRORS + square + i;
                lent_light[square + i] = v.zw;
                asks[i] = false;
            }
            lent_t[square + i] = pane_t[i];
            lent_ray[square + i] = ray | (pane_face[i] << 16u);
            lent_glow[square + i] = vec2<u32>(0u);
        }
    }
    workgroupBarrier();
    for (var i = 0u; i < 2u; i++) {
        if (!asks[i]) { continue; }
        let lent = lent_ray[square + i];
        if ((lent & 0xFFFFu) != NO_MIRROR && same_pane(lent, lent_t[square + i], pane_face[i], pane_t[i])) {
            pane_ray[i] = lent & 0xFFFFu;
        } else {
            pane_ray[i] = ask_mirror(own_p[i], own_d[i], own_rough[i], false, pixel);
        }
    }
    if (again) { pane_ray[1] = pane_ray[0]; }
    workgroupBarrier();
    for (var i = pixel; i < min(atomicLoad(&mirror_count), MIRRORS); i += 256u) {
        let r = mirror_rays[i];
        let px = tile.xy * 16u + vec2<u32>(r.who & 15u, (r.who >> 4u) & 15u);
        let c = mirror(vec3<f32>(r.x, r.y, r.z), unpack_dir(r.dir), f32(r.who >> 16u) / 65535.0, (r.who & 256u) != 0u, px, max_steps);
        let kept = min(c, vec3<f32>(60000.0));
        mirror_light[i] = vec2<u32>(pack2x16float(kept.rg), pack2x16float(vec2<f32>(kept.b, 0.0)));
    }
    for (var i = pixel; i < atomicLoad(&frost_count); i += 256u) {
        let j = frost_jobs[i];
        let at_tile = vec2<u32>(j.who & 15u, (j.who >> 4u) & 15u);
        let px = tile.xy * 16u + at_tile;
        let d = view_direction(px, P.jitter.xy);
        let c = min(frost_light(o + d * j.t, d, unpack4x8snorm(j.face).xyz, j.t, j.through, px, max_steps), vec3<f32>(60000.0));
        lent_glow[((at_tile.y / 2u) * 8u + at_tile.x / 2u) * 2u + (j.who >> 8u)] = vec2<u32>(pack2x16float(c.rg), pack2x16float(vec2<f32>(c.b, 1.0)));
    }
    workgroupBarrier();

    if (polish_ray != NO_MIRROR) { col = col * polish_own + mirrored(polish_ray) * polish_tint; }
    if (first.hit) {
        for (var i = 0u; i < 2u; i++) {
            if (dim[i]) {
                let v = lent_glow[square + i];
                let b = unpack2x16float(v.y);
                // (at the edge of a pane nobody works it out: the sky's share)
                var glow = vec3<f32>(unpack2x16float(v.x), b.x);
                if (b.y == 0.0 || !same_pane(lent_ray[square + i], lent_t[square + i], pane_face[i], pane_t[i])) {
                    glow = sky_fill(0.5) * 0.35 * mirror_sky(own_p[i]);
                }
                glare += glow_tint[i] * glow;
            }
            if (pane_ray[i] == NO_MIRROR) { continue; }
            let half_way = o.y + 0.5 * dir.y * pane_t[i];
            glare += pane_tint[i] * mix(mirrored(pane_ray[i]), air_colour(dir), air_scatter(pane_t[i] * 0.1 / dm, half_way * 0.1 / dm));
        }
        var behind = pane_background(first,dir,min(fx_t,depth.x),col);
        if (blur > 0.05) {
            // what lies close behind the pane stays sharper than what is far
            let gap = max(min(depth.x, 200.0 * dm) - blur_t, 0.0);
            let r = blur * 0.16 * gap / (blur_t + gap) / spread;
            let swing = noise_px(gid.xy, 44u) * 6.2832;
            var sum = col;
            var weight = 1.0;
            for (var i = 0; i < 10; i++) {
                let a = f32(i) * 2.39996 + swing;
                let q = at + vec2<i32>(round(vec2<f32>(cos(a), sin(a)) * (r * sqrt((f32(i) + 0.7) / 10.0))));
                if (any(q < vec2<i32>(0)) || any(q >= vec2<i32>(res))) { continue; }
                let there = textureLoad(depth_in, q, 0).x;
                if (there < blur_t) { continue; }
                sum += min(textureLoad(scene_in, q, 0).rgb, vec3<f32>(12.0));
                weight += 1.0;
            }
            behind = sum / weight;
        }
        col = behind * left + glare;
        let hp = o + dir * first.t;
        col = mark_edit(col, first.cell, first.normal, first.n, hp, first.p, first.body >= 0, u32(max(first.body, 0)), first.lvl);
    }
    if (glassy || shine > 0.0) { textureStore(out_tex, at, vec4<f32>(col, mark)); }
}
