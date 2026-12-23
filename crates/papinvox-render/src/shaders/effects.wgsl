// Effects simulation on the GPU: particles (spray, foam, bubbles, debris,
// motes, rain) and grass blades around the camera. Compiled after trace.wgsl, so
// it reads the world through the same grids (land_mat, trace).
//
// Particles live in a ring of `cap` slots: the CPU hands over a list of
// emitters each frame, `fx_emit` writes their particles at the ring head
// (overwriting the oldest), `fx_update` moves every live particle, kills it
// or keeps it, and appends the survivors to the draw list. Grass is rebuilt
// by `fx_grass` only when the camera has moved or the terrain changed.

struct Emitter {
    pos: vec3<f32>,
    first: u32,      // index of its first new particle this frame
    spread: vec3<f32>,
    life0: f32,
    vel: vec3<f32>,
    life1: f32,
    jitter: f32,
    ring: f32,
    up: f32,
    info: u32,       // kind | size << 4 | material << 8
};

struct FxParams {
    a: vec4<f32>,    // x = dt, y = time, z = gravity (cells/s²), w = cells per metre
    b: vec4<u32>,    // x = ring head, y = new particles, z = emitters, w = ring size
    c: vec4<u32>,    // x = frame seed, y = grass capacity, z = grass columns across, w = column spacing (cells)
    g: vec4<i32>,    // grass: x, z = low corner column (grid-local), y = scan top, w = scan bottom
    h: vec4<f32>,    // grass: xyz = scan centre (grid-local), w = radius (cells)
    k: vec4<u32>,    // pusher count, scan margin, cache generation, refresh flags
    patch_lo: vec4<i32>,
    patch_hi: vec4<i32>,
    // the far land in fine cells the last scan saw (cells), when it was replaced
    kept_lo: vec4<i32>,
    kept_hi: vec4<i32>,
    // things bending the grass aside: xyz grid-local, w = radius (cells)
    pushers: array<vec4<f32>, 16>,
};

@group(0) @binding(10) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(11) var<storage, read> emitters: array<Emitter>;
// [0..4) particle draw args (vertex count, instance count, 0, 0), [4..8) grass draw args
@group(0) @binding(12) var<storage, read_write> draw_args: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read_write> alive: array<u32>;
@group(0) @binding(14) var<uniform> F: FxParams;
// The draw records are four floats. The tail of the same buffer holds
// the last scan's integer world column, root height and generation tag.
@group(0) @binding(15) var<storage, read_write> grass: array<vec4<u32>>;
const GRASS_EMPTY: u32 = 0x80000000u;
// palette w: material flags (papinvox_render: MAT_FLAG_*); MAT_FLAG_FOLIAGE comes from trace.wgsl

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

// Uniform 0..1 from a running state.
fn rnd(s: ptr<function, u32>) -> f32 {
    *s = pcg(*s);
    return f32(*s >> 8u) / 16777216.0;
}

fn world_mat(p: vec3<f32>) -> u32 {
    return fine_mat(vec3<i32>(floor(p)));
}

fn kind_of(info: u32) -> u32 { return info & 0xFu; }

fn with_kind(info: u32, k: u32) -> u32 { return (info & ~0xFu) | k; }

@compute @workgroup_size(64, 1, 1)
fn fx_emit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= F.b.y) { return; }
    // the emitter this particle belongs to: last one with first <= i
    var lo = 0u;
    var hi = F.b.z;
    while (hi - lo > 1u) {
        let mid = (lo + hi) / 2u;
        if (emitters[mid].first <= i) { lo = mid; } else { hi = mid; }
    }
    let e = emitters[lo];
    if (kind_of(e.info) == K_PARCEL) {
        // The cubes of one drop keep their places in it, and their colours,
        // from frame to frame.
        var look = pcg((e.info >> 8u) & 0xFFu) + (i - e.first) * 7919u;
        let off = vec3<f32>(rnd(&look), rnd(&look), rnd(&look)) * 2.0 - vec3<f32>(1.0);
        let pos = e.pos + off * e.spread;
        let info = (e.info & 0xFFFFu) | (pcg(look) & 0xFFFF0000u);
        particles[(F.b.x + i) % F.b.w] = Particle(pos, 1.0, vec3<f32>(0.0), info);
        return;
    }
    var s = pcg(i * 9781u + F.c.x * 6271u + 17u);
    let box = vec3<f32>(rnd(&s), rnd(&s), rnd(&s)) * 2.0 - vec3<f32>(1.0);
    let pos = e.pos + box * e.spread;
    // a random direction for the jitter
    let a = rnd(&s) * 6.2831853;
    let z = rnd(&s) * 2.0 - 1.0;
    let rr = sqrt(max(1.0 - z * z, 0.0));
    let dir = vec3<f32>(rr * cos(a), z, rr * sin(a));
    var out = pos.xz - e.pos.xz;
    if (dot(out, out) < 1e-6) { out = vec2<f32>(cos(a), sin(a)); }
    out = normalize(out);
    var v = e.vel + dir * e.jitter * rnd(&s) + vec3<f32>(out.x, 0.0, out.y) * e.ring * (0.6 + 0.4 * rnd(&s));
    v.y += e.up * rnd(&s);
    var p: Particle;
    p.pos = pos;
    p.vel = v;
    p.life = mix(e.life0, e.life1, rnd(&s));
    p.info = (e.info & 0xFFFFu) | ((s >> 16u) << 16u);
    if (kind_of(p.info) == K_SMOKE || kind_of(p.info) == K_STEAM) {
        // Vapour has no solid material. Store its initial lifetime instead.
        p.info = (p.info & ~0xFF00u) | (u32(clamp(p.life * 60.0, 1.0, 255.0)) << 8u);
    }
    // Reject sheltered spawns once, including inside a building. Drifting
    // flakes subsequently use only a point lookup for ground contact.
    if (kind_of(p.info) == K_SNOW) {
        if (cold_belt(pos.xz) < rnd(&s) || sky_column(pos) == 0.0) { p.life = 0.0; }
    }
    particles[(F.b.x + i) % F.b.w] = p;
}

// Move a debris chip by `d`, one axis at a time, bouncing off solid cells.
fn debris_move(p: ptr<function, Particle>, d: vec3<f32>) {
    for (var ax = 0; ax < 3; ax++) {
        var q = (*p).pos;
        q[ax] += d[ax];
        if (blocks_ray(world_mat(q))) {
            (*p).vel[ax] *= -0.3;
            if (ax == 1) {
                // on the ground: friction, and rest when slow
                (*p).vel.x *= 0.6;
                (*p).vel.z *= 0.6;
                if (abs((*p).vel.y) < 0.6 * F.a.w * 0.1) { (*p).vel.y = 0.0; }
            }
        } else {
            (*p).pos = q;
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn fx_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= F.b.w) { return; }
    var p = particles[i];
    if (p.life <= 0.0) { return; }
    let dt = F.a.x;
    let t = F.a.y;
    let g = F.a.z;
    let cpm = F.a.w; // cells per metre
    let seed = p.info >> 16u;
    let shade = f32(seed & 0xFFu) / 255.0;
    p.life -= dt;
    var dead = p.life <= 0.0;
    let k = kind_of(p.info);
    if (k == K_PARCEL) {
        // Draw once, even at a paused clock. A later frame can only
        // contain the parcels still present in its simulation snapshot.
        p.life = 0.0;
        dead = false;
    } else if (!dead && k == K_SPRAY) {
        p.vel.y -= g * dt;
        p.vel *= 1.0 - min(0.4 * dt, 0.5);
        // a drop that meets a loose body or the land splashes off it: most
        // of its speed into the surface is lost, the rest scatters along it
        var go = p.vel * dt;
        let far = length(go);
        var struck = false;
        if (far > 1e-4) {
            let dir = go / far;
            let bh = trace_bodies(p.pos, dir, 24u, far, false);
            if (bh.hit) {
                let n = to_world_dir(bodies[bh.idx], vec3<f32>(bh.h.normal));
                p.pos += dir * max(bh.h.t - 0.05, 0.0);
                p.vel -= 1.25 * dot(p.vel, n) * n;
                struck = true;
                go = vec3<f32>(0.0);
            }
        }
        for (var ax = 0; ax < 3; ax++) {
            var q = p.pos;
            q[ax] += go[ax];
            if (blocks_ray(world_mat(q))) {
                p.vel[ax] *= -0.25;
                struck = true;
            } else {
                p.pos = q;
            }
        }
        if (struck) {
            var rs = seed ^ (u32(t * 977.0) * 2654435761u) ^ i;
            let fling = (vec3<f32>(rnd(&rs), rnd(&rs), rnd(&rs)) - 0.5) * 1.2 * cpm;
            p.vel = p.vel * 0.55 + vec3<f32>(fling.x, abs(fling.y) * 0.5, fling.z);
            p.life = min(p.life, 0.25 + 0.5 * shade);
        }
        let m = world_mat(p.pos);
        if (m == MAT_WATER) {
            // back into the water: some of it stays as foam
            if (p.vel.y < 0.0 && (seed % 10u) < 2u) {
                p.info = with_kind(p.info, K_FOAM);
                p.vel = vec3<f32>(p.vel.x, 0.0, p.vel.z) * 0.2;
                p.pos.y = floor(p.pos.y) + 1.5;
                p.life = 0.55 + 1.25 * shade;
            } else {
                dead = true;
            }
        } else if (blocks_ray(m)) {
            dead = true;
        }
    } else if (!dead && k == K_FOAM) {
        // floats on the surface and drifts, slowing down
        p.pos.x += p.vel.x * dt;
        p.pos.z += p.vel.z * dt;
        p.vel *= 1.0 - min(0.3 * dt, 0.5);
        let m = world_mat(p.pos);
        if (m == MAT_WATER) {
            p.pos.y = floor(p.pos.y) + 1.5; // rise to the top
        } else if (blocks_ray(m)) {
            dead = true;
        } else if (world_mat(p.pos - vec3<f32>(0.0, 1.0, 0.0)) != MAT_WATER) {
            // the water ran out from under it: it drops
            p.info = with_kind(p.info, K_SPRAY);
            p.vel.y = 0.0;
        }
    } else if (!dead && k == K_BUBBLE) {
        // rises towards ~25 cm/s and wobbles; pops at the surface
        let rise = 0.25 * cpm * (0.7 + 0.6 * shade);
        p.vel.y += (rise - p.vel.y) * min(3.0 * dt, 1.0);
        p.vel.x *= 1.0 - min(2.0 * dt, 1.0);
        p.vel.z *= 1.0 - min(2.0 * dt, 1.0);
        let ph = t * (7.0 + 4.0 * shade) + f32(seed) * 0.01;
        let wob = 0.04 * cpm * vec2<f32>(sin(ph), cos(ph * 1.3));
        p.pos += (p.vel + vec3<f32>(wob.x, 0.0, wob.y)) * dt;
        let m = world_mat(p.pos);
        if (m != MAT_WATER) {
            if (m == 0u && world_mat(p.pos - vec3<f32>(0.0, 1.0, 0.0)) == MAT_WATER && (seed % 5u) == 0u) {
                // a small fleck of foam where it broke the surface
                p.info = with_kind(p.info, K_FOAM);
                p.pos.y = floor(p.pos.y) + 0.5;
                p.vel = vec3<f32>(0.0);
                p.life = 0.4 + 0.8 * shade;
            } else {
                dead = true;
            }
        }
    } else if (!dead && k == K_BANK) {
        // Integrate differences, so the same piece lands on its bank at
        // any frame rate. The crest rises as the turf slides sideways.
        let duration = 0.36;
        let a = max(0.0, 1.0 - (p.life + dt) / duration);
        let b = 1.0 - p.life / duration;
        let travel = p.vel * duration;
        let height = min(0.48 * cpm, length(travel) * 0.37 + 0.06 * cpm) * (0.84 + 0.32 * shade);
        p.pos += travel * (smoothstep(0.0, 1.0, b) - smoothstep(0.0, 1.0, a));
        p.pos.y += 4.0 * height * (b * (1.0 - b) - a * (1.0 - a));
    } else if (!dead && k == K_DEBRIS) {
        let in_water = world_mat(p.pos) == MAT_WATER;
        if (in_water) {
            p.vel.y -= g * 0.15 * dt;
            p.vel *= 1.0 - min(4.0 * dt, 0.9);
        } else {
            p.vel.y -= g * dt;
            p.vel *= 1.0 - min(0.2 * dt, 0.5);
        }
        debris_move(&p, p.vel * dt);
        if (blocks_ray(world_mat(p.pos))) { dead = true; } // buried by an edit
    } else if (!dead && k == K_RAIN) {
        // falls at a steady speed; gone where it lands
        p.pos += p.vel * dt;
        let m = world_mat(p.pos);
        if (m == MAT_WATER || blocks_ray(m)) { dead = true; }
    } else if (!dead && k == K_SNOW) {
        let phase = t*(1.4+shade) + f32(seed);
        p.pos += (p.vel + vec3<f32>(cos(phase),0.11*sin(phase),sin(phase*1.3)) * (0.28*cpm))*dt;
        dead = world_mat(p.pos) != 0u;
    } else if (!dead && k == K_LEAF) {
        let phase = t * 3.0 + f32(seed);
        let flutter = vec3<f32>(cos(phase), 0.22 * sin(phase), sin(phase * 1.3));
        p.pos += (p.vel + flutter * (0.25 * cpm)) * dt;
        dead = world_mat(p.pos) != 0u;
    } else if (!dead && k == K_MOTE) {
        let ph = t * 0.5 + f32(seed) * 0.37;
        p.pos += p.vel * dt + vec3<f32>(sin(ph), sin(ph * 0.7 + 1.0) * 0.5, cos(ph * 0.9)) * (0.03 * cpm * dt);
        // (pollen carried by the wind: gone where it meets something)
        dead = dot(p.vel, p.vel) > 0.0 && blocks_ray(world_mat(p.pos));
    }
    // (what rises from a fire, in the wind that bends the flames)
    if (!dead && (k == K_SPARK || k == K_SMOKE || k == K_STEAM)) {
        let wind = vec3<f32>(P.sway.z, 0.0, P.sway.w) * ((0.12 + 0.5 * P.sway.y) * cpm);
        let ph = t * (2.2 + 3.0 * shade) + f32(seed) * 0.37;
        let curl = vec3<f32>(sin(ph), 0.35 * sin(ph * 1.7), cos(ph * 1.21));
        if (k == K_SPARK) {
            // hot air carries it up; it slows, swirls and burns out
            p.vel += (wind + vec3<f32>(0.0, 0.55 * cpm, 0.0) - p.vel) * min(1.3 * dt, 1.0);
            p.pos += (p.vel + curl * (0.22 * cpm)) * dt;
        } else {
            p.vel += (wind * 1.4 + vec3<f32>(0.0, 0.65 * cpm, 0.0) - p.vel) * min(0.8 * dt, 1.0);
            p.pos += (p.vel + curl * (0.14 * cpm)) * dt;
        }
        let m = world_mat(p.pos);
        dead = m == MAT_WATER || blocks_ray(m);
    }
    if (dead) {
        p.life = 0.0;
        particles[i] = p;
        return;
    }
    particles[i] = p;
    if (k == K_SMOKE || k == K_STEAM) {
        let slot = atomicAdd(&draw_args[17], 1u);
        alive[F.b.w - 1u - slot] = i;
        return;
    }
    let slot = atomicAdd(&draw_args[1], 1u);
    alive[slot] = i;
}

// Whether the sun reaches a root on level k (bit 0; -1 the box, 0 the land
// past it in fine cells), and whether the sky is open over it (bit 1).
fn grass_light(root: vec3<f32>, k: i32) -> u32 {
    // Sun visibility from just above the ground (glass lets light in).
    pass_glass = true;
    let sun = normalize(P.sun_dir.xyz);
    let lift = root + vec3<f32>(0.0, 0.6, 0.0) + sun * 0.5;
    let steps = u32(P.grid_dims.w) / 2u;
    var shaded = k < 0 && trace(lift, sun, steps).hit;
    if (!shaded) {
        if (k < 0) { shaded = land_occluded(lift, sun, steps); } else { shaded = lod_occluded(lift, sun, k, steps); }
    }
    let sky = column_open(k, vec3<i32>(floor(land_frame(root, k))));
    return select(1u, 0u, shaded) | (u32(sky) << 1u);
}

// Queue only roots whose lighting needs to be recomputed. The second
// dispatch traces dense batches instead of keeping a whole scan group
// waiting for a handful of rays at the moving edge of the window.
fn append_blade(root: vec3<f32>, d: f32, reach: u32, shape: u32, lit: u32, cache: u32, k: i32, refresh: bool) {
    if (atomicAdd(&draw_args[12], 1u) >= F.c.y) {
        // Never reuse a placeholder if this column returns under budget.
        grass[cache].w = 0u;
        return;
    }
    // Near and far draw lists grow from opposite ends of the same allocation.
    // Allow for camera movement before the next scan when picking the list.
    var slot: u32;
    if (d > GRASS_NEAR_M * F.a.w + f32(F.k.y) + 2.0) {
        slot = F.c.y - 1u - atomicAdd(&draw_args[9], 1u);
    } else {
        slot = atomicAdd(&draw_args[5], 1u);
    }
    if (refresh) {
        let job = F.b.w + 2u * atomicAdd(&draw_args[13], 1u);
        alive[job] = slot;
        alive[job + 1u] = cache | select(0u, 0x80000000u, k == 0);
    }
    // w: whether it bears an ear (1 bit), colour (4), curl (2), way it leans
    // (3), height in cells (6), sun (1), reach (6): within the 24 bits a
    // float holds exactly. The sign marks shelter.
    let packed = f32(shape | ((lit & 1u) << 6u) | reach);
    grass[slot] = bitcast<vec4<u32>>(vec4<f32>(root, select(-packed, packed, lit >= 2u)));
}

@compute @workgroup_size(64, 1, 1)
fn fx_light_grass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= atomicLoad(&draw_args[13])) { return; }
    let job = F.b.w + 2u * gid.x;
    let slot = alive[job];
    let key = alive[job + 1u];
    let cache = key & 0x7FFFFFFFu;
    let blade = bitcast<vec4<f32>>(grass[slot]);
    let lit = grass_light(blade.xyz, i32(key >> 31u) - 1);
    let packed = abs(blade.w) + f32((lit & 1u) << 6u);
    grass[slot].w = bitcast<u32>(select(-packed, packed, lit >= 2u));
    // A stacked column has an invalid tag. Only one root per valid
    // column can reach this write, regardless of the job order.
    if ((grass[cache].w >> 2u) == F.k.z) {
        grass[cache].w = (F.k.z << 2u) | lit;
    }
}

fn emit_grass(root: vec3<f32>, d: f32, reach: u32, shape: u32, k: i32, cache: u32) {
    // Multiple grass surfaces in one column (a ledge over grass) are
    // uncommon. Leave the tag invalid and rescan those columns in full.
    let first = grass[cache].y == GRASS_EMPTY;
    grass[cache].y = bitcast<u32>(i32(root.y));
    grass[cache].w = select(0u, F.k.z << 2u, first);
    append_blade(root, d, reach, shape, 0u, cache, k, true);
}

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

// Whether a mixed brick (`entry`) holds no grass, from its palette: the
// scan below then crosses it at once. False where that cannot be told.
fn brick_without_grass(g: Grid, entry: u32) -> bool {
    let rec = g.pool + entry - 1u;
    let head = land_word(g.src, rec);
    let base = rec + select(17u, 1u, (head & PACKED_FULL) != 0u);
    let b = head & 0xFFu;
    if (b == 16u) { return false; }
    let n = select((head >> 8u) & 0x1FFu, 1u, b == 0u);
    for (var i = 0u; i < n; i++) {
        if (((land_word(g.src, base + (i >> 1u)) >> ((i & 1u) * 16u)) & 0xFFFFu) == MAT_GRASS) { return false; }
    }
    return true;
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

// One column of the grass window: a blade of the tuft it belongs to, if any.
// Find the ground from above; on grass it grows, its sun visibility traced
// once here.
@compute @workgroup_size(8, 8, 1)
fn fx_grass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = F.c.z;
    if (gid.x >= n || gid.y >= n) { return; }
    let sp = i32(F.c.w);
    let col = vec2<i32>(F.g.x, F.g.z) + vec2<i32>(gid.xy) * sp;
    // stable per world column, so blades stay put as the window moves
    var s = pcg(u32(col.x + 0x4000) * 73856093u ^ u32(col.y + 0x4000) * 19349663u);
    let own = vec2<f32>(col) + vec2<f32>(rnd(&s), rnd(&s)) * f32(sp);
    let tuft = tuft_at(own);
    if (tuft.spread == 0.0) { return; }
    let out = own - tuft.foot;
    let base = tuft.foot + out * 0.3;
    let x = i32(floor(base.x));
    let z = i32(floor(base.y));
    let d = length(base - F.h.xz);
    let radius = F.h.w;
    // Each tuft has its own draw distance, for all its blades. The extra scan
    // margin covers camera movement until the next scan, so a refresh cannot
    // pop blades in.
    var t = tuft.seed;
    let reach = u32(mix(0.7, 1.0, rnd(&t)) * f32(GRASS_REACH));
    if (d > radius * f32(reach) / f32(GRASS_REACH) + f32(F.k.y)) { return; }
    // the grid the column is in, and its cells' distance from the box's
    let size = P.grid_dims.xyz * 8;
    let k = select(-1, 0, x < 0 || z < 0 || x >= size.x || z >= size.z);
    if (k >= P.lod_head.y) { return; }
    let g = grid_of(k);
    let o = vec3<i32>(lod_corner(k));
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
    let shape = (u32(ear) << 22u) | (hue << 18u) | (curl << 16u) | (way << 13u) | (u32(clamp(round(h), 2.0, 63.0)) << 7u);

    // A translated n by n scan owns every slot exactly once, including
    // across negative coordinates. World tags reject wrapped columns.
    // Vulkan leaves the remainder of a negative integer undefined (one
    // driver takes it as unsigned, so columns west of zero landed in the
    // slots of others and left blades at their height in the air): shift
    // the column index above zero by whole windows first.
    let tile = vec2<u32>(col / sp + vec2<i32>(i32(n) * (0x40000000 / i32(n)))) % n;
    let cache = F.c.y + tile.x + tile.y * n;
    let old = grass[cache];
    let coord = vec2<u32>(u32(x), u32(z));
    let tag = F.k.z << 2u;
    let lo = F.patch_lo.xyz;
    let hi = F.patch_hi.xyz;
    let edited = x >= lo.x && x < hi.x && z >= lo.z && z < hi.z;
    // (water where the cached blade stands)
    let wet = old.y != GRASS_EMPTY && land_mat(k, vec3<i32>(x, bitcast<i32>(old.y), z) - o) == MAT_WATER;
    // The far land in fine cells was replaced: the same land where the old
    // one reached this column (a brick in from its edge, for the shore
    // tests) over the same rows (the scan reads no others).
    let top = o.y + g.dims.y * 8;
    let kept = x >= F.kept_lo.x + 8 && x < F.kept_hi.x - 8 && z >= F.kept_lo.z + 8 && z < F.kept_hi.z - 8
        && max(F.kept_lo.y, F.g.w) == max(o.y, F.g.w) && min(F.kept_hi.y, F.g.y + 2) == min(top, F.g.y + 2);
    if (!edited && !wet && (old.w >> 2u) == F.k.z - 1u && all(old.xz == coord) && (k < 0 || (F.k.w & 2u) == 0u || kept)) {
        var lit = old.w & 3u;
        if (old.y != GRASS_EMPTY) {
            let root = vec3<f32>(base.x, f32(bitcast<i32>(old.y)), base.y);
            // A tall new wall can darken untouched ground. Retest the
            // cached blade if its shadow ray crosses any changed brick.
            let sun = normalize(P.sun_dir.xyz);
            let lift = root + vec3<f32>(0.0, 0.6, 0.0) + sun * 0.5;
            let changed = hi.x > lo.x && aabb_enter(lift, 1.0 / sun, vec3<f32>(lo), vec3<f32>(hi)) < INF;
            let refresh = (F.k.w & 1u) != 0u || changed;
            lit = select(lit, 0u, refresh);
            grass[cache].w = tag | lit;
            append_blade(root, d, reach, shape, lit, cache, k, refresh);
            return;
        }
        grass[cache].w = tag | lit;
        return;
    }
    grass[cache] = vec4<u32>(coord.x, GRASS_EMPTY, coord.y, tag);
    // An overhang and the ground below can both grow grass. Visit each
    // exposed surface in the window, skipping homogeneous spans at once.
    var c = vec3<i32>(x, F.g.y, z) - o;
    if (c.x < 0 || c.z < 0 || c.x >= g.dims.x * 8 || c.z >= g.dims.z * 8) { return; }
    c.y = min(c.y, g.dims.y * 8 - 1);
    var open = lets_grow(land_mat(k, c + vec3<i32>(0, 1, 0)));
    while (c.y >= max(F.g.w - o.y, 0)) {
        let e = brick_of(g, c >> vec3<u32>(3u));
        // (the lowest cell of the brick or group in this column)
        let foot = vec3<i32>(c.x, c.y & ~i32(e.y), c.z);
        // Of a mixed brick without grass (a crown's leaves and twigs) only
        // that cell matters: whether it lets light down. Cell by cell the
        // near land's scan took 8 to 20 ms when it moved.
        let whole = e.x == 0u || (e.x & UNIFORM_BIT) != 0u;
        if (e.x == 0u || (!whole && brick_without_grass(g, e.x))) {
            open = lets_grow(land_mat(k, foot));
            c.y = foot.y - 1;
            continue;
        }
        let m = land_mat(k, c);
        if (m == MAT_GRASS && open && !grass_wet(k, c)) { emit_grass(vec3<f32>(base.x, f32(c.y + o.y + 1), base.y), d, reach, shape, k, cache); }
        open = lets_grow(m);
        c.y = select(c.y, foot.y, whole) - 1;
    }
}
