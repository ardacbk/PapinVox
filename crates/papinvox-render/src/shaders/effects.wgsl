// Effects simulation on the GPU: particles (spray, foam, bubbles, debris,
// motes, rain). Compiled after trace.wgsl, so it reads the world through the
// same grids (land_mat, trace).
//
// Particles live in a ring of `cap` slots: the CPU hands over a list of
// emitters each frame, `fx_emit` writes their particles at the ring head
// (overwriting the oldest), `fx_update` moves every live particle, kills it
// or keeps it, and appends the survivors to the draw list. Leaves are on
// their way for so long that a downpour would go round the ring over them:
// they have a ring of their own behind the other.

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

struct Whirl {
    at: vec4<f32>,   // xyz = its foot (cells), w = radius of the strongest wind (m)
    way: vec4<f32>,  // xyz = how it goes, w = its strongest wind (m/s; 0: none)
};

struct FxParams {
    a: vec4<f32>,    // x = dt, y = time, z = gravity (cells/s²), w = cells per metre
    b: vec4<u32>,    // x = ring head, y = new particles, z = emitters, w = ring size
    c: vec4<u32>,    // x = frame seed, y = leaves begin at this new particle, z = head and w = size of their ring
    wind: vec4<f32>, // xyz = the mean wind (m/s), w = 1 where the air moves
    whirls: array<Whirl, 2>,
};

@group(0) @binding(10) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(11) var<storage, read> emitters: array<Emitter>;
// draw args (vertex count, instance count, 0, 0): [0..4) cubes, [4..8) vapour
@group(0) @binding(12) var<storage, read_write> draw_args: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read_write> alive: array<u32>;
@group(0) @binding(14) var<uniform> F: FxParams;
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

const MAT_SNOW: u32 = 40u;
// The size of a leaf that comes down in a place the simulation knows, where
// its cells will lie when its life is over (papinvox_core::effects).
const LEAF_BOUND: u32 = 8u;

// What a leaf falls through: air, and the leaves of a crown.
fn lets_by(m: u32) -> bool {
    return m == 0u || (m != MAT_WATER && (u32(palette[m].w) & MAT_FLAG_FOLIAGE) != 0u) || (m != MAT_WATER && !blocks_ray(m));
}

fn world_mat(p: vec3<f32>) -> u32 {
    return fine_mat(vec3<i32>(floor(p)));
}

fn kind_of(info: u32) -> u32 { return info & 0xFu; }

fn with_kind(info: u32, k: u32) -> u32 { return (info & ~0xFu) | k; }

// The air at a place of the grid, cells/s: the wind in gusts, and round and
// up a whirlwind (papinvox_core::nature::Vortex::stir).
fn air_at(p: vec3<f32>) -> vec3<f32> {
    if (F.wind.w == 0.0) { return vec3<f32>(0.0); }
    let cpm = F.a.w;
    let m = p / cpm;
    let speed = length(F.wind.xyz);
    var v = F.wind.xyz;
    if (speed > 0.5) {
        let way = F.wind.xyz / speed;
        let along = dot(m, way) - speed * F.a.y;
        let over = dot(m, vec3<f32>(-way.z, 0.7, way.x));
        let gust = sin(along * 0.17 + 1.3 * sin(over * 0.11)) + 0.6 * sin(along * 0.53 + over * 0.31);
        v = v * (1.0 + 0.17 * gust) + vec3<f32>(-way.z, 0.35, way.x) * (0.13 * speed * sin(along * 0.29 + over * 0.47));
    }
    for (var i = 0; i < 2; i++) {
        let w = F.whirls[i];
        if (w.way.w <= 0.0) { continue; }
        let d = (p - w.at.xyz) / cpm;
        let height = max(d.y, 0.0);
        let r = length(d.xz);
        let q = r / (w.at.w * (1.0 + height / 60.0));
        if (q > 40.0) { continue; }
        let q2 = q * q;
        let round = w.way.w * q * 1.41421 / sqrt(1.0 + q2 * q2);
        let out = select(vec2<f32>(1.0, 0.0), d.xz / max(r, 1e-3), r > 1e-3);
        let up = w.way.w * 0.55 * exp(-0.5 * q2) * (0.25 + 0.75 * min(height / 4.0, 1.0));
        let inward = round * 0.32 * exp(-height / 25.0);
        v += vec3<f32>(-out.y * round - out.x * inward, up, out.x * round - out.y * inward) + w.way.xyz / (1.0 + 0.25 * q2);
    }
    return v * cpm;
}

// The slot of new particle `i`.
fn slot_of(i: u32) -> u32 {
    if (i < F.c.y) { return (F.b.x + i) % F.b.w; }
    return F.b.w + (F.c.z + i - F.c.y) % F.c.w;
}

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
        particles[slot_of(i)] = Particle(pos, 1.0, vec3<f32>(0.0), info);
        return;
    }
    if (kind_of(e.info) == K_GAUGE) {
        particles[slot_of(i)] = Particle(e.pos, 1.0, vec3<f32>(0.0), e.info & 0xFFFFu);
        return;
    }
    var s = pcg(i * 9781u + F.c.x * 6271u + 17u);
    // the four cubes of a leaf go as one: which of them it is, in the top bits
    var cube = 0u;
    let leaf = kind_of(e.info) == K_LEAF;
    if (leaf) {
        cube = (i - e.first) & 3u;
        s = pcg((i - cube) * 9781u + F.c.x * 6271u + 17u);
        if (((e.info >> 4u) & 15u) == LEAF_BOUND) {
            let info = (e.info & 0xFFFFu) | (u32(e.up) << 16u) | (cube << 30u);
            particles[slot_of(i)] = Particle(e.pos, e.life0, e.vel, info);
            return;
        }
    }
    if (kind_of(e.info) == K_BOLT) {
        let at = e.pos + e.vel * ((f32(i - e.first) + 0.5) * e.up);
        particles[slot_of(i)] = Particle(at, mix(e.life0, e.life1, rnd(&s)), vec3<f32>(0.0), (e.info & 0xFFFFu) | ((s >> 16u) << 16u));
        return;
    }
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
    if (leaf) { p.info = (p.info & 0x3FFFFFFFu) | (cube << 30u); }
    if (kind_of(p.info) == K_SMOKE || kind_of(p.info) == K_STEAM) {
        // Vapour has no solid material. Store its initial lifetime instead.
        p.info = (p.info & ~0xFF00u) | (u32(clamp(p.life * 60.0, 1.0, 255.0)) << 8u);
    }
    // Reject sheltered spawns once, including inside a building. Drifting
    // flakes subsequently use only a point lookup for ground contact.
    if (kind_of(p.info) == K_SNOW) {
        if (cold_belt(pos.xz) < rnd(&s) || sky_column(pos) == 0.0) { p.life = 0.0; }
    }
    particles[slot_of(i)] = p;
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

// A leaf tumbles down with the air. On the ground it lies still, on the water
// it floats along, and in the end it goes under.
fn leaf_goes(p: ptr<function, Particle>, seed: f32, dt: f32, t: f32) {
    let cpm = F.a.w;
    let up = vec3<f32>(0.0, 1.0, 0.0);
    if (world_mat((*p).pos) == MAT_WATER || world_mat((*p).pos - up) == MAT_WATER) {
        if ((*p).life < 1.5) {
            (*p).pos.y -= 0.12 * cpm * dt;
            return;
        }
        if (world_mat((*p).pos) == MAT_WATER) { (*p).pos.y = floor((*p).pos.y) + 1.5; }
        (*p).vel = vec3<f32>((*p).vel.x, 0.0, (*p).vel.z) * (1.0 - min(0.8 * dt, 0.5));
        let drift = vec3<f32>(sin(seed), 0.0, cos(seed)) * (0.05 * cpm);
        let q = (*p).pos + ((*p).vel + drift) * dt;
        if (!blocks_ray(world_mat(q))) { (*p).pos = q; }
        return;
    }
    if (all((*p).vel == vec3<f32>(0.0))) {
        // it lies, until what it lies on goes
        if (lets_by(world_mat((*p).pos - up))) { (*p).vel.y = -0.5 * cpm; }
        return;
    }
    let phase = t * 3.0 + seed;
    let flutter = vec3<f32>(cos(phase), 0.22 * sin(phase), sin(phase * 1.3));
    if (F.wind.w > 0.0) {
        (*p).vel += (air_at((*p).pos) * 0.9 - vec3<f32>(0.0, 0.7 * cpm, 0.0) - (*p).vel) * min(2.5 * dt, 1.0);
    } else if (P.sway.y > 0.0) {
        // a gust that passes takes it along and holds it up
        let gust = wind_gust((*p).pos.xz / cpm + P.snow.zw, P.gale.xy, P.sway.zw) * min(P.sway.y, 1.5);
        let along = P.sway.zw * (0.2 + 2.3 * gust);
        (*p).vel += (vec3<f32>(along.x, 0.5 * gust - 0.8, along.y) * cpm - (*p).vel) * min(1.8 * dt, 1.0);
    }
    let go = ((*p).vel + flutter * (0.25 * cpm)) * dt;
    for (var ax = 0; ax < 3; ax++) {
        var q = (*p).pos;
        q[ax] += go[ax];
        if (lets_by(world_mat(q))) {
            (*p).pos = q;
        } else if (ax == 1 && go.y < 0.0) {
            (*p).pos.y = floor((*p).pos.y) + 0.5;
            (*p).vel = vec3<f32>(0.0);
            (*p).life = max((*p).life, 5.0 + 0.4 * (seed % 16.0));
            return;
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn fx_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= F.b.w + F.c.w) { return; }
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
    if (k == K_PARCEL || k == K_GAUGE) {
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
        if (((p.info >> 4u) & 15u) == LEAF_BOUND) {
            p.pos += p.vel * dt;
        } else {
            leaf_goes(&p, f32(seed & 0x3FFFu), dt, t);
        }
    } else if (!dead && k == K_DUST) {
        // the air takes it along, the large grains later; it sinks slowly,
        // and slides along what is in its way
        let size = f32((p.info >> 4u) & 15u);
        let air = air_at(p.pos);
        let snow = ((p.info >> 8u) & 0xFFu) == MAT_SNOW;
        let sinks = select(0.25 + 0.05 * size, 1.1 + 0.5 * shade, snow && size < 2.0) * cpm;
        p.vel += (air - vec3<f32>(0.0, sinks, 0.0) - p.vel) * min((5.5 - 0.22 * size) * dt, 1.0);
        let ph = t * (2.6 + 3.0 * shade) + f32(seed);
        let stir = (0.18 * cpm + 0.09 * length(air)) * vec3<f32>(sin(ph), 0.5 * sin(ph * 1.7), cos(ph * 1.21));
        let go = (p.vel + stir) * dt;
        for (var ax = 0; ax < 3; ax++) {
            var q = p.pos;
            q[ax] += go[ax];
            let m = world_mat(q);
            if (m == 0u || !(blocks_ray(m) || m == MAT_WATER)) {
                p.pos = q;
            } else {
                p.vel[ax] = 0.0;
                if (ax == 1 && go.y < 0.0) { p.life = min(p.life, select(0.35, 0.05, snow)); }
            }
        }
    } else if (!dead && k == K_MOTE) {
        let ph = t * 0.5 + f32(seed) * 0.37;
        p.pos += p.vel * dt + vec3<f32>(sin(ph), sin(ph * 0.7 + 1.0) * 0.5, cos(ph * 0.9)) * (0.03 * cpm * dt);
        // (pollen carried by the wind: gone where it meets something)
        dead = dot(p.vel, p.vel) > 0.0 && blocks_ray(world_mat(p.pos));
    }
    // (what rises from a fire, in the wind that bends the flames)
    if (!dead && (k == K_SPARK || k == K_SMOKE || k == K_STEAM)) {
        let wind = vec3<f32>(P.sway.z, 0.0, P.sway.w) * ((0.12 + 0.5 * min(P.sway.y, 1.0)) * cpm) + air_at(p.pos) * 0.8;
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
        let slot = atomicAdd(&draw_args[5], 1u);
        alive[F.b.w + F.c.w - 1u - slot] = i;
        return;
    }
    let slot = atomicAdd(&draw_args[1], 1u);
    alive[slot] = i;
}
