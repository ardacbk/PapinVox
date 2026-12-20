// Effects simulation on the GPU: particles (spray, foam, bubbles, debris,
// motes, rain) and grass blades around the camera. Compiled after trace.wgsl, so
// it reads the world through the same grid (mat_at, trace).
//
// Particles live in a ring of `cap` slots: the CPU hands over a list of
// emitters each frame, `fx_emit` writes their particles at the ring head
// (overwriting the oldest), `fx_update` moves every live particle, kills it
// or keeps it, and appends the survivors to the draw list. Grass is rebuilt
// by `fx_grass` only when the camera has moved or the terrain changed.

struct Particle {
    pos: vec3<f32>,
    life: f32,       // seconds left; <= 0 = free slot
    vel: vec3<f32>,
    info: u32,       // kind (4 bits) | size (4) << 4 | material (8) << 8 | seed (16) << 16
};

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

const K_SPRAY: u32 = 0u;
const K_FOAM: u32 = 1u;
const K_BUBBLE: u32 = 2u;
const K_DEBRIS: u32 = 3u;
const K_MOTE: u32 = 4u;
const K_RAIN: u32 = 5u;
const K_LEAF: u32 = 6u;
const K_SNOW: u32 = 8u;
const K_BANK: u32 = 7u;
const K_SPARK: u32 = 9u;
const K_SMOKE: u32 = 10u;
const K_STEAM: u32 = 11u;
const K_PARCEL: u32 = 12u;
const MAT_GRASS: u32 = 3u;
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
    return mat_at(vec3<i32>(floor(p)), P.grid_dims.xyz, 0u);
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
        // Sample the same ballistic arc as the collision sweep. The head
        // position and instantaneous velocity come from the last tick.
        let t = f32(i - e.first) * e.life0;
        let pos = e.pos - e.vel * t - vec3<f32>(0.0, 0.5 * F.a.z * t * t, 0.0);
        let cell = bitcast<vec3<u32>>(vec3<i32>(floor(pos)));
        let seed = pcg(cell.x ^ pcg(cell.y) ^ pcg(cell.z * 997u));
        let info = (e.info & 0xFFFFu) | (seed & 0xFFFF0000u);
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
        if (cold_belt(pos.xz) < rnd(&s) || open_column(pos) == 0.0) { p.life = 0.0; }
        if (P.lod_head.y == 1 && (any(pos.xz < vec2<f32>(0.0)) || any(pos.xz >= vec2<f32>(P.grid_dims.xz*8)))) {
            if (near_open_column(pos) == 0.0) { p.life = 0.0; }
        }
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
        if (m == MAT_WATER || blocks_ray(m) || p.pos.y < 0.0) { dead = true; }
    } else if (!dead && k == K_SNOW) {
        let phase = t*(1.4+shade) + f32(seed);
        p.pos += (p.vel + vec3<f32>(cos(phase),0.11*sin(phase),sin(phase*1.3)) * (0.28*cpm))*dt;
        let c = vec3<i32>(floor(p.pos));
        if (P.lod_head.y == 1 && (any(c < vec3<i32>(0)) || any(c >= P.grid_dims.xyz*8))) {
            dead = lod_mat(0,c-P.lod[0].xyz) != 0u;
        } else { dead = world_mat(p.pos) != 0u; }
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

// `near`: the root is on the far land round the eye (level 0), not in the grid.
fn grass_light(root: vec3<f32>, near: bool) -> u32 {
    // Sun visibility from just above the ground (glass lets light in).
    pass_glass = true;
    let sun = normalize(P.sun_dir.xyz);
    let lift = root + vec3<f32>(0.0, 0.6, 0.0) + sun * 0.5;
    var shaded: bool;
    if (near) { shaded = lod_occluded(lift, sun, 0, u32(P.grid_dims.w) / 2u); }
    else { shaded = trace(lift, sun, u32(P.grid_dims.w) / 2u).hit || land_occluded(lift, sun, u32(P.grid_dims.w) / 2u); }
    // Cache vertical exposure separately from sun visibility.
    var sky = 1.0;
    if (near) { sky = near_open_column(root); }
    else { sky = open_column(root); }
    return select(1u, 0u, shaded) | (u32(sky) << 1u);
}

// Queue only roots whose lighting needs to be recomputed. The second
// dispatch traces dense batches instead of keeping a whole scan group
// waiting for a handful of rays at the moving edge of the window.
fn append_blade(root: vec3<f32>, d: f32, reach: u32, hq: u32, lit: u32, cache: u32, near: bool, refresh: bool) {
    if (atomicAdd(&draw_args[12], 1u) >= F.c.y) {
        // Never reuse a placeholder if this column returns under budget.
        grass[cache].w = 0u;
        return;
    }
    // Near and far draw lists grow from opposite ends of the same allocation.
    // Allow for camera movement before the next scan when picking the list.
    var slot: u32;
    if (d > 4.2 * F.a.w + f32(F.k.y) + 2.0) {
        slot = F.c.y - 1u - atomicAdd(&draw_args[9], 1u);
    } else {
        slot = atomicAdd(&draw_args[5], 1u);
    }
    if (refresh) {
        let job = F.b.w + 2u * atomicAdd(&draw_args[13], 1u);
        alive[job] = slot;
        alive[job + 1u] = cache | select(0u, 0x80000000u, near);
    }
    // w: meadow colour (4 bits), height (8 bits), sun (1 bit), reach (11 bits)
    // The magnitude uses all 24 exact integer bits. Sign marks shelter.
    let packed = f32((hq << 12u) | ((lit & 1u) << 11u) | reach);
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
    let lit = grass_light(blade.xyz, (key >> 31u) != 0u);
    let packed = abs(blade.w) + f32((lit & 1u) << 11u);
    grass[slot].w = bitcast<u32>(select(-packed, packed, lit >= 2u));
    // A stacked column has an invalid tag. Only one root per valid
    // column can reach this write, regardless of the job order.
    if ((grass[cache].w >> 2u) == F.k.z) {
        grass[cache].w = (F.k.z << 2u) | lit;
    }
}

fn emit_grass(root: vec3<f32>, d: f32, reach: u32, hq: u32, near: bool, cache: u32) {
    // Multiple grass surfaces in one column (a ledge over grass) are
    // uncommon. Leave the tag invalid and rescan those columns in full.
    let first = grass[cache].y == GRASS_EMPTY;
    grass[cache].y = bitcast<u32>(i32(root.y));
    grass[cache].w = select(0u, F.k.z << 2u, first);
    append_blade(root, d, reach, hq, 0u, cache, near, true);
}

// A grass cell at the water's edge: water beside it at its own height or
// just above. Blades there would stand on the water surface.
fn shore_fine(c: vec3<i32>, dims: vec3<i32>) -> bool {
    for (var i = 0; i < 4; i++) {
        let d = select(select(vec3<i32>(0, 0, 1), vec3<i32>(0, 0, -1), i == 3), select(vec3<i32>(1, 0, 0), vec3<i32>(-1, 0, 0), i == 1), i < 2);
        if (mat_at(c + d, dims, 0u) == MAT_WATER || mat_at(c + d + vec3<i32>(0, 1, 0), dims, 0u) == MAT_WATER) { return true; }
    }
    return false;
}

fn shore_lod(c: vec3<i32>) -> bool {
    for (var i = 0; i < 4; i++) {
        let d = select(select(vec3<i32>(0, 0, 1), vec3<i32>(0, 0, -1), i == 3), select(vec3<i32>(1, 0, 0), vec3<i32>(-1, 0, 0), i == 1), i < 2);
        if (lod_mat(0, c + d) == MAT_WATER || lod_mat(0, c + d + vec3<i32>(0, 1, 0)) == MAT_WATER) { return true; }
    }
    return false;
}

// Water over a grass cell across a thin gap of air (water settled on a
// slope finer than its own 10 cm grid): no blade, it would stand in the water.
fn water_over_fine(c: vec3<i32>, dims: vec3<i32>) -> bool {
    for (var k = 2; k <= 2 * i32(P.resolution.w); k++) {
        let m = mat_at(c + vec3<i32>(0, k, 0), dims, 0u);
        if (m == MAT_WATER) { return true; }
        if (m != 0u && (u32(palette[m].w) & MAT_FLAG_FOLIAGE) == 0u) { return false; }
    }
    return false;
}

fn water_over_lod(c: vec3<i32>) -> bool {
    for (var k = 2; k <= 2 * i32(P.resolution.w); k++) {
        let m = lod_mat(0, c + vec3<i32>(0, k, 0));
        if (m == MAT_WATER) { return true; }
        if (m != 0u && (u32(palette[m].w) & MAT_FLAG_FOLIAGE) == 0u) { return false; }
    }
    return false;
}

// Whether the cell a cached blade stands in (just above its grass) is
// water now: the column is scanned again rather than trusting the cache.
fn root_wet(x: i32, y: i32, z: i32, near: bool) -> bool {
    if (near) {
        let o = vec3<i32>(P.lod[0].xyz);
        return lod_mat(0, vec3<i32>(x, y, z) - o) == MAT_WATER;
    }
    return mat_at(vec3<i32>(x, y, z), P.grid_dims.xyz, 0u) == MAT_WATER;
}

// A column of the grass window past the fine grid, on the far land in fine
// cells round the eye (level 0 when lod_head.y is 1): the same scan.
fn grass_near(x: i32, z: i32, base: vec2<f32>, d: f32, reach: u32, hq: u32, cache: u32) {
    let o = vec3<i32>(P.lod[0].xyz);
    let bd = P.lod[1].xyz;
    let cx = x - o.x;
    let cz = z - o.z;
    if (cx < 0 || cz < 0 || cx >= bd.x * 8 || cz >= bd.z * 8) { return; }
    var y = min(F.g.y - o.y, bd.y * 8 - 1);
    let above = lod_mat(0, vec3<i32>(cx, y + 1, cz));
    var open = above == 0u || (u32(palette[above].w) & MAT_FLAG_FOLIAGE) != 0u;
    while (y >= max(F.g.w - o.y, 0)) {
        let c = vec3<i32>(cx, y, cz);
        let b = c / 8;
        let e = lod_brick(0, b);
        if (e == 0u) { y = b.y * 8 - 1; open = true; continue; }
        // as in the box: a mixed brick with no grass is crossed at once
        // (cell by cell, the near land's scan took 8 to 20 ms when it moved)
        if ((e & UNIFORM_BIT) == 0u && lod_brick_without_grass(e)) {
            let low = lod_cell(0, e, vec3<i32>(c.x - b.x * 8, 0, c.z - b.z * 8));
            open = low == 0u || (u32(palette[low].w) & MAT_FLAG_FOLIAGE) != 0u;
            y = b.y * 8 - 1;
            continue;
        }
        let mat = lod_cell(0, e, c - b * 8);
        let through = mat == 0u || (u32(palette[mat].w) & MAT_FLAG_FOLIAGE) != 0u;
        if (mat == MAT_GRASS && open && !shore_lod(c) && !water_over_lod(c)) { emit_grass(vec3<f32>(base.x, f32(y + o.y + 1), base.y), d, reach, hq, true, cache); }
        open = through;
        if ((e & UNIFORM_BIT) != 0u) { y = b.y * 8 - 1; } else { y -= 1; }
    }
}

// Whether a mixed brick (`entry`) holds no grass, from its palette: the
// scan below then crosses it at once. False where that cannot be told.
fn brick_without_grass(entry: u32) -> bool {
    let off = entry - 1u;
    let hdr = pool[off];
    var base = off + 1u;
    if ((hdr & PACKED_FULL) == 0u) { base += 16u; }
    let b = hdr & 0xFFu;
    if (b == 0u) { return (pool[base] & 0xFFFFu) != MAT_GRASS; }
    if (b == 16u) { return false; }
    let n = (hdr >> 8u) & 0x1FFu;
    for (var i = 0u; i < n; i++) {
        if (((pool[base + (i >> 1u)] >> ((i & 1u) * 16u)) & 0xFFFFu) == MAT_GRASS) { return false; }
    }
    return true;
}

// brick_without_grass for a record in the near land's pool
fn lod_brick_without_grass(entry: u32) -> bool {
    let off = u32(P.lod[2].x) + entry - 1u;
    let hdr = lw(0, off);
    var base = off + 1u;
    if ((hdr & PACKED_FULL) == 0u) { base += 16u; }
    let b = hdr & 0xFFu;
    if (b == 0u) { return (lw(0, base) & 0xFFFFu) != MAT_GRASS; }
    if (b == 16u) { return false; }
    let n = (hdr >> 8u) & 0x1FFu;
    for (var i = 0u; i < n; i++) {
        if (((lw(0, base + (i >> 1u)) >> ((i & 1u) * 16u)) & 0xFFFFu) == MAT_GRASS) { return false; }
    }
    return true;
}

// Sample once per candidate, not at every vertex of the blade. Two
// overlapping scales keep neighbouring stems together in small tufts.
fn meadow_patch(q: vec2<f32>) -> f32 {
    let p = vec2<i32>(floor(q));
    let f = smoothstep(vec2<f32>(0.0), vec2<f32>(1.0), fract(q));
    let k = bitcast<u32>(p.x) * 73856093u + bitcast<u32>(p.y) * 19349663u;
    let u = vec4<f32>(f32(pcg(k)), f32(pcg(k + 73856093u)), f32(pcg(k + 19349663u)), f32(pcg(k + 93205756u))) * (1.0 / 4294967296.0);
    return mix(mix(u.x, u.y, f.x), mix(u.z, u.w, f.x), f.y);
}

// One column of the grass window: find the ground from above; on grass, a
// blade with a random height, its sun visibility traced once here.
@compute @workgroup_size(8, 8, 1)
fn fx_grass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = F.c.z;
    if (gid.x >= n || gid.y >= n) { return; }
    let sp = i32(F.c.w);
    let col = vec2<i32>(F.g.x, F.g.z) + vec2<i32>(gid.xy) * sp;
    // stable per world column, so blades stay put as the window moves
    var s = pcg(u32(col.x + 0x4000) * 73856093u ^ u32(col.y + 0x4000) * 19349663u);
    let jx = rnd(&s);
    let jz = rnd(&s);
    let x = col.x + i32(jx * f32(sp));
    let z = col.y + i32(jz * f32(sp));
    let base = vec2<f32>(f32(x) + fract(jx * f32(sp)), f32(z) + fract(jz * f32(sp)));
    let d = length(base - F.h.xz);
    let radius = F.h.w;
    // Each column keeps its own draw distance. The extra scan margin covers
    // camera movement until the next scan, so a refresh cannot pop blades in.
    let pick = rnd(&s);
    if (pick >= 0.85) { return; }
    let rank = pick / 0.85;
    let rank2 = rank * rank;
    let reach = u32(mix(1.0 / 3.0, 1.0, rank2 * rank2) * 2047.0);
    if (d > radius * f32(reach) / 2047.0 + f32(F.k.y)) { return; }
    let dims = P.grid_dims.xyz;
    let near = x < 0 || z < 0 || x >= dims.x * 8 || z >= dims.z * 8;
    if (near && P.lod_head.y != 1) { return; }
    let dm = f32(P.resolution.w);
    let site = base / dm;
    let meadow = meadow_patch(site * 0.065);
    let tuft = meadow_patch(site * 0.43 + vec2<f32>(23.0, -27.0));
    let fleck = rnd(&s);
    let ear = fleck > 0.92 && tuft > 0.56 && meadow > 0.48;
    let h = dm * (0.23 + tuft * 0.68 + 0.41 * rnd(&s) + select(0.0,0.27,ear));
    let tone = clamp(0.54 * meadow + 0.29 * tuft + 0.17 * fleck,0.0,1.0);
    let hue = select(u32(round(14.0 * tone)), 15u, ear);
    let hq = (hue << 8u) | u32(clamp(h * 16.0, 8.1, 255.0));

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
    let wet = old.y != GRASS_EMPTY && root_wet(x, bitcast<i32>(old.y), z, near);
    // The far land in fine cells was replaced: the same land where the old
    // one reached this column (a brick in from its edge, for the shore
    // tests) over the same rows (the scan reads no others).
    let o = P.lod[0].xyz;
    let top = o.y + P.lod[1].y * 8;
    let kept = x >= F.kept_lo.x + 8 && x < F.kept_hi.x - 8 && z >= F.kept_lo.z + 8 && z < F.kept_hi.z - 8
        && max(F.kept_lo.y, F.g.w) == max(o.y, F.g.w) && min(F.kept_hi.y, F.g.y + 2) == min(top, F.g.y + 2);
    if (!edited && !wet && (old.w >> 2u) == F.k.z - 1u && all(old.xz == coord) && (!near || (F.k.w & 2u) == 0u || kept)) {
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
            append_blade(root, d, reach, hq, lit, cache, near, refresh);
            return;
        }
        grass[cache].w = tag | lit;
        return;
    }
    grass[cache] = vec4<u32>(coord.x, GRASS_EMPTY, coord.y, tag);
    if (near) {
        grass_near(x, z, base, d, reach, hq, cache);
        return;
    }
    // An overhang and the ground below can both grow grass. Visit each
    // exposed surface in the window, skipping homogeneous spans at once.
    var y = min(F.g.y, dims.y * 8 - 1);
    let above = mat_at(vec3<i32>(x, y + 1, z), dims, 0u);
    var open = above == 0u || (u32(palette[above].w) & MAT_FLAG_FOLIAGE) != 0u;
    while (y >= max(F.g.w, 0)) {
        let c = vec3<i32>(x, y, z);
        let b = c / 8;
        let ge = group_entry(b / 4, dims);
        if (ge == 0u) { y = (b.y / 4) * 32 - 1; open = true; continue; }
        let e = page_entry(ge, b);
        if (e == 0u) { y = b.y * 8 - 1; open = true; continue; }
        // (a crown's leaves and twigs: no grass in the brick, only whether
        // its lowest cell in the column lets light down matters)
        if ((e & UNIFORM_BIT) == 0u && brick_without_grass(e)) {
            let low = cell_mat(e, vec3<i32>(c.x - b.x * 8, 0, c.z - b.z * 8));
            open = low == 0u || (u32(palette[low].w) & MAT_FLAG_FOLIAGE) != 0u;
            y = b.y * 8 - 1;
            continue;
        }
        let mat = cell_mat(e, c - b * 8);
        let through = mat == 0u || (u32(palette[mat].w) & MAT_FLAG_FOLIAGE) != 0u;
        if (mat == MAT_GRASS && open && !shore_fine(c, dims) && !water_over_fine(c, dims)) { emit_grass(vec3<f32>(base.x, f32(y + 1), base.y), d, reach, hq, false, cache); }
        open = through;
        if ((ge & UNIFORM_BIT) != 0u) { y = (b.y / 4) * 32 - 1; }
        else if ((e & UNIFORM_BIT) != 0u) { y = b.y * 8 - 1; }
        else { y -= 1; }
    }
}
