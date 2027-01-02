// Drawing the effects (effects.wgsl simulates them) into the HDR image after
// the trace: particles as small voxel cubes, grass as columns of voxel
// cubes that sway smoothly in the wind. Hidden where the traced scene is nearer; both sort
// among themselves with a depth buffer.

struct Whirl {
    at: vec4<f32>,   // xyz = its foot (cells), w = radius of the strongest wind (m)
    way: vec4<f32>,  // xyz = how it goes, w = its strongest wind (m/s; 0: none)
};

struct FxParams {
    a: vec4<f32>,
    b: vec4<u32>,
    c: vec4<u32>,
    wind: vec4<f32>, // xyz = the mean wind (m/s), w = 1 where the air moves
    whirls: array<Whirl, 2>,
};

@group(0) @binding(0) var<uniform> P: Params;
// x = distance to the first opaque surface (the water counts when seen from
// above), y = distance to the first solid one
@group(0) @binding(16) var scene_depth: texture_2d<f32>;
@group(0) @binding(10) var<storage, read> particles: array<Particle>;
@group(0) @binding(13) var<storage, read> alive: array<u32>;
@group(0) @binding(3) var<storage, read> palette: array<vec4<f32>>;
@group(0) @binding(50) var<storage, read> grass_shown: array<ShownBlade>;
@group(0) @binding(14) var<uniform> F: FxParams;
// trace.wgsl's lights from glowing cells
struct Light {
    pos: vec4<f32>,
    col: vec4<f32>,
};
@group(0) @binding(25) var<storage, read> lights: array<Light>;
@group(0) @binding(26) var<storage, read> light_grid: array<u32>;

// Light from the glowing cells nearby, without shadows (blades and specks
// are too small to need them): every light of the grid cell.
fn glow_light(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if (P.lights.w <= 0) { return vec3<f32>(0.0); }
    let g = vec3<i32>(floor((p - P.lights_o.xyz) / P.lights_f.x));
    if (any(g < vec3<i32>(0)) || any(g >= P.lights.xyz)) { return vec3<f32>(0.0); }
    let head = light_grid[u32(g.x + g.y * P.lights.x + g.z * P.lights.x * P.lights.y)];
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < (head & 0xFFu); i++) {
        let l = flame_light(lights[light_grid[(head >> 8u) + i]]);
        let v = l.pos.xyz - p;
        let d2 = dot(v, v);
        if (d2 >= l.pos.w * l.pos.w) { continue; }
        let dist = sqrt(d2);
        let win = clamp(1.0 - pow(dist / l.pos.w, 4.0), 0.0, 1.0);
        // blades take light on both sides
        let ndl = 0.35 + 0.65 * abs(dot(n, v / max(dist, 1e-4)));
        sum += l.col.rgb * (ndl * win * win / max(d2, l.col.w * l.col.w + 1.0));
    }
    return sum;
}

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) albedo: vec3<f32>,
    // x = 1 for bubbles (seen through the water), y = sun visibility, z = height along a blade
    @location(3) @interpolate(flat) flags: vec3<f32>,
    @location(4) height: f32,
    // For what flies: how much of its place it leaves within a frame, 0..1
    // (blades and what lies still: 0).
    @location(5) @interpolate(flat) passing: f32,
};

const NEAR: f32 = 0.05;
const MAT_DIRT: u32 = 2u;
const MAT_GRASS: u32 = 3u;
const MAT_SNOW: u32 = 40u;

// Reversed-z clip position of a grid-local point, with the trace's jitter so
// effects get anti-aliased with the rest.
fn project(wp: vec3<f32>) -> vec4<f32> {
    let v = wp - P.cam_pos.xyz;
    let z = dot(v, P.cam_fwd.xyz);
    let tanf = P.cam_pos.w;
    let aspect = P.cam_fwd.w;
    let j = P.jitter.xy / vec2<f32>(P.resolution.xy) * 2.0 * z;
    return vec4<f32>(dot(v, P.cam_right.xyz) / (tanf * aspect) - j.x, dot(v, P.cam_up.xyz) / tanf + j.y, NEAR, z);
}

// Nothing that floats in the air gets right in front of the eye, where a flake
// would be as large as a house: the face is in its way.
fn clear_of_the_eye(at: vec3<f32>) -> f32 {
    return smoothstep(0.28, 1.15, length(at - P.cam_pos.xyz) / (10.0 * DM));
}

// (papinvox_core::effects, effects.wgsl)
const LEAF_BOUND: u32 = 8u;
const RAG: u32 = 9u;            // (papinvox_core::effects `RAG`)
// The cells of a leaf, four to a shape (papinvox_core::leaves `SHAPES`).
var<private> LEAF_CELLS: array<vec2<f32>, 16> = array<vec2<f32>, 16>(
    vec2<f32>(0., 0.), vec2<f32>(1., 0.), vec2<f32>(0., 1.), vec2<f32>(1., 1.),
    vec2<f32>(0., 0.), vec2<f32>(1., 0.), vec2<f32>(2., 0.), vec2<f32>(1., 1.),
    vec2<f32>(0., 0.), vec2<f32>(0., 1.), vec2<f32>(0., 2.), vec2<f32>(1., 1.),
    vec2<f32>(0., 0.), vec2<f32>(1., 0.), vec2<f32>(1., 1.), vec2<f32>(2., 1.));

// How a leaf is turned: it rocks from side to side, slowly goes round, and
// comes down flat (`flies` = 0).
fn leaf_turn(phase: f32, way: f32, flies: f32) -> mat3x3<f32> {
    let round = way * flies;
    let rock = vec2<f32>(1.15 * cos(phase), 0.8 * cos(phase * 0.77 + 1.3)) * flies;
    let c = cos(vec3<f32>(round, rock));
    let s = sin(vec3<f32>(round, rock));
    let about_y = mat3x3<f32>(vec3<f32>(c.x, 0., -s.x), vec3<f32>(0., 1., 0.), vec3<f32>(s.x, 0., c.x));
    let about_z = mat3x3<f32>(vec3<f32>(c.y, s.y, 0.), vec3<f32>(-s.y, c.y, 0.), vec3<f32>(0., 0., 1.));
    let about_x = mat3x3<f32>(vec3<f32>(1., 0., 0.), vec3<f32>(0., c.z, s.z), vec3<f32>(0., -s.z, c.z));
    return about_z * about_x * about_y;
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    let p = particles[alive[ii]];
    let face = vi / 6u;
    let k = vi % 6u;
    // two triangles per face: corners (0,0) (1,0) (1,1) / (0,0) (1,1) (0,1)
    var uvs = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
                                  vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let uv = uvs[k];
    let axis = face / 2u;
    let sgn = select(-1.0, 1.0, face % 2u == 1u);
    var n = vec3<f32>(0.0);
    var corner = vec3<f32>(0.0);
    // culling is off, so the winding does not matter
    if (axis == 0u) { n = vec3<f32>(sgn, 0.0, 0.0); corner = vec3<f32>(sgn, uv.x, uv.y); }
    if (axis == 1u) { n = vec3<f32>(0.0, sgn, 0.0); corner = vec3<f32>(uv.x, sgn, uv.y); }
    if (axis == 2u) { n = vec3<f32>(0.0, 0.0, sgn); corner = vec3<f32>(uv.x, uv.y, sgn); }
    let kind = p.info & 0xFu;
    let size = f32(max((p.info >> 4u) & 0xFu, 1u));
    let mat = (p.info >> 8u) & 0xFFu;
    let shade = f32((p.info >> 16u) & 0xFFu) / 255.0;
    // snapped to a grid of its own size: the voxel look
    let c = floor(p.pos / size) * size + vec3<f32>(size * 0.5);
    // One cube per particle. Rain, debris, leaves and surface foam
    // keep the same edge length along all three local axes.
    var center = c;
    var scale = size;
    if kind == K_PARCEL || kind == K_GAUGE { center = p.pos; }
    if kind == K_DUST {
        center = p.pos;
        scale *= (0.55 + 0.45 * shade) * smoothstep(0.0, 0.35, p.life) * clear_of_the_eye(center);
    }
    if kind == K_BOLT {
        center = p.pos;
        scale *= 0.7 + 0.5 * shade;
    }
    if kind == K_SPRAY || kind == K_DEBRIS || kind == K_MOTE {
        center = p.pos;
        scale *= smoothstep(0.0, 0.22, p.life);
        if kind == K_MOTE { scale *= clear_of_the_eye(center); }
    }
    if kind == K_FOAM || kind == K_BUBBLE {
        center = p.pos;
        scale *= (0.64 + 0.45 * shade) * smoothstep(0.0, 0.38, p.life);
    }
    if kind == K_BANK {
        center = p.pos;
        scale *= smoothstep(0.0, 0.07, p.life);
    }
    if kind == K_SPARK {
        center = p.pos;
        scale *= (0.35 + 0.45 * shade) * smoothstep(0.0, 0.35, p.life);
    }
    if kind == K_SNOW {
        center = p.pos;
        let dist = length(center - P.cam_pos.xyz) / (10.0 * DM);
        scale *= (0.40 + shade * 0.60) * smoothstep(0.0,0.55,p.life) * clear_of_the_eye(center) * min(1.0,0.013 * dist * 10.0 * DM / size);
    }
    var offset = corner * (0.5 * scale);
    if kind == K_LEAF {
        // four cubes that tumble as one, and lie flat on the grid of the land
        let seed = (p.info >> 16u) & 0x3FFFu;
        let bound = ((p.info >> 4u) & 15u) == LEAF_BOUND;
        let lies = all(p.vel == vec3<f32>(0.0));
        let flies = select(select(1.0, 0.0, lies), smoothstep(0.0, 0.7, p.life), bound);
        scale = select(smoothstep(0.0, 0.55, p.life), 1.0, bound) * clear_of_the_eye(p.pos);
        center = p.pos;
        let phase = P.sun_dir.w * (2.2 + 1.9 * shade) + f32(seed) * 0.91;
        if bound {
            let swing = flies * F.a.w * (0.07 + 0.11 * shade);
            center += swing * vec3<f32>(sin(phase), 0.45 * abs(cos(phase)), sin(phase * 0.77 + 1.3));
        }
        let at = LEAF_CELLS[(seed & 3u) * 4u + (p.info >> 30u)];
        let turn = leaf_turn(phase, f32(seed) * 0.37 + P.sun_dir.w * (shade - 0.5) * 2.4, flies);
        offset = turn * ((vec3<f32>(at.x, 0.0, at.y) + 0.5 * corner) * scale);
        n = turn * n;
    }
    if kind == K_DEBRIS {
        let angle = shade * 6.28 + p.life * (4.0 + 9.0 * shade);
        let cs = cos(angle);
        let sn = sin(angle);
        offset = vec3<f32>(cs * offset.x - sn * offset.y, sn * offset.x + cs * offset.y, offset.z);
        n = vec3<f32>(cs * n.x - sn * n.y, sn * n.x + cs * n.y, n.z);
    }
    let wp = center + offset;
    var o: VOut;
    o.pos = project(wp);
    o.world = wp;
    o.normal = n;
    let step = length(p.vel) * F.a.x;
    o.passing = clamp(step / max(step + scale, 1e-3), 0.02, 1.0);
    var albedo = vec3<f32>(0.70, 0.84, 0.90);
    if (kind == K_SPRAY) {
        albedo = mix(vec3<f32>(0.46, 0.68, 0.76), vec3<f32>(0.94, 0.98, 1.0), sqrt(shade));
        albedo *= 1.0 + 1.8 * step(0.85, shade) * max(n.y, 0.0);
    }
    // (water in one piece: some of it white, the rest as clear as a stream)
    if (kind == K_PARCEL) { albedo = mix(vec3<f32>(0.20, 0.50, 0.58), vec3<f32>(0.90, 0.97, 1.0), smoothstep(0.25, 0.85, shade)); }
    if (kind == K_FOAM) { albedo = mix(vec3<f32>(0.62, 0.80, 0.85), vec3<f32>(0.95, 0.99, 1.0), shade); }
    if (kind == K_BUBBLE) { albedo = vec3<f32>(0.85, 0.95, 1.0) * 1.3; }
    if (kind == K_DEBRIS || kind == K_LEAF || kind == K_BANK) { albedo = palette[mat].rgb; }
    if (kind == K_LEAF && u32(size) == RAG) {
        let dye = vec3<f32>(f32(mat >> 5u) / 7.0, f32((mat >> 2u) & 7u) / 7.0, f32(mat & 3u) / 3.0);
        albedo = dye * dye * (0.85 + 0.3 * shade);
    }
    if (kind == K_BANK && mat == MAT_GRASS) {
        let sod = palette[MAT_GRASS].rgb * mix(vec3<f32>(0.53, 0.81, 1.21), vec3<f32>(1.01, 1.0, 0.62), shade);
        albedo = select(palette[MAT_DIRT].rgb, sod, n.y > 0.5);
    }
    if (kind == K_MOTE) {
        albedo = vec3<f32>(0.9, 0.85, 0.7);
        if (mat != 0u) { albedo = mix(palette[mat].rgb, albedo, 0.25 + shade * 0.45); }
    }
    if (kind == K_RAIN) { albedo = vec3<f32>(0.42, 0.46, 0.52); }
    if (kind == K_SNOW) { albedo = vec3<f32>(1.55,1.75,2.0); }
    if (kind == K_DUST) {
        // dry and stirred up it is paler than what it came from
        albedo = select(mix(palette[mat].rgb, vec3<f32>(0.42, 0.36, 0.28), 0.25 + 0.35 * shade), vec3<f32>(1.15, 1.25, 1.4), mat == MAT_SNOW);
    }
    o.albedo = albedo * (0.85 + 0.15 * shade);
    o.flags = vec3<f32>(select(0.0, 1.0, kind == K_BUBBLE), 1.0, 0.0);
    o.height = 1.0;
    if (kind == K_SPARK) {
        // its own light (height < 0): white-hot, cooling to a dull red
        o.albedo = fire_colour(clamp(p.life * 1.1, 0.12, 0.95)) * 1.4;
        o.height = -1.0;
    }
    if (kind == K_BOLT) {
        // it flickers a few times and goes out
        let beat = 0.45 + 0.55 * step(0.0, sin(P.sun_dir.w * 95.0));
        o.albedo = mix(vec3<f32>(0.55, 0.62, 1.0), vec3<f32>(1.0), shade) * (9.0 * beat * smoothstep(0.0, 0.09, p.life));
        o.height = -1.0;
    }
    if (kind == K_GAUGE) {
        let load = f32(mat) / 200.0;
        let low = mix(vec3<f32>(0.02, 0.20, 0.55), vec3<f32>(0.05, 0.62, 0.16), smoothstep(0.0, 0.3, load));
        let high = mix(vec3<f32>(0.95, 0.75, 0.04), vec3<f32>(1.0, 0.05, 0.02), smoothstep(0.55, 0.95, load));
        // (a face a side, so that the cubes read as cubes)
        o.albedo = mix(low, high, smoothstep(0.3, 0.55, load)) * (0.62 + 0.38 * max(n.y, 0.0) + 0.16 * abs(n.x));
        o.height = -2.0;
    }
    return o;
}

// Smoke and vapour are translucent voxel parcels on the world lattice.
// Draw their three visible faces. A parcel grows as it cools and disperses.
struct VapourOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) colour: vec4<f32>,
};
@vertex
fn vs_vapour(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VapourOut {
    let p = particles[alive[F.b.w + F.c.w - 1u - ii]];
    let steam = (p.info & 15u) == K_STEAM;
    let seed = f32(p.info >> 16u) / 65535.0;
    let age = clamp(1.0 - 60.0 * p.life / max(1.0, f32((p.info >> 8u) & 255u)), 0.0, 1.0);
    let size = max(1.0, round(F.a.w * (0.74 + seed * 0.55) * (0.054 + 0.11 * age)));
    let a = smoothstep(0.0, 0.10, age) * (1.0 - smoothstep(0.22, 1.0, age));
    let soot = mix(vec3<f32>(0.062,0.051,0.047), vec3<f32>(0.18,0.169,0.151), seed);
    let colour = select(soot, vec3<f32>(0.76,0.84,0.90), steam) * (1.0 - 0.78 * P.key_light.w);
    let lo=floor(p.pos-size*0.5);
    let side=select(vec3<f32>(0.0),vec3<f32>(1.0),P.cam_pos.xyz>lo+size*0.5);
    var coords=array<vec2<f32>,6>(vec2<f32>(0.,0.),vec2<f32>(1.,0.),vec2<f32>(1.,1.),vec2<f32>(0.,0.),vec2<f32>(1.,1.),vec2<f32>(0.,1.));
    let uv=coords[vi%6u];
    var k=vec3<f32>(side.x,uv);
    if vi/6u==1u {k=vec3<f32>(uv.x,side.y,uv.y);}
    if vi/6u==2u {k=vec3<f32>(uv,side.z);}
    var o: VapourOut;
    o.world=lo+k*size;
    o.pos=project(o.world);
    let shade=select(0.83,1.0,vi/6u==1u);
    o.colour=vec4<f32>(colour*shade,a*select(0.32,0.46,steam));
    return o;
}

@fragment
fn fs_vapour(in: VapourOut) -> @location(0) vec4<f32> {
    let scene=textureLoad(scene_depth,vec2<i32>(in.pos.xy),0).x;
    if scene<distance(in.world,P.cam_pos.xyz){discard;}
    return vec4<f32>(in.colour.rgb*in.colour.w,in.colour.w);
}

// One grass blade, built of voxels: runs of whole cells, each a box, that
// step outwards from the foot of the tuft as they go up; the outermost
// blades arch over and hang at the tip. Each run is shifted as the blade
// bends (a gentle sway in the wind, more towards the tip; pushed aside and
// flattened where something walks or lies on it). The sway is smooth, not
// from cell to cell. Only the three faces of a box that can face the camera
// are drawn: 72 vertices; far blades are one box.
const RUNS: u32 = 4u;

// The foot and the top of a run in sixteenths of the height, and how many
// steps out it stands.
fn blade_run(curl: u32, seg: u32) -> vec3<i32> {
    var upright = array<vec3<i32>, 4>(vec3<i32>(0, 7, 0), vec3<i32>(7, 12, 0), vec3<i32>(12, 15, 0), vec3<i32>(15, 16, 0));
    var leaning = array<vec3<i32>, 4>(vec3<i32>(0, 6, 0), vec3<i32>(6, 11, 0), vec3<i32>(10, 14, 1), vec3<i32>(13, 16, 2));
    var bent = array<vec3<i32>, 4>(vec3<i32>(0, 6, 0), vec3<i32>(5, 11, 1), vec3<i32>(10, 14, 2), vec3<i32>(13, 15, 3));
    var arched = array<vec3<i32>, 4>(vec3<i32>(0, 7, 0), vec3<i32>(6, 12, 1), vec3<i32>(11, 13, 2), vec3<i32>(8, 12, 3));
    if (curl == 0u) { return upright[seg]; }
    if (curl == 1u) { return leaning[seg]; }
    if (curl == 2u) { return bent[seg]; }
    return arched[seg];
}

@vertex
fn vs_grass(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    // (the far ones from the other end of the list: a box each)
    let far = vi >= 18u * RUNS;
    let g = grass_shown[select(ii, arrayLength(&grass_shown) - 1u - ii, far)];
    let bits = g.bits;
    let root = g.root;
    let seed = (bitcast<u32>(i32(root.x)) * 73856093u ^ bitcast<u32>(i32(root.z)) * 19349663u) & 0x7FFu;
    let light = unpack2x16unorm(g.lit_fade);
    let fade = light.y;
    let sheltered = ((bits >> 23u) & 1u) != 0u;
    let h = f32((bits >> 7u) & 63u) * select(1.0, 0.6, sheltered);
    let way = (bits >> 13u) & 7u;
    let curl = (bits >> 16u) & 3u;
    let hue = (bits >> 18u) & 15u;
    let ear = ((bits >> 22u) & 1u) != 0u;
    let seg = (vi % (18u * RUNS)) / 18u;
    let face = (vi % 18u) / 6u;
    let k = vi % 6u;
    let push = g.push;
    let flat = g.flat;
    // a flattened blade lies down to a single cell
    let cells = max(i32(round(mix(h, 1.0, smoothstep(0.0, 0.7, flat)))), 1);
    // this run's cells, [y0, y1) of the height, and its place in the tuft
    let run = select(blade_run(curl, seg), vec3<i32>(0, 12, i32(curl)), far);
    let y0 = (cells * run.x) / 16;
    let y1 = max((cells * run.y + 8) / 16, y0 + 1);
    // (a tall blade takes two cells at a step)
    let step = select(1 + cells / 18, 1, ear);
    var ways = array<vec2<i32>, 8>(vec2<i32>(1, 0), vec2<i32>(1, 1), vec2<i32>(0, 1), vec2<i32>(-1, 1),
                                   vec2<i32>(-1, 0), vec2<i32>(-1, -1), vec2<i32>(0, -1), vec2<i32>(1, -1));
    let dir = ways[way];
    var wide = vec2<i32>(1);
    if (run.z > 0) { wide = max(abs(dir) * step, vec2<i32>(1)); }
    // half of them have broad leaves
    if (far || (seed & 1u) == 0u && seg < 2u && !ear) { wide += select(vec2<i32>(0), vec2<i32>(1), dir == vec2<i32>(0)); }
    let stand = vec2<f32>(dir * (run.z * step) - select(vec2<i32>(0), wide - 1, dir < vec2<i32>(0)) * sign(run.z));
    // Translate each run as a rigid box, keeping the faces axis-aligned.
    let t = min(f32(y0 + y1) * 0.5 / f32(cells) + 0.2 * f32(run.z > 1), 1.0);
    let time = P.sun_dir.w;
    let wpos = root.xz / DM; // 10 cm units
    let wd = P.sway.zw;
    let gust = wind_gust(wpos * 0.1 + P.snow.zw, P.gale.xy, wd);
    // (a blade swings back and forth as it is held down, the harder the
    // quicker, and those side by side nearly together)
    let pace = time * 2.6 + dot(wpos, vec2<f32>(0.21, 0.17)) + f32(seed & 63u) * 0.02;
    let flutter = sin(pace * 1.31 + 1.0);
    let along = 0.06 + 0.62 * gust + (0.05 + 0.13 * gust) * sin(pace);
    let wind = (wd * along + vec2<f32>(-wd.y, wd.x) * (0.05 + 0.12 * gust) * flutter) * P.sway.y;
    // (a far one is a single box: as the middle of a near one goes)
    var bend = wind * h * select(0.75 * t * t, 0.30, far) * (1.0 - flat);
    if (!far) { bend += push * h * 0.9 * t; }
    let off = stand + bend;
    // It goes over the ground as that rises and falls (grass.wgsl
    // `ground_slope`): on a hillside it would lean into the earth, whose
    // steps would show between its slices. Each run reaches down to the one
    // below it, which went less far.
    let slope = (vec2<f32>(vec2<u32>(bits >> 24u, bits >> 28u) & vec2<u32>(15u)) - 8.0) / 6.0;
    let rise = dot(slope, off);
    let joint = clamp(rise, 0.0, 2.0) * sign(f32(y0));
    let lo = root + vec3<f32>(off.x, (f32(y0) + max(rise, -f32(y0)) - joint) * fade, off.y);
    let size = vec3<f32>(f32(wide.x), (f32(y1 - y0) + joint) * fade, f32(wide.y));
    // the face of the box on the camera's side along this axis
    let toward = P.cam_pos.xyz - (lo + size * 0.5);
    var uvs = array<vec2<f32>, 6>(vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
                                  vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0));
    let uv = uvs[k];
    var corner = vec3<f32>(0.0);
    var n = vec3<f32>(0.0);
    if (face == 0u) {
        let s = select(0.0, 1.0, toward.x > 0.0);
        corner = vec3<f32>(s, uv.x, uv.y);
        n = vec3<f32>(s * 2.0 - 1.0, 0.0, 0.0);
    } else if (face == 1u) {
        let s = select(0.0, 1.0, toward.y > 0.0);
        corner = vec3<f32>(uv.x, s, uv.y);
        n = vec3<f32>(0.0, s * 2.0 - 1.0, 0.0);
    } else {
        let s = select(0.0, 1.0, toward.z > 0.0);
        corner = vec3<f32>(uv.x, uv.y, s);
        n = vec3<f32>(0.0, 0.0, s * 2.0 - 1.0);
    }
    let wp = lo + corner * size;
    var o: VOut;
    o.pos = select(project(wp), vec4<f32>(0.0), dot(toward, toward) < EYE_CLEARS * EYE_CLEARS);
    o.world = wp;
    o.normal = n;
    // Tufts take the green of the ground they stand on, deep where the grass
    // does well and yellower where it is thin; ears are the colour of straw.
    // Each run is a single voxel colour.
    let green = mix(vec3<f32>(0.135, 0.225, 0.050), vec3<f32>(0.060, 0.168, 0.040), f32(hue) / 15.0);
    o.albedo = select(green, vec3<f32>(0.19, 0.20, 0.055), ear && seg >= 2u);
    // a gust lays them over and shows their paler sides (trace.wgsl
    // `wind_sheen` does the same to the turf)
    o.albedo *= vec3<f32>(1.0) + (gust - 0.30) * min(0.35 + 0.65 * P.sway.y, 1.6) * vec3<f32>(0.46, 0.38, 0.20);
    // crushed blades turn a duller, yellower green
    o.albedo *= mix(vec3<f32>(1.0), vec3<f32>(0.78, 0.72, 0.36), flat);
    o.flags = vec3<f32>(0.0, light.x, select(2.0, 1.0, sheltered));
    // one shade per box: darker near the ground, lighter towards the tip
    o.height = (f32(y1) - 0.5) / f32(cells);
    return o;
}

// ---------------------------------------------------------------------------
// Cloth (cloth.wgsl): cubes that lie in it, turned the way it hangs.

@group(0) @binding(58) var<storage, read> cloth_cubes: array<ClothCube>;

struct ClothOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) normal: vec3<f32>,
    // the cloth's own
    @location(2) @interpolate(flat) across: vec3<f32>,
    @location(3) @interpolate(flat) albedo: vec3<f32>,
    @location(4) @interpolate(flat) light: vec3<f32>,
};

fn unpack_way(v: u32) -> vec3<f32> {
    let p = unpack2x16snorm(v);
    var n = vec3<f32>(p, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) { n = vec3<f32>((1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0)), n.z); }
    return normalize(n);
}

// Of a cube the three faces towards the eye: 18 vertices.
@vertex
fn vs_cloth(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> ClothOut {
    let c = cloth_cubes[ii];
    // (they stand upright, as the cells of the land do: a fold goes in steps)
    var axes = array<vec3<f32>, 3>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    let reach = 0.5 * c.size;
    let face = vi / 6u;
    let toward = P.cam_pos.xyz - c.at;
    var uvs = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
                                  vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let uv = uvs[vi % 6u];
    let u = (face + 1u) % 3u;
    let v = (face + 2u) % 3u;
    let n = axes[face] * select(-1.0, 1.0, dot(toward, axes[face]) >= 0.0);
    let wp = c.at + (n + axes[u] * uv.x + axes[v] * uv.y) * reach;
    var o: ClothOut;
    o.pos = project(wp);
    o.world = wp;
    o.normal = n;
    o.across = unpack_way(c.across);
    let colour = unpack4x8unorm(c.colour).rgb;
    o.albedo = colour * colour;
    o.light = unpack4x8unorm(c.light).xyz;
    return o;
}

@fragment
fn fs_cloth(in: ClothOut) -> @location(0) vec4<f32> {
    let d = length(in.world - P.cam_pos.xyz);
    if (d > textureLoad(scene_depth, vec2<i32>(in.pos.xy), 0).x + 0.02) { discard; }
    let sun = normalize(P.sun_dir.xyz);
    // some of the sun comes through to the side that is turned away from it
    let front = dot(in.normal, sun);
    let through = abs(dot(in.across, sun));
    let direct = 0.8 * max(front, 0.0) + 0.27 * through * (1.0 - step(0.0, front));
    var light = sun_light() * (direct * in.light.x) + sky_fill(in.normal.y * 0.5 + 0.5) * (1.3 * in.light.y);
    light += glow_light(in.world, in.normal) + vec3<f32>(0.125, 0.115, 0.075) * (1.0 - in.light.y);
    // (what has come through it has its colour twice)
    let dyed = mix(in.albedo, in.albedo * in.albedo * 1.6 + 0.12 * in.albedo, 0.35 * (1.0 - step(0.0, front)));
    var col = dyed * light;
    let mid_height = (in.world.y + P.cam_pos.y) * 0.05 / DM;
    col = mix(col, air_colour((in.world - P.cam_pos.xyz) / max(d, 0.001)), air_scatter(d * 0.1 / DM, mid_height) * in.light.y);
    return vec4<f32>(col, 1.0 - in.light.z);
}

fn shade_px(in: VOut, front: bool) -> vec4<f32> {
    let px = vec2<i32>(in.pos.xy);
    let scene = textureLoad(scene_depth, px, 0);
    let sd = scene.xy;
    let d = length(in.world - P.cam_pos.xyz);
    let bubble = in.flags.x > 0.5;
    // bubbles show through the water surface; the rest stops at it
    let limit = select(sd.x, sd.y, bubble);
    if (d > limit + 0.02 && in.height > -1.5) { discard; }
    if (in.height < 0.0) { return vec4<f32>(in.albedo, 0.0); } // (alpha: see taa.wgsl `quick`)
    let sun = normalize(P.sun_dir.xyz);
    let n = in.normal;
    let blade = in.flags.z > 0.5;
    var ndl = max(dot(n, sun), 0.0) * 0.8;
    var sky = sky_fill(n.y * 0.5 + 0.5) * 1.3;
    if (blade) {
        // Light goes through a leaf: most of what falls on the turf round it
        // reaches all its sides, and the sides still differ.
        ndl = 0.72 * max(sun.y, 0.0) + 0.45 * ndl;
        sky = sky_fill(0.75 + 0.25 * n.y) * 1.2;
    }
    let sky_amount = select(scene.w, 1.0, scene.z > 0.0);
    var visibility = in.flags.y;
    if (blade && scene.z <= -1.0 && scene.z > -16.0) {
        // Match the ground immediately behind the blade. Where its tip
        // silhouettes against a distant surface, use the root's own shadow.
        let near = 1.0 - smoothstep(0.5, 2.0, (sd.x - d) / DM);
        visibility = mix(visibility, -1.0 - scene.z, near);
    }
    var light = (sun_light() * ndl * visibility + sky) * sky_amount + glow_light(in.world, n);
    light += vec3<f32>(0.125, 0.115, 0.075) * (1.0 - sky_amount);
    var albedo = in.albedo;
    if (blade) {
        // darker near the ground, light through the blade from behind
        if (P.snow.x > 0.0 && in.flags.z > 1.5) {
            albedo = mix(albedo,vec3<f32>(0.73,0.81,0.91),P.snow.x*cold_belt(in.world.xz)*(0.85 + 0.15*in.height));
        }
        albedo *= 0.42 + 0.66 * in.height;
        let back = max(dot(-n, sun), 0.0);
        light += sun_light() * vec3<f32>(0.34, 0.42, 0.20) * back * visibility * (0.25 + 0.75 * in.height) * sky_amount;
    }
    var col = albedo * light;
    if (bubble && d > sd.x) {
        // seen through the water: fade towards its colour with depth
        let w = 1.0 - exp(-((d - sd.x) / DM) * 0.12);
        col = mix(col, vec3<f32>(0.05, 0.16, 0.2) * sky_amount, clamp(w, 0.0, 0.85));
    }
    let mid_height = (in.world.y + P.cam_pos.y) * 0.05 / DM;
    let scatter = air_scatter(d * 0.1 / DM, mid_height) * sky_amount;
    col = mix(col, air_colour((in.world - P.cam_pos.xyz) / max(d, 0.001)), scatter);
    // What has gone on by the next frame is seen as it is now. Averaged over
    // the frames, a flake or a drop would be a twentieth of itself. And it
    // leaves no trail: see `quick` in taa.wgsl.
    return vec4<f32>(col, 1.0 - in.passing);
}

@fragment
fn fs(in: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    return shade_px(in, front);
}
