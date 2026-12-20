// Drawing the effects (effects.wgsl simulates them) into the HDR image after
// the trace: particles as small voxel cubes, grass as columns of voxel
// cubes that sway smoothly in the wind. Hidden where the traced scene is nearer; both sort
// among themselves with a depth buffer.

struct Params {
    cam_pos: vec4<f32>,     // xyz grid-local, w = tan(fov/2)
    cam_fwd: vec4<f32>,     // w = aspect
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    sun_dir: vec4<f32>,     // w = time (s)
    grid_dims: vec4<i32>,
    misc: vec4<i32>,
    selected: vec4<i32>,
    sel_normal: vec4<i32>,
    resolution: vec4<u32>,  // xy internal resolution, z = frame, w = res
    hotbar: vec4<u32>,
    ripple: vec4<f32>,
    jitter: vec4<f32>,      // xy = sub-pixel offset this frame (pixels, TAA)
    key_light: vec4<f32>,   // rgb = sun or moon light, w = night 0..1
    sky_sun: vec4<f32>,
    lights: vec4<i32>,
    lights_f: vec4<f32>,
    snow: vec4<f32>,
    sway: vec4<f32>,        // x = leaf sway (cells), y = grass sway 0..1, zw = wind direction
    object: vec4<i32>,      // highlighted object: xyz lowest cell, w = 1; or w = 2, x = body index
    object_size: vec4<i32>, // its box, cells
    lights_o: vec4<f32>,    // xyz = low corner of the light grid (cells)
};

struct Particle {
    pos: vec3<f32>,
    life: f32,
    vel: vec3<f32>,
    info: u32,
};

struct FxParams {
    a: vec4<f32>,
    b: vec4<u32>,
    c: vec4<u32>,
    g: vec4<i32>,
    h: vec4<f32>,    // xyz = grass scan centre, w = grass radius (cells)
    k: vec4<u32>,    // pusher count, scan margin, cache generation, refresh flags
    patch_lo: vec4<i32>,
    patch_hi: vec4<i32>,
    // things bending the grass aside: xyz grid-local, w = radius (cells)
    pushers: array<vec4<f32>, 16>,
};

@group(0) @binding(0) var<uniform> P: Params;
// x = distance to the first opaque surface (the water counts when seen from
// above), y = distance to the first solid one; -1 = HUD
@group(0) @binding(1) var scene_depth: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> particles: array<Particle>;
@group(0) @binding(3) var<storage, read> alive: array<u32>;
@group(0) @binding(4) var<storage, read> palette: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> grass: array<vec4<f32>>;
@group(0) @binding(6) var<uniform> F: FxParams;
// trace.wgsl's lights from glowing cells
struct Light {
    pos: vec4<f32>,
    col: vec4<f32>,
};
@group(0) @binding(7) var<storage, read> lights: array<Light>;
@group(0) @binding(8) var<storage, read> light_grid: array<u32>;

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
};

const NEAR: f32 = 0.05;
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
const K_STEAM: u32 = 11u;
const K_PARCEL: u32 = 12u;
const MAT_DIRT: u32 = 2u;
const MAT_GRASS: u32 = 3u;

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
    if kind == K_SPRAY || kind == K_DEBRIS || kind == K_MOTE {
        center = p.pos;
        scale *= smoothstep(0.0, 0.22, p.life);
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
        let dist = length(center - P.cam_pos.xyz) / (10.0 * f32(P.resolution.w));
        scale *= (0.40 + shade * 0.60) * smoothstep(0.0,0.55,p.life) * smoothstep(0.28,1.15,dist) * min(1.0,0.013 * dist * 10.0 * f32(P.resolution.w) / size);
    }
    if kind == K_LEAF {
        center = p.pos;
        scale *= smoothstep(0.0, 0.55, p.life);
    }
    var offset = corner * (0.5 * scale);
    if kind == K_DEBRIS || kind == K_LEAF {
        let angle = shade * 6.28 + select(p.life * (4.0 + 9.0 * shade), P.sun_dir.w * 3.0, kind == K_LEAF);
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
    var albedo = vec3<f32>(0.70, 0.84, 0.90);
    if (kind == K_SPRAY || kind == K_PARCEL) {
        albedo = mix(vec3<f32>(0.19, 0.59, 0.81), vec3<f32>(1.0, 0.98, 0.85), shade);
        albedo *= 1.0 + 1.8 * step(0.85, shade) * max(n.y, 0.0);
    }
    if (kind == K_FOAM) { albedo = mix(vec3<f32>(0.43, 0.78, 0.85), vec3<f32>(0.97, 1.0, 0.94), shade); }
    if (kind == K_BUBBLE) { albedo = vec3<f32>(0.85, 0.95, 1.0) * 1.3; }
    if (kind == K_DEBRIS || kind == K_LEAF || kind == K_BANK) { albedo = palette[mat].rgb; }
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
    o.albedo = albedo * (0.85 + 0.15 * shade);
    o.flags = vec3<f32>(select(0.0, 1.0, kind == K_BUBBLE), 1.0, 0.0);
    o.height = 1.0;
    if (kind == K_SPARK) {
        // its own light (height < 0): white-hot, cooling to a dull red
        o.albedo = fire_colour(clamp(p.life * 1.1, 0.12, 0.95)) * 1.4;
        o.height = -1.0;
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
    let p = particles[alive[F.b.w - 1u - ii]];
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

// One grass blade, built of voxels: a column of whole cells on its grass
// cell, cut into three runs. Each run is a box one cell across, shifted as
// the blade bends (a slow lean, a gentle sway in the wind, more towards the
// tip; pushed aside and flattened where something walks or lies on it). The
// sway is smooth, not from cell to cell. Only the three faces of a box that
// can face the camera are drawn: 54 vertices; far blades are one box.
fn hidden_vertex(root: vec3<f32>) -> VOut {
    var o: VOut;
    o.pos = vec4<f32>(2.0, 2.0, 0.5, 1.0);
    o.world = root;
    o.normal = vec3<f32>(0.0, 1.0, 0.0);
    o.albedo = vec3<f32>(0.0);
    o.flags = vec3<f32>(0.0);
    o.height = 0.0;
    return o;
}

@vertex
fn vs_grass(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    let single_box = vi >= 54u;
    let g = grass[select(ii, F.c.y - 1u - ii, single_box)];
    let bits = u32(abs(g.w));
    let seed = (bitcast<u32>(i32(floor(g.x))) * 73856093u ^ bitcast<u32>(i32(floor(g.z))) * 19349663u) & 0x7FFu;
    let lit = select(1.0, f32((bits >> 11u) & 1u), P.misc.y != 0);
    let dm = f32(P.resolution.w); // cells per 10 cm
    let h = f32((bits >> 12u) & 255u) / 16.0;
    let root = vec3<f32>(floor(g.x), g.y, floor(g.z));
    // shrink away towards the edge of the grass window
    let offset = root - P.cam_pos.xyz;
    let depth = dot(offset, P.cam_fwd.xyz);
    let pad = h * 2.0 + 2.0; // includes the bent tip and its box
    let half_view = vec2<f32>(P.cam_fwd.w, 1.0) * P.cam_pos.w * max(depth + pad, 0.0) + vec2<f32>(pad);
    if (depth < -pad || abs(dot(offset, P.cam_right.xyz)) > half_view.x || abs(dot(offset, P.cam_up.xyz)) > half_view.y) {
        return hidden_vertex(root);
    }
    let dist = length(offset);
    let reach = F.h.w * f32(bits & 0x7FFu) / 2047.0;
    let fade = 1.0 - smoothstep(reach - 2.0 * F.a.w, reach, dist);
    if (fade <= 0.0) { return hidden_vertex(root); }
    let seg = (vi % 54u) / 18u;
    let face = (vi % 18u) / 6u;
    let k = vi % 6u;
    let far = single_box || dist > 4.2 * F.a.w;
    if (far && seg > 0u) { return hidden_vertex(root); }
    // trampled: pushed away from whatever walks or lies on it, and flattened
    var push = vec2<f32>(0.0);
    var flat = 0.0;
    for (var i = 0u; i < min(F.k.x, 16u); i++) {
        let q = F.pushers[i];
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
    // a flattened blade lies down to a single cell
    let cells = i32(round(mix(h, min(h, 1.0), smoothstep(0.0, 0.7, flat))));
    if (cells < 1) { return hidden_vertex(root); }
    // this run's cells: [y0, y1) of the column
    var y0 = 0;
    var y1 = cells;
    if (!far) {
        y0 = (cells * i32(seg)) / 3;
        y1 = (cells * i32(seg + 1u)) / 3;
    }
    if (y1 <= y0) { return hidden_vertex(root); }
    // Translate each run as a rigid box, keeping the faces axis-aligned.
    let t = (f32(y0 + y1) * 0.5) / f32(cells);
    let time = P.sun_dir.w;
    let wpos = root.xz / dm; // 10 cm units
    let wd = P.sway.zw;
    let gust = sin(time * 0.8 - dot(wpos, wd) * 0.05) * 0.5 + 0.5;
    let flutter = sin(time * 2.3 + f32(seed) * 0.37 + wpos.x * 0.21);
    let wind = (wd * (0.1 + 0.3 * gust) + vec2<f32>(-wd.y, wd.x) * 0.12 * flutter) * P.sway.y;
    let lean = vec2<f32>(cos(f32(seed) * 0.61), sin(f32(seed) * 0.61)) * 0.25;
    var bend = (wind + lean) * h * 0.7 * t * t * (1.0 - flat) + push * h * 0.9 * t;
    if (far) { bend = vec2<f32>(0.0); }
    let off = bend;
    let lo = root + vec3<f32>(off.x, f32(y0) * fade, off.y);
    let size = vec3<f32>(1.0, f32(y1 - y0) * fade, 1.0);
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
    o.pos = project(wp);
    o.world = wp;
    o.normal = n;
    let hue = bits >> 20u;
    let tint = smoothstep(3.0, 11.0, f32(hue));
    let base = palette[MAT_GRASS].rgb;
    // Cool moss in short clumps, sage and sparse oat-coloured tips
    // among the longer grass. Each segment is a single voxel colour.
    let green = base * mix(vec3<f32>(0.29,0.61,7.8), vec3<f32>(1.90,1.06,2.7),tint);
    o.albedo = select(green,vec3<f32>(0.50,0.35,0.083),hue == 15u && seg == 2u && !far);
    // crushed blades turn a duller, yellower green
    o.albedo *= mix(vec3<f32>(1.0), vec3<f32>(0.78, 0.72, 0.36), flat);
    o.flags = vec3<f32>(0.0, lit, select(1.0, 2.0, g.w > 0.0));
    // one shade per box: darker near the ground, lighter towards the tip
    o.height = (f32(y1) - 0.5) / f32(cells);
    return o;
}

// trace.wgsl's sunlight (or moonlight) and sky fill
fn sun_light(sun: vec3<f32>) -> vec3<f32> {
    return P.key_light.rgb;
}

fn sky_fill(up: f32) -> vec3<f32> {
    let day = mix(vec3<f32>(0.11, 0.12, 0.15), vec3<f32>(0.30, 0.40, 0.60), up);
    let night = mix(vec3<f32>(0.012, 0.015, 0.026), vec3<f32>(0.030, 0.042, 0.080), up);
    return mix(night, day, 1.0 - P.key_light.w) * (1.0 - 0.3 * P.lights_f.w);
}

fn shade_px(in: VOut, front: bool) -> vec4<f32> {
    let px = vec2<i32>(in.pos.xy);
    let scene = textureLoad(scene_depth, px, 0);
    let sd = scene.xy;
    let d = length(in.world - P.cam_pos.xyz);
    let bubble = in.flags.x > 0.5;
    // bubbles show through the water surface; the rest stops at it
    let limit = select(sd.x, sd.y, bubble);
    if (sd.x < 0.0 || d > limit + 0.02) { discard; }
    if (in.height < 0.0) { return vec4<f32>(in.albedo, 0.0); } // (alpha: see taa.wgsl `quick`)
    let sun = normalize(P.sun_dir.xyz);
    let n = in.normal;
    let blade = in.flags.z > 0.5;
    let ndl = max(dot(n, sun), 0.0);
    let sky_amount = select(scene.w, 1.0, scene.z > 0.0);
    var visibility = in.flags.y;
    if (blade && scene.z <= -1.0) {
        // Match the ground immediately behind the blade. Where its tip
        // silhouettes against a distant surface, use the root's own shadow.
        let near = 1.0 - smoothstep(1.0, 4.0, (sd.x - d) / f32(P.resolution.w));
        visibility = mix(visibility, -1.0 - scene.z, near);
    }
    var light = (sun_light(sun) * ndl * 0.8 * visibility + sky_fill(n.y * 0.5 + 0.5) * 1.3) * sky_amount + glow_light(in.world, n);
    light += vec3<f32>(0.125, 0.115, 0.075) * (1.0 - sky_amount);
    var albedo = in.albedo;
    if (blade) {
        // darker near the ground, light through the blade from behind
        if (P.snow.x > 0.0 && in.flags.z > 1.5) {
            albedo = mix(albedo,vec3<f32>(0.73,0.81,0.91),P.snow.x*cold_belt(in.world.xz)*(0.85 + 0.15*in.height));
        }
        albedo *= 0.45 + 0.75 * in.height;
        let back = max(dot(-n, sun), 0.0);
        light += vec3<f32>(1.6, 1.8, 0.9) * back * 0.35 * visibility * in.height * sky_amount;
    }
    var col = albedo * light;
    let dm = f32(max(P.resolution.w, 1u));
    if (bubble && d > sd.x) {
        // seen through the water: fade towards its colour with depth
        let w = 1.0 - exp(-((d - sd.x) / dm) * 0.12);
        col = mix(col, vec3<f32>(0.05, 0.16, 0.2) * sky_amount, clamp(w, 0.0, 0.85));
    }
    let mid_height = (in.world.y + P.cam_pos.y) * 0.05 / dm;
    let scatter = air_scatter(d * 0.1 / dm, mid_height) * sky_amount;
    col = mix(col, air_colour((in.world - P.cam_pos.xyz) / max(d, 0.001)), scatter);
    // (a little under 1 for what flies: it leaves no trail, see taa.wgsl)
    return vec4<f32>(col, select(0.98, 1.0, blade));
}

@fragment
fn fs(in: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    return shade_px(in, front);
}
