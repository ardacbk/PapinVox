// Shared by every pass that draws the world (papinvox_render::Params).

// Cells per 10 cm (papinvox_core::RES).
const DM: f32 = 8.0;
// Leaves and blades of grass nearer to the eye than this (30 cm) are not in
// the picture: one of them would cover all of it.
const EYE_CLEARS: f32 = 3.0 * DM;
// Farther than anything.
const INF: f32 = 1e30;

// Metres from the eye within which a blade of grass has all its runs.
const GRASS_NEAR_M: f32 = 10.0;
// How far off a blade is drawn, in steps of this many to the grass radius.
const GRASS_REACH: u32 = 63u;

// A blade of grass to draw (grass.wgsl).
struct ShownBlade {
    root: vec3<f32>, // grid-local cells
    bits: u32,       // its shape
    push: vec2<f32>, // what bends it aside, and how flat it is trodden
    flat: f32,
    lit_fade: u32,   // the sun on it and how much of its height shows, 16 bits each
};

struct GrassParams {
    radius: f32,       // how far grass is drawn (cells)
    shown: u32,        // where the tiles in view begin in `grass_jobs`
    pusher_count: u32,
    unused: u32,
    pushers: array<vec4<f32>, 16>, // what bends it aside: xyz grid-local, w = radius (cells)
};

// Trees in the wind (sway.wgsl): groups of bricks across a window, and the
// windows there are.
const SWAY_N: i32 = 96;
const SWAY_LEVELS: i32 = 4;

// How hard a gust blows at `m` (metres in the world), 0 to 1. The gusts come
// with the wind, which blows along `w`, in crooked fronts 10 and 30 m apart
// that have got `gone` metres far. All that the wind moves goes by this:
// crowns, grass, leaves in the air and the light on them.
fn wind_gust(m: vec2<f32>, gone: vec2<f32>, w: vec2<f32>) -> f32 {
    let q = m - gone;
    let along = dot(q, w);
    let side = q.x * w.y - q.y * w.x;
    let bend = 2.1 * sin(side * 0.083) + 1.1 * sin(side * 0.197 + along * 0.041);
    let wide = 0.5 + 0.5 * sin(along * 0.207 + bend);
    let close = 0.5 + 0.5 * sin(along * 0.61 + 1.6 * sin(side * 0.29 + 1.0) + 0.7 * bend);
    return wide * wide * (0.62 + 0.38 * close) * 0.85 + 0.15 * close;
}

struct Params {
    cam_pos: vec4<f32>,     // xyz grid-local, w = tan(fov/2)
    cam_fwd: vec4<f32>,     // w = aspect
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,       // w = local snowfall intensity
    sun_dir: vec4<f32>,     // w = time (s)
    grid_dims: vec4<i32>,   // bricks, w = max steps
    misc: vec4<i32>,        // x = debug mode, y = shadows on, z = ao on, w = body count
    selected: vec4<i32>,    // xyz grid-local cell, w = valid
    sel_normal: vec4<i32>,  // xyz normal, w = brush radius (cells)
    resolution: vec4<u32>,  // xy internal resolution, z = frame
    ripple: vec4<f32>,      // ripple window: xy = low corner (texels), z = texel size (cells), w = texels across
    current: array<vec4<f32>, 3>, // currents by scale: xy = low corner (cells), z = texel size (cells; 0: none), w = what a full texel is (cells/s)
    jitter: vec4<f32>,      // xy = sub-pixel ray offset this frame (pixels, TAA), z = far filter on, w = light shafts on
    key_light: vec4<f32>,   // rgb = key light (sun or moon, along sun_dir), w = night (0 day .. 1 night)
    sky_sun: vec4<f32>,     // xyz = the sun's own direction, w = cloud cover 0..1
    lights: vec4<i32>,      // light grid cells along xyz, w = light count
    lights_f: vec4<f32>,    // x = light grid cell (cells), y = how deep under water the eye is (cells; 0: it is not), z = light of a bolt 0..1, w = rain 0..1
    cloud_frame: vec4<f32>, // xyz = the grid's corner in the clouds' drifting frame (m), w = how much earth the water carries 0..1
    cloud_map: vec4<i32>,   // xy = low corner of the map of the clouds' shadow (cloud voxels along x and z), zw = free
    snow: vec4<f32>,
    sway: vec4<f32>,        // x = leaf sway (cells), y = grass sway 0..1, zw = wind direction
    gale: vec4<f32>,        // xy = how far the gusts have gone (m), z = how far the tip of a tree goes in the wind (cells; 0: all stands still), w = time (s)
    gale_before: vec4<f32>, // the same of the last frame
    eye_group: vec4<i32>,   // xyz = the eye's block of 4x4x4 groups
    sway_at: array<vec4<i32>, 4>, // the windows of sway.wgsl: xyz = low corner (groups, grid-local), w = 1 when there
    object: vec4<i32>,      // highlighted object: xyz lowest cell, w = 1; or w = 2, x = body index
    object_size: vec4<i32>, // its box, cells
    lights_o: vec4<f32>,    // xyz = low corner of the light grid (cells), w = 1 glass + 2 polished things about
    work: vec4<i32>,        // the daylight's turn: x = 0..31, y = 1 to look for walls again
    lod_head: vec4<i32>,    // x = coarse levels drawn, y = 1 when level 0 is the near window (near_data), z = what the kept densities go by
    lod_f: vec4<f32>,       // x = pixels per cell at hand-over, yw = how far the wind has carried the eddies of flames (m), z = TAA detail scale
    lod: array<vec4<i32>, 24>, // per level: origin (its cells) + shift; dims (bricks) + table base; pool base
};

// A cube of a cloth that is drawn (cloth.wgsl).
struct ClothCube {
    at: vec3<f32>,  // its middle, grid-local cells
    colour: u32,    // rgb, 8 bits each of their square roots
    across: u32,    // the way through the cloth there (`pack_way`)
    spare: u32,
    size: f32,      // its edge, cells
    light: u32,     // the sun's, the daylight's, how quickly it goes by: 8 bits each
};
// Where the map of a cloth's shadow is (sun.wgsl `cloth_sun`).
struct ClothShadeFrame {
    lo: vec4<f32>,   // xy: its corner, z: a texel, w: the lowest it reaches (cells)
    hi: vec4<f32>,   // z: the highest it reaches, w: how much of the sun it keeps
    size: vec4<u32>, // its first texel, and how many there are either way
};
const CLOTH_DEPTH: f32 = 256.0; // steps of its depth in a cell

struct Particle {
    pos: vec3<f32>,
    life: f32,       // seconds left; <= 0 = free slot
    vel: vec3<f32>,
    info: u32,       // kind (4 bits) | size (4) << 4 | material (8) << 8 | seed (16) << 16
};

// Its kinds (papinvox_core::effects).
const K_SPRAY: u32 = 0u;
const K_FOAM: u32 = 1u;
const K_BUBBLE: u32 = 2u;
const K_DEBRIS: u32 = 3u;
const K_MOTE: u32 = 4u;
const K_RAIN: u32 = 5u;
const K_LEAF: u32 = 6u;
const K_BANK: u32 = 7u;
const K_SNOW: u32 = 8u;
const K_SPARK: u32 = 9u;
const K_SMOKE: u32 = 10u;
const K_STEAM: u32 = 11u;
const K_PARCEL: u32 = 12u;
const K_DUST: u32 = 13u;
const K_BOLT: u32 = 14u;
const K_GAUGE: u32 = 15u;
