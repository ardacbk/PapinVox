// Shared by every pass that draws the world (papinvox_render::Params).

// Cells per 10 cm (papinvox_core::RES).
const DM: f32 = 8.0;

// Metres from the eye within which a blade of grass has all its runs.
const GRASS_NEAR_M: f32 = 10.0;
// How far off a blade is drawn, in steps of this many to the grass radius.
const GRASS_REACH: u32 = 63u;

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
    lights_f: vec4<f32>,    // x = light grid cell (cells), yz = cloud drift (m), w = rain 0..1
    snow: vec4<f32>,
    sway: vec4<f32>,        // x = leaf sway (cells), y = grass sway 0..1, zw = wind direction
    object: vec4<i32>,      // highlighted object: xyz lowest cell, w = 1; or w = 2, x = body index
    object_size: vec4<i32>, // its box, cells
    lights_o: vec4<f32>,    // xyz = low corner of the light grid (cells), w = 1 glass + 2 polished things about
    work: vec4<i32>,        // the daylight's turn: x = 0..31, y = 1 to look for walls again
    lod_head: vec4<i32>,    // x = coarse levels drawn, y = 1 when level 0 is the near window (near_data), z = what the kept densities go by, w = the kept places
    lod_f: vec4<f32>,       // x = pixels per cell at hand-over, y = free, z = TAA detail scale
    lod: array<vec4<i32>, 24>, // per level: origin (its cells) + shift; dims (bricks) + table base; pool base
};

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
