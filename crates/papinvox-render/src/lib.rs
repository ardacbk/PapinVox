//! papinvox-render — wgpu compute renderer that traces rays directly through the
//! sparse brick grid (no meshes). The CPU owns the world; this crate only
//! mirrors `papinvox_core::raycast::GpuGrid` into GPU buffers.

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Vec3};
use papinvox_core::material::catalog;
use papinvox_core::raycast::{GpuGrid, Upload};
use wgpu::util::DeviceExt;

mod bind;
mod bloom;
mod blueprint;
mod bodies;
mod camera;
pub mod cloth;
mod clouds;
mod currents;
mod dive;
pub mod effects;
mod finish;
mod flames;
mod frame;
mod gpu;
pub mod grass;
pub mod lights;
mod lod;
pub mod looks;
mod mirror;
mod palette;
mod pipelines;
pub mod probe;
mod reflect;
mod renderer;
mod ripples;
mod screen;
mod settings;
mod sky;
mod sun;
mod surfaces;
mod sway;
mod taa;
mod timer;
pub mod ui;

pub use blueprint::{Blueprint, Ghost, Tint};
pub use bodies::{gpu_bodies, with_bvh, GpuBody};
pub use camera::Camera;
pub use flames::MAX_FLAMES;
pub use grass::TerrainChange;
pub use mirror::UploadStats;
pub use palette::{material_keys, trace_source};
pub use renderer::Renderer;
pub use ripples::{MAX_IMPACTS, RIPPLE_N};
pub use settings::{FrameSettings, Highlight, Storm};
pub use sky::{key_light, sun_at, DEFAULT_HOUR};
pub use timer::PassTimes;

use bind::*;
use clouds::*;
use currents::Currents;
use gpu::*;
use lights::*;
use lod::*;
use mirror::*;
use palette::*;
use pipelines::*;
use reflect::*;
use ripples::*;
use screen::*;
use sun::*;
use sway::Winds;
use taa::*;
use timer::*;

/// The door to the graphics drivers this engine can draw with: Vulkan, Direct3D
/// 12 and Metal (or those named in `WGPU_BACKEND`). OpenGL is left out: it
/// has no room for the buffers of the trace, and only asking it for its
/// adapters loads its drivers, one of which crashed now and then as the
/// program ended (Intel's on Windows: 7 of 30 runs).
pub fn instance() -> wgpu::Instance {
    let backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
    wgpu::Instance::new(&wgpu::InstanceDescriptor { backends, ..Default::default() })
}

/// All that the pipelines are compiled from, but for the recipes and what
/// [`shader_sources`] adds for the registered materials.
const SHADERS: [&str; 14] = [
    TRACE_WGSL,
    include_str!("shaders/finish.wgsl"),
    include_str!("shaders/dive.wgsl"),
    include_str!("shaders/blueprint.wgsl"),
    include_str!("shaders/effects.wgsl"),
    include_str!("shaders/grass.wgsl"),
    cloth::CLOTH_WGSL,
    FLAMES_WGSL,
    include_str!("shaders/gas.wgsl"),
    PARTICLES_WGSL,
    bloom::BLOOM_WGSL,
    TAA_WGSL,
    BLIT_WGSL,
    RIPPLE_WGSL,
];

/// The shaders as they are compiled for the materials registered now, but for
/// the recipes: compiled pipelines that are kept are those of this text.
pub fn shader_sources() -> String {
    SHADERS.join("\n") + &palette::finish_source(&papinvox_core::material::catalog())
}

pub const TRACE_WGSL: &str = concat!(
    include_str!("shaders/params.wgsl"),
    "\n",
    include_str!("shaders/trace.wgsl"),
    "\n",
    include_str!("shaders/clouds.wgsl"),
    "\n",
    include_str!("shaders/sun.wgsl"),
    "\n",
    include_str!("shaders/sway.wgsl"),
    "\n",
    include_str!("shaders/light.wgsl"),
    "\n",
    include_str!("shaders/flame.wgsl"),
    "\n",
    include_str!("shaders/fire_grid.wgsl"),
    "\n",
    include_str!("shaders/glass.wgsl")
);
pub const BLIT_WGSL: &str = include_str!("shaders/blit.wgsl");
pub const PARTICLES_WGSL: &str = concat!(
    include_str!("shaders/params.wgsl"),
    "\n",
    include_str!("shaders/particles.wgsl"),
    "\n",
    include_str!("shaders/light.wgsl"),
    "\n",
    include_str!("shaders/flame.wgsl")
);
const FLAMES_WGSL: &str = concat!(
    include_str!("shaders/params.wgsl"),
    "\n",
    include_str!("shaders/particles.wgsl"),
    "\n",
    include_str!("shaders/light.wgsl"),
    "\n",
    include_str!("shaders/flame.wgsl"),
    "\n",
    include_str!("shaders/fire_grid.wgsl"),
    "\n",
    include_str!("shaders/flames.wgsl")
);
pub const RIPPLE_WGSL: &str = include_str!("shaders/ripple.wgsl");
pub const TAA_WGSL: &str = include_str!("shaders/taa.wgsl");
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const SCENE_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const SCENE_Z_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const ZBUF_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// The uniforms of the passes that draw the world (`shaders/params.wgsl`
/// has the same struct).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default)]
pub struct Params {
    pub cam_pos: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub cam_right: [f32; 4],
    /// Camera up, w = snowfall at the eye.
    pub cam_up: [f32; 4],
    pub sun_dir: [f32; 4],
    pub grid_dims: [i32; 4],
    pub misc: [i32; 4],
    pub selected: [i32; 4],
    pub sel_normal: [i32; 4],
    /// Size of the traced image in xy, z = frame.
    pub resolution: [u32; 4],
    /// Water ripples: the window's corner (texels), a texel's size (cells; 0:
    /// there are none) and texels across.
    pub ripple: [f32; 4],
    /// The water's current, by scale: the low corner (cells), a texel's size
    /// (cells; 0: there is none) and what a full texel is (cells/s).
    pub current: [[f32; 4]; papinvox_core::water::SCALES.len()],
    pub jitter: [f32; 4],
    /// Key light (the sun by day, the moon by night): linear RGB, w = how
    /// far into the night it is (0 day, 1 night). `sun_dir` is its direction.
    pub key_light: [f32; 4],
    /// The sun's own direction (xyz) and the cloud cover (w, 0..1).
    pub sky: [f32; 4],
    /// Light grid cells along each axis, w = number of lights.
    pub lights: [i32; 4],
    /// x = light grid cell (cells), y, z = free, w = rain (0..1).
    pub lights_f: [f32; 4],
    /// Where the grid's corner is in the drifting frame of the clouds (m,
    /// xyz), w = how much earth the water carries (0..1).
    pub cloud_frame: [f32; 4],
    /// xy = low corner of the map of the clouds' shadow (cloud voxels along
    /// x and z), zw = free.
    pub cloud_map: [i32; 4],
    /// Snow cover, climate offset and horizontal grid origin in metres.
    pub snow: [f32; 4],
    /// x = leaf sway (cells), y = grass sway (0..1), zw = wind direction.
    pub sway: [f32; 4],
    /// Trees in the wind: xy = how far the gusts have gone (m), z = how far
    /// the tip of a tree goes (cells; 0: all stands still), w = time (s).
    pub gale: [f32; 4],
    /// The same of the last frame.
    pub gale_before: [f32; 4],
    /// The block of 4³ groups of bricks that the eye is in (xyz).
    pub eye_group: [i32; 4],
    /// The windows that say how the trees move: low corner (groups of their
    /// level, grid-local, xyz), w = 1 for one that is there.
    pub sway_at: [[i32; 4]; sway::WINDOWS],
    /// The highlighted object: lowest cell (grid-local, xyz) and w = 1 when
    /// shown; or w = 2 and x = the highlighted body's index.
    pub object: [i32; 4],
    /// Size of the highlighted object's box, cells.
    pub object_size: [i32; 4],
    /// Low corner of the light grid (grid-local cells, xyz), w = 1 when
    /// there is glass about, plus 2 for polished surfaces.
    pub lights_o: [f32; 4],
    /// Points of the daylight under cover looked at in this frame: x = which
    /// of 32 turns, y = 1 when they look for walls again.
    pub work: [i32; 4],
    /// Coarse levels (`papinvox_core::lod`): x = how many are drawn, y = 1
    /// when the first is the far land in fine cells around the eye, z = the
    /// epoch of the kept densities (`surfaces`).
    pub lod_head: [i32; 4],
    /// x = how many pixels a level's cell spans where the next coarser
    /// level takes over (1: a cell is a pixel).
    pub lod_f: [f32; 4],
    /// Three rows per level: origin (cells of the level) and shift; dims
    /// (bricks) and group table base; pool base (words in the LOD buffer).
    pub lod: [[i32; 4]; 3 * (papinvox_core::lod::MAX_LEVELS + 1)],
}

/// Camera rows for the TAA pass: pos (w = tan(fov/2)), fwd (w = aspect), right, up.
type CamRows = [[f32; 4]; 4];

#[cfg(test)]
mod tests {
    #[test]
    fn shaders_know_the_voxel_size() {
        assert!(super::TRACE_WGSL.contains(&format!("const DM: f32 = {:.1};", papinvox_core::RES as f32)));
    }

    /// The WGSL must parse and validate (no GPU needed).
    #[test]
    fn shaders_validate() {
        let looks = super::looks::compile(super::looks::DEFAULT_LOOKS, &super::material_keys()).unwrap();
        let trace = super::trace_source(&looks);
        let effects = super::grass::source(&trace);
        let plan = super::dive::source(&super::finish::source(&super::blueprint::source(&trace)));
        // (as it is with glass and polished materials registered)
        let glazed = plan.replace(
            &super::palette::finish_source(&papinvox_core::material::catalog()),
            "const HAS_GLASS: bool = true; const HAS_POLISH: bool = true; fn is_glass(m: u32) -> bool { return m == 70u; } fn is_polished(m: u32) -> bool { return m == 71u; }",
        );
        assert_ne!(plan, glazed);
        for (name, src) in [
            ("blueprint, finish and dive", plan.as_str()),
            ("finish", glazed.as_str()),
            ("flames", super::FLAMES_WGSL),
            ("voxel gas", super::flames::GAS_WGSL),
            ("trace", trace.as_str()),
            ("effects and grass", effects.as_str()),
            ("blit", super::BLIT_WGSL),
            ("particles", super::PARTICLES_WGSL),
            ("ripple", super::RIPPLE_WGSL),
            ("taa", super::TAA_WGSL),
            ("bloom", super::bloom::BLOOM_WGSL),
        ] {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
    }
}
