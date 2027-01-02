//! What a frame shows: the switches and values a game sets every frame.

use super::*;

#[derive(Clone, Debug)]
pub struct FrameSettings {
    /// 0 the picture, 1 the steps of its rays, 2 normals, 3 depth, 4 the
    /// colour of the surfaces, 5 how much of the sun gets to them, through
    /// glass and water (black where they face away from it).
    pub debug_mode: i32,
    pub shadows: bool,
    pub ao: bool,
    pub max_steps: i32,
    pub sun_dir: Vec3,
    pub time: f32,
    pub selected: Option<(IVec3, IVec3)>, // global cell, normal
    pub brush_radius: i32,
    /// Match the cubic editing brush on the visible voxel faces.
    pub cube_brush: bool,
    /// Temporal anti-aliasing (jittered rays blended over frames).
    pub taa: bool,
    /// Pre-filtered shading where a voxel is smaller than a pixel.
    pub far_filter: bool,
    /// Seconds since the last frame, for the effects.
    pub dt: f32,
    /// Grass blades around the camera.
    pub grass: bool,
    /// Sunlit haze with light shafts through the trees.
    pub shafts: bool,
    /// Bright parts glow into what is around them.
    pub bloom: bool,
    /// Share of the sky covered by clouds, 0..1 (0: no clouds drawn).
    pub clouds: f32,
    /// Wind that moves the clouds, m/s along x and z.
    pub wind: glam::Vec2,
    /// What the weather of the simulation adds to the look.
    pub storm: Storm,
    /// Light from glowing materials onto what is around them.
    pub glow_lights: bool,
    /// How hard it rains, 0..1: a grey sky, dimmer sun, wet ground. The drops
    /// themselves are particles (`papinvox_core::effects::Effects::rain`).
    pub rain: f32,
    /// Snow accumulation, local flurry strength and eastward climate offset (m).
    pub snow: [f32; 3],
    /// How much leaves and grass sway in the wind, 0..1.
    pub sway: f32,
    /// A tint creeping in from the edges of the view (frost when cold):
    /// colour and reach, 0 (none) to 1.
    pub edge: [f32; 4],
    /// How deep under water the eye is, in cells ([`papinvox_core::world::World::water_over`];
    /// 0: it is not in water).
    pub under_water: f32,
    /// An object to outline (the one under the crosshair).
    pub highlight: Option<Highlight>,
}

/// An object outlined on screen: a world object (its cells, as a bit mask
/// over its box) or a moving body.
#[derive(Clone, Debug)]
pub enum Highlight {
    Cells {
        /// Lowest cell of the box (global cells) and its size.
        min: IVec3,
        dims: IVec3,
        /// One bit per cell of the box, x fastest, then y, then z.
        bits: std::sync::Arc<Vec<u32>>,
        /// Changes whenever the cells do (the renderer uploads them then).
        id: u64,
    },
    /// A body, by its index in the grid's body list.
    Body(usize),
}

impl Highlight {
    /// The highlight for these cells (global), or `None` if their box is
    /// too large to send (over 16 million cells).
    pub fn cells(cells: impl Iterator<Item = IVec3> + Clone, id: u64) -> Option<Self> {
        let (min, max) = cells.clone().fold((IVec3::MAX, IVec3::MIN), |(a, b), c| (a.min(c), b.max(c)));
        if min.x > max.x {
            return None;
        }
        let dims = max - min + IVec3::ONE;
        let n = dims.x as usize * dims.y as usize * dims.z as usize;
        if n > 1 << 24 {
            return None;
        }
        let mut bits = vec![0u32; n.div_ceil(32)];
        for c in cells {
            let l = c - min;
            let i = l.x as usize + dims.x as usize * (l.y as usize + dims.y as usize * l.z as usize);
            bits[i / 32] |= 1 << (i % 32);
        }
        Some(Highlight::Cells { min, dims, bits: std::sync::Arc::new(bits), id })
    }
}

/// Bad weather of the simulation ([`papinvox_core::nature`]) as the picture
/// takes it. All zero on a fair day.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Storm {
    /// The mean wind, m/s, x and z.
    pub gale: glam::Vec2,
    /// How hard it rains, 0..1.
    pub rain: f32,
    /// How much of the sky is overcast, 0..1.
    pub cover: f32,
    /// How thick the air is with snow: 1 in a quiet snowfall, and several
    /// times that where a gale drives it.
    pub snow: f32,
    /// The light of a bolt that struck near by, 0..1.
    pub flash: f32,
    /// How hard the ground shakes the crowns of the trees, 0..1.
    pub tremor: f32,
    /// How much earth the water carries, 0..1: after a downpour, in a flood.
    pub silt: f32,
}

impl FrameSettings {
    /// Fade rain out as it turns to snow without changing the player's
    /// setting. The water, weather sounds and lighting share this weight.
    pub fn liquid_rain(&self) -> f32 {
        self.rain.max(self.storm.rain).clamp(0., 1.) * (1. - self.snow[1].clamp(0., 1.))
    }
}

impl FrameSettings {
    /// Is there sunlight to see: in the picture, and in the view of it alone.
    pub(crate) fn shows_sun(&self) -> bool {
        matches!(self.debug_mode, 0 | 5)
    }
}

impl Default for FrameSettings {
    fn default() -> Self {
        Self {
            debug_mode: 0,
            shadows: true,
            ao: true,
            max_steps: 1024 * papinvox_core::RES,
            sun_dir: crate::sun_at(crate::DEFAULT_HOUR),
            time: 0.0,
            selected: None,
            brush_radius: 0,
            cube_brush: false,
            taa: true,
            far_filter: true,
            dt: 1.0 / 60.0,
            grass: true,
            shafts: true,
            bloom: true,
            clouds: 0.4,
            wind: glam::Vec2::new(6.0, 2.0),
            storm: Storm::default(),
            glow_lights: true,
            rain: 0.0,
            snow: [0.; 3],
            sway: 1.0,
            edge: [0.0; 4],
            under_water: 0.0,
            highlight: None,
        }
    }
}
