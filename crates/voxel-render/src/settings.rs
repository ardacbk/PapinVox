//! What a frame shows: the switches and values a game sets every frame.

use super::*;

#[derive(Clone, Debug)]
pub struct FrameSettings {
    pub debug_mode: i32,
    pub shadows: bool,
    pub ao: bool,
    pub max_steps: i32,
    pub sun_dir: Vec3,
    pub time: f32,
    pub selected: Option<(IVec3, IVec3)>, // global cell, normal
    pub brush_radius: i32,
    /// Material ids shown in the hotbar and the selected slot.
    pub hotbar: Option<(Vec<u16>, usize)>,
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
    /// Light from glowing materials onto what is around them.
    pub glow_lights: bool,
    /// How hard it rains, 0..1: a grey sky, dimmer sun, wet ground. The drops
    /// themselves are particles (`voxel_core::effects::Effects::rain`).
    pub rain: f32,
}

impl Default for FrameSettings {
    fn default() -> Self {
        Self {
            debug_mode: 0,
            shadows: true,
            ao: true,
            max_steps: 1024 * voxel_core::res(),
            sun_dir: Vec3::new(0.45, 0.8, 0.3).normalize(),
            time: 0.0,
            selected: None,
            brush_radius: 0,
            hotbar: None,
            taa: true,
            far_filter: true,
            dt: 1.0 / 60.0,
            grass: true,
            shafts: true,
            bloom: true,
            clouds: 0.4,
            wind: glam::Vec2::new(6.0, 2.0),
            glow_lights: true,
            rain: 0.0,
        }
    }
}
