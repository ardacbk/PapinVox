//! The sun and the moon: where they stand at an hour, and the light they give.

use super::*;

/// Key light for a sun direction: (direction, linear RGB, night amount).
/// The sun while it is up, the moon (opposite it) once it has set.
pub fn key_light(sun: Vec3) -> (Vec3, Vec3, f32) {
    let s = sun.normalize_or(Vec3::Y);
    let ss = |a: f32, b: f32, x: f32| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let night = 1.0 - ss(-0.25, 0.05, s.y);
    if s.y > -0.05 {
        let day = ss(-0.05, 0.12, s.y);
        // (a low sun: weaker, a deep gold, through more air)
        let col = Vec3::new(3.5, 2.05, 0.92).lerp(Vec3::new(4.7, 3.76, 2.84), ss(0.12, 0.65, s.y)) * day;
        (s, col, night)
    } else {
        let moon = -s;
        (moon, Vec3::new(0.24, 0.32, 0.52) * ss(0.0, 0.25, moon.y), night)
    }
}

/// Morning light along the river and through the eastern canopy.
pub const DEFAULT_HOUR: f32 = 8.65;

/// Direction of the sun at `hour` (0..24, local solar time): it rises in
/// the east (+x) at 6, stands 55° high in the south (+z) at noon and sets
/// in the west at 18; at night it is below the horizon.
pub fn sun_at(hour: f32) -> Vec3 {
    let a = (hour - 6.0) / 24.0 * std::f32::consts::TAU;
    let tilt = 35f32.to_radians();
    Vec3::new(a.cos(), a.sin() * tilt.cos(), a.sin() * tilt.sin()).normalize()
}
