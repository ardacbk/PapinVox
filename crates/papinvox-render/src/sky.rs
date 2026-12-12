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
        // (a low sun: weaker, orange-gold, through more air)
        let col = Vec3::new(2.7, 1.75, 0.9).lerp(Vec3::new(3.6, 3.08, 2.35), ss(0.12, 0.65, s.y)) * day;
        (s, col, night)
    } else {
        let moon = -s;
        (moon, Vec3::new(0.20, 0.26, 0.42) * ss(0.0, 0.25, moon.y), night)
    }
}

/// The hour a world starts at while no day cycle runs: late afternoon,
/// the sun about 24° up, its light warm and low through the trees. (Much
/// later the hills west of the starting valley leave it in their shade.)
pub const DEFAULT_HOUR: f32 = 16.0;

/// Direction of the sun at `hour` (0..24, local solar time): it rises in
/// the east (+x) at 6, stands 55° high in the south (+z) at noon and sets
/// in the west at 18; at night it is below the horizon.
pub fn sun_at(hour: f32) -> Vec3 {
    let a = (hour - 6.0) / 24.0 * std::f32::consts::TAU;
    let tilt = 35f32.to_radians();
    Vec3::new(a.cos(), a.sin() * tilt.cos(), a.sin() * tilt.sin()).normalize()
}
