//! The camera.

use super::*;

#[derive(Clone, Debug)]
pub struct Camera {
    /// Global cell units.
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y: f32,
}

impl Camera {
    /// Camera at `pos` looking at `target` (both in global cell units).
    pub fn look_at(pos: Vec3, target: Vec3, fov_deg: f32) -> Self {
        let d = (target - pos).normalize();
        Self { pos, yaw: d.z.atan2(d.x), pitch: d.y.asin(), fov_y: fov_deg.to_radians() }
    }
    pub fn forward(&self) -> Vec3 {
        Vec3::new(self.yaw.cos() * self.pitch.cos(), self.pitch.sin(), self.yaw.sin() * self.pitch.cos()).normalize()
    }
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let f = self.forward();
        let r = f.cross(Vec3::Y).normalize();
        let u = r.cross(f).normalize();
        (f, r, u)
    }
}
