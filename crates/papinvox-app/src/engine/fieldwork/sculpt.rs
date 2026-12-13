//! A continuous surface brush. The centre follows the next ray hit, so
//! overlapping strokes can grow out of a wall or bore straight through it.
use super::*;

impl Tool {
    pub(in crate::engine) fn for_pack(self, sculpting: bool) -> Self {
        if sculpting && matches!(self, Self::Build | Self::Paint | Self::Line | Self::Box | Self::Room | Self::Ball | Self::Fill) {
            Self::Sculpt
        } else {
            self
        }
    }
}

impl Engine {
    /// Offer a tool belt and finished objects in place of loose materials.
    pub fn enable_sculpting(&mut self) {
        self.controls.sculpting = true;
        self.controls.cube_brush = false;
        self.controls.brush = 7 * res();
        self.field.pins = [Tool::Sculpt, Tool::Earth, Tool::Axe, Tool::Glow, Tool::Water, Tool::Grove, Tool::Bridge, Tool::Skiff, Tool::Lantern].map(Some);
        self.equip_tool(Tool::Sculpt);
        self.field.previous = Tool::Earth;
    }

    pub(in crate::engine) fn sculpt_radius(&self) -> i32 {
        self.controls.brush.clamp(res(), 8 * res())
    }

    pub(in crate::engine) fn sculpt_target(&self, cut: bool) -> Option<(IVec3, IVec3)> {
        let h = self.pick_unblocked()?;
        let at = self.patch_below(h.cell).or_else(|| cut.then_some(h.cell))?;
        if !cut && (self.input.down(KeyCode::ShiftLeft) || self.input.down(KeyCode::ShiftRight)) {
            let mut lip = at;
            for _ in 0..=40 * res() {
                if lip.y <= 0 {
                    return None;
                }
                let below = self.site_material(lip - IVec3::Y);
                if below == AIR {
                    return Some((lip, IVec3::NEG_Y));
                }
                if !terrain(below) {
                    return None;
                }
                lip -= IVec3::Y;
            }
            return None;
        }
        // A single grassy slope exposes alternating horizontal and
        // vertical voxel faces. Stay on the same sheet across those steps.
        let eye = -self.camera.forward();
        let v = eye.abs();
        let k = if v.y >= v.x.max(v.z) {
            1
        } else if v.x >= v.z {
            0
        } else {
            2
        };
        let axis = IVec3::AXES[k] * if eye[k] > 0. { 1 } else { -1 };
        if terrain(self.site_material(at)) && axis != h.normal {
            let mut top = at;
            for _ in 0..=self.sculpt_radius() / 2 {
                let m = self.site_material(top + axis);
                if m == AIR || papinvox_core::field::wildflower(m) {
                    return Some((top, axis));
                }
                if !terrain(m) {
                    break;
                }
                top += axis;
            }
        }
        let normal = if at != h.cell { IVec3::Y } else { h.normal };
        if normal == IVec3::ZERO {
            return None;
        }
        Some((at, normal))
    }

    pub(super) fn sculpt(&mut self, cut: bool) {
        let Some((at, normal)) = self.sculpt_target(cut) else { return };
        let radius = self.sculpt_radius();
        if !cut {
            // Keep both the player and the free camera clear of rising soil.
            let (lo, hi) = self.player.as_ref().map_or_else(
                || {
                    let eye = self.camera.pos.floor().as_ivec3();
                    (eye, eye + IVec3::ONE)
                },
                Player::occupied_bounds,
            );
            let mut delta = at.clamp(lo, hi - IVec3::ONE) - at;
            if normal.y == 0 && delta.y < 0 {
                delta.y = (delta.y + radius).min(0);
            }
            if delta.dot(normal).abs() <= papinvox_core::field::sculpt_depth(radius) + 1 && delta.cross(normal).abs().max_element() <= radius {
                return;
            }
        }
        let id = self.next_op();
        let mode = Stroke::Sculpt { normal, cut };
        self.sim.submit(Command::Stroke { op_id: id, at, radius, mode });
        self.field.pending.push(Pending { id, at, radius, mode, material: self.site_material(at) });
    }
}
