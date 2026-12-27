//! A continuous surface brush. A held button is one gesture: the first
//! strokes pull on the aimed surface, then the free end follows the
//! crosshair like the tip of a pen, rounding its corners on the way.
use super::*;

/// The gesture of a held button.
#[derive(Clone)]
pub(super) struct Pen {
    cut: bool,
    /// Last surface cell pulled on, its side and the distance to the eye.
    at: IVec3,
    normal: IVec3,
    depth: f32,
    /// Where the current lip started.
    root: IVec3,
    /// Centre of the brush once it has left the surface.
    tip: Option<Vec3>,
    heading: Vec3,
    trail: Vec<Vec3>,
    /// The tip has joined the surface under the crosshair.
    joined: bool,
    /// The button is up. A new press near the tip picks it up again.
    lifted: bool,
}

// Turn `from` towards `to` without a corner.
fn ease(from: Vec3, to: Vec3, share: f32) -> Vec3 {
    (from * (1. - share) + to * share).try_normalize().unwrap_or(to)
}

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
        self.controls.brush = 7 * RES;
        self.field.pins = [Tool::Sculpt, Tool::Earth, Tool::Axe, Tool::Glow, Tool::Water, Tool::Grove, Tool::Bridge, Tool::Skiff, Tool::Lantern].map(Some);
        self.equip_tool(Tool::Sculpt);
        self.field.previous = Tool::Earth;
    }

    pub(in crate::engine) fn sculpt_radius(&self) -> i32 {
        self.controls.brush.clamp(RES, 8 * RES)
    }

    pub(in crate::engine) fn sculpt_target(&self, cut: bool) -> Option<(IVec3, IVec3)> {
        let h = self.pick_unblocked()?;
        let at = self.patch_below(h.cell).or_else(|| cut.then_some(h.cell))?;
        if !cut && (self.input.down(KeyCode::ShiftLeft) || self.input.down(KeyCode::ShiftRight)) {
            let mut lip = at;
            for _ in 0..=40 * RES {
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

    /// The button was pressed anew: go on from a free end under the
    /// crosshair or start another gesture.
    pub(in crate::engine) fn press_tool(&mut self) {
        self.field.cuts.clear();
        self.field.felled = false;
        if let Some(p) = &mut self.field.pen {
            p.lifted = true;
        }
    }

    /// Centre and heading of the free end that the held button is drawing.
    pub(in crate::engine) fn pen_tip(&self) -> Option<(Vec3, Vec3)> {
        let pen = self.field.pen.as_ref().filter(|p| !p.cut && self.action_held(action::BUILD))?;
        Some((pen.tip?, pen.heading))
    }

    pub(super) fn sculpt(&mut self, cut: bool) {
        let reach = 1.6 * self.sculpt_radius() as f32;
        let spot = self.pick_unblocked().map(|h| h.cell.as_vec3());
        // An undone end is no longer there to go on from.
        let near = |t: Vec3| spot.is_some_and(|p| p.distance(t) < reach) && terrain(self.site_material(t.floor().as_ivec3()));
        let kept = |p: &Pen| p.cut == cut && (!p.lifted || !cut && !p.joined && p.tip.is_some_and(near));
        let kept = self.field.pen.as_ref().is_some_and(kept);
        let pen = self.field.pen.take().filter(|_| kept);
        let pen = pen.map(|p| Pen { lifted: false, ..p });
        self.field.pen = if cut {
            self.bore(pen)
        } else if pen.as_ref().is_some_and(|p| p.tip.is_some()) {
            pen.map(|p| self.draw(p))
        } else {
            self.pull(pen)
        };
    }

    fn submit_sculpt(&mut self, at: IVec3, mode: Stroke) {
        let radius = self.sculpt_radius();
        if let Stroke::Sculpt { cut: false, .. } | Stroke::Sweep { cut: false, .. } = mode {
            // ground raised is ground the player brings: half a ball of it
            let cells = (std::f32::consts::PI * 2.0 / 3.0 * (radius as f32).powi(3)) as u64;
            if !self.supplied(&[(self.site_material(at), cells)]) {
                return;
            }
        }
        let id = self.next_op();
        self.effort.strokes += 1;
        self.sim.submit(Command::Stroke { op_id: id, at, radius, mode });
        self.field.pending.push(Pending { id, at, radius, mode, material: self.site_material(at) });
    }

    // The player, or the free camera, which rising soil must not bury.
    fn kept_clear(&self) -> (IVec3, IVec3) {
        self.player.as_ref().map_or_else(
            || {
                let eye = self.camera.pos.floor().as_ivec3();
                (eye, eye + IVec3::ONE)
            },
            Player::occupied_bounds,
        )
    }

    // Grow the connected surface itself. A lip that stands a brush length
    // clear of a wall, or that the crosshair leaves, becomes a free end.
    fn pull(&mut self, pen: Option<Pen>) -> Option<Pen> {
        let r = self.sculpt_radius() as f32;
        let eye = self.camera.pos;
        let target = self.sculpt_target(false);
        let steered = self.input.down(KeyCode::ShiftLeft) || self.input.down(KeyCode::ShiftRight);
        if let Some(mut p) = pen.clone().filter(|_| !steered) {
            let away = target.is_none_or(|(at, _)| (at.as_vec3().distance(eye) - p.depth).abs() > 3. * r && (at - p.at).as_vec3().length() > 3. * r);
            let out = (p.at - p.root).dot(p.normal) as f32;
            if away || p.normal.y <= 0 && out >= 0.7 * r {
                let n = p.normal.as_vec3();
                let tip = p.at.as_vec3() + Vec3::splat(0.5) - n * (0.7 * r).min(out.max(0.));
                p.heading = n;
                p.tip = Some(tip);
                p.trail.push(tip);
                return Some(self.draw(p));
            }
        }
        let Some((at, normal)) = target else { return pen };
        // Keep both the player and the free camera clear of rising soil.
        let radius = r as i32;
        let (lo, hi) = self.kept_clear();
        let mut delta = at.clamp(lo, hi - IVec3::ONE) - at;
        if normal.y == 0 && delta.y < 0 {
            delta.y = (delta.y + radius).min(0);
        }
        if delta.dot(normal).abs() <= papinvox_core::field::sculpt_depth(radius) + 1 && delta.cross(normal).abs().max_element() <= radius {
            return pen;
        }
        let root = pen.filter(|p| p.normal == normal && (at - p.root).cross(normal).as_vec3().length() < 0.8 * r).map_or(at, |p| p.root);
        self.submit_sculpt(at, Stroke::Sculpt { normal, cut: false });
        let depth = at.as_vec3().distance(eye);
        Some(Pen { cut: false, at, normal, depth, root, tip: None, heading: normal.as_vec3(), trail: vec![], joined: false, lifted: false })
    }

    // Draw the free end one step towards the crosshair.
    fn draw(&mut self, mut pen: Pen) -> Pen {
        let Some(tip) = pen.tip else { return pen };
        let r = self.sculpt_radius() as f32;
        let (eye, f) = (self.camera.pos, self.camera.forward());
        let depth = (tip - eye).dot(f).max(2. * r);
        let side = eye + f * depth - tip;
        let steered = self.input.down(KeyCode::ShiftLeft) || self.input.down(KeyCode::ShiftRight);
        let mut left = f32::INFINITY;
        let wish = if steered {
            // Straight down, sinking into the first ground below.
            if pen.joined {
                return pen;
            }
            let start = (1.35 * r).ceil() as i32;
            let foot = tip.floor().as_ivec3();
            if (start..start + (0.5 * r).ceil() as i32).any(|y| terrain(self.site_material(foot - IVec3::Y * y))) {
                pen.joined = true;
                left = 1.4 * r;
            }
            Vec3::NEG_Y
        } else {
            let ground = self.joint(&pen, depth, r);
            match ground {
                Some(g) => {
                    pen.joined = false;
                    left = g.distance(tip);
                    (g - tip).normalize_or_zero()
                }
                // Rest after joining a surface until the crosshair moves on.
                None if pen.joined && side.length() < 2. * r => return pen,
                None => {
                    pen.joined = false;
                    let t = ((side.length() / r - 0.1) / 0.4).clamp(0., 1.);
                    let w = t * t * (3. - 2. * t);
                    if w < 0.5 && depth < 2.6 * r {
                        return pen;
                    }
                    (side.normalize_or_zero() * w - f * (1. - w)).normalize_or(-f)
                }
            }
        };
        pen.heading = ease(pen.heading, wish, 0.42);
        // A far crosshair pulls harder than one that rests on the tip.
        let pace = if steered { 0.5 } else { 0.3 + 0.14 * (side.length() / r).clamp(0., 3.) };
        let step = (pace * r).max(1.);
        let mut next = tip + pen.heading * step;
        if left <= step.max(1.4 * r) {
            next = tip + wish * left;
            pen.joined = true;
        }
        let (from, to) = (tip.floor().as_ivec3(), next.floor().as_ivec3());
        let (lo, hi) = self.kept_clear();
        let gap = |p: Vec3| p.distance(p.clamp(lo.as_vec3(), hi.as_vec3()));
        if gap(next) < 1.3 * r + 2. && gap(next) <= gap(tip) {
            return pen;
        }
        if from != to {
            self.submit_sculpt(from, Stroke::Sweep { to: to - from, cut: false });
        }
        pen.tip = Some(next);
        if pen.trail.last().is_none_or(|t| t.distance(next) > 0.5 * r) {
            pen.trail.push(next);
        }
        pen
    }

    // The spot under the crosshair that the free end should join: ground
    // below it, seen past or through the growth itself, or any surface at
    // about the same distance. Distant scenery and the wall behind do not
    // draw the tip away from its course.
    fn joint(&self, pen: &Pen, depth: f32, r: f32) -> Option<Vec3> {
        let tip = pen.tip?;
        let (eye, f) = (self.camera.pos, self.camera.forward());
        let own = |p: Vec3| pen.trail.iter().any(|t| t.distance_squared(p) < (1.6 * r).powi(2));
        let first = self.pick_unblocked()?;
        let range = depth + (6. * r).max(30. * RES as f32);
        let mut t = first.t;
        let mut hit = Some(first.cell);
        if own(first.cell.as_vec3()) {
            // Step out of the growth, then find the ground beyond it.
            let pace = (0.2 * r).max(1.);
            let at = |t: f32| (eye + f * t).floor().as_ivec3();
            while t < range && (own(eye + f * t) || !terrain(self.site_material(at(t)))) {
                t += pace;
            }
            // Back to the skin of what the stride ended in.
            while terrain(self.site_material(at(t - 1.))) && !own(eye + f * (t - 1.)) {
                t -= 1.;
            }
            hit = (t < range).then(|| at(t));
        }
        let cell = self.patch_below(hit?)?;
        let spot = cell.as_vec3() + Vec3::splat(0.5);
        if t > range || own(spot) {
            return None;
        }
        let above = self.site_material(cell + IVec3::Y);
        let floor = spot.y < tip.y && (above == AIR || papinvox_core::field::wildflower(above)) && self.slope(cell, r as i32).y > 0.6;
        (floor || (t - depth).abs() < 1.5 * r).then_some(spot)
    }

    // Outward side of the surface near `at`, averaged over the brush.
    fn slope(&self, at: IVec3, r: i32) -> Vec3 {
        let s = (r / 4).max(1);
        let mut sum = Vec3::ZERO;
        for i in 0..343 {
            let d = IVec3::new(i % 7, i / 7 % 7, i / 49) - IVec3::splat(3);
            if d.length_squared() <= 10 && !papinvox_core::material::blocks_ray(self.site_material(at + d * s)) {
                sum += d.as_vec3();
            }
        }
        sum.normalize_or_zero()
    }

    // Press the round brush into the aimed surface and carry it along.
    fn bore(&mut self, pen: Option<Pen>) -> Option<Pen> {
        let Some(h) = self.pick_unblocked() else { return pen };
        let at = self.patch_below(h.cell).unwrap_or(h.cell);
        let radius = self.sculpt_radius();
        let r = radius as f32;
        let f = self.camera.forward();
        let wish = (f - self.slope(at, radius)).normalize_or(f);
        let depth = papinvox_core::field::sculpt_depth(radius) as f32;
        let place = |heading: Vec3| at.as_vec3() + Vec3::splat(0.5) + heading * (depth - 0.5 - r);
        let last = pen.and_then(|p| Some((p.tip?, p.heading))).filter(|(t, _)| t.distance(place(wish)) <= 2.5 * r);
        let heading = last.map_or(wish, |(_, h)| ease(h, wish, 0.5));
        let tip = place(heading);
        let from = last.map_or(tip, |(t, _)| t).floor().as_ivec3();
        self.submit_sculpt(from, Stroke::Sweep { to: tip.floor().as_ivec3() - from, cut: true });
        Some(Pen { cut: true, at, normal: h.normal, depth: h.t, root: at, tip: Some(tip), heading, trail: vec![], joined: false, lifted: false })
    }
}
