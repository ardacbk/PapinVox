//! Rope in the world. A thrown grapple or a tow line is a chain of short
//! twisted pieces, traced, lit and shadowed like everything else.
use super::*;
use glam::{Mat3, Quat};

type Pose = (Vec3, Quat);

/// Length of one piece. Enough of them cover the longest line with slack.
const PIECE_M: f32 = 0.4;
const PIECES: usize = 76;
/// How fast the grapple flies out, and how long it takes to come back.
const THROW_MS: f32 = 48.0;
const RETURN_S: f32 = 0.22;

/// A line between the hand and its far end, as the renderer needs it.
pub(super) struct Line {
    pub(super) end: Vec3,
    /// 0 in the hand, 1 at the target.
    out: f32,
    /// Seconds since the far end took hold, negative while in flight.
    held: f32,
    /// Spare rope in metres.
    slack: f32,
}

// Three strands laid around the core. `x` runs along the rope and `turn`
// is the cell's corner, so the colours climb in diagonal bands.
fn strand(x: i32, turn: i32, step: i32) -> MaterialId {
    match (x.div_euclid(step) + turn).rem_euclid(4) {
        0 => ids::SANDSTONE,
        1 => ids::SAND,
        _ => ids::PLANKS,
    }
}

fn voxels(dims: IVec3, get: impl Fn(IVec3) -> MaterialId) -> Prefab {
    let mut p = Prefab::new(dims);
    for z in 0..dims.z {
        for y in 0..dims.y {
            for x in 0..dims.x {
                let q = IVec3::new(x, y, z);
                p.set(q, get(q));
            }
        }
    }
    p
}

fn piece() -> Prefab {
    let r = res();
    let w = (r / 4).max(1);
    voxels(IVec3::new((PIECE_M * 10. * r as f32) as i32, w, w), |p| {
        let (y, z) = (2 * p.y + 1 - w, 2 * p.z + 1 - w);
        let turn = match (y >= 0, z >= 0) {
            (true, true) => 0,
            (false, true) => 1,
            (false, false) => 2,
            _ => 3,
        };
        strand(p.x, turn, (r / 4).max(1))
    })
}

// Spare rope over the hand, wound a few turns thick.
fn coil() -> Prefab {
    let cell = 10. / res() as f32;
    let dims = (Vec3::new(17., 17., 5.) / cell).ceil().as_ivec3().max(IVec3::ONE);
    let mid = dims.as_vec3() * 0.5;
    voxels(dims, |p| {
        let q = (p.as_vec3() + Vec3::splat(0.5) - mid) * cell;
        let radius = q.truncate().length();
        // Loops of slightly different size lie side by side.
        let loop_at = (q.z + 2.5).div_euclid(1.7);
        let ring = 6.4 - 0.55 * (loop_at - 1.).abs();
        if (radius - ring).abs() > 1.25_f32.max(cell * 0.6) {
            return AIR;
        }
        let along = q.y.atan2(q.x) * 9. + loop_at * 2.;
        strand(along.floor() as i32, i32::from(radius > ring), 2)
    })
}

// Iron with four flukes. The eye for the rope is at x = 0.
fn grapnel() -> Prefab {
    let cell = 10. / res() as f32;
    let dims = (Vec3::new(24., 17., 17.) / cell).ceil().as_ivec3().max(IVec3::ONE);
    let mid = dims.as_vec3() * 0.5;
    let fat = cell.max(1.25) * 0.75;
    voxels(dims, |p| {
        let q = (p.as_vec3() + Vec3::splat(0.5) - mid.with_x(0.)) * cell;
        let (a, b) = (q.y.abs().max(q.z.abs()), q.y.abs().min(q.z.abs()));
        let radius = Vec2::new(q.y, q.z).length();
        // Eye, wrapped shank and a collar where the flukes part.
        if q.x < 3.5 && a < 2.1 && b < fat {
            return if a < 0.8 && (1. ..2.6).contains(&q.x) { AIR } else { ids::GRAVEL };
        }
        if q.x < 8. && radius < 1.9 {
            return strand((q.x * 1.4) as i32, i32::from(q.y > 0.) + 2 * i32::from(q.z > 0.), 1);
        }
        if radius < 1.3_f32.max(cell * 0.6) && q.x < 20. {
            return ids::STONE;
        }
        if (17.5..20.5).contains(&q.x) && radius < 2.3 {
            return ids::GRAVEL;
        }
        // Each fluke sweeps out of the crown and bends back to a point.
        let bend = Vec2::new(q.x - 16.6, a - 3.9);
        let taper = fat * if q.x < 15. { 0.72 } else { 1. };
        if b < taper && (bend.length() - 3.7).abs() < taper + 0.35 && (q.x > 16.6 || a > 3.9) && q.x > 12.6 {
            return if q.x < 15. { ids::SNOW } else { ids::STONE };
        }
        AIR
    })
}

fn knot() -> Prefab {
    let w = (res() * 3 / 4).max(1);
    voxels(IVec3::splat(w), |p| {
        let corners = [p.x, p.y, p.z].iter().filter(|&&c| c == 0 || c == w - 1).count();
        if corners == 3 && w > 2 {
            AIR
        } else {
            strand(p.x + p.y, p.z / 2, 1)
        }
    })
}

/// The parts of a tool that works with rope, in the order of their poses:
/// coil, far end, then the pieces while the line is out.
pub(super) fn kit(tool: Tool, out: bool) -> Vec<Prefab> {
    let mut parts = vec![coil()];
    if tool == Tool::Hook {
        parts.push(grapnel());
    } else if out {
        parts.push(knot());
    }
    if out {
        let p = piece();
        parts.extend(std::iter::repeat_n(p, PIECES));
    }
    parts
}

fn along(dir: Vec3) -> Quat {
    Quat::from_rotation_arc(Vec3::X, dir.normalize_or(Vec3::X))
}

impl Engine {
    /// Ticks the grapple needs to reach `at`.
    pub(super) fn throw_ticks(&self, at: Vec3) -> u64 {
        (at.distance(self.camera.pos) / Self::cells_per_metre() / THROW_MS * 60.).ceil() as u64
    }

    pub(super) fn line_out(&self) -> bool {
        match self.menu.tool {
            Tool::Hook => self.field.hook.is_some() || self.field.reel.is_some_and(|(_, t)| self.sim.tick < t + (RETURN_S * 60.) as u64),
            Tool::Rope => self.field.rope.is_some(),
            _ => false,
        }
    }

    fn line(&self, alpha: f32, hand: Vec3) -> Option<Line> {
        let now = self.time() + alpha * DT as f32;
        let since = |tick: u64| now - tick as f32 * DT as f32;
        let cpm = Self::cells_per_metre();
        if self.menu.tool == Tool::Rope {
            let (id, length) = self.field.rope?;
            let b = self.sim.bodies.iter().find(|b| b.id == id)?;
            let (pos, rot) = b.render_pose(alpha);
            // Tied where it was aimed, unless that corner has been cut off.
            let local = if b.get(self.field.tie) == AIR { b.mass.com } else { self.field.tie.as_vec3() + Vec3::splat(0.5) };
            let end = pos + rot * local;
            let held = since(self.field.swing.unwrap_or(0));
            return Some(Line {
                end,
                out: (held / 0.16).clamp(0.05, 1.),
                held: held - 0.16,
                slack: (length - self.tow_hand().distance(pos + rot * b.mass.com) / cpm).max(0.),
            });
        }
        if let Some(hook) = self.field.hook {
            // Rest on the near side of the cell it caught.
            let at = hook.as_vec3() + Vec3::splat(0.5);
            let end = at + (hand - at).normalize_or_zero() * (0.07 * cpm);
            let flight = (self.field.lands - self.field.swing.unwrap_or(0)).max(1) as f32 * DT as f32;
            let t = since(self.field.swing.unwrap_or(0));
            return Some(Line { end, out: (t / flight).clamp(0.03, 1.), held: t - flight, slack: 0. });
        }
        let (end, tick) = self.field.reel?;
        let t = since(tick) / RETURN_S;
        (t < 1.).then(|| Line { end, out: (1. - t * t).clamp(0.03, 1.), held: -1., slack: 0.4 })
    }

    /// Where the rope runs, from the hand to its far end.
    fn run(&self, line: &Line, hand: Vec3) -> Vec<Vec3> {
        let cpm = Self::cells_per_metre();
        let tip = hand.lerp(line.end, line.out);
        let span = tip - hand;
        let d = span.length() / cpm;
        // A shallow hanging curve holds its spare length in this much sag.
        let sag = (0.375 * d * line.slack.min(d * 0.6)).sqrt().max(0.012 * d);
        // A throw whips the rope. It rings out once the hook bites.
        let whip = if line.held < 0. { 0.17 * (1. - 0.5 * line.out) } else { 0.12 * (-7. * line.held).exp() } * (d * 0.4).min(1.);
        let side = span.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = side.cross(span).normalize_or(Vec3::Y);
        let phase = self.time() * 34.;
        let n = (((d * d + sag * sag * 16. / 3.).sqrt() * 1.06 / PIECE_M).ceil() as usize).clamp(1, PIECES);
        let mut points: Vec<Vec3> = (0..=n)
            .map(|i| {
                let t = i as f32 / n as f32;
                let free = 4. * t * (1. - t);
                let a = t * d * 2.6 - phase;
                hand + span * t + (side * a.sin() + up * (a * 0.83).cos()) * (whip * free * cpm) - Vec3::Y * (sag * free * cpm)
            })
            .collect();
        // Spare rope lies on the ground instead of sinking into it.
        if line.slack > 0.05 {
            let lift = (0.02 * cpm).max(0.5);
            for p in &mut points[1..n] {
                let mut q = p.floor().as_ivec3();
                let from = q.y;
                while q.y < from + 15 * res() && papinvox_core::material::blocks_ray(self.site_material(q)) {
                    q.y += 1;
                }
                if q.y > from && q.y < from + 15 * res() {
                    p.y = q.y as f32 + lift;
                }
            }
        }
        // Even out the spacing, since no piece can stretch over a gap.
        let total: f32 = points.windows(2).map(|p| p[0].distance(p[1])).sum();
        let n = ((total / (PIECE_M * 0.94 * cpm)).ceil() as usize).clamp(1, PIECES);
        let mut even = Vec::with_capacity(n + 1);
        let (mut i, mut passed) = (0, 0.);
        for k in 0..n {
            let want = total * k as f32 / n as f32;
            while i + 2 < points.len() && passed + points[i].distance(points[i + 1]) < want {
                passed += points[i].distance(points[i + 1]);
                i += 1;
            }
            let part = points[i].distance(points[i + 1]).max(1e-4);
            even.push(points[i].lerp(points[i + 1], ((want - passed) / part).clamp(0., 1.)));
        }
        even.push(tip);
        even
    }

    /// Poses for [`kit`], in the same order.
    pub(super) fn rope_poses(&self, alpha: f32, hand: Vec3, swing: f32, sway: f32, poses: &mut Vec<Pose>) {
        let cpm = Self::cells_per_metre();
        let eye = self.camera.pos;
        let (f, right, up) = self.camera.basis();
        let frame = Quat::from_mat3(&Mat3::from_cols(right, up, -f));
        let parts = &self.field.props[self.field.markers..];
        let centred = |i: usize, at: Vec3, rot: Quat| (at - rot * (parts[i].dims.as_vec3() * 0.5), rot);
        let grip = eye + frame * ((hand + Vec3::new(0., 0.02 + swing * 0.05, -0.04 - swing * 0.16)) * cpm);
        let hold = (frame * Quat::from_euler(glam::EulerRot::YXZ, 0.42 + sway * 2., -0.2, 0.15)).normalize();
        poses.push(centred(0, grip, hold));
        // The rope pays out over the top of the coil.
        let from = grip + frame * (Vec3::new(-0.02, 0.07, -0.02) * cpm);
        let line = (parts.len() > 2).then(|| self.line(alpha, from)).flatten();
        let Some(line) = line else {
            for i in 1..parts.len() {
                if i == 1 && self.menu.tool == Tool::Hook {
                    // Swings from the hand, ready to throw.
                    let down = (frame * Vec3::new(-0.35 + sway * 6., -1., -0.25 + sway * 4.)).normalize();
                    let rot = along(down);
                    let eyelet = Vec3::new(0., parts[1].dims.y as f32, parts[1].dims.z as f32) * 0.5;
                    poses.push((grip - frame * (Vec3::new(0.02, 0.05, 0.02) * cpm) - rot * eyelet, rot));
                } else {
                    poses.push((eye - Vec3::Y * 400. * cpm, Quat::IDENTITY));
                }
            }
            return;
        };
        let points = self.run(&line, from);
        let n = points.len() - 1;
        let tail = points[n] - points[n - 1];
        if self.menu.tool == Tool::Hook {
            let spin = if line.held < 0. { Quat::from_rotation_x(line.held * 17.) } else { Quat::IDENTITY };
            let rot = along(if line.held >= 0. { line.end - from } else { tail }) * spin;
            let size = parts[1].dims.as_vec3();
            // Flukes forward, so that their tips and not the eye meet the rock.
            poses.push((points[n] - rot * Vec3::new(if line.out < 1. { 0. } else { size.x * 0.8 }, size.y * 0.5, size.z * 0.5), rot));
        } else {
            poses.push(centred(1, points[n], along(tail)));
        }
        for i in 0..PIECES {
            let Some(pair) = points.get(i..i + 2) else {
                poses.push((eye - Vec3::Y * 400. * cpm, Quat::IDENTITY));
                continue;
            };
            // Turn each piece a little so that joints never share a face.
            let rot = along(pair[1] - pair[0]) * Quat::from_rotation_x(i as f32 * 0.6);
            poses.push(centred(i + 2, (pair[0] + pair[1]) * 0.5, rot.normalize()));
        }
    }
}
