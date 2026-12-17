//! The axe bites where the player looks. A trunk or a hull takes several
//! blows; the core decides when the rest of it tears.
use super::*;

const REACH_M: f32 = 3.7;
/// Ticks between blows: a quick chop, then a wide swing.
const PACE: [u64; 2] = [18, 28];

/// How the blade is held: the tilt of the cut from level, in degrees, set
/// by the player. Level fells a standing trunk; upright cuts a log lying
/// across the view. The plane leans to the right for positive angles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Blade(pub i32);

impl Blade {
    /// One turn of the wheel or the brush keys.
    pub const STEP: i32 = 15;

    /// Tilt one step further, or back: -75 to 90, upright being one way
    /// whichever side it is turned from.
    pub fn turn(self, forward: bool) -> Blade {
        let d = self.0 + if forward { Self::STEP } else { -Self::STEP };
        Blade((d + 90 - Self::STEP).rem_euclid(180) - 90 + Self::STEP)
    }

    pub fn degrees(self) -> i32 {
        self.0
    }

    /// Normal of the cut: up tilted towards the horizontal right of the view.
    pub fn normal(self, right: Vec3) -> Vec3 {
        let right = right.with_y(0.).normalize_or(Vec3::X);
        let a = (self.0 as f32).to_radians();
        Vec3::Y * a.cos() + right * a.sin()
    }

    /// The line of the edge for a swing along `forward`: it lies in the
    /// plane of the cut, across the swing. A swing square to the plane
    /// goes in as the view would, levelled.
    pub fn edge(self, forward: Vec3, right: Vec3) -> Vec3 {
        let n = self.normal(right);
        let swing = forward - n * forward.dot(n);
        let swing = if swing.length() > 0.2 { swing } else { Vec3::Y.cross(right.with_y(0.).normalize_or(Vec3::X)) };
        n.cross(swing).normalize_or_zero()
    }
}

/// Wood within the swing: a cell of the world, or of a body in its frame.
pub(in crate::engine) struct Timber {
    body: Option<usize>,
    cell: IVec3,
    material: MaterialId,
    pub(in crate::engine) at: Vec3,
}

impl Engine {
    /// Depth of a blow in cells.
    pub(super) fn bite(heavy: bool) -> i32 {
        (if heavy { 42 } else { 26 } * res() / 10).max(2)
    }

    /// The timber that a swing meets. The blade is wider than the crosshair,
    /// so wood right beside it still counts. Otherwise the last thread of a
    /// trunk could stand behind the gap that the earlier blows opened.
    pub(in crate::engine) fn timber_ahead(&self) -> Option<Timber> {
        let reach = self.controls.reach_m.min(REACH_M) * Self::cells_per_metre();
        let (f, r, u) = self.camera.basis();
        let offset = |x: f32, y: f32| (f * reach + (r * x + u * y) * res() as f32 * 2.2).normalize();
        let sides = [0.3, 0.6, 1., 1.5, 2.].into_iter().flat_map(|k| [(k, 0.), (-k, 0.), (0., k * 0.5), (0., -k * 0.5)]);
        std::iter::once((0., 0.)).chain(sides).find_map(|(x, y)| self.timber_along(offset(x, y), reach))
    }

    fn timber_along(&self, d: Vec3, reach: f32) -> Option<Timber> {
        use papinvox_core::material::{blocks_ray, is_foliage};
        let o = self.camera.pos;
        // The blade goes through leaves, as the player does: a tree felled
        // onto its crown still shows its trunk to the axe from below.
        let past_leaves = |g: &papinvox_core::raycast::GpuGrid| {
            let mut t = 0.0;
            for _ in 0..512 {
                let h = g.raycast(o + d * t, d, 4096).hit()?;
                if !is_foliage(h.material) {
                    return Some(papinvox_core::raycast::Hit { t: t + h.t, ..h });
                }
                // leave the leaf cell and look on
                let p = o + d * t;
                let exit = (0..3).filter(|&a| d[a] != 0.0).map(|a| ((h.cell[a] + (d[a] > 0.0) as i32) as f32 - p[a]) / d[a]).fold(f32::INFINITY, f32::min);
                t += exit.max(h.t) + 1e-3;
                if t > reach {
                    return None;
                }
            }
            None
        };
        let world = [Some(&self.grid), self.near.as_ref().map(|n| &n.grid)]
            .into_iter()
            .flatten()
            .filter_map(past_leaves)
            .min_by(|a, b| a.t.total_cmp(&b.t))
            .filter(|h| h.t <= reach);
        let limit = world.map_or(reach, |h| h.t);
        let bodies = self.sim.bodies.iter().enumerate();
        let solid = |m| blocks_ray(m) && !is_foliage(m);
        let body = bodies.filter_map(|(i, b)| b.raycast_where(o, d, limit, solid).map(|h| (i, h))).min_by(|a, b| a.1.t.total_cmp(&b.1.t));
        let hit = match (body, world) {
            (Some((i, h)), _) => {
                let b = &self.sim.bodies[i];
                Timber { body: Some(i), cell: h.local_cell, material: b.get(h.local_cell), at: o + d * h.t }
            }
            (None, Some(h)) => Timber { body: None, cell: h.cell, material: h.material, at: o + d * h.t },
            _ => return None,
        };
        timber(hit.material).then_some(hit)
    }

    /// The line of the blade in the world.
    pub(in crate::engine) fn blade_edge(&self) -> Vec3 {
        let (forward, right, _) = self.camera.basis();
        self.field.blade.edge(forward, right)
    }

    /// Turn the blade a step and say how it is held.
    pub(in crate::engine) fn turn_blade(&mut self, forward: bool) {
        self.field.blade = self.field.blade.turn(forward);
        self.status = format!("{} {}\u{b0}", self.ui_text("Axe angle"), self.field.blade.degrees());
    }

    pub(super) fn swing_axe(&mut self, heavy: bool) {
        // Clicking fast does not swing faster than holding.
        let now = self.sim.tick;
        if now < self.field.rested || self.field.felled {
            return;
        }
        let pace = PACE[usize::from(heavy)];
        self.field.rested = now + pace;
        self.last_edit_tick = (now + pace).saturating_sub(Tool::Axe.repeat_delay(0));
        self.field.swing = Some(now);
        let aim = |v: Vec3| (v * 64.).round().as_ivec3();
        let edge = self.blade_edge();
        // A blade square to the swing goes in levelled, so the blow travels
        // in the plane of the cut.
        let forward = edge.cross(self.field.blade.normal(self.camera.basis().1));
        let bite = Self::bite(heavy);
        let Some(wood) = self.timber_ahead() else {
            self.status = "Reach a trunk, log or hull".into();
            return;
        };
        if let Some(i) = wood.body {
            let b = &self.sim.bodies[i];
            let (dir, edge) = (aim(b.rot.inverse() * forward), aim(b.rot.inverse() * edge));
            self.sim.submit(Command::Hew { body: b.id, local: wood.cell, dir, edge, bite });
            self.chips(wood.at, wood.material, heavy);
            return;
        }
        // Another cut would start the search for what falls all over again
        // and leave the crown hanging.
        if now < self.field.fell + 600 && self.sim.support_pending() {
            return;
        }
        let id = self.next_op();
        let mode = Stroke::Hew { dir: aim(forward), edge: aim(edge) };
        self.sim.submit(Command::Stroke { op_id: id, at: wood.cell, radius: bite, mode });
        self.field.pending.push(Pending { id, at: wood.cell, radius: bite, material: wood.material, mode });
    }

    /// Bark and pale heartwood spring back out of the cut, to both sides.
    pub(super) fn chips(&mut self, at: Vec3, bark: MaterialId, heavy: bool) {
        let cpm = Self::cells_per_metre();
        self.builtin_sound(Sound::Chop, Some(at), if heavy { 1.0 } else { 0.85 });
        self.brush_pulse = Some((self.sim.tick, true));
        let (f, right, _) = self.camera.basis();
        let (big, small) = ((res() / 2).max(1) as u32, (res() / 4).max(1) as u32);
        let n = if heavy { 2 } else { 1 };
        for side in [-1., 1.] {
            for (material, size, count, speed) in [(ids::PLANKS, big, n, 1.25), (ids::PLANKS, small, 3 * n, 1.7), (bark, small, 2 * n, 0.95)] {
                self.effects.emit(Emitter {
                    pos: at - f * (0.04 * cpm),
                    spread: Vec3::splat(0.05 * cpm),
                    vel: (right * side * 0.7 - f + Vec3::Y * 0.75) * speed * cpm,
                    jitter: 1.1 * cpm,
                    ring: 0.0,
                    up: 0.6 * cpm,
                    count,
                    kind: Kind::Debris,
                    size,
                    material,
                    life: (0.18, 0.46),
                });
            }
        }
    }
}
