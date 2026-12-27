//! The axe bites where the player looks. A trunk or a hull takes several
//! blows; the core decides when the rest of it tears.
use super::*;

const REACH_M: f32 = 3.7;
/// Ticks of the player's clock between blows: a quick chop, then a wide swing.
const PACE: [u64; 2] = [18, 28];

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
        let tenths = if heavy { 42 } else { 26 };
        tenths * RES / 10
    }

    /// The timber that a swing meets. The blade is wider than the crosshair,
    /// so wood right beside it still counts. Otherwise the last thread of a
    /// trunk could stand behind the gap that the earlier blows opened.
    pub(in crate::engine) fn timber_ahead(&self) -> Option<Timber> {
        let reach = self.controls.reach_m.min(REACH_M) * Self::cells_per_metre();
        let (f, r, u) = self.camera.basis();
        let offset = |x: f32, y: f32| (f * reach + (r * x + u * y) * RES as f32 * 2.2).normalize();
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
        let world = [Some(&self.grid), self.near().map(|n| &n.grid)]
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

    /// Has a blow brought a tree down, so that the next takes a new press?
    pub(crate) fn axe_rests(&self) -> bool {
        self.field.felled
    }

    /// The last swing of the axe, by the player's clock, and how long one
    /// takes, s.
    pub(crate) fn last_blow(&self) -> Option<(u64, f64)> {
        let at = self.field.swing?;
        Some((at, (self.ready.1 - at) as f64 * DT))
    }

    pub(in crate::engine) fn swing_axe(&mut self, heavy: bool) {
        // Clicking fast does not swing faster than holding.
        let now = self.clock();
        if self.axe_rests() {
            return;
        }
        if !self.hands_ready() {
            self.too_soon(heavy);
            return;
        }
        // a tired player swings slower
        let pace = (PACE[usize::from(heavy)] as f32 * self.controls.work_pace.max(1.0)).round() as u64;
        self.ready = (Tool::Axe, now + pace);
        self.field.swing = Some(now);
        let aim = |v: Vec3| (v * 64.).round().as_ivec3();
        // The core cuts across the grain of what it meets: a standing trunk
        // level, a lying log through.
        let forward = self.camera.forward();
        let bite = Self::bite(heavy);
        let Some(wood) = self.timber_ahead() else {
            self.status = "Reach a trunk, log or hull".into();
            return;
        };
        if let Some(i) = wood.body {
            let b = &self.sim.bodies[i];
            let dir = aim(b.rot.inverse() * forward);
            self.sim.submit(Command::Hew { body: b.id, local: wood.cell, dir, bite });
            self.effort.strokes += 1;
            self.chips(wood.at, wood.material, heavy);
            return;
        }
        // It is heard and the chips fly as it lands, not when the world has
        // come round to it.
        self.chips(wood.at, wood.material, heavy);
        let id = self.next_op();
        let mode = Stroke::Hew { dir: aim(forward) };
        self.effort.strokes += 1;
        self.sim.submit(Command::Stroke { op_id: id, at: wood.cell, radius: bite, mode });
        self.field.pending.push(Pending { id, at: wood.cell, radius: bite, material: wood.material, mode });
    }

    /// Bark and pale heartwood spring back out of the cut, to both sides.
    pub(super) fn chips(&mut self, at: Vec3, bark: MaterialId, heavy: bool) {
        let cpm = Self::cells_per_metre();
        self.builtin_sound(Sound::Chop, Some(at), if heavy { 1.0 } else { 0.85 });
        self.brush_pulse = Some((self.clock(), true));
        let (f, right, _) = self.camera.basis();
        let (big, small) = ((RES / 2) as u32, (RES / 4) as u32);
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
