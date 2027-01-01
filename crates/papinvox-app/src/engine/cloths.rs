//! Cloth in the hands of the player: it is hung up, taken along by whoever
//! walks through it, and cut down ([`papinvox_core::cloth`]).

use super::*;
use papinvox_core::cloth::{Brush, Cut, Hanging};

/// Whoever passes a cloth at less than this tells it, metres.
const PASSES_M: f32 = 1.5;
/// How far to each side a walker touches it: less than the box that keeps
/// them off the walls, whose corners nobody has.
const WIDE: f32 = 0.85;
/// What is cut out of a cloth, metres: a hole as wide as the brush, and no
/// less than this, and a slash with
/// a blade, so far to both sides of where it is aimed at; and how far before
/// and behind that, as it hangs in folds.
const HOLE_M: f32 = 0.09;
const SLASH_M: f32 = 0.34;
const SLASH_WIDE_M: f32 = 0.016;
const FOLDS_M: f32 = 0.2;

impl Engine {
    /// Hang a cloth up on the next tick, by what there is where it is held;
    /// the number of that operation ([`Sim::hung`] tells what came of it).
    pub fn hang_cloth(&mut self, hanging: Hanging) -> u64 {
        let op_id = self.next_op();
        self.sim.submit(Command::Hang { op_id, hanging });
        op_id
    }

    /// The cloth under the crosshair, if nothing is in front of it, and how far
    /// off it is, cells.
    pub fn pick_cloth(&self, reach_m: f32) -> Option<(u64, f32)> {
        let (id, far) = self.sim.cloths.hit(self.camera.pos, self.camera.forward(), reach_m * Self::cells_per_metre())?;
        let land = self.pick(reach_m).is_none_or(|h| far < h.t);
        (land && self.pick_body(reach_m).is_none_or(|b| far < b.1)).then_some((id, far))
    }

    /// Cut a hole into the cloth under the crosshair, or a `slash` across it;
    /// one that lies about is taken away. False if there is none.
    pub fn cut_cloth(&mut self, slash: bool) -> bool {
        let Some((cloth, far)) = self.pick_cloth(self.controls.reach_m) else { return false };
        let (from, into) = (self.camera.pos, self.camera.forward());
        let at = from + into * far;
        if self.sim.cloths.get(cloth).is_some_and(|c| c.pins().is_empty()) {
            self.sim.submit(Command::TakeDown { cloth });
        } else {
            let m = Self::cells_per_metre();
            let wide = if self.controls.sculpting { self.sculpt_radius() } else { self.controls.brush };
            // (from one side, and then from the other)
            let side = into.cross(Vec3::Y).normalize_or(Vec3::X);
            self.slashes = !self.slashes;
            let way = side * if self.slashes { 0.94 } else { -0.94 } + side.cross(into) * 0.34;
            let (along, radius) = if slash { (way * SLASH_M * m, SLASH_WIDE_M * m) } else { (Vec3::ZERO, (HOLE_M * m).max(wide as f32 + 0.5)) };
            self.sim.submit(Command::Cut(Cut { at, along, into: into * FOLDS_M * m, radius }));
        }
        self.builtin_sound(Sound::Clay { cut: false }, None, 0.35);
        true
    }

    /// The walking player goes through what hangs there.
    pub(super) fn brush_cloths(&mut self) {
        let Some(p) = &self.player else { return };
        let (at, vel, height) = (p.pos, p.vel, p.height());
        if self.sim.cloths.near(at + Vec3::Y * (0.5 * height), 0.5 * height + PASSES_M * Self::cells_per_metre()) {
            self.sim.submit(Command::Brush(Brush { at, vel, radius: papinvox_core::player::HALF_W * WIDE, height }));
        }
    }

    /// How far a frame that comes `alpha` past the last tick shows them on
    /// their way, as with what else moves.
    pub(crate) fn cloths_between(&self, alpha: f32) -> f32 {
        self.world_between(alpha)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use papinvox_core::cloth::{Hung, Weave};

    /// A curtain in the way of the player sways when they walk into it, lets
    /// them through, and can be cut.
    #[test]
    fn who_walks_into_a_curtain_moves_it() {
        let cpm = Engine::cells_per_metre();
        let m = |x: f32, y: f32, z: f32| (Vec3::new(x, y, z) * cpm).as_ivec3();
        let mut w = World::with_chunks((m(8.0, 5.0, 8.0) + 31) / 32);
        w.fill_box(IVec3::ZERO, m(8.0, 1.0, 8.0), ids::STONE);
        w.fill_box(m(2.5, 3.2, 4.0), m(5.5, 3.3, 4.1), ids::PLANKS);
        for x in [2.5, 5.4] {
            w.fill_box(m(x, 1.0, 4.0), m(x + 0.1, 3.3, 4.1), ids::PLANKS);
        }
        let mut e = Engine::new(w).expect("the engine");
        e.walk_at(4.0 * cpm, 2.5 * cpm);
        e.hang_cloth(Hanging {
            hung: Hung::Edges,
            corner: Vec3::new(3.0, 3.2, 4.05) * cpm,
            along: Vec3::X * 2.0 * cpm,
            down: Vec3::NEG_Y * 2.0 * cpm,
            full: 1.0,
            weight: 0.25,
            weave: Weave::Plain,
            colours: [0xB04030, 0xF0E0C0],
        });
        (0..90).for_each(|_| e.step(&mut ()));
        let middle = |e: &Engine| {
            let c = e.sim.cloths.iter().next().expect("it hangs");
            c.knots().iter().map(|k| k.z).fold(f32::MIN, f32::max) / cpm
        };
        let before = middle(&e);
        let eye = e.camera.pos;
        e.camera = Camera::look_at(eye, eye + Vec3::Z * cpm, 65.0);
        assert!(e.pick_cloth(4.0).is_some(), "it is in front of the eye");
        e.key(&mut (), KeyCode::KeyW, true);
        let mut most = f32::MIN;
        for _ in 0..90 {
            e.step(&mut ());
            most = most.max(middle(&e));
        }
        e.key(&mut (), KeyCode::KeyW, false);
        let at = e.player.as_ref().expect("the walker").pos.z / cpm;
        assert!(at > 4.6, "the player stands at {at} m");
        assert!(most > before + 0.35, "the curtain went from {before} to {most} m");
        (0..60).for_each(|_| e.step(&mut ()));
        let eye = e.camera.pos;
        e.camera = Camera::look_at(eye, eye - Vec3::Z * cpm, 65.0);
        // a hole goes through where it is aimed at, and a slash is longer
        let cells = |e: &Engine| e.sim.cloths.iter().map(|c| (0..c.knots().len()).map(|k| c.cells(k).count_ones()).sum::<u32>()).sum::<u32>();
        let whole = cells(&e);
        e.controls.brush = 12;
        assert!(e.cut_cloth(false));
        e.step(&mut ());
        let holed = cells(&e);
        let round = std::f32::consts::PI * 12.5 * 12.5;
        let share = (whole - holed) as f32 / round;
        assert!((0.8..1.6).contains(&share), "{} cells are gone, {share} of a brush", whole - holed);
        assert!(e.pick_cloth(4.0).is_none(), "there is a hole");
        e.camera.pitch += 0.15;
        assert!(e.cut_cloth(true));
        e.step(&mut ());
        assert!((60..260).contains(&(holed - cells(&e))), "{} cells are gone", holed - cells(&e));
    }
}
