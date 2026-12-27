//! Cosmetic voxel models use the normal body tracer, including lighting,
//! shadows and water, but never enter the physics world or the save file.
use super::*;
use glam::{Mat3, Quat};
use papinvox_core::fasthash::FastMap;
use papinvox_core::raycast::{BodyBricks, GpuGrid, Upload};
use std::ops::RangeBounds;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

type Pose = (Vec3, Quat);

/// The tool models are laid out in units of 2.5 cm.
const UNIT: i32 = RES / 4;

/// A shape to be drawn that is no body of the simulation (a marker, see
/// [`Engine::set_markers`]), worked out once: make it while loading, then
/// show it as often as you like.
#[derive(Clone)]
pub struct Model {
    body: VoxelBody,
    bricks: BodyBricks,
}

impl Model {
    pub fn new(p: &Prefab) -> Self {
        // (the simulation counts its bodies from the other end)
        static NEXT: AtomicU64 = AtomicU64::new(u64::MAX);
        let body = VoxelBody::from_local(NEXT.fetch_sub(1, Relaxed), p.size, &p.cells_at(IVec3::ZERO), Vec3::ZERO, Quat::IDENTITY);
        Self { bricks: GpuGrid::encode_body_bricks(&body), body }
    }

    /// As a body of its own, at the origin (to test a ray against, say).
    pub fn body(&self) -> &VoxelBody {
        &self.body
    }
}

/// Everything drawn that is no body of the simulation: the markers, then
/// what is in the hand.
#[derive(Default)]
pub(in crate::engine) struct Props {
    pub all: Vec<VoxelBody>,
    pub markers: usize,
    /// The tool in the hand, and whether its line is out.
    pub hand: Option<(Tool, bool)>,
    /// The tools that have been in it.
    kits: Vec<((Tool, bool), Vec<Model>)>,
}

impl Props {
    /// Put other ones in the place of some. Those of one model share its
    /// bricks, and only a model that is not on show yet is uploaded.
    fn put<'a>(
        &mut self,
        place: impl RangeBounds<usize>,
        with: impl Iterator<Item = (&'a Model, Pose)> + Clone,
        bodies: &[VoxelBody],
        grid: &mut GpuGrid,
    ) -> Option<Upload> {
        let mut bricks = FastMap::default();
        for (model, _) in with.clone() {
            let id = model.body.id;
            if !grid.holds_body(id) && !bricks.contains_key(&id) {
                bricks.insert(id, model.bricks.clone());
            }
        }
        let placed = with.map(|(model, (pos, rot))| {
            let mut body = model.body.clone();
            (body.pos, body.rot, body.prev_pos, body.prev_rot) = (pos, rot, pos, rot);
            body
        });
        self.all.splice(place, placed);
        grid.set_scene(bodies, &self.all, &mut bricks)
    }
}

/// The parts of a tool.
fn kit(tool: Tool, out: bool) -> Vec<Model> {
    if matches!(tool, Tool::Hook | Tool::Rope) {
        return line::kit(tool, out);
    }
    let mut parts = Vec::new();
    let mut make = |size: [i32; 3], shapes: &[([i32; 3], [i32; 3], MaterialId)]| {
        let mut p = Prefab::new(IVec3::from(size) * UNIT);
        for &(lo, hi, mat) in shapes {
            p.fill_box(IVec3::from(lo) * UNIT, IVec3::from(hi) * UNIT, mat);
        }
        parts.push(Model::new(&p));
    };
    use ids::*;
    match tool {
        Tool::Axe => {
            make(
                [14, 30, 5],
                &[
                    ([8, 0, 1], [11, 29, 4], PLANKS),
                    ([9, 2, 1], [12, 13, 4], LOG),
                    ([8, 6, 0], [12, 13, 5], BARK_PINE),
                    ([8, 10, 0], [12, 11, 5], PLANKS),
                    ([8, 13, 1], [11, 21, 4], BARK_PLANE),
                    ([7, 18, 1], [12, 21, 4], BRICK),
                    ([7, 19, 0], [12, 20, 5], BARK_PINE),
                    ([6, 21, 0], [14, 27, 5], GRAVEL),
                    ([6, 21, 0], [13, 22, 5], CHAR),
                    ([6, 26, 0], [13, 27, 5], STONE),
                    ([12, 22, 0], [14, 26, 5], STONE),
                    ([3, 20, 1], [8, 27, 4], STONE),
                    ([2, 19, 1], [5, 27, 4], STONE),
                    ([1, 18, 1], [4, 27, 4], GRAVEL),
                    ([1, 19, 2], [3, 28, 3], SNOW),
                    ([0, 20, 2], [1, 27, 3], SNOW),
                    ([8, 26, 1], [11, 28, 4], PLANKS),
                    ([8, 28, 1], [11, 29, 4], BARK_PINE),
                    ([9, 23, 4], [11, 25, 5], SNOW),
                    ([2, 21, 1], [6, 23, 4], GRAVEL),
                ],
            );
        }
        Tool::Shovel => {
            // an ash handle with a crossed grip, a broad iron-grey blade
            make(
                [10, 32, 4],
                &[
                    ([4, 9, 1], [6, 29, 3], LOG),
                    ([2, 29, 1], [8, 31, 3], PLANKS),
                    ([4, 6, 1], [6, 9, 3], CHAR),
                    ([1, 0, 1], [9, 7, 2], STONE),
                    ([2, 7, 1], [8, 8, 2], GRAVEL),
                ],
            );
        }
        Tool::Level | Tool::Trail => {
            make(
                [10, 32, 4],
                &[
                    ([4, 0, 1], [6, 26, 3], LOG),
                    ([3, 16, 0], [7, 19, 4], BARK_PINE),
                    ([3, 19, 0], [7, 24, 4], CHAR),
                    ([0, 21, 1], [10, 29, 3], STONE),
                    ([1, 28, 1], [9, 30, 3], GRAVEL),
                    ([2, 30, 1], [8, 31, 3], SNOW),
                    ([3, 23, 2], [7, 28, 4], GRAVEL),
                    ([4, 21, 3], [6, 27, 4], STONE),
                ],
            );
        }
        Tool::Earth => {
            make(
                [7, 7, 7],
                &[
                    ([2, 0, 2], [5, 3, 6], STONE),
                    ([1, 1, 1], [6, 4, 6], DIRT),
                    ([0, 3, 0], [7, 5, 7], DIRT),
                    ([0, 5, 0], [7, 6, 7], GRASS),
                    ([2, 6, 3], [5, 7, 4], LEAVES_LIME),
                    ([1, 4, 6], [4, 5, 7], MOSS),
                    ([1, 2, 3], [2, 4, 7], SANDSTONE),
                    ([2, 0, 2], [4, 1, 6], STONE),
                ],
            );
            for i in 0..3 {
                let mat = [MOSS, DIRT, STONE][i];
                make([2, 2, 2], &[([0, 0, 0], [2, 2, 2], mat)]);
            }
        }
        Tool::Glow => parts.push(Model::new(&Engine::glowstone_plan(RES / 4))),
        Tool::Lantern => {
            make(
                [8, 13, 8],
                &[
                    ([0, 0, 0], [8, 2, 8], BARK_PINE),
                    ([1, 2, 1], [7, 8, 7], GLOW),
                    ([1, 2, 1], [2, 8, 2], LOG),
                    ([6, 2, 1], [7, 8, 2], LOG),
                    ([1, 2, 6], [2, 8, 7], LOG),
                    ([6, 2, 6], [7, 8, 7], LOG),
                    ([0, 8, 0], [8, 9, 8], BARK_PINE),
                    ([1, 9, 1], [7, 10, 7], LOG),
                    ([2, 10, 3], [3, 13, 5], CHAR),
                    ([5, 10, 3], [6, 13, 5], CHAR),
                    ([2, 12, 3], [6, 13, 5], CHAR),
                ],
            );
        }
        Tool::Skiff => {
            make(
                [70, 4, 9],
                &[
                    ([0, 1, 3], [65, 3, 6], PLANKS),
                    ([0, 0, 3], [8, 4, 6], BARK_PINE),
                    ([17, 0, 2], [21, 4, 7], LOG),
                    ([47, 1, 2], [69, 3, 7], LOG),
                    ([50, 1, 1], [70, 3, 8], BARK_PLANE),
                    ([54, 1, 0], [68, 3, 9], PLANKS),
                    ([66, 1, 0], [68, 3, 9], BARK_PINE),
                ],
            );
            // the two are alike
            parts.push(parts[0].clone());
        }
        _ => {}
    }
    parts
}

impl Engine {
    /// Display voxel landmarks in the trace pass only, in front of the
    /// held-tool entries in the body index. These never affect picking,
    /// support, physics, the world, or checkpoints. Positions are in cells.
    /// Pass an empty slice to clear the landmarks. Those that show the same
    /// model share its bricks; only a model that was not shown before is
    /// uploaded.
    pub fn set_markers(&mut self, markers: &[(&Model, Vec3, Quat)]) {
        let props = &mut self.field.props;
        let shown = markers.iter().map(|&(model, pos, rot)| (model, (pos, rot)));
        let up = props.put(..props.markers, shown, &self.sim.bodies, &mut self.grid);
        props.markers = markers.len();
        self.uploads.extend(up);
    }

    /// Reposition a landmark without uploading its geometry. The caller
    /// animates the pose in render time, independently of the fixed tick.
    pub fn move_marker(&mut self, index: usize, pos: Vec3, rot: Quat) {
        let props = &mut self.field.props;
        if let Some(body) = props.all[..props.markers].get_mut(index) {
            body.pos = pos;
            body.prev_pos = pos;
            body.rot = rot;
            body.prev_rot = rot;
        }
    }

    pub(in crate::engine) fn refresh_props(&mut self) {
        let tool = self.menu.tool;
        let display = if self.paused() || !self.controls.editing || self.held.is_some() {
            None
        } else if self.aboard() {
            Some(Tool::Skiff)
        } else {
            matches!(tool, Tool::Axe | Tool::Level | Tool::Shovel | Tool::Trail | Tool::Lantern | Tool::Glow | Tool::Earth | Tool::Hook | Tool::Rope)
                .then_some(tool)
        };
        let display = display.map(|tool| (tool, self.line_out()));
        let props = &mut self.field.props;
        if props.hand == display {
            return;
        }
        props.hand = display;
        let mut kits = std::mem::take(&mut props.kits);
        if let Some(new) = display.filter(|d| kits.iter().all(|k| k.0 != *d)) {
            kits.push((new, kit(new.0, new.1)));
        }
        let parts = kits.iter().filter(|k| Some(k.0) == display).flat_map(|k| &k.1);
        // (their poses are made up for every frame)
        let up = props.put(props.markers.., parts.map(|model| (model, (Vec3::ZERO, Quat::IDENTITY))), &self.sim.bodies, &mut self.grid);
        props.kits = kits;
        self.uploads.extend(up);
    }

    pub(crate) fn render_poses(&self, alpha: f32) -> Vec<Pose> {
        let props = &self.field.props;
        let on = self.world_between(alpha);
        let mut poses = Vec::with_capacity(self.sim.bodies.len() + props.all.len());
        poses.extend(self.sim.bodies.iter().map(|b| b.render_pose(on)));
        poses.extend(props.all[..props.markers].iter().map(|b| (b.pos, b.rot)));
        let Some((tool, _)) = props.hand else { return poses };
        let cpm = Self::cells_per_metre();
        let time = self.time() + on * DT as f32;
        if tool == Tool::Skiff {
            if let Some(b) = self.vessel() {
                let (origin, rotation) = b.render_pose(on);
                let com = origin + rotation * b.mass.com;
                for side in [-1., 1.] {
                    let (axis, pivot) = self.oar(b, side, time);
                    let rot = axis * Quat::from_rotation_x(side * 0.75);
                    let centre = com + pivot * cpm;
                    poses.push((centre - rot * Vec3::new(0.48, 0.05, 0.11) * cpm, rot));
                }
            }
            return poses;
        }
        // (the hand goes by the player's clock)
        let time = self.since(0, alpha);
        let (f, right, up) = self.camera.basis();
        let eye = self.camera.pos;
        let frame = Quat::from_mat3(&Mat3::from_cols(right, up, -f));
        let walker = self.player.as_ref().map_or(0., |p| (p.vel.with_y(0.).length() / cpm / 4.).min(1.));
        let sway = (time * 10.).sin() * 0.012 * walker + (time * 2.2).sin() * 0.006;
        let elapsed = self.field.swing.map_or(3., |step| self.since(step, alpha));
        let t = (elapsed / 0.35).clamp(0., 1.);
        let swing = (std::f32::consts::PI * t.sqrt()).sin().powi(2);
        let aspect = self.gpu_info.output_size.0 as f32 / self.gpu_info.output_size.1.max(1) as f32;
        let distance = (0.39 / (self.camera.fov_y / 2.).tan()).clamp(0.34, 1.38);
        let sx = 0.39 * aspect.clamp(1., 2.);
        let hand = Vec3::new(0.63 * sx + sway, -0.22 + sway, -distance);
        if matches!(tool, Tool::Hook | Tool::Rope) {
            self.rope_poses(alpha, hand, swing, sway, &mut poses);
            return poses;
        }
        let mut held = |local: Vec3, rot: Quat, pivot: Vec3| {
            let pose = eye + frame * ((local - rot * pivot) * cpm);
            poses.push((pose, (frame * rot).normalize()));
        };
        match tool {
            Tool::Earth => {
                let centre = hand * 1.33 + Vec3::Y * (0.064 + (time * 2.7).sin() * 0.012 + swing * 0.10);
                held(centre, Quat::from_euler(glam::EulerRot::YXZ, time * 0.64, 0.30, 0.09), Vec3::splat(0.0875));
                for i in 0..3 {
                    let phase = time * 1.8 + i as f32 * 2.094;
                    let shift = Vec3::new(phase.cos(), (phase * 1.35).sin() * 0.50, phase.sin()) * (0.16 + swing * 0.05);
                    held(centre + shift, Quat::from_rotation_y(phase), Vec3::splat(0.025));
                }
            }
            Tool::Glow => {
                let radius = (RES / 4) as f32 * 0.1 / RES as f32;
                let center = hand * (radius / 0.025).max(1.) - Vec3::Y * (swing * 0.09);
                held(center, Quat::from_euler(glam::EulerRot::YXZ, 0.4 + sway * 2., 0.2, -0.08), Vec3::new(3.5, 3.5, 3.5) * radius);
            }
            Tool::Lantern => held(hand, Quat::from_rotation_y(0.6 + sway * 3.), Vec3::new(0.1, 0.11, 0.1)),
            _ => {
                let axe = tool == Tool::Axe;
                let base = hand * 1.18 + Vec3::new(0.035, 0.082, -0.16) + Vec3::new(-0.26, 0.07, -0.17) * swing;
                let rot = Quat::from_euler(glam::EulerRot::YXZ, -0.71, -0.22 - swing * 0.96, 0.35 + sway - swing * 0.65);
                let pivot = if axe { Vec3::new(0.23, 0.57, 0.06) } else { Vec3::new(0.125, 0.56, 0.05) };
                held(base, rot, pivot);
            }
        }
        poses
    }

    pub(super) fn paddle_splashes(&mut self) {
        let cpm = Self::cells_per_metre();
        let time = self.time();
        let mut heard = false;
        for side in [-1., 1.] {
            let Some(b) = self.vessel() else { return };
            let (axis, pivot) = self.oar(b, side, time);
            let blade = axis * Vec3::X;
            if blade.y > -0.22 {
                continue;
            }
            let end = b.com_world() + (pivot + blade * 1.08) * cpm;
            let mut p = end.floor().as_ivec3();
            if self.site_material(p) != ids::WATER {
                continue;
            }
            for _ in 0..5 * RES {
                if self.site_material(p) != ids::WATER {
                    break;
                }
                p.y += 1;
            }
            if self.site_material(p) != AIR {
                continue;
            }
            let at = end.with_y(p.y as f32 + 0.5);
            let (prev, _) = self.oar(b, side, time - 0.05);
            let dir = (blade - prev * Vec3::X).with_y(0.).normalize_or_zero();
            self.effects.paddle(at, dir);
            if !heard && (prev * Vec3::X).y > -0.22 {
                self.builtin_sound(Sound::Swim, Some(at), 0.46);
                heard = true;
            }
        }
    }

    fn oar(&self, b: &VoxelBody, side: f32, time: f32) -> (Quat, Vec3) {
        let up = b.rot * Vec3::Y;
        let bow = b.bow();
        let out = bow.cross(up).normalize_or_zero() * side;
        let pad = self.input.stick_move;
        let back = self.action_held(action::BACK) || pad.y < -0.1;
        let forward = self.action_held(action::FORWARD) || pad.y > 0.1;
        let steer = f32::from(u8::from(self.action_held(action::RIGHT))) - f32::from(u8::from(self.action_held(action::LEFT))) + pad.x;
        let row = if forward {
            1.
        } else if back {
            -1.
        } else {
            0.
        };
        let drive = (row - side * steer).clamp(-1., 1.);
        let phase = time * std::f32::consts::TAU * 60. / 43.;
        let sweep = phase.sin() * 0.48 * drive;
        let dip = 0.16 - drive.abs() * (phase.cos() * 0.19 - 0.01);
        let axis = (out * sweep.cos() + bow * sweep.sin() - up * dip).normalize();
        let z = axis.cross(up).normalize();
        let rotation = Quat::from_mat3(&Mat3::from_cols(axis, z.cross(axis), z));
        let width = (b.dims.x.min(b.dims.z) as f32 / Self::cells_per_metre() * 0.5).clamp(0.22, 2.4);
        (rotation, out * width + up * 0.335 + bow * 0.045)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model shown many times over is uploaded once, and comes and goes
    /// without another upload of the ones that stay.
    #[test]
    fn a_model_is_sent_once_however_often_it_is_shown() {
        let model = |m: MaterialId| {
            let mut p = Prefab::new(IVec3::new(20, 12, 9));
            p.fill_box(IVec3::ZERO, p.size, m);
            p.fill_box(IVec3::new(3, 2, 1), IVec3::new(9, 9, 9), ids::STONE);
            Model::new(&p)
        };
        let (a, b) = (model(ids::PLANKS), model(ids::LOG));
        let world = World::with_chunks(IVec3::ONE);
        let mut grid = GpuGrid::from_world(&world, IVec3::ZERO, IVec3::splat(4));
        let mut props = Props::default();
        let at = |i: usize| (Vec3::new(40.0 * i as f32, 0.0, 0.0), Quat::IDENTITY);
        let words = |up: Option<Upload>| up.map_or(0, |up| up.pool_ranges.iter().map(|r| r.1).sum::<u32>());
        let one = words(props.put(.., [(&a, at(0))].into_iter(), &[], &mut grid));
        assert!(one > 0);
        let many = |n: usize| (1..n).map(|i| (&a, at(i)));
        assert_eq!(words(props.put(1.., many(50), &[], &mut grid)), 0, "the same bricks again");
        assert_eq!(props.all.len(), 50);
        let other = words(props.put(1..2, [(&b, at(1))].into_iter(), &[], &mut grid));
        assert!(other > 0 && other <= 2 * one, "{other} words for another one");
        assert_eq!(words(props.put(2.., many(3), &[], &mut grid)), 0);
        assert!(grid.holds_body(a.body().id) && grid.holds_body(b.body().id));
        // each stands where it was put
        let places: Vec<Vec3> = props.all.iter().map(|m| m.pos).collect();
        assert_eq!(places, [0, 1, 1, 2].map(|i| at(i).0));
    }
}
