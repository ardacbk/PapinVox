//! The seat follows a real voxel body. The oars drive the wet hull and the
//! camera can orbit it without steering or teleporting the body.
use super::*;
use std::f32::consts::{FRAC_PI_2, TAU};

pub(super) struct Seat {
    id: u64,
    heading: f32,
    pub(super) distance_m: f32,
    pub(super) walking: bool,
}

impl Engine {
    /// Shallow skiff with a tapered bow, contrasting gunwales and two seats.
    /// Dimensions here and in the plans drawer are in decimetres.
    pub fn skiff_plan(r: i32) -> Prefab {
        let mut p = Prefab::new(IVec3::new(26, 6, 14) * r);
        let mut fill = |a: [i32; 3], b: [i32; 3], m| p.fill_box(IVec3::from(a) * r, IVec3::from(b) * r, m);
        for x in 0..26 {
            let inset = ((x - 18) / 2).max(0);
            fill([x, 0, inset], [x + 1, 2, 14 - inset], ids::PLANKS);
            for z in [inset, 13 - inset] {
                fill([x, 2, z], [x + 1, 5, z + 1], ids::LOG);
                fill([x, 5, z], [x + 1, 6, z + 1], ids::BARK_PINE);
            }
        }
        fill([0, 2, 1], [1, 6, 13], ids::PLANKS);
        fill([25, 2, 4], [26, 6, 10], ids::PLANKS);
        for x in [5, 15] {
            fill([x, 4, 1], [x + 3, 5, 13], ids::PLANKS);
            for z in [0, 13] {
                fill([x + 1, 3, z], [x + 2, 6, z + 1], ids::BARK_BIRCH);
            }
        }
        p
    }

    /// Whether a body has the controls.
    pub fn aboard(&self) -> bool {
        self.field.seat.is_some()
    }

    /// The body currently being steered.
    pub fn vessel(&self) -> Option<&VoxelBody> {
        let id = self.field.seat.as_ref()?.id;
        self.sim.bodies.iter().find(|b| b.id == id)
    }

    // Do not start a second craft inside an existing one. A body closer
    // than the water surface takes precedence even if the lakebed is visible.
    pub(in crate::engine) fn water_site(&self) -> Option<(IVec3, IVec3, i32)> {
        let o = self.camera.pos;
        let d = self.camera.forward();
        let range = self.controls.reach_m;
        let ray = |w: &World| papinvox_core::raycast::pick_liquid(w, o, d, range * Self::cells_per_metre());
        let h = ray(&self.sim.world)
            .into_iter()
            .chain(self.near.as_ref().and_then(|n| ray(&n.world)).filter(|h| !self.sim.world.is_loaded(h.cell)))
            .min_by(|a, b| a.t.total_cmp(&b.t))?;
        if h.material != ids::WATER || self.pick_body(range).is_some_and(|(_, t, _)| t < h.t) {
            return None;
        }
        let turns = (self.field.turns - (self.camera.yaw / FRAC_PI_2).round() as i32).rem_euclid(4);
        let size = if turns % 2 == 0 { IVec3::new(26, 6, 14) } else { IVec3::new(14, 6, 26) } * res();
        let mut at = h.cell;
        // On a sloping stream a side may be picked a little below its lip.
        for _ in 0..10 * res() {
            if self.site_material(at + IVec3::Y) != ids::WATER {
                break;
            }
            at.y += 1;
        }
        if self.site_material(at - IVec3::Y * (3 * res())) != ids::WATER {
            return None;
        }
        at += IVec3::new(-size.x / 2, 1 + res(), -size.z / 2);
        Some((at, size, turns))
    }

    pub(super) fn skiff(&mut self, left: bool) {
        if let Some((i, _)) = self.cut_target() {
            let b = &self.sim.bodies[i];
            let immersed = self.sim.water_forces.get(i).is_some_and(|f| f.fraction > 0.02);
            if b.dims.x.max(b.dims.z) >= 8 * res() && b.dims.x.min(b.dims.z) >= 3 * res() && (b.rot * Vec3::Y).y > 0.5 && immersed {
                self.board(b.id);
                return;
            }
            if !left {
                self.status = "Find a floating deck".into();
                return;
            }
        }
        if !left {
            self.status = "Aim at a boat to board it".into();
            return;
        }
        let Some((at, _, turns)) = self.water_site() else {
            self.status = "Find clear water at least 40 cm deep".into();
            return;
        };
        let prefab = Arc::new(Self::skiff_plan(res()).rotated_y(turns));
        if self.stamp_blocked(&prefab, at) || !self.clear_site(&prefab, at, true) {
            self.status = "Move the skiff clear of the bank".into();
            return;
        }
        if !self.supplied(&Self::need_of(&[(at, prefab.clone())])) {
            return;
        }
        let op_id = self.next_op();
        self.field.launched = Some(op_id);
        self.sim.submit(Command::Launch { op_id, at, prefab });
    }

    pub(super) fn board(&mut self, id: u64) {
        let Some(b) = self.sim.bodies.iter().find(|b| b.id == id) else { return };
        let dir = b.bow();
        let heading = dir.z.atan2(dir.x);
        self.field.seat = Some(Seat { id, heading, distance_m: 3.8, walking: self.player.take().is_some() });
        self.camera.yaw = heading;
        self.camera.pitch = -0.34;
        self.held = None;
        self.field.rope = None;
        self.ride_camera();
        self.builtin_sound(Sound::Pick, None, 0.65);
    }

    pub(super) fn zoom_ride(&mut self, wheel: f32) {
        if let Some(seat) = &mut self.field.seat {
            seat.distance_m = (seat.distance_m - wheel * 0.44).clamp(0.0, 6.5);
        }
    }

    pub(super) fn steer(&mut self) {
        let Some(seat) = &self.field.seat else { return };
        if !self.controls.movement || !self.input.captured {
            return;
        }
        let amount = |a, b, stick: f32| {
            let v = i32::from(self.action_held(a)) - i32::from(self.action_held(b));
            ((v as f32 + stick).clamp(-1.0, 1.0) * 100.0).round() as i8
        };
        let throttle = amount(action::FORWARD, action::BACK, self.input.stick_move.y);
        let turn = amount(action::RIGHT, action::LEFT, self.input.stick_move.x);
        let brake = self.action_held(action::JUMP) || self.action_held(action::DIG);
        self.sim.submit(Command::Row { body: seat.id, throttle, turn, brake });
        if (throttle != 0 || turn != 0) && !brake && self.sim.tick.is_multiple_of(3) {
            self.paddle_splashes();
        }
    }

    pub(super) fn follow_skiff(&mut self) {
        if let Some(op) = self.field.launched.take() {
            if let Some(&(_, id)) = self.sim.launched.iter().find(|&&(p, _)| p == op) {
                if self.menu.tool == Tool::Skiff {
                    self.board(id);
                }
            } else {
                self.status = "No room to launch here".into();
            }
        }
        let Some(seat) = &mut self.field.seat else { return };
        let Some(b) = self.sim.bodies.iter().find(|b| b.id == seat.id) else {
            self.end_ride();
            return;
        };
        if (b.rot * Vec3::Y).y < 0.25 {
            self.end_ride();
            self.status = "Capsized".into();
            return;
        }
        let bow = b.bow();
        let heading = bow.z.atan2(bow.x);
        let delta = heading - seat.heading;
        self.camera.yaw += delta.sin().atan2(delta.cos());
        seat.heading = heading;
        self.ride_camera();
    }

    pub(in crate::engine) fn ride_camera(&mut self) {
        let Some(seat) = self.field.seat.as_ref() else { return };
        let cpm = Self::cells_per_metre();
        let Some(b) = self.vessel() else { return };
        let centre = b.com_world();
        let origin = centre + Vec3::Y * cpm * (1.16 - 0.59 * (seat.distance_m * 0.7).min(1.0));
        self.camera.pitch = self.camera.pitch.clamp(-1.18, 0.095);
        let back = -self.camera.forward();
        let span = seat.distance_m * cpm;
        let mut free = span;
        if span > 0.0 {
            for grid in std::iter::once(&self.grid).chain(self.near.iter().map(|l| &l.grid)) {
                if let Some(h) = grid.raycast(origin, back, 4096).hit() {
                    free = free.min((h.t - 0.16 * cpm).max(0.0));
                }
            }
        }
        self.camera.pos = origin + back * free;
    }

    /// Look for a clear footing on the two banks, then a place to swim.
    /// Leave the hull in the world so another trip can start from there.
    pub(in crate::engine) fn end_ride(&mut self) {
        let Some(seat) = self.field.seat.take() else { return };
        let cpm = Self::cells_per_metre();
        let body = self.sim.bodies.iter().find(|b| b.id == seat.id);
        let centre = body.map_or(self.camera.pos - Vec3::Y * eye_height(), VoxelBody::com_world);
        let dir = body.map_or(self.camera.yaw, |_| seat.heading) + FRAC_PI_2;
        let mut landing = None;
        let mut swim = None;
        if body.is_some() {
            'outer: for reach in [1.20, 1.65, 2.1, 2.6] {
                for j in 0..12 {
                    let angle = dir + (j / 2) as f32 * TAU / 12.0 + (j % 2) as f32 * std::f32::consts::PI;
                    let edge = centre + Vec3::new(angle.cos(), 0.0, angle.sin()) * cpm * reach;
                    for dy in (-6 * res()..=9 * res()).rev() {
                        let p = edge.floor().as_ivec3() + IVec3::Y * dy;
                        let mat = self.site_material(p);
                        if mat == AIR {
                            continue;
                        }
                        let point = Vec3::new(edge.x, p.y as f32 + 1.01, edge.z);
                        let pl = Player::new(point);
                        let (min, max) = pl.body_box();
                        if pl.collides_at(&self.sim.world, point)
                            || self.sim.bodies.iter().any(|b| {
                                let (lo, hi) = b.world_aabb();
                                min.cmplt(hi).all() && max.cmpgt(lo).all()
                            })
                        {
                            break;
                        }
                        if mat == ids::WATER {
                            swim.get_or_insert(point);
                        } else {
                            landing = Some(point);
                            break 'outer;
                        }
                        break;
                    }
                }
            }
        }
        let point = landing.or(swim).unwrap_or_else(|| {
            let y = body.map_or(centre.y, |b| b.world_aabb().1.y);
            centre.with_y(y + 1.0)
        });
        let pl = Player::new(point);
        self.camera.pos = pl.eye();
        self.player = seat.walking.then_some(pl);
    }
}
