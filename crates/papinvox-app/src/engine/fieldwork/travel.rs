use super::*;

impl Engine {
    pub(super) fn grapple(&mut self, left: bool) {
        self.cancel_hook();
        if !left {
            return;
        }
        let reach = self.controls.reach_m.max(26.0);
        let Some(h) = self.pick(reach).filter(|h| self.pick_body(reach).is_none_or(|(_, t, _)| h.t <= t)) else {
            self.status = "Aim at a ledge within 26 m".into();
            return;
        };
        if self.player.is_none() {
            self.toggle_flight();
        }
        self.field.hook = Some(h.cell);
        self.field.swing = Some(self.sim.tick);
        self.builtin_sound(Sound::Throw, None, 0.7);
        self.builtin_sound(Sound::Pick, Some(h.cell.as_vec3()), 0.7);
    }

    pub(in crate::engine) fn cancel_hook(&mut self) {
        self.field.hook = None;
    }

    /// The controller still sweeps the player against terrain and bodies.
    /// Aim above the latch so the last part of the pull clears the lip.
    pub(in crate::engine) fn climbing_velocity(&mut self) -> Option<Vec3> {
        let hook = self.field.hook?;
        let cpm = Self::cells_per_metre();
        let p = self.player.as_ref()?;
        let delta = hook.as_vec3() + Vec3::splat(0.5) + Vec3::Y * 0.28 * cpm - p.pos;
        let d = delta.length() / cpm;
        let elapsed = self.sim.tick.saturating_sub(self.field.swing.unwrap_or(0));
        let lost = self.sim.world.is_loaded(hook) && self.sim.world.material(hook) == AIR;
        if !(0.54..=30.0).contains(&d) || elapsed > 240 || lost || self.action_held(action::JUMP) {
            self.cancel_hook();
            return None;
        }
        let speed = (d * 5.6).clamp(2.0, 10.0);
        Some(delta.normalize_or_zero() * (speed * cpm))
    }

    pub(super) fn tether(&mut self, left: bool) {
        if !left {
            if self.field.rope.take().is_some() {
                self.builtin_sound(Sound::Pick, None, 0.48);
            }
            return;
        }
        let Some((i, _)) = self.cut_target() else {
            self.status = "Aim at a loose log, boat or block".into();
            return;
        };
        let b = &self.sim.bodies[i];
        let d = (b.com_world() - self.camera.pos).length() / Self::cells_per_metre();
        self.field.rope = Some((b.id, (d - 0.5).clamp(0.9, 18.0)));
        self.builtin_sound(Sound::Throw, None, 0.5);
    }

    pub(super) fn tension(&mut self) {
        let Some((body, length_m)) = self.field.rope else { return };
        let cpm = Self::cells_per_metre();
        let hand = self.camera.pos - Vec3::Y * 0.52 * cpm;
        if self.held.is_some() || !self.sim.bodies.iter().any(|b| b.id == body && b.com_world().distance(hand) < 26.0 * cpm) {
            self.field.rope = None;
            self.status = "Line released".into();
        } else if self.input.captured {
            self.sim.submit(Command::Tow { body, hand, length_m });
        }
    }

    /// A personal return point. Recheck the destination every trip, since
    /// it may now contain a wall, a fallen tree or the player's own build.
    pub(super) fn waystone(&mut self, left: bool) {
        if left {
            self.field.waypoint = Some(self.camera.clone());
            self.status = "Return point set".into();
            self.builtin_sound(Sound::Tone { hz: 659.25, seconds: 0.27 }, None, 0.3);
            return;
        }
        let Some(dest) = self.field.waypoint.as_ref() else {
            self.status = "Set a return point first".into();
            return;
        };
        let pl = Player::new(dest.pos - Vec3::Y * eye_height());
        let world = self.walking_world.around(&self.sim.world, &self.origin, pl.pos);
        let (min, max) = pl.body_box();
        let occupied = self.sim.bodies.iter().any(|b| {
            let (lo, hi) = b.world_aabb();
            lo.cmplt(max).all() && hi.cmpgt(min).all()
        });
        if occupied || pl.collides_at(world, pl.pos) {
            self.status = "The return point is blocked".into();
            return;
        }
        self.camera.pos = dest.pos;
        self.camera.yaw = dest.yaw;
        self.camera.pitch = dest.pitch;
        if self.player.is_some() {
            self.player = Some(pl);
        }
        self.status = "Back at the waystone".into();
        self.builtin_sound(Sound::Tone { hz: 440.0, seconds: 0.42 }, None, 0.3);
    }
}
