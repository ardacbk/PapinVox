//! The player's own clock, a step for every tick that comes due, whether
//! the world is there with it or late: how the walker and the flier get
//! about in a step, what the hands do, and where the eye is between two.

use super::*;

/// What the last step left for the next one and for the frames.
pub(super) struct Stride {
    /// Steps taken ahead of the world, which is that many ticks late.
    ahead: u32,
    /// Steps taken since the start.
    steps: u64,
    /// The tick of the world a held button last did something in.
    worked: Option<u64>,
    /// A press that came a little before the axe was ready, and up to when
    /// it counts.
    hasty: Option<(bool, u64)>,
    /// The way of the eye in the last step.
    glide: Option<Glide>,
    /// How much of it the frame at hand shows (1: all).
    between: f32,
    /// And how far it shows the moving bodies on their way from the last
    /// tick but one to the last, if a clock tells.
    world: Option<f32>,
    /// The current the walker stood in, and where it was going.
    current: Vec3,
    wish: Vec3,
    /// How far it went since the foot was last heard, cells.
    paced: f32,
}

struct Glide {
    from: Vec3,
    to: Vec3,
    /// Where between the two the frame saw it.
    seen: Option<Vec3>,
}

impl Default for Stride {
    fn default() -> Self {
        Self { ahead: 0, steps: 0, worked: None, hasty: None, glide: None, between: 1.0, world: None, current: Vec3::ZERO, wish: Vec3::ZERO, paced: 0.0 }
    }
}

/// So many ticks too early a press still counts.
const HASTY: u64 = 10;

impl Engine {
    /// Has the tool in hand come back from its last stroke?
    pub(super) fn hands_ready(&self) -> bool {
        let (tool, at) = self.ready;
        tool != self.menu.tool || self.clock() >= at
    }

    /// The hands were not ready for this press.
    pub(super) fn too_soon(&mut self, heavy: bool) {
        self.stride.hasty = Some((heavy, self.clock() + HASTY));
    }

    /// Ticks of the player's own clock since the start: 60 a second, also
    /// while the world is late or slower than that. What the player does
    /// goes by it, the pace of a tool and the pose of the hand.
    pub fn clock(&self) -> u64 {
        self.stride.steps
    }

    /// Seconds since `step` of the player's clock, `alpha` past the last one.
    pub(super) fn since(&self, step: u64, alpha: f32) -> f32 {
        (self.stride.steps.saturating_sub(step) as f32 + alpha) * DT as f32
    }

    /// What the hands do in the step that belongs to a tick, unless it was
    /// taken already while the world was late.
    pub(super) fn work_on(&mut self) {
        if self.stride.ahead == 0 {
            self.hands();
        }
    }

    /// One step of the hands: the strokes a held button repeats, at the
    /// pace of the tool. Each finds the land as the one before left it, so
    /// there is one a tick of the world at most. Only the axe waits for
    /// nothing: whoever swings it hears and feels its beat.
    fn hands(&mut self) {
        self.catch_hook();
        if let Some((heavy, until)) = self.stride.hasty.filter(|_| self.hands_ready()) {
            self.stride.hasty = None;
            if self.clock() <= until && self.menu.tool == Tool::Axe {
                self.swing_axe(heavy);
            }
        }
        let repeats = |e: &Self| match e.menu.tool {
            Tool::Modules => e.builder.as_ref().is_some_and(|b| b.repeat(e, e.action_held(action::DIG))),
            tool => tool.repeats(),
        };
        let free = self.controls.editing && self.input.captured && self.held.is_none() && !self.throw_click && !self.aboard();
        let tick = self.sim.next_tick();
        let due = self.hands_ready() && (self.menu.tool == Tool::Axe || self.stride.worked != Some(tick));
        if !(free && due && repeats(self)) {
            return;
        }
        let Some(dig) = [(action::DIG, true), (action::BUILD, false)].into_iter().find_map(|(a, dig)| self.action_held(a).then_some(dig)) else { return };
        self.stride.worked = Some(tick);
        // (they look for their place in the mirror)
        self.sync_grid();
        self.apply_equipped(dig);
    }

    /// The step of the walker that belongs to a tick, unless it was taken
    /// already.
    pub(super) fn walk_on(&mut self) {
        let taken = self.stride.ahead > 0;
        self.stride.ahead = self.stride.ahead.saturating_sub(1);
        if self.controls.movement && !self.aboard() {
            if !taken {
                self.movement(false);
            }
            self.lean();
        }
        self.stride.steps += u64::from(!taken);
    }

    /// Which way the keys and the stick point over the ground (a unit vector
    /// or zero), and how far: a stick pushed half way walks half as fast.
    fn heading(&self) -> (Vec3, f32) {
        let (f, right, _) = self.camera.basis();
        let ahead = Vec3::new(f.x, 0.0, f.z).normalize_or_zero();
        let axis = |plus, minus| f32::from(self.action_held(plus)) - f32::from(self.action_held(minus));
        let keys = Vec2::new(axis(action::RIGHT, action::LEFT), axis(action::FORWARD, action::BACK));
        let stick = self.input.stick_move;
        let amount = if keys != Vec2::ZERO { 1.0 } else { stick.length().min(1.0) };
        let v = keys + stick;
        ((ahead * v.y + right * v.x).with_y(0.0).normalize_or_zero(), amount)
    }

    /// One step of the walker or the flier. `ahead`: the world is late, and
    /// is not waited for.
    fn movement(&mut self, ahead: bool) {
        let from = self.camera.pos;
        match self.player.take() {
            Some(mut pl) => {
                self.walk(&mut pl, DT as f32, ahead);
                self.player = Some(pl);
            }
            None => self.fly_on(DT as f32),
        }
        self.stride.glide = Some(Glide { from, to: self.camera.pos, seen: None });
    }

    /// The world is `late` ticks behind the clock, and `given_up` more will
    /// never run: the player keeps to the clock.
    pub(crate) fn walk_ahead(&mut self, late: u32, given_up: u32) {
        let steps = given_up.min(12) + late.saturating_sub(self.stride.ahead);
        self.stride.ahead = late;
        for _ in 0..steps {
            self.hands();
            if self.controls.movement && !self.aboard() {
                self.movement(true);
            }
            self.stride.steps += 1;
        }
    }

    pub(super) fn eye_between_steps(&self) -> f32 {
        self.stride.between
    }

    /// How far a frame that comes `alpha` past the last tick due shows the
    /// moving bodies on their way.
    pub(super) fn world_between(&self, alpha: f32) -> f32 {
        self.stride.world.unwrap_or(alpha)
    }

    /// The moving bodies are seen `on` of their way (None: as the frames'
    /// clock tells).
    pub(crate) fn show_world(&mut self, on: Option<f32>) {
        self.stride.world = on;
    }

    /// The eye goes `alpha` of its way from the last step to the one before
    /// it, where the moving bodies are drawn too: the steps come at their
    /// own rate, not at that of the frames.
    pub(crate) fn eye_between(&mut self, alpha: f32) {
        self.stride.between = alpha;
        // (it may have been taken elsewhere since)
        if let Some(g) = self.stride.glide.as_mut().filter(|g| g.to == self.camera.pos) {
            self.camera.pos = g.from.lerp(g.to, alpha);
            g.seen = Some(self.camera.pos);
        }
    }

    /// Back to where the last step took it.
    pub(crate) fn eye_at_tick(&mut self) {
        self.stride.between = 1.0;
        if let Some(g) = self.stride.glide.as_mut().filter(|g| g.seen == Some(self.camera.pos)) {
            self.camera.pos = g.to;
        }
    }

    fn fly_on(&mut self, dt: f32) {
        let (mut v, mut amount) = self.heading();
        for (key, way) in [(action::JUMP, Vec3::Y), (action::CROUCH, Vec3::NEG_Y)] {
            if self.action_held(key) {
                v += way;
                amount = 1.0;
            }
        }
        let speed = if self.action_held(action::RUN) { self.controls.fly_fast_speed } else { self.controls.fly_speed };
        self.camera.pos += v.normalize_or_zero() * amount * speed * Self::cells_per_metre() * dt;
    }

    fn walk(&mut self, pl: &mut Player, dt: f32, ahead: bool) {
        let cpm = Self::cells_per_metre();
        let [run, crouch, jump] = [action::RUN, action::CROUCH, action::JUMP].map(|a| self.action_held(a));
        let (heading, amount) = self.heading();
        let lift = self.climbing_velocity(pl);
        if !ahead || self.sim.water_ready() {
            self.stride.current = self.sim.current_on(pl);
        }
        let ground = self.walking_world.around(&self.sim.world, &self.origin, pl.pos);
        self.sim.player_crouch_in(ground, pl, crouch);
        let c = &self.controls;
        let speed = if pl.swimming {
            c.swim_speed / papinvox_core::player::SWIM_PACE
        } else if pl.crouching {
            c.walk_speed * 0.45
        } else if run {
            c.walk_speed * c.run_factor
        } else {
            c.walk_speed
        };
        let mut wish = heading * amount * speed * cpm;
        if run && !pl.crouching && pl.on_ground && !pl.swimming && wish != Vec3::ZERO && c.run_factor > 1.0 {
            self.effort.run_s += dt;
        }
        if let Some(pull) = lift {
            wish = (pull.with_y(0.0) + wish * 0.42).clamp_length_max(11.0 * cpm);
            pl.vel.y = pull.y;
        }
        wish += self.buffeted(pl, dt);
        let ground = self.walking_world.around(&self.sim.world, &self.origin, pl.pos);
        let before = pl.clone();
        self.sim.player_step_in(ground, pl, self.stride.current, wish, jump, dt);
        let under = ground.material((pl.pos - Vec3::Y * 0.5).floor().as_ivec3());
        self.footsteps(&before, pl, run, under);
        self.stride.wish = wish;
        // the eye follows steps and crouching smoothly, never more than 30 cm behind
        let eye = pl.eye();
        let lag = 0.3 * cpm;
        let y = if pl.on_ground { self.camera.pos.y + (eye.y - self.camera.pos.y) * (dt * 14.0).min(1.0) } else { eye.y };
        self.camera.pos = eye.with_y(y.clamp(eye.y - lag, eye.y + lag));
    }

    /// Leaning on a loose piece pushes it (not the one in hand).
    fn lean(&mut self) {
        let Some(pl) = &self.player else { return };
        let held = self.held.map(|h| h.0);
        match self.sim.push_contact(pl, self.stride.wish) {
            Some(Command::Push { body, .. }) if Some(body) == held => {}
            Some(push) => self.sim.submit(push),
            None => {}
        }
    }

    /// Steps, jumps, landings and getting into water, heard at the feet.
    /// `under`: what the player stands on.
    fn footsteps(&mut self, before: &Player, pl: &Player, run: bool, under: MaterialId) {
        let cpm = Self::cells_per_metre();
        // m/s downward as the tick began
        let fall = -before.vel.y / cpm;
        let mut hear = |sound, volume| self.builtin_sound(sound, Some(pl.pos), volume);
        if pl.swimming && !before.swimming {
            hear(Sound::Splash { strength: (fall / 8.0).clamp(0.2, 1.0) }, 0.7);
        }
        if pl.on_ground && !before.on_ground && fall > 3.0 {
            let strength = ((fall - 3.0) / 7.0).clamp(0.0, 1.0);
            hear(Sound::Land { strength }, 0.5 + 0.5 * strength);
            self.stride.paced = 0.0;
        } else if before.on_ground && !pl.on_ground && pl.vel.y > 0.0 {
            hear(Sound::Jump, 0.5);
            self.effort.jumps += 1;
        } else if pl.climbing() && !before.climbing() {
            // the hands on the edge
            hear(Sound::Step { hardness: 0.5 }, 0.6);
            self.effort.jumps += 1;
        }
        if !pl.swimming && !pl.on_ground {
            return;
        }
        let pace = match () {
            _ if pl.swimming => SWIM_STROKE_M,
            _ if pl.crouching => STRIDE_M * 0.7,
            _ if run => STRIDE_M * 1.3,
            _ => STRIDE_M,
        };
        self.stride.paced += (pl.pos - before.pos).with_y(0.0).length();
        if self.stride.paced > pace * cpm {
            self.stride.paced = 0.0;
            if pl.swimming {
                self.builtin_sound(Sound::Swim, Some(pl.pos), 0.5);
            } else {
                self.builtin_sound(Sound::Step { hardness: hardness(under) }, Some(pl.pos), if pl.crouching { 0.25 } else { 0.5 });
            }
        }
    }
}
