//! An optional two-lap challenge on the water that is actually here.
//! All course coordinates are horizontal metres. The timer uses game ticks.
use super::*;
use glam::{IVec2, Quat};
use papinvox_app::{audio::Sound, Tool};

const SIDE: i32 = 37;
const MID: i32 = SIDE / 2;
const COUNT: usize = (SIDE * SIDE) as usize;
const LAPS: usize = 2;
const TARGETS: usize = LAPS * 3;
const REACH: f32 = 1.42;
const SPACING: f32 = 0.5;

struct Pool {
    centre: Vec2,
    level: f32,
    water: [bool; COUNT],
    clear: [bool; COUNT],
}

fn index(p: IVec2) -> usize {
    (p.x + MID + SIDE * (p.y + MID)) as usize
}

impl Pool {
    fn survey(e: &Engine) -> Option<Self> {
        let m = Engine::cells_per_metre();
        let r = e.origin.res;
        let body = e.vessel()?;
        let origin = body.com_world().floor().as_ivec3();
        let mut at = (-7..=5).rev().map(|i| origin + IVec3::Y * i * r).find(|&p| e.site_material(p) == ids::WATER)?;
        while at.y <= origin.y + 5 * r && e.site_material(at) == ids::WATER {
            at.y += 1;
        }
        if at.y > origin.y + 5 * r {
            return None;
        }
        let level = at.y as f32 / m;
        let centre = (body.com_world().xz() / (m * SPACING)).round() * SPACING;
        let wet = |pos: Vec2| {
            let p = IVec3::new((pos.x * m).floor() as i32, at.y, (pos.y * m).floor() as i32);
            // The hull needs draft and the oars need headroom. A pier, a
            // wall or a drained channel must change the course immediately.
            e.site_material(p - IVec3::Y * (2 * r + 1)) == ids::WATER
                && [0, r, 2 * r, 4 * r, 6 * r].into_iter().all(|h| {
                    let mat = e.site_material(p + IVec3::Y * h);
                    matches!(mat, AIR | ids::WATER | ids::REED | ids::CATTAIL)
                })
        };
        let mut pool = Self { centre, level, water: [false; COUNT], clear: [false; COUNT] };
        for z in -MID..=MID {
            for x in -MID..=MID {
                let p = IVec2::new(x, z);
                pool.water[index(p)] = wet(pool.point(p));
            }
        }
        pool.clearance();
        Some(pool)
    }

    fn clearance(&mut self) {
        for z in 2 - MID..=MID - 2 {
            for x in 2 - MID..=MID - 2 {
                let p = IVec2::new(x, z);
                self.clear[index(p)] =
                    self.water[index(p)] && (-2..=2).all(|dz| (-2..=2).all(|dx| dx * dx + dz * dz > 4 || self.water[index(p + IVec2::new(dx, dz))]));
            }
        }
    }

    fn point(&self, p: IVec2) -> Vec2 {
        self.centre + p.as_vec2() * SPACING
    }

    fn passage(&self, a: IVec2, b: IVec2) -> bool {
        let slices = (a - b).abs().max_element().max(1) * 2;
        (0..=slices).all(|s| self.clear[index(a.as_vec2().lerp(b.as_vec2(), s as f32 / slices as f32).round().as_ivec2())])
    }

    // The longest clear sight lines nearby are candidates for the two
    // outside marks. Prefer a broad triangle, with the first turn ahead.
    fn course(&self, bow: Vec2) -> Option<[IVec2; 3]> {
        let start = (-2..=2)
            .flat_map(|z| (-2..=2).map(move |x| IVec2::new(x, z)))
            .filter(|p| p.length_squared() <= 5 && self.clear[index(*p)])
            .min_by_key(|p| p.length_squared())?;
        let mut candidates = vec![];
        for i in 0..32 {
            let theta = std::f32::consts::TAU * i as f32 / 32.;
            let dir = Vec2::new(theta.cos(), theta.sin());
            let p = (6..=14).rev().map(|s| start + (dir * s as f32).round().as_ivec2()).find(|&p| self.passage(start, p));
            if let Some(p) = p {
                candidates.push(p);
            }
        }
        let mut best = None;
        let mut score = f32::NEG_INFINITY;
        for &a in &candidates {
            for &b in &candidates {
                let line = (a - b).length_squared();
                if !(36..=400).contains(&line) {
                    continue;
                }
                let x = (a - start).as_vec2();
                let y = (b - start).as_vec2();
                let area = x.perp_dot(y).abs();
                if area < 20. {
                    continue;
                }
                let value = area + 16. * x.normalize().dot(bow) + 0.4 * (x.length() + y.length());
                if value > score && self.passage(a, b) {
                    score = value;
                    best = Some([a, b, start]);
                }
            }
        }
        best
    }
}

struct Course {
    marks: [Vec2; 3],
    pool: Pool,
    key: String,
    best: Option<u64>,
}

impl Course {
    fn chart(e: &Engine) -> Option<Self> {
        let pool = Pool::survey(e)?;
        let direction = e.vessel()?.bow().xz().normalize_or_zero();
        let marks = pool.course(direction)?.map(|p| pool.point(p));
        let mut key = format!("game.river.{}.{}.{}", e.origin.scene.id(), e.origin.seed, (pool.level * 10.).round() as i32);
        for p in marks {
            key.push_str(&format!(".{}.{}", (p.x / SPACING).round() as i32, (p.y / SPACING).round() as i32));
        }
        let best = e.setting(&key).and_then(|s| s.parse().ok());
        Some(Self { marks, pool, key, best })
    }

    fn ready(&self, e: &Engine) -> bool {
        let m = Engine::cells_per_metre();
        e.vessel().is_some_and(|b| {
            let centre = b.com_world() / m;
            centre.xz().distance(self.marks[2]) <= REACH && (centre.y - self.pool.level).abs() < 0.8
        })
    }

    fn marker(&self, i: usize, t: f32) -> (Vec3, Quat) {
        let p = self.marks[i % 3];
        let wave = (t * 2.7).sin() * 0.038;
        let turn = (self.marks[(i + 2) % 3] - p).normalize();
        let rot = Quat::from_rotation_y(turn.x.atan2(turn.y)) * Quat::from_rotation_z((t * 1.9).sin() * 0.055);
        let pivot = Vec3::new(p.x, self.pool.level + wave, p.y);
        ((pivot - rot * Vec3::new(0.35, 0.11, 0.35)) * Engine::cells_per_metre(), rot)
    }

    fn distance(&self) -> f32 {
        (0..3).map(|i| self.marks[i].distance(self.marks[(i + 1) % 3])).sum::<f32>() * LAPS as f32
    }
}

struct Run {
    boat: u64,
    next: usize,
    start: Option<u64>,
}

#[derive(Default)]
pub(super) struct Races {
    pub(super) page: bool,
    course: Option<Course>,
    run: Option<Run>,
    last: Option<(u64, bool, u64)>,
    reason: &'static str,
}

fn clock(ticks: u64) -> String {
    let cs = (ticks as f64 * DT * 100.).round() as u64;
    format!("{}:{:02}.{:02}", cs / 6000, (cs / 100) % 60, cs % 100)
}

fn buoy(r: i32, finish: bool) -> Prefab {
    let mut p = Prefab::new(IVec3::new(12, 17, 7) * r);
    let mut block = |a: [i32; 3], b: [i32; 3], mat| p.fill_box(IVec3::from(a) * r, IVec3::from(b) * r, mat);
    block([1, 0, 0], [6, 2, 7], ids::BARK_PINE);
    block([0, 0, 1], [7, 2, 6], ids::BARK_PINE);
    block([1, 2, 1], [6, 3, 6], ids::FLOWER_ORANGE);
    block([2, 3, 2], [5, 4, 5], ids::SNOW);
    block([3, 4, 3], [4, 16, 4], ids::LOG);
    block([3, 15, 3], [4, 17, 4], ids::GLOW);
    block([2, 5, 2], [5, 7, 5], ids::GLOW);
    block([2, 7, 2], [5, 8, 5], ids::BARK_PINE);
    for x in 4..12 {
        for y in 9..15 {
            if !finish && x >= 10 && (11..=12).contains(&y) {
                continue;
            }
            let color = if finish {
                if ((x - 4) / 2 + (y - 9) / 2) % 2 == 0 {
                    ids::SNOW
                } else {
                    ids::CHAR
                }
            } else if x == 4 || x == 5 || y == 14 {
                ids::FLOWER_RED
            } else if (x == 7 || x == 8) && (11..=12).contains(&y) {
                ids::GLOW
            } else {
                ids::FLOWER_ORANGE
            };
            block([x, y, 3], [x + 1, y + 1, 4], color);
        }
    }
    p
}

impl Races {
    pub(super) fn active(&self) -> bool {
        self.run.is_some()
    }

    pub(super) fn prepare(&mut self, e: &Engine) {
        self.reason = "";
        if self.active() || !e.aboard() {
            return;
        }
        if !self.course.as_ref().is_some_and(|course| course.ready(e)) {
            self.chart(e);
        }
    }

    fn chart(&mut self, e: &Engine) {
        self.last = None;
        self.course = Course::chart(e);
        self.reason = if self.course.is_some() { "" } else { "Find a wider stretch of water" };
    }

    fn flag(&self, e: &mut Engine) {
        let (Some(run), Some(course)) = (&self.run, &self.course) else {
            return;
        };
        let (pos, rot) = course.marker(run.next, e.time());
        e.set_markers(&[(&buoy(e.origin.res, run.next % 3 == 2), pos, rot)]);
    }

    fn stop(&mut self, e: &mut Engine) {
        self.run = None;
        e.set_markers(&[]);
    }

    pub(super) fn toggle(&mut self, e: &mut Engine) {
        if self.active() {
            self.stop(e);
            e.status = "Race ended".into();
            return;
        }
        let Some(boat) = e.vessel().map(|b| b.id) else {
            e.equip_tool(Tool::Skiff);
            e.status = "Board a boat, then press F8".into();
            return;
        };
        self.prepare(e);
        if self.course.is_none() {
            e.status = self.reason.into();
            return;
        }
        self.last = None;
        self.run = Some(Run { boat, next: 0, start: None });
        e.status.clear();
        self.flag(e);
        e.play(Sound::Tone { hz: 392., seconds: 0.16 }, None, 0.21);
    }

    pub(super) fn tick(&mut self, e: &mut Engine) {
        let Some(run) = &mut self.run else { return };
        let Some(b) = e.vessel().filter(|b| b.id == run.boat) else {
            self.stop(e);
            return;
        };
        let course = self.course.as_mut().unwrap();
        let here = b.com_world() / Engine::cells_per_metre();
        let time = e.sim.tick;
        if run.start.is_none() && (b.linvel.xz().length() > 0.35 || here.xz().distance(course.marks[2]) > REACH) {
            run.start = Some(time);
        }
        let Some(start) = run.start else {
            return;
        };
        if here.xz().distance(course.marks[run.next % 3]) > REACH || (here.y - course.pool.level).abs() > 0.85 {
            return;
        }
        run.next += 1;
        if run.next == TARGETS {
            let result = time.saturating_sub(start);
            let record = course.best.is_none_or(|t| t > result);
            if record {
                course.best = Some(result);
                e.set_setting(&course.key, &result.to_string());
            }
            self.last = Some((result, record, time));
            self.stop(e);
            for hz in [523.25, 659.25, 783.99] {
                e.play(Sound::Tone { hz, seconds: 0.52 }, None, 0.16);
            }
        } else {
            let hz = [523., 659., 784., 880., 988.][run.next - 1];
            e.play(Sound::Tone { hz, seconds: 0.19 }, None, 0.24);
            self.flag(e);
        }
    }

    pub(super) fn button(&mut self, e: &mut Engine, id: u32) {
        match id {
            26 => {
                self.toggle(e);
                e.resume_menu();
            }
            27 => e.resume_menu(),
            28 if !self.active() => self.chart(e),
            _ => {}
        }
    }

    pub(super) fn frame(&self, e: &mut Engine) -> bool {
        let unit = (e.ui.size.0 as f32 / 385.).min(e.ui.size.1 as f32 / 315.).floor().clamp(1., 4.);
        let centre = e.ui.size.0 as f32 * 0.5;
        let dark = [0.022, 0.085, 0.11, 0.91];
        if let (Some(run), Some(course), Some(body)) = (&self.run, &self.course, e.vessel()) {
            let delta = course.marks[run.next % 3] - body.com_world().xz() / Engine::cells_per_metre();
            let front = body.bow().xz().normalize_or_zero();
            let dir = delta.normalize_or_zero();
            let angle = front.perp_dot(dir).atan2(front.dot(dir));
            let lap = run.next / 3 + 1;
            let title = if let Some(t) = run.start {
                format!("{}  {lap}/{LAPS}    {}", e.ui_text("Lap"), clock(e.sim.tick.saturating_sub(t)))
            } else {
                e.ui_text("Row to start").to_string()
            };
            let dist = format!("{:.1} m", delta.length());
            let (pos, rot) = course.marker(run.next, e.time());
            e.move_marker(0, pos, rot);
            if e.paused() || e.diagnostics {
                return true;
            }
            let x = centre - 97. * unit;
            e.ui.rect(x, 7. * unit, 194. * unit, 27. * unit, dark);
            e.ui.label(x + 8. * unit, 14. * unit, unit, PAPER, &title, true);
            // A small compass relative to the bow. An orbiting camera
            // should not change the direction of the next steering input.
            let needle = Vec2::new(angle.sin(), -angle.cos());
            for i in -4..=5 {
                let p = needle * i as f32;
                let w = if i > 1 { 6 - i } else { 1 };
                for j in -w..=w {
                    let q = (p + needle.perp() * j as f32).round();
                    e.ui.rect(x + (125. + q.x) * unit, (17. + q.y) * unit, unit, unit, GOLD);
                }
            }
            e.ui.label(x + 143. * unit, 14. * unit, unit, MINT, &dist, false);
            for i in 0..TARGETS {
                e.ui.rect(
                    x + (8. + i as f32 * 30.) * unit,
                    28. * unit,
                    27. * unit,
                    2. * unit,
                    if i < run.next {
                        MINT
                    } else if i == run.next {
                        GOLD
                    } else {
                        [0.18, 0.32, 0.33, 1.]
                    },
                );
            }
            true
        } else if let Some((ticks, record, t)) = self.last.filter(|&(_, _, t)| e.sim.tick.saturating_sub(t) < 360 && e.aboard() && !e.paused()) {
            let label = format!("{}    {}", e.ui_text(if record { "New best" } else { "Finish time" }), clock(ticks));
            let w = papinvox_render::ui::Ui::label_width(&label, true) as f32;
            e.ui.rect(centre - (w * 0.5 + 10.) * unit, 9. * unit, (w + 20.) * unit, 24. * unit, dark);
            let x = centre - w * unit * 0.5;
            e.ui.label(x, 16. * unit, unit, GOLD, &label, true);
            e.ui.rect(x, 30. * unit, w * unit * (1. - e.sim.tick.saturating_sub(t) as f32 / 360.), unit, MINT);
            true
        } else {
            false
        }
    }

    pub(super) fn draw(&self, e: &Engine, c: &mut MenuPanel<'_, '_>) {
        let course = self.course.as_ref();
        if let Some(course) = course.filter(|_| e.aboard()) {
            let pool = &course.pool;
            c.rect([9, 7, 191, 191], INK);
            for z in -MID..=MID {
                for x in -MID..=MID {
                    let i = index(IVec2::new(x, z));
                    let color = if pool.clear[i] {
                        [0.1, 0.42, 0.52, 1.]
                    } else if pool.water[i] {
                        [0.25, 0.59, 0.63, 1.]
                    } else {
                        [0.36, 0.48, 0.28, 1.]
                    };
                    c.rect([12 + (x + MID) * 5, 10 + (z + MID) * 5, 5, 5], color);
                }
            }
            let coords = |p: Vec2| ((p - pool.centre) * (5. / SPACING)).round().as_ivec2() + IVec2::new(104, 102);
            for i in 0..3 {
                let p = course.marks[i];
                let q = course.marks[(i + 1) % 3];
                let count = (p.distance(q) * 1.6).ceil() as usize;
                for step in 1..count {
                    let v = coords(p.lerp(q, step as f32 / count as f32));
                    c.rect([v.x - 1, v.y - 1, 3, 3], PAPER);
                }
            }
            for (i, mark) in course.marks.into_iter().enumerate() {
                let p = coords(mark);
                c.rect([p.x - 9, p.y - 9, 18, 18], INK);
                c.rect([p.x - 7, p.y - 7, 14, 14], if i == 2 { MINT } else { GOLD });
                c.bold(
                    p.x - 2,
                    p.y - 3,
                    1,
                    if i == 2 {
                        "*"
                    } else if i == 0 {
                        "1"
                    } else {
                        "2"
                    },
                    INK,
                );
            }
            c.centre(104, 204, &format!("{:.0} m", course.distance()), GREEN);
        } else {
            c.item(39, 29, 8, Tool::Skiff);
            c.centre(103, 168, if e.aboard() { "Find open water" } else { "Board a skiff" }, GOLD);
        }
        c.bold(222, 11, 2, "River cup", PAPER);
        c.text(222, 40, 1, "Two laps. Three flags. Beat your best time.", GOLD);
        c.text(222, 68, 1, "Pass close to the orange flag.", PAPER);
        c.text(222, 83, 1, "The chequered flag marks the lap line.", PAPER);
        c.text(222, 98, 1, "The clock starts when you row.", PAPER);
        if !self.reason.is_empty() {
            c.text(222, 129, 1, self.reason, GOLD);
        } else if let Some(course) = course {
            let best = course.best.map_or_else(|| "-".to_string(), clock);
            c.text(222, 122, 1, &format!("{}    {best}", c.translate("Course best")), MINT);
            if let Some((ticks, _, _)) = self.last {
                c.text(222, 137, 1, &format!("{}    {}", c.translate("Last run"), clock(ticks)), GREEN);
            }
        }
        if self.active() {
            c.button([222, 159, 132, 26], 27, "Continue race", true);
            c.button([360, 159, 133, 26], 26, "End race", false);
        } else if !e.aboard() {
            c.button([222, 159, 170, 26], 26, "Take skiff", true);
        } else {
            if course.is_some() {
                c.button([222, 159, 132, 26], 26, "Start race", true);
            }
            c.button([360, 159, 133, 26], 28, "Chart here", false);
        }
        c.text(222, 198, 1, "F8 aboard   Start or end a race", GREEN);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use papinvox_app::MouseButton;
    use papinvox_core::world::World;

    #[test]
    fn a_channel_without_turning_room_has_no_course() {
        let mut pool = Pool { centre: Vec2::ZERO, level: 0., water: [false; COUNT], clear: [false; COUNT] };
        for z in -2..=2 {
            for x in -MID..=MID {
                pool.water[index(IVec2::new(x, z))] = true;
            }
        }
        pool.clearance();
        assert!(pool.course(Vec2::X).is_none());
    }

    #[test]
    fn the_clock_waits_for_motion_and_two_laps_leave_no_physical_markers() {
        let mut w = World::with_chunks(IVec3::new(6, 2, 6));
        w.fill_box(IVec3::ZERO, IVec3::new(192, 8, 192), ids::STONE);
        w.fill_box(IVec3::new(0, 8, 0), IVec3::new(192, 24, 192), ids::WATER);
        let mut e = Engine::new(w).unwrap();
        e.resume_menu();
        e.camera = Camera::look_at(Vec3::new(66., 44., 96.), Vec3::new(96., 24., 96.), 65.);
        e.equip_tool(Tool::Skiff);
        e.mouse(&mut (), MouseButton::Left, true);
        e.mouse(&mut (), MouseButton::Left, false);
        e.step(&mut ());
        assert!(e.aboard(), "{}", e.status);
        let mut race = Races::default();
        race.toggle(&mut e);
        assert!(race.active(), "{}", e.status);
        let marks = race.course.as_ref().unwrap().marks;
        let key = race.course.as_ref().unwrap().key.clone();
        race.tick(&mut e);
        assert!(race.run.as_ref().unwrap().start.is_none());
        let cells = e.sim.world.material_counts();
        e.sim.bodies[0].linvel = Vec3::X;
        race.tick(&mut e);
        let start = e.sim.tick;
        for i in 0..TARGETS {
            let p = marks[i % 3] * Engine::cells_per_metre();
            let b = &mut e.sim.bodies[0];
            b.pos += Vec3::new(p.x, 24., p.y) - b.com_world();
            e.sim.tick += 60;
            race.tick(&mut e);
            assert_eq!(race.active(), i + 1 < TARGETS);
        }
        assert_eq!(race.last, Some((360, true, start + 360)));
        assert_eq!(e.setting(&key), Some("360"));
        assert_eq!(e.sim.bodies.len(), 1);
        assert_eq!(e.sim.world.material_counts(), cells);
        race.toggle(&mut e);
        e.equip_tool(Tool::Axe);
        race.tick(&mut e);
        assert!(!race.active());
    }
}
