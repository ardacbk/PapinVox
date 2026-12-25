//! What the surface of the water does round the eye, to be drawn and heard:
//! the current of the natural river as well as of the water that is worked
//! out, and where falls come down. Nothing here is fed back.

use super::*;
use glam::Vec2;
use std::sync::atomic::{AtomicU64, Ordering};

/// Squares across each scale of a chart.
pub const ACROSS: i32 = 256;
/// 10 cm columns across a square, by scale.
pub const SCALES: [i32; 3] = [1, 4, 16];
/// The river is read off by patches of so many squares: at the finest scale
/// those of a chunk.
const PATCH: i32 = CHUNK / BRICK;
const PATCHES: i32 = ACROSS / PATCH;
/// The eye goes this far from the middle, in patches, before a scale
/// follows it.
const STEP: i32 = 2;
/// How far froth goes along with the current, in columns.
const TRAIL: f32 = 70.0;
/// The fastest current a texel holds, m/s.
pub const FASTEST: f32 = 4.0;
/// The coarse scales show water on the move only this often, ticks.
const SELDOM: u64 = 8;

/// The surface in one square: its speed along x and z, m/s, and how much of
/// it is froth (0..1).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Surface {
    pub speed: [f32; 2],
    pub froth: f32,
}

impl Surface {
    /// As the graphics card has it: the speed as a part of [`FASTEST`], and
    /// the froth, in 127ths.
    fn texel(&self) -> [i8; 4] {
        // (whole numbers up from -127, rounded by cutting off)
        let part = |v: f32| ((v.clamp(-1.0, 1.0) * 127.0 + 127.5) as i32 - 127) as i8;
        [part(self.speed[0] / FASTEST), part(self.speed[1] / FASTEST), part(self.froth), 0]
    }
}

/// Where falling water comes down: on the surface, cells; how wide, in 10 cm
/// columns; how fast, m/s; and how much, m³/s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Foot {
    pub at: Vec3,
    pub width: i32,
    pub speed: f32,
    pub flow: f32,
    /// The river's own, not worked out: it is in no [`Water::landings`].
    pub natural: bool,
}

impl Foot {
    /// What comes down here in a tick.
    pub fn in_a_tick(&self) -> Landing {
        Landing { at: self.at, vel: Vec3::NEG_Y * self.speed, units: (self.flow * DT as f32 * UNITS_PER_M3) as i32 }
    }
}

/// The surface round the eye at each of [`SCALES`].
pub struct Chart {
    scales: [Scale; SCALES.len()],
}

impl Default for Chart {
    fn default() -> Self {
        Self { scales: SCALES.map(|stride| Scale { stride, ..Scale::default() }) }
    }
}

impl Chart {
    pub fn scales(&self) -> &[Scale] {
        &self.scales
    }

    /// Where water falls in close to the eye, by columns.
    pub fn feet(&self) -> &[Foot] {
        &self.scales[0].feet
    }

    /// Where water falls in within 50 m.
    pub fn feet_around(&self) -> &[Foot] {
        &self.scales[1].feet
    }

    /// Is the ground round `eye` on it? (It is drawn up anew where it is not:
    /// at first, and when the eye has gone a long way at once.)
    pub(crate) fn shows(&self, eye: Vec3) -> bool {
        self.scales[0].slot(column_of(eye)).is_some()
    }

    /// Let `other` have what changed since it was last given anything.
    pub(crate) fn publish(&mut self, other: &mut Chart) {
        for (from, to) in self.scales.iter_mut().zip(&mut other.scales).filter(|(a, b)| a.version != b.version) {
            (to.corner, to.version) = (from.corner, from.version);
            // (each is drawn from nothing the next time)
            std::mem::swap(&mut from.shown, &mut to.shown);
            std::mem::swap(&mut from.texels, &mut to.texels);
            std::mem::swap(&mut from.feet, &mut to.feet);
        }
    }

    /// Bring the chart up to date round `eye` (cells).
    pub fn follow(&mut self, water: &Water, world: &World, eye: Vec3) {
        for (k, s) in self.scales.iter_mut().enumerate() {
            s.follow(water, world, column_of(eye), k == 0 || water.stats.steps % SELDOM == k as u64);
        }
    }
}

/// One scale of a [`Chart`].
#[derive(Default)]
pub struct Scale {
    /// Columns across a square.
    stride: i32,
    corner: Option<Column>,
    /// Patches of the river whose land has yet to load.
    awaited: Vec<Column>,
    /// The river as it was made, and the falls that come down in it.
    natural: Vec<[f32; 2]>,
    veils: Vec<(Column, Veil)>,
    shown: Vec<Surface>,
    /// The same for the graphics card: a frame has only to hand it over.
    texels: Vec<[i8; 4]>,
    feet: Vec<Foot>,
    /// Some of what is shown was worked out.
    live: bool,
    version: u64,
}

impl Scale {
    /// Columns across a square, and the chart's low corner, in columns; None
    /// before it is drawn up.
    pub fn place(&self) -> Option<(i32, [i32; 2])> {
        self.corner.map(|(x, z)| (self.stride, [x, z]))
    }

    /// Its squares, row by row along x.
    pub fn squares(&self) -> &[Surface] {
        &self.shown
    }

    /// The same as texels: the current along x and z as parts of
    /// [`FASTEST`], the froth, and nothing.
    pub fn texels(&self) -> &[[i8; 4]] {
        &self.texels
    }

    /// Another number for each thing that was ever shown.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Water that runs faster than a slow walk: the middle of the square (x
    /// and z in cells) and its speed, m/s.
    pub fn running(&self) -> impl Iterator<Item = (f32, f32, f32)> + '_ {
        self.shown.iter().zip(0..).filter_map(|(s, i)| {
            let v = Vec2::from(s.speed).length();
            let c = self.column(i);
            let middle = |k: i32| (k * BRICK + BRICK / 2) as f32;
            (v > 0.25).then(|| (middle(c.0), middle(c.1), v))
        })
    }

    fn follow(&mut self, water: &Water, world: &World, eye: Column, due: bool) {
        let patch = PATCH * self.stride;
        let low = |c: i32| c.div_euclid(patch) - PATCHES / 2;
        let far = |c: i32, k: i32| (low(c) - k.div_euclid(patch)).abs() > STEP;
        let moved = self.corner.is_none_or(|k| far(eye.0, k.0) || far(eye.1, k.1));
        if moved {
            self.shift((low(eye.0) * patch, low(eye.1) * patch), water);
        }
        let came = self.stride == 1 && self.read(water, world);
        let live = water.net.stepped() > 0 || !water.air.is_empty();
        if moved || came || due && (live || self.live) {
            self.live = live;
            self.draw(water, world);
        }
    }

    /// The square column `c` lies in.
    fn slot(&self, c: Column) -> Option<usize> {
        let k = self.corner?;
        let (x, z) = ((c.0 - k.0).div_euclid(self.stride), (c.1 - k.1).div_euclid(self.stride));
        ((0..ACROSS).contains(&x) && (0..ACROSS).contains(&z)).then_some((x + z * ACROSS) as usize)
    }

    /// The column in the middle of square `i`.
    fn column(&self, i: i32) -> Column {
        let k = self.corner.unwrap_or_default();
        (k.0 + i % ACROSS * self.stride + self.stride / 2, k.1 + i / ACROSS * self.stride + self.stride / 2)
    }

    /// The middle columns of the squares of the patch at `p`.
    fn within(&self, p: Column) -> impl Iterator<Item = Column> + use<> {
        let s = self.stride;
        (0..PATCH * PATCH).map(move |i| (p.0 + i % PATCH * s + s / 2, p.1 + i / PATCH * s + s / 2))
    }

    /// Move the chart to `to`. What it had of the river stays, the rest is
    /// taken as it was made.
    fn shift(&mut self, to: Column, water: &Water) {
        let was = std::mem::take(self);
        (self.stride, self.corner, self.live, self.version) = (was.stride, Some(to), was.live, was.version);
        self.natural = (0..ACROSS * ACROSS).map(|i| was.slot(self.column(i)).map_or([0.0; 2], |k| was.natural[k])).collect();
        self.veils = was.veils.iter().filter(|v| self.slot(v.0).is_some()).copied().collect();
        self.awaited = was.awaited.iter().filter(|&&p| self.slot(p).is_some()).copied().collect();
        let Some(river) = &water.river else { return };
        let patch = PATCH * self.stride;
        let new: Vec<Column> =
            (0..PATCHES * PATCHES).map(|i| (to.0 + i % PATCHES * patch, to.1 + i / PATCHES * patch)).filter(|&p| was.slot(p).is_none()).collect();
        // (where the eye jumps to all of them are new, and a frame waits)
        let made = crate::crew::share(&new, |&p| {
            if !self.within(p).any(|c| river.bed(c).is_some()) {
                return None;
            }
            let current = |c| {
                let ((_, depth), i) = (river.bed(c)?, self.slot(c)?);
                let v = water.natural_current(c, depth as f32);
                Some((i, [v.x, v.z]))
            };
            // (falls lie across x or z anywhere: no column of a row is left out)
            let rows = (0..PATCH).map(|j| p.1 + j * self.stride + self.stride / 2).flat_map(|z| (p.0..p.0 + patch).map(move |x| (x, z)));
            let veils = rows.flat_map(|c| river.veils(c).into_iter().filter(|v| v.off == v.reach).map(move |v| (c, v)));
            Some((p, self.within(p).filter_map(current).collect::<Vec<_>>(), veils.collect::<Vec<_>>()))
        });
        for (p, currents, veils) in made.into_iter().flatten() {
            currents.into_iter().for_each(|(i, v)| self.natural[i] = v);
            self.veils.extend(veils);
            self.awaited.push(p);
        }
        self.veils.sort_by_key(|(c, v)| (*c, v.axis, v.side));
    }

    /// Take the true depth of the river where its land has loaded. Tells
    /// whether any had.
    fn read(&mut self, water: &Water, world: &World) -> bool {
        let Some(river) = &water.river else { return false };
        let awaited = std::mem::take(&mut self.awaited);
        let before = awaited.len();
        // (all of them where the eye has jumped, as in `shift`)
        let found = crate::crew::share(&awaited, |&p| {
            let tops = || self.within(p).filter_map(|c| river.bed(c).map(|b| (c, IVec3::new(c.0 * BRICK + BRICK / 2, b.0 - 1, c.1 * BRICK + BRICK / 2))));
            let current = |(c, top)| {
                let v = water.natural_current(c, depth(world, top));
                Some((self.slot(c)?, [v.x, v.z]))
            };
            tops().all(|(_, top)| world.is_loaded(top)).then(|| tops().filter_map(current).collect::<Vec<_>>())
        });
        for (p, currents) in awaited.into_iter().zip(found) {
            match currents {
                Some(currents) => currents.into_iter().for_each(|(i, v)| self.natural[i] = v),
                None => self.awaited.push(p),
            }
        }
        self.awaited.len() < before
    }

    fn draw(&mut self, water: &Water, world: &World) {
        static DRAWN: AtomicU64 = AtomicU64::new(1);
        self.version = DRAWN.fetch_add(1, Ordering::Relaxed);
        self.shown.clear();
        self.shown.extend(self.natural.iter().map(|&speed| Surface { speed, froth: 0.0 }));
        let runs = water.net.awake(|n, node| self.slot(node.col).map(|i| (i, water.speed(n))));
        for (i, v) in runs {
            self.shown[i].speed = [v.x, v.z];
        }
        self.feet.clear();
        for &(c, v) in &self.veils {
            let ledge = v.ledge(c);
            if water.air.sheets.contains_key(&v.lip(ledge)) || !goes_on(water, world, ledge, &v) {
                continue;
            }
            let at = Vec3::new((c.0 * BRICK + BRICK / 2) as f32, v.foot as f32, (c.1 * BRICK + BRICK / 2) as f32);
            let fall = (v.sill - v.foot).max(0) as f32 * VOXEL_M;
            let flow = v.units as f32 / UNITS_PER_M3 / DT as f32 * self.stride as f32;
            self.feet.push(Foot { at, width: self.stride, speed: (2.0 * G * fall).sqrt(), flow, natural: true });
        }
        for s in water.air.all() {
            if let Some(&at) = s.path.last().filter(|&&at| s.units() > 0 && self.slot(column_of(at)).is_some()) {
                self.feet.push(Foot { at, width: 1, speed: s.vel.length(), flow: s.flow(), natural: false });
            }
        }
        for k in 0..self.feet.len() {
            self.trail(self.feet[k]);
        }
        self.texels.clear();
        self.texels.extend(self.shown.iter().map(Surface::texel));
    }

    /// Froth from where water falls in goes along with the current until it
    /// has burst.
    fn trail(&mut self, f: Foot) {
        let square = (self.stride * BRICK) as f32;
        // (a litre a second from a metre up is hardly seen)
        let much = (f.flow / f.width as f32 * 1000.0 * f.speed / 40.0).min(1.0) * (f.width as f32 / self.stride as f32).min(1.0);
        let mut at = Vec2::new(f.at.x, f.at.z);
        let mut gone = 0.0;
        while gone < TRAIL {
            let Some(i) = self.slot(column_of(Vec3::new(at.x, 0.0, at.y))) else { return };
            let froth = much * (1.0 - gone / TRAIL).powi(2);
            let s = &mut self.shown[i];
            s.froth = (s.froth + froth).min(1.0);
            let v = Vec2::from(s.speed);
            if froth < 0.02 || v.length_squared() < 1e-4 {
                return;
            }
            at += v.normalize() * square;
            gone += self.stride as f32;
        }
    }
}

/// Does the natural fall `v` off `ledge` run as it was made? Where the land
/// is not loaded it does, unless it was changed before.
fn goes_on(water: &Water, world: &World, ledge: Column, v: &Veil) -> bool {
    if world.is_loaded(IVec3::new(ledge.0 * BRICK, v.sill, ledge.1 * BRICK)) {
        return Water::untouched(&water.net, world, ledge, v);
    }
    water.net.once.range((ledge.0, ledge.1, i32::MIN)..=(ledge.0, ledge.1, i32::MAX)).next().is_none()
}

/// How deep the water is from cell `top` down, in cells.
pub(super) fn depth(world: &World, top: IVec3) -> f32 {
    (0..(3.0 / VOXEL_M) as i32).find(|&k| world.material(top - IVec3::Y * k) != WATER).unwrap_or(0).max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::{GenParams, Scene};
    use crate::sim::Command;
    use crate::water::tests::by_the_fall;

    #[test]
    fn texels_hold_speed_and_froth() {
        assert_eq!(Surface { speed: [-1.0, 9.0], froth: 1.0 }.texel(), [-32, 127, 127, 0]);
        assert_eq!(Surface { speed: [-9.0, 0.01], froth: 0.5 }.texel(), [-127, 0, 64, 0]);
        assert_eq!(Surface::default().texel(), [0; 4]);
    }

    /// The chart has the river's current and froth under its falls, whether
    /// their land is loaded or not, and says the same however the eye came
    /// there.
    #[test]
    fn it_follows_the_eye_along_the_river() {
        let (mut sim, f, z) = by_the_fall(Scene::Alpine, 60, 40);
        let whole = crate::river::discharge(&GenParams { scene: Scene::Alpine, ..Default::default() });
        let eye = |x: f32| Vec3::new(x * BRICK as f32, (f.under * BRICK) as f32 + 60.0, (z * BRICK) as f32);
        let drawn = |c: &Chart| c.scales().iter().map(|s| s.version()).collect::<Vec<_>>();
        let mean = |s: &Scale| s.squares().iter().map(|s| f64::from(Vec2::from(s.speed).length())).sum::<f64>();
        let mut late = Chart::default();
        late.follow(&sim.water, &World::new(), eye(f.x - 30.0));
        let mut a = Chart::default();
        a.follow(&sim.water, &sim.world, eye(f.x - 30.0));
        for c in [&late, &a] {
            for s in c.scales() {
                let poured: f32 = s.feet.iter().filter(|p| (p.at.x / BRICK as f32 - f.x).abs() < 60.0).map(|f| f.flow).sum();
                assert!((poured / whole - 1.0).abs() < 0.12, "{poured} of {whole} m³/s come down, stride {}", s.stride);
                let white = s.squares().iter().filter(|s| s.froth > 0.5).count() as i32 * s.stride * s.stride;
                assert!((500..6000).contains(&white), "{white} columns are white, stride {}", s.stride);
            }
        }
        assert!(a.feet().len() > 40, "{} feet", a.feet().len());
        assert!((mean(&late.scales[0]) / mean(&a.scales[0]) - 1.0).abs() < 0.1, "the river runs as fast before its land is there");
        let before = drawn(&a);
        a.follow(&sim.water, &sim.world, eye(f.x - 30.0));
        assert_eq!(drawn(&a), before, "nothing changed");
        late.follow(&sim.water, &sim.world, eye(f.x - 30.0));
        assert!(late.scales[0].squares() == a.scales[0].squares());

        for k in 0..12 {
            a.follow(&sim.water, &sim.world, eye(f.x - 30.0 + 3.0 * k as f32));
        }
        for (k, s) in a.scales().iter().enumerate() {
            let mut b = Chart::default();
            let middle = s.column(ACROSS / 2 * (ACROSS + 1));
            b.follow(&sim.water, &sim.world, Vec3::new((middle.0 * BRICK) as f32, 0.0, (middle.1 * BRICK) as f32));
            assert_eq!(b.scales[k].place(), s.place());
            assert!(b.scales[k].squares() == s.squares() && b.scales[k].feet == s.feet, "stride {}", s.stride);
        }

        // what is worked out goes over what was made
        let mut now = Chart::default();
        now.follow(&sim.water, &sim.world, eye(f.x));
        let made = mean(&now.scales[0]);
        sim.submit(Command::Pump { at: IVec3::new((f.x as i32 + 5) * BRICK, f.over * BRICK - 4, z * BRICK), drain: true, litres: 5 });
        for _ in 0..3 {
            sim.step();
        }
        assert!(sim.water.active_count() > 0);
        now.follow(&sim.water, &sim.world, eye(f.x));
        assert!((mean(&now.scales[0]) / made - 1.0).abs() < 0.05);
    }
}
