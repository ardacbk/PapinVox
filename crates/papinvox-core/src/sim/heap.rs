//! Earth and snow that slid and have come to rest are ground again. A clod
//! lays its cells down where it lies, column by column on what is under it,
//! and is no longer a body: it can be dug and built on, and costs nothing.
//!
//! It flowed as a ball, so parts of it may be in a wall that it lies against.
//! They have no place there, nor behind it or on top of it: only where the
//! ground can be come to from the middle of the clod is there any for it
//! ([`Bed`]). There it runs apart until it is nowhere steeper than such stuff
//! stands ([`Bed::settle`]).

use super::*;
use crate::bits;
use crate::body::VoxelBody;
use crate::fasthash::{FastMap, FastSet};
use crate::material::blocks_ray;
use crate::world::{PreparedPatches, Told, BRICK};
use crate::VOXEL_M;
use glam::Vec3Swizzles;

/// Clods are laid down at most so many at a time, so many ticks after they
/// were found at rest, and one more for every so many cells of them: another
/// thread needs a third of that, or half beside many others.
const AT_ONCE: usize = 8;
const TICKS: u64 = 6;
const CELLS_A_TICK: u64 = 25_000;
/// Seconds after it should have come to rest that a clod which only creeps
/// is taken to lie.
const CREEPS_S: u64 = 6;
/// Earth that hangs over the edge of what it lies on falls at most so far,
/// metres; beyond, it stays a body.
const FALLS_M: f32 = 8.0;
/// Where other bodies lie under its edges the clod goes into the rest of its
/// own place, up to this share of it. Above that it lies on them and waits
/// until they are ground, and is content with a little less every time.
const ON_OTHERS: f32 = 0.25;
const CONTENT: f32 = 0.05;
const MOST_ON_OTHERS: f32 = 0.6;
/// It runs apart at most so far beyond its own box, cells.
const REACH: i32 = 160;
/// Where little of its place is free, at the end of the land or in a corner,
/// all of it stands up to so many times its height there before it runs apart.
const PILED: i32 = 4;
/// It lies on a step of the ground up to so high, cells.
const STEP: i32 = BRICK;
/// So often at most it is seen to for every cell whether something runs down.
const MOVES: usize = 20;
/// It is laid down if the others round it have moved less than this
/// meanwhile, cells, and no clod among them has come deeper than this into
/// what it will fill.
const STILL: f32 = 3.0;

/// A clod as it was found lying.
struct Lain {
    id: u64,
    revision: u64,
    /// The tick until which it was to flow.
    until: u64,
    place: Place,
    /// The bodies round it, and where they were.
    near: Vec<(u64, Vec3)>,
}

/// Where a clod goes.
#[derive(Debug)]
enum Place {
    /// The cells of the land it will fill.
    Here(Vec<Patch>),
    /// It lies on others that will be ground themselves.
    Later,
    /// It lies on too little, or on something that is no ground.
    Never,
}

/// A body that is in the way of the cells of others. A clod is only where the
/// ball is that it flows as: the rest of it is among the others already.
struct Other {
    id: u64,
    lo: Vec3,
    hi: Vec3,
    com: Vec3,
    /// Its cells; none if it will be ground itself.
    body: Option<(glam::Quat, VoxelBody)>,
}

impl Other {
    fn new(b: &VoxelBody, clod: bool) -> Self {
        let r = Vec3::splat(crate::physics::grain(b.solid));
        let com = b.com_world();
        let (lo, hi) = if clod { (com - r, com + r) } else { b.world_aabb() };
        Self { id: b.id, lo, hi, com, body: (!clod).then(|| (b.rot.inverse(), b.clone())) }
    }

    fn clod(&self) -> bool {
        self.body.is_none()
    }

    /// The lowest cell that it takes from `p` on and below `up_to`.
    fn lowest(&self, p: IVec3, up_to: i32) -> Option<i32> {
        let at = p.as_vec3() + 0.5;
        if at.x < self.lo.x || at.x > self.hi.x || at.z < self.lo.z || at.z > self.hi.z {
            return None;
        }
        let Some((back, body)) = &self.body else {
            let r = (self.hi.x - self.lo.x) * 0.5;
            let high = (r * r - (at - self.com).with_y(0.0).length_squared()).max(0.0).sqrt();
            let there = high > 1.0 && self.com.y + high > at.y && self.com.y - high < up_to as f32;
            return there.then(|| p.y.max((self.com.y - high) as i32));
        };
        let (a, b) = (p.y.max(self.lo.y as i32 - 1), up_to.min(self.hi.y as i32 + 1));
        (a..b).step_by(2).find(|&y| body.get((*back * (at.with_y(y as f32 + 0.5) - body.pos)).floor().as_ivec3()) != AIR)
    }
}

/// The box that `cells` lie in, by the brick.
fn room(cells: &[Patch]) -> (Vec3, Vec3) {
    let (lo, hi) = cells.iter().fold((IVec3::MAX, IVec3::MIN), |(lo, hi), p| (lo.min(p.brick), hi.max(p.brick + 1)));
    ((lo * BRICK).as_vec3(), (hi * BRICK).as_vec3())
}

/// Clods on their way into the ground.
pub(super) struct Heaping {
    at: u64,
    lain: crate::crew::Task<(Vec<Lain>, PreparedPatches)>,
}

impl Heaping {
    pub(super) fn ready(&mut self, tick: u64) -> bool {
        self.at > tick || self.lain.done()
    }
}

impl Sim {
    /// Clods that have come to rest go into the ground.
    pub(super) fn heap_up(&mut self, w: &mut TickWork) {
        if self.heaping.as_ref().is_some_and(|h| h.at <= self.tick) {
            let (lain, all) = self.heaping.take().expect("it is there").lain.wait();
            self.bury(lain, all, w);
        }
        let bodies = &self.bodies;
        let of = |id: u64| bodies.binary_search_by_key(&id, |b| b.id).ok().map(|i| &bodies[i]);
        self.nature.flowing.retain(|f| of(f.id).is_some());
        if self.heaping.is_some() {
            return;
        }
        // the lowest first, that others may lie on
        let lie = |c: &crate::nature::Clod| of(c.id).filter(|b| rests(b, self.tick, c.until)).map(|b| (b, *c));
        let mut some: Vec<_> = self.nature.flowing.iter().filter_map(lie).collect();
        some.sort_by(|(a, i), (b, k)| i.tries.cmp(&k.tries).then(a.com_world().y.total_cmp(&b.com_world().y)).then(a.id.cmp(&b.id)));
        some.truncate(AT_ONCE);
        let some: Vec<_> = some.into_iter().map(|(b, c)| (b.clone(), c)).collect();
        if !some.is_empty() {
            let ticks = TICKS + some.iter().map(|(b, _)| b.solid as u64).sum::<u64>() / CELLS_A_TICK;
            let mut land = self.world.snapshot();
            // (its room is told by the brick)
            let (under, round) = (Vec3::Y * FALLS_M / VOXEL_M, Vec3::splat(BRICK as f32) + Vec3::new(REACH as f32, 0.0, REACH as f32));
            let over: Vec<_> =
                some.iter().map(|(b, _)| b.world_aabb()).map(|(lo, hi)| (lo - under - round, hi + round + Vec3::Y * (hi.y - lo.y) * PILED as f32)).collect();
            let near = |b: &VoxelBody| {
                let (lo, hi) = b.world_aabb();
                over.iter().any(|o| lo.cmplt(o.1).all() && hi.cmpgt(o.0).all())
            };
            let clods: FastSet<u64> = self.nature.flowing.iter().map(|c| c.id).collect();
            let mut others: Vec<Other> = bodies.iter().filter(|b| near(b)).map(|b| Other::new(b, clods.contains(&b.id))).collect();
            let lay = move || {
                let before = land.snapshot();
                let mut out = vec![];
                let mut all = vec![];
                for (b, clod) in some {
                    let itself = others.iter().position(|o| o.id == b.id).map(|i| others.remove(i));
                    let share = (ON_OTHERS + CONTENT * clod.tries as f32).min(MOST_ON_OTHERS);
                    let place = lay_down(&land, &b, &others, share);
                    let mut near = vec![];
                    if let Place::Here(cells) = &place {
                        let (lo, hi) = room(cells);
                        near = others.iter().filter(|o| o.lo.cmplt(hi).all() && o.hi.cmpgt(lo).all()).map(|o| (o.id, o.com)).collect();
                        land.write_patches(cells.clone());
                        all.extend(cells.iter().cloned());
                    } else {
                        others.extend(itself);
                    }
                    out.push(Lain { id: b.id, revision: b.revision, until: clod.until, place, near });
                }
                let all = before.prepare_patches(all, Told::Solid);
                (out, all)
            };
            self.heaping = Some(Heaping { at: self.tick + ticks, lain: crate::crew::Task::new(lay) });
        }
    }

    /// Lay down those of `lain` that still lie there, but for what may lie on
    /// one that does not. `all`: what that does to the land if it is all of
    /// them.
    fn bury(&mut self, lain: Vec<Lain>, all: PreparedPatches, w: &mut TickWork) {
        let (mut gone, mut stay): (FastSet<u64>, FastSet<u64>) = Default::default();
        // the places of those that stay
        let mut left: Vec<(Vec3, Vec3)> = vec![];
        let mut cells = vec![];
        for l in lain {
            let own = match l.place {
                Place::Here(own) => own,
                Place::Later => {
                    self.nature.flowing.iter_mut().filter(|c| c.id == l.id).for_each(|c| c.tries += 1);
                    continue;
                }
                Place::Never => {
                    stay.insert(l.id);
                    continue;
                }
            };
            let same = self
                .bodies
                .binary_search_by_key(&l.id, |b| b.id)
                .is_ok_and(|i| self.bodies[i].revision == l.revision && rests(&self.bodies[i], self.tick, l.until));
            let (lo, hi) = room(&own);
            // (it was laid down as if that were ground)
            if left.iter().any(|o| lo.xz().cmple(o.1.xz()).all() && hi.xz().cmpge(o.0.xz()).all()) {
                left.push((lo, hi));
                continue;
            }
            // (something may have got in the way since)
            let clods = &self.nature.flowing;
            let still = self.bodies.iter().filter(|b| b.id != l.id && !gone.contains(&b.id)).all(|b| {
                let (mut a, mut z) = b.world_aabb();
                if a.cmpge(hi).any() || z.cmple(lo).any() {
                    return true;
                }
                // (one that becomes ground lifts those beside it a little,
                // which is no reason for them to wait: it is where the earth
                // would go into one that counts)
                let ball = clods.iter().any(|c| c.id == b.id).then(|| (b.com_world(), crate::physics::grain(b.solid) - STILL));
                if let Some((com, r)) = ball {
                    (a, z) = (com - r, com + r);
                }
                let met = |p: &Patch| {
                    let at = (p.brick * BRICK).as_vec3();
                    let inside = |(com, r): (Vec3, f32)| bits::cells(p.cells).any(|c| (at + c.as_vec3() + 0.5).distance_squared(com) < r * r);
                    a.cmplt(at + BRICK as f32).all() && z.cmpgt(at).all() && ball.is_none_or(inside)
                };
                let apart = a.cmpge(hi).any() || z.cmple(lo).any();
                apart || l.near.iter().any(|n| n.0 == b.id && n.1.distance(b.com_world()) < STILL) || !own.iter().any(met)
            });
            let free = |p: &Patch| self.world.brick(p.brick).is_some_and(|b| !bits::any(&bits::and(&p.cells, &b.bits_where(&blocks_ray))));
            if same && still && own.iter().all(free) {
                gone.insert(l.id);
                cells.extend(own);
            } else {
                // once more, but after others
                self.nature.flowing.iter_mut().filter(|c| c.id == l.id).for_each(|c| c.tries += 1);
                left.push((lo, hi));
            }
        }
        // (what has no ground to lie on is a body like any other)
        self.nature.flowing.retain(|f| !stay.contains(&f.id));
        for b in self.bodies.iter().filter(|b| stay.contains(&b.id)) {
            self.rigid.flow(b, crate::physics::Flow::No);
        }
        if gone.is_empty() {
            return;
        }
        let cs = if left.is_empty() { self.world.apply_patches(all) } else { self.world.write_patches(cells) };
        self.changed(cs, w);
        self.bodies.retain(|b| !gone.contains(&b.id));
        self.fire.retain_bodies(&self.bodies);
    }
}

/// Does the clod lie, that was to flow `until` then? (What is about to sleep
/// is kept from it by the others that still come down.)
fn rests(b: &VoxelBody, tick: u64, until: u64) -> bool {
    b.sleeping || b.drowsy_s > 0.5 || (until > 0 && tick > until + CREEPS_S * u64::from(TICK_HZ) && b.linvel.length() < 0.4)
}

/// The cells of the land that the clod fills once it lies on what is under
/// it: as many as it is made of. It is not laid down if more than a `share`
/// of it lies on `others`.
fn lay_down(world: &World, b: &VoxelBody, others: &[Other], share: f32) -> Place {
    let size = b.dims.as_usizevec3();
    let mut own = vec![AIR; size.element_product()];
    let mut counts: FastMap<MaterialId, usize> = Default::default();
    for (c, m) in b.solid_cells() {
        own[c.x as usize + size.x * (c.y as usize + size.y * c.z as usize)] = m;
        *counts.entry(m).or_default() += 1;
    }
    let Some(most) = counts.iter().max_by_key(|(&m, &n)| (n, m)).map(|(&m, _)| m) else { return Place::Never };
    let (lo, hi) = b.world_aabb();
    let (lo, hi) = (lo.floor().as_ivec3(), hi.ceil().as_ivec3());
    let back = b.rot.inverse();
    let up = back * Vec3::Y;
    // what of it is in each column of the land, from below, and from where on
    let wide = hi.x - lo.x;
    let mut stacks: Vec<(i32, Vec<MaterialId>)> = Vec::with_capacity((wide * (hi.z - lo.z)) as usize);
    for z in lo.z..hi.z {
        for x in lo.x..hi.x {
            let first = back * (Vec3::new(x as f32, lo.y as f32, z as f32) + 0.5 - b.pos);
            let mut of = vec![];
            let mut foot = 0;
            // (only as far as it goes through the box of the body)
            let (mut from, mut to) = (0.0f32, (hi.y - lo.y) as f32);
            for a in 0..3 {
                let ends = [(0.0 - first[a]) / up[a], (b.dims[a] as f32 - first[a]) / up[a]];
                if up[a].abs() > 1e-6 {
                    (from, to) = (from.max(ends[0].min(ends[1]) - 1.0), to.min(ends[0].max(ends[1]) + 1.0));
                }
            }
            for k in from as i32..to as i32 {
                let c = first + up * k as f32;
                if c.cmplt(Vec3::ZERO).any() || c.cmpge(b.dims.as_vec3()).any() {
                    continue;
                }
                let m = own[c.x as usize + size.x * (c.y as usize + size.y * c.z as usize)];
                if m != AIR {
                    if of.is_empty() {
                        foot = lo.y + k;
                    }
                    of.push(m);
                }
            }
            stacks.push((foot, of));
        }
    }
    // from its middle on, over the ground: a column that is come to so gets
    // what is over it
    let far = (lo - IVec3::new(REACH, 0, REACH), hi + IVec3::new(REACH, (hi.y - lo.y) * PILED, REACH));
    let mut bed = Bed {
        ground: Ground::new(world, far.0, far.1),
        others: others.iter().filter(|o| o.lo.cmplt(far.1.as_vec3()).all() && o.hi.x > far.0.x as f32 && o.hi.z > far.0.z as f32).collect(),
        lo: far.0,
        hi: far.1,
        columns: vec![],
        known: vec![0; ((far.1.x - far.0.x) * (far.1.z - far.0.z)) as usize],
    };
    let com = bed.ground.open(b.com_world().floor().as_ivec3());
    let (mut taken, mut waits, mut over) = (0, false, vec![]);
    let mut next = std::collections::VecDeque::from([(com, STEP)]);
    let mut seen = vec![false; stacks.len()];
    while let Some((from, step)) = next.pop_front() {
        let i = ((from.x - lo.x) + wide * (from.z - lo.z)) as usize;
        if seen[i] {
            continue;
        }
        let (foot, of) = &mut stacks[i];
        let at = match bed.ground.under(from, step) {
            Under::Land(y) => y,
            // (there may be another way to it, and what is beyond the end of
            // the land goes to the rest)
            Under::Wall => continue,
            Under::Nothing => return Place::Never,
        };
        seen[i] = true;
        let of = std::mem::take(of);
        let top = (*foot + of.len() as i32).max(at + 1);
        match bed.open(from.with_y(at), top) {
            Ok(k) => {
                let c = &mut bed.columns[k as usize];
                let room = of.len().min(c.free as usize);
                over.extend_from_slice(&of[room..]);
                c.of = of;
                c.of.truncate(room);
                c.high = room as i32;
            }
            Err(clod) => {
                waits |= clod;
                taken += of.len();
                over.extend(of);
            }
        }
        for d in SIDES {
            let to = IVec3::new(from.x, at, from.z) + d;
            if to.x >= lo.x && to.z >= lo.z && to.x < hi.x && to.z < hi.z {
                next.push_back((to, STEP));
            }
        }
    }
    if taken as f32 > share * b.solid as f32 {
        return if waits { Place::Later } else { Place::Never };
    }
    // what is in a wall or on others goes to the rest of it; turned, it goes
    // through a few cells more or fewer than it has
    over.extend(stacks.into_iter().flat_map(|s| s.1));
    let laid = bed.columns.iter().map(|c| c.of.len()).sum::<usize>();
    over.resize(b.solid.saturating_sub(laid), most);
    let mut spare = laid.saturating_sub(b.solid);
    while spare > 0 {
        let some: Vec<usize> = (0..bed.columns.len()).filter(|&i| bed.columns[i].high > 0).collect();
        for &i in some.iter().step_by((some.len() / spare).max(1)).take(spare) {
            let c = &mut bed.columns[i];
            c.of.pop();
            c.high -= 1;
            spare -= 1;
        }
    }
    while !over.is_empty() {
        let open: Vec<usize> = (0..bed.columns.len()).filter(|&i| bed.columns[i].room() > 0).collect();
        if open.is_empty() {
            return Place::Never;
        }
        let each = over.len().div_ceil(open.len());
        for i in open {
            let c = &mut bed.columns[i];
            let from = over.len() - each.min(c.room() as usize).min(over.len());
            c.put(over.drain(from..));
        }
    }
    bed.settle();
    let mut out: FastMap<([i32; 3], MaterialId), [u64; BRICK as usize]> = Default::default();
    // (what goes into one brick of one material, before it is noted)
    let mut some = ((IVec3::MAX, AIR), [0; BRICK as usize]);
    for c in bed.columns {
        for (y, m) in (c.foot.y..).zip(c.of) {
            let p = c.foot.with_y(y);
            let (brick, c) = (p.div_euclid(IVec3::splat(BRICK)), p.rem_euclid(IVec3::splat(BRICK)));
            if some.0 != (brick, m) {
                note(&mut out, some);
                some = ((brick, m), [0; BRICK as usize]);
            }
            some.1[c.z as usize] |= 1 << (c.x + BRICK * c.y);
        }
    }
    note(&mut out, some);
    let mut out: Vec<Patch> = out.into_iter().map(|((brick, material), cells)| Patch { brick: brick.into(), cells, material }).collect();
    out.sort_unstable_by_key(|p| (p.brick.to_array(), p.material));
    if out.iter().all(|p| world.is_loaded(p.brick * BRICK)) {
        Place::Here(out)
    } else {
        Place::Never
    }
}

const SIDES: [IVec3; 4] = [IVec3::X, IVec3::Z, IVec3::NEG_X, IVec3::NEG_Z];

/// A column of the land that a clod is laid down on.
struct Column {
    /// Its lowest cell that is free.
    foot: IVec3,
    /// So many cells are free from there on.
    free: i32,
    /// What lies there of the clod, from below, and how much is to.
    of: Vec<MaterialId>,
    high: i32,
    /// How much further up than its neighbours it may stand: such stuff is
    /// lumpy.
    lump: i32,
    /// Is it still to be seen to?
    waits: bool,
}

impl Column {
    fn room(&self) -> i32 {
        self.free - self.high
    }

    /// Where its top is, but for the lump there.
    fn level(&self) -> i32 {
        self.foot.y + self.high - self.lump
    }

    /// Put these on it, under the uppermost cell, which may be grass.
    fn put(&mut self, these: impl Iterator<Item = MaterialId>) {
        let top = self.of.pop();
        self.of.extend(these);
        self.of.extend(top);
        self.high = self.of.len() as i32;
    }
}

/// The ground that a clod can get to.
struct Bed<'a> {
    ground: Ground<'a>,
    others: Vec<&'a Other>,
    lo: IVec3,
    hi: IVec3,
    columns: Vec<Column>,
    /// Which of the columns is where in the box from `lo` to `hi`, from 1 on;
    /// 0 where it is not known yet, [`CLOSED`] where another body is.
    known: Vec<u32>,
}

const CLOSED: u32 = u32::MAX;

impl Bed<'_> {
    fn place(&self, x: i32, z: i32) -> usize {
        ((x - self.lo.x) + (self.hi.x - self.lo.x) * (z - self.lo.z)) as usize
    }

    /// The column over `foot`, for what comes down there from below `top`.
    /// If another body is in the way: is that a clod?
    fn open(&mut self, foot: IVec3, top: i32) -> Result<u32, bool> {
        let place = self.place(foot.x, foot.z);
        let up_to = self.hi.y.max(top);
        let mut free = self.ground.over(foot, up_to).unwrap_or(up_to);
        for o in &self.others {
            let Some(y) = o.lowest(foot, free) else { continue };
            if y < top {
                self.known[place] = CLOSED;
                return Err(o.clod());
            }
            free = y;
        }
        let i = self.columns.len() as u32;
        self.known[place] = i + 1;
        let lump = (crate::rng::hash2(0x4EA9, foot.x >> 2, foot.z >> 2) % 3) as i32;
        self.columns.push(Column { foot, free: free - foot.y, of: vec![], high: 0, lump, waits: false });
        Ok(i)
    }

    /// The column that something runs into from `from`, at whose side it is.
    fn beside(&mut self, from: IVec3) -> Option<u32> {
        // (it ends there: the box is a cell wider than where columns are)
        if from.x <= self.lo.x || from.z <= self.lo.z || from.x >= self.hi.x - 1 || from.z >= self.hi.z - 1 {
            return None;
        }
        match self.known[self.place(from.x, from.z)] {
            0 => {
                // (over a wall it may run later, when there is more of it)
                let Under::Land(y) = self.ground.under(from, 0) else { return None };
                self.open(from.with_y(y), from.y + 1).ok()
            }
            CLOSED => None,
            i => Some(i - 1),
        }
    }

    /// The lowest place `far` cells from column `i` that what is uppermost
    /// there may run down to, if it is steeper than 45 degrees to there:
    /// where it is, and its level.
    fn lower(&mut self, i: usize, far: i32) -> Option<(usize, i32)> {
        let (at, top, level) = (self.columns[i].foot, self.columns[i].foot.y + self.columns[i].high, self.columns[i].level());
        let turn = (at.x + at.z) as usize;
        let mut low = None;
        let mut least = level - far;
        'sides: for d in (0..4).map(|k| SIDES[(turn + k) % 4]) {
            let mut n = 0;
            for k in 1..=far {
                let Some(next) = self.beside(at.with_y(top - k) + d * k) else { continue 'sides };
                n = next as usize;
                // (it has to get in there under what is over it)
                let c = &self.columns[n];
                if c.level() > level || c.foot.y + c.free <= top - k {
                    continue 'sides;
                }
            }
            let c = &self.columns[n];
            if c.level() < least && c.room() > 0 {
                least = c.level();
                low = Some((n, least));
            }
        }
        low
    }

    /// What stands too steep runs down until it does not any more: such stuff
    /// stands at 45 degrees. First what is too steep over a few hands, then
    /// ever finer: from cell to cell alone a pile would take ten times as many
    /// steps to run apart.
    fn settle(&mut self) {
        let mut left = MOVES * self.columns.iter().map(|c| c.of.len()).sum::<usize>();
        for far in [16, 8, 4, 2, 1] {
            let mut next: std::collections::VecDeque<u32> = (0..self.columns.len() as u32).collect();
            self.columns.iter_mut().for_each(|c| c.waits = true);
            while let Some(i) = next.pop_front() {
                let i = i as usize;
                self.columns[i].waits = false;
                let mut ran = false;
                while self.columns[i].high > 0 && left > 0 {
                    left -= 1;
                    let Some((to, lower)) = self.lower(i, far) else { break };
                    let much = (self.columns[i].level() - lower - far + 1) / 2;
                    let much = much.min(self.columns[i].high).min(self.columns[to].room());
                    self.columns[i].high -= much;
                    let to_it = &mut self.columns[to];
                    to_it.high += much;
                    if !std::mem::replace(&mut to_it.waits, true) {
                        next.push_back(to as u32);
                    }
                    ran = true;
                }
                if ran {
                    let (at, level) = (self.columns[i].foot, self.columns[i].level());
                    for p in SIDES.map(|d| at + d * far) {
                        if p.x < self.lo.x || p.z < self.lo.z || p.x >= self.hi.x || p.z >= self.hi.z {
                            continue;
                        }
                        let n = self.known[self.place(p.x, p.z)];
                        if n == 0 || n == CLOSED {
                            continue;
                        }
                        let c = &mut self.columns[n as usize - 1];
                        if c.level() > level + far && c.high > 0 && !std::mem::replace(&mut c.waits, true) {
                            next.push_back(n - 1);
                        }
                    }
                }
            }
        }
        // where it is higher now it has got what is gone elsewhere
        let mut gone = vec![];
        for c in &mut self.columns {
            if c.high == 0 {
                gone.append(&mut c.of);
            } else if (c.high as usize) < c.of.len() {
                let end = c.of.len() - 1;
                gone.extend(c.of.drain(c.high as usize - 1..end));
            }
        }
        let mut gone = gone.into_iter();
        for c in &mut self.columns {
            c.put(gone.by_ref().take(c.high as usize - c.of.len()));
        }
    }
}

/// Put the cells of a brick with those that are there already.
fn note(out: &mut FastMap<([i32; 3], MaterialId), [u64; BRICK as usize]>, ((brick, m), cells): ((IVec3, MaterialId), [u64; BRICK as usize])) {
    if m != AIR {
        out.entry((brick.to_array(), m)).or_default().iter_mut().zip(cells).for_each(|(a, b)| *a |= b);
    }
}

/// Which cells of the land are taken, asked for column by column.
struct Ground<'a> {
    world: &'a World,
    /// The bricks from here on, so many each way.
    lo: IVec3,
    size: IVec3,
    /// Where the cells of each are in `bits`, from 2 on; 0 as long as nobody
    /// has asked, 1 for one that is not loaded.
    of: Vec<u32>,
    bits: Vec<[u64; BRICK as usize]>,
}

/// What is under a cell.
enum Under {
    /// Ground: the cell on it.
    Land(i32),
    /// The cell is in something, or the land ends before it.
    Wall,
    /// Nothing, as far as it may fall.
    Nothing,
}

impl<'a> Ground<'a> {
    /// That of the cells from `lo` to `hi`, and as far down as may be fallen.
    fn new(world: &'a World, lo: IVec3, hi: IVec3) -> Self {
        let lo = (lo - IVec3::Y * ((FALLS_M / VOXEL_M) as i32 + 1)) >> BRICK.ilog2();
        let size = (hi >> BRICK.ilog2()) + 1 - lo;
        Self { world, lo, size, of: vec![0; size.as_usizevec3().element_product()], bits: vec![] }
    }

    /// The cells of a brick that are taken; None if it is not loaded.
    fn brick(&mut self, brick: IVec3) -> Option<[u64; BRICK as usize]> {
        let read = |world: &World| world.brick(brick).map(|b| b.bits_where(&blocks_ray));
        let p = brick - self.lo;
        if p.cmplt(IVec3::ZERO).any() || p.cmpge(self.size).any() {
            return read(self.world);
        }
        // (those over each other lie side by side)
        let i = (p.y + self.size.y * (p.x + self.size.x * p.z)) as usize;
        if self.of[i] == 0 {
            self.of[i] = 1;
            if let Some(bits) = read(self.world) {
                self.bits.push(bits);
                self.of[i] = self.bits.len() as u32 + 1;
            }
        }
        (self.of[i] > 1).then(|| self.bits[self.of[i] as usize - 2])
    }

    /// `p`, or the free cell of its brick next to it if it is taken. The
    /// middle of a ball can be in the ground: to the solver that is made of
    /// whole bricks, and one that is not half full is open.
    fn open(&mut self, p: IVec3) -> IVec3 {
        let brick = p >> BRICK.ilog2();
        let Some(taken) = self.brick(brick) else { return p };
        let free = bits::cells(taken.map(|row| !row)).map(|c| brick * BRICK + c);
        free.min_by_key(|c| ((*c - p).length_squared(), c.to_array())).unwrap_or(p)
    }

    /// The cells of the column of `p` in its brick that are taken, a bit for
    /// each from below; None if it is not loaded.
    fn column(&mut self, p: IVec3) -> Option<u32> {
        let c = p & (BRICK - 1);
        let row = self.brick(p >> BRICK.ilog2())?[c.z as usize] >> c.x;
        Some((0..BRICK).fold(0, |all, y| all | ((row >> (BRICK * y)) as u32 & 1) << y))
    }

    /// The first cell that is taken from `p` up and below `up_to`.
    fn over(&mut self, p: IVec3, up_to: i32) -> Option<i32> {
        let mut y = p.y;
        while y < up_to {
            let foot = y & !(BRICK - 1);
            let taken = self.column(p.with_y(y)).unwrap_or(0) >> (y - foot);
            if taken != 0 {
                return Some(y + taken.trailing_zeros() as i32).filter(|&y| y < up_to);
            }
            y = foot + BRICK;
        }
        None
    }

    /// Go down from `p`; if that is in something, first up by up to `step`.
    fn under(&mut self, p: IVec3, step: i32) -> Under {
        let mut y = p.y;
        while let Some(taken) = self.column(p.with_y(y)).map(|c| c >> (y & (BRICK - 1))).filter(|c| c & 1 != 0) {
            y += taken.trailing_ones() as i32;
            if y > p.y + step {
                return Under::Wall;
            }
        }
        let least = p.y - (FALLS_M / VOXEL_M) as i32;
        // (the cells below `y` in its brick)
        loop {
            let foot = (y - 1) & !(BRICK - 1);
            let Some(taken) = self.column(p.with_y(foot)) else { return Under::Wall };
            let below = taken & ((1u32 << (y - foot)) - 1);
            y = if below != 0 { foot + 32 - below.leading_zeros() as i32 } else { foot };
            if y < least {
                return Under::Nothing;
            }
            if below != 0 {
                return Under::Land(y);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::{DIRT, GRASS, STONE};

    /// Where another body lies the clod does not go: it leaves its place to
    /// one that lies beside it under its edge, and waits on one that carries
    /// it. (Laid down all the same it filled the place of the lower one, which
    /// then fell and fell inside the ground.)
    #[test]
    fn a_clod_leaves_others_their_place() {
        let mut w = World::with_chunks(IVec3::splat(4));
        w.fill_box(IVec3::ZERO, IVec3::new(128, 20, 128), STONE);
        let block = |id: u64, at: Vec3, turn: f32| {
            let cells: Vec<_> = (0..40 * 40 * 40).map(|i| (IVec3::new(i % 40, i / 40 % 40, i / 1600), DIRT)).collect();
            let mut b = VoxelBody::from_world_cells(id, &cells);
            (b.pos, b.rot) = (at, glam::Quat::from_rotation_z(turn));
            b
        };
        let lower = block(1, Vec3::new(20.0, 20.0, 40.0), 0.0);
        let under = |clod: bool| vec![Other::new(&lower, clod)];
        let upper = block(2, Vec3::new(25.0, 60.0, 42.0), 0.0);
        assert!(matches!(lay_down(&w, &upper, &under(true), ON_OTHERS), Place::Later));
        assert!(matches!(lay_down(&w, &upper, &under(false), ON_OTHERS), Place::Never));
        // it leans on the lower one with an edge
        for (clod, x) in [(false, 54.0), (true, 40.0)] {
            let beside = block(3, Vec3::new(x, 55.0, 40.0), -0.8);
            let Place::Here(laid) = lay_down(&w, &beside, &under(clod), ON_OTHERS) else { panic!("most of it lies on the ground") };
            assert_eq!(laid.iter().map(|p| crate::bits::count(&p.cells)).sum::<usize>(), beside.solid);
            for c in laid.iter().flat_map(|p| crate::bits::cells(p.cells).map(|c| p.brick * BRICK + c)) {
                let at = c.as_vec3() + 0.5;
                let taken = if clod {
                    at.distance(lower.com_world()) < crate::physics::grain(lower.solid) - 2.0
                } else {
                    lower.get((at - lower.pos).floor().as_ivec3()) != AIR
                };
                assert!(!taken, "{c} is taken");
            }
        }
    }

    /// A clod that hangs over the end of the land is laid down on the land.
    /// (For what there was nothing under it stayed a body for good.)
    #[test]
    fn a_clod_at_the_end_of_the_land_lies_on_it() {
        let mut w = World::with_chunks(IVec3::new(4, 3, 4));
        w.fill_box(IVec3::ZERO, IVec3::new(128, 20, 128), STONE);
        for (x, z) in [(-9, 50), (117, 50), (-9, -9)] {
            let b = cube(IVec3::new(x, 20, z), 20, DIRT);
            let Place::Here(laid) = lay_down(&w, &b, &[], ON_OTHERS) else { panic!("there is ground under its middle at {x} {z}") };
            assert_eq!(laid.iter().map(|p| crate::bits::count(&p.cells)).sum::<usize>(), b.solid);
            assert!(laid.iter().all(|p| w.is_loaded(p.brick * BRICK)), "some of it lies beyond the land at {x} {z}");
        }
    }

    /// The solver lets a clod go where there is little in the way, and so its
    /// middle may be in a thin thing that stands there. It is laid down beside
    /// that. (It was taken to be in a wall, and stayed a body for good.)
    #[test]
    fn a_clod_with_its_middle_in_a_post_lies_round_it() {
        let mut w = World::with_chunks(IVec3::splat(4));
        w.fill_box(IVec3::ZERO, IVec3::new(128, 24, 128), STONE);
        w.fill_box(IVec3::new(66, 24, 65), IVec3::new(69, 70, 68), STONE);
        let b = cube(IVec3::new(62, 24, 62), 9, DIRT);
        assert!(blocks_ray(w.material(b.com_world().floor().as_ivec3())));
        let Place::Here(laid) = lay_down(&w, &b, &[], ON_OTHERS) else { panic!("there is ground round the post") };
        assert_eq!(laid.iter().map(|p| crate::bits::count(&p.cells)).sum::<usize>(), b.solid);
        assert!(heights(&w, &laid).values().all(|&top| top < 40), "it stands up the post");
    }

    /// How high it lies in each column, over what was there.
    fn heights(world: &World, laid: &[Patch]) -> std::collections::BTreeMap<(i32, i32), i32> {
        let mut tops = std::collections::BTreeMap::new();
        for c in laid.iter().flat_map(|p| crate::bits::cells(p.cells).map(|c| p.brick * BRICK + c)) {
            assert!(!blocks_ray(world.material(c)), "{c} is taken");
            let top = tops.entry((c.x, c.z)).or_insert(c.y + 1);
            *top = (*top).max(c.y + 1);
        }
        tops
    }

    /// What of a clod is in the wall that it lies against comes to lie before
    /// the wall, neither on it nor behind it, and stands no steeper than such
    /// stuff does. (Every column went up through what it was in: snow stood in
    /// spikes on a roof, and on the tip of a rod of iron.)
    #[test]
    fn a_clod_against_a_wall_lies_before_it() {
        let mut w = World::with_chunks(IVec3::new(8, 5, 5));
        w.fill_box(IVec3::ZERO, IVec3::new(256, 20, 160), STONE);
        // a wall with a room behind it, a roof over that, and a thin rod
        w.fill_box(IVec3::new(100, 20, 0), IVec3::new(112, 90, 160), STONE);
        w.fill_box(IVec3::new(94, 90, 0), IVec3::new(256, 96, 160), STONE);
        w.fill_box(IVec3::new(78, 20, 80), IVec3::new(82, 140, 84), STONE);
        let cells: Vec<_> = (0..40 * 44 * 48).map(|i| (IVec3::new(i % 40, i / 40 % 44, i / (40 * 44)), DIRT)).collect();
        for turn in [0.0, 0.5, 1.2] {
            let mut b = VoxelBody::from_world_cells(1, &cells);
            b.rot = glam::Quat::from_euler(glam::EulerRot::XYZ, turn, 0.6 * turn, -0.4 * turn);
            b.pos += Vec3::new(88.0, 42.0, 78.0) - b.com_world();
            let Place::Here(laid) = lay_down(&w, &b, &[], ON_OTHERS) else { panic!("there is ground before the wall") };
            assert_eq!(laid.iter().map(|p| crate::bits::count(&p.cells)).sum::<usize>(), b.solid);
            let tops = heights(&w, &laid);
            for (&(x, z), &top) in &tops {
                assert!(x < 100, "turned by {turn}, it lies in or behind the wall at {x} {z}");
                assert!(top < 80, "turned by {turn}, it stands {top} high at {x} {z}");
                for (a, b) in [(x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)] {
                    let beside = tops.get(&(a, b)).copied().unwrap_or(20);
                    assert!(top - beside <= 3 || blocks_ray(w.material(IVec3::new(a, top - 1, b))), "turned by {turn}, {} steep at {x} {z}", top - beside);
                }
            }
        }
    }

    /// A clod on a steep roof runs down it and off its eaves.
    #[test]
    fn a_clod_runs_off_a_steep_roof() {
        let mut w = World::with_chunks(IVec3::new(8, 8, 5));
        w.fill_box(IVec3::ZERO, IVec3::new(256, 20, 160), STONE);
        // (five up for four along)
        for x in 80..200 {
            let y = 80 + (x - 80) * 5 / 4;
            w.fill_box(IVec3::new(x, y - 8, 0), IVec3::new(x + 1, y, 160), STONE);
        }
        let cells: Vec<_> = (0..24 * 24 * 24).map(|i| (IVec3::new(i % 24, i / 24 % 24, i / 576), DIRT)).collect();
        let mut b = VoxelBody::from_world_cells(1, &cells);
        b.pos += Vec3::new(100.0, 80.0 + 25.0 + 14.0, 80.0) - b.com_world();
        let Place::Here(laid) = lay_down(&w, &b, &[], ON_OTHERS) else { panic!("there is ground under the eaves") };
        // (it may run in under the eaves, too)
        let on = heights(&w, &laid).into_iter().filter(|(_, top)| *top > 80).collect::<Vec<_>>();
        let up = laid.iter().flat_map(|p| crate::bits::cells(p.cells).map(|c| (p.brick * BRICK + c).y)).filter(|&y| y >= 72).count();
        assert!(up * 20 < b.solid, "{up} of {} cells are still on the roof, in {} columns", b.solid, on.len());
        assert!(on.iter().all(|(at, _)| at.0 < 125), "it went up the roof");
    }

    /// A cube of earth or stone, `n` cells a side.
    fn cube(at: IVec3, n: i32, m: MaterialId) -> VoxelBody {
        let cells: Vec<_> = (0..n * n * n).map(|i| (at + IVec3::new(i % n, i / n % n, i / (n * n)), m)).collect();
        VoxelBody::from_world_cells(0, &cells)
    }

    /// Clods of earth at these places of a field 20 cells high, that flow for
    /// half a second.
    fn clods(at: &[IVec3]) -> (Sim, Vec<u64>) {
        let mut w = World::with_chunks(IVec3::new(12, 3, 4));
        w.fill_box(IVec3::ZERO, IVec3::new(384, 20, 128), STONE);
        let mut s = Sim::new(w);
        let ids: Vec<u64> = at.iter().map(|&at| s.spawn_body(cube(at, 24, DIRT))).collect();
        s.nature.flowing.extend(ids.iter().map(|&id| crate::nature::Clod { id, until: 30, tries: 0 }));
        (s, ids)
    }

    /// What gets in the way of a clod while it is laid down holds up that one
    /// and no other. (All that were laid down after it had to be so again: of
    /// a slope that slid that was half of the work.)
    #[test]
    fn what_is_in_the_way_of_one_holds_up_no_other() {
        let (mut s, ids) = clods(&[40, 160, 280].map(|x| IVec3::new(x, 20, 50)));
        while s.heaping.is_none() {
            s.step();
            assert!(s.tick < 300, "they lie, and nobody sees to it");
        }
        s.spawn_body(cube(IVec3::new(29, 20, 58), 8, STONE));
        while s.heaping.as_ref().is_some_and(|h| h.at >= s.tick) && s.bodies.len() == 4 {
            s.step();
        }
        assert!(s.bodies.iter().any(|b| b.id == ids[0]), "it was laid into what is in its way");
        assert!(!s.bodies.iter().any(|b| ids[1..].contains(&b.id)), "the others had to wait for it");
    }

    /// What is heaped up is ground to all at once: a clod that lies on another
    /// lies on what that one has become.
    #[test]
    fn what_a_clod_became_carries_the_next() {
        let (mut s, ids) = clods(&[IVec3::new(100, 20, 50), IVec3::new(112, 60, 56)]);
        let place = |s: &Sim, id: u64| s.bodies.iter().find(|b| b.id == id).map(VoxelBody::com_world);
        while place(&s, ids[0]).is_some() {
            s.step();
            assert!(s.tick < 600, "the lower one is still a body");
        }
        while let Some(at) = place(&s, ids[1]) {
            s.step();
            assert!(s.rigid.terrain_in_sync(&s.world), "tick {}", s.tick);
            let Some(to) = place(&s, ids[1]) else { break };
            assert!((to.y - at.y).abs() < 6.0, "it was put from {at} to {to}");
            assert!(s.tick < 1200, "the upper one is still a body at {to}");
        }
        assert_eq!(s.counters.bodies_surfaced, 0, "it sank into what the other became");
    }

    /// A clod at any angle fills as many cells as it has, all of them on
    /// something, also if there is nothing of it in its middle.
    #[test]
    fn a_clod_becomes_as_much_ground() {
        let mut w = World::with_chunks(IVec3::splat(4));
        w.fill_box(IVec3::ZERO, IVec3::new(128, 20, 128), STONE);
        w.fill_box(IVec3::new(60, 20, 0), IVec3::new(128, 27, 128), STONE);
        let cells: Vec<_> =
            (0..45 * 33 * 39).map(|i| IVec3::new(i % 45, i / 45 % 33, i / (45 * 33))).map(|p| (p, if p.y == 32 { GRASS } else { DIRT })).collect();
        let ring: Vec<_> = cells.iter().copied().filter(|(p, _)| (p.x - 22).abs() > 6 || (p.z - 19).abs() > 6).collect();
        for (cells, turn) in [0.0, 0.4, 1.1, 2.7].into_iter().flat_map(|t| [(&cells, t), (&ring, t), (&ring, 0.02 * t)]) {
            let mut b = VoxelBody::from_world_cells(1, cells);
            b.pos = Vec3::new(55.0, 30.0, 60.0);
            b.rot = glam::Quat::from_euler(glam::EulerRot::XYZ, turn, 0.7 * turn, -0.3 * turn);
            let Place::Here(laid) = lay_down(&w, &b, &[], ON_OTHERS) else { panic!("it has ground under it") };
            let mut land = w.snapshot();
            let p = land.prepare_patches(laid.clone(), Told::Solid);
            land.apply_patches(p);
            let now = laid.iter().map(|p| crate::bits::count(&p.cells)).sum::<usize>();
            assert_eq!(now, b.solid, "turned by {turn}");
            for p in &laid {
                for c in crate::bits::cells(p.cells) {
                    assert!(blocks_ray(land.material(p.brick * BRICK + c - IVec3::Y)), "it hangs in the air");
                }
            }
        }
    }
}
