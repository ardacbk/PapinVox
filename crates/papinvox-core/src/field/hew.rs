//! Axe work. Each blow takes a wedge out of the weakest section in reach.
//! Once too little wood is left to carry the piece, the rest tears along
//! its fibres and leaves splinters on both sides instead of a flat cut.
use super::*;

/// Wood left standing, in percent of the sound section, that still holds.
const HINGE: usize = 9;

// Planes to compare, up and down the grain.
fn levels(step: i32) -> impl Iterator<Item = i32> {
    let r = crate::res();
    (-3 * r..=3 * r).step_by(step as usize)
}

// One transverse plane of the piece, sampled around the line of the blow.
struct Section {
    entry: IVec3,
    /// Side coordinates of the connected wood, and where it was found.
    cells: Vec<(i32, i32)>,
}

struct Frame<'a, F: Fn(IVec3) -> MaterialId> {
    get: &'a F,
    wood: &'a dyn Fn(MaterialId) -> bool,
    /// Grain direction and the two axes across it.
    axes: [usize; 3],
    reach: i32,
}

impl<F: Fn(IVec3) -> MaterialId> Frame<'_, F> {
    fn solid(&self, p: IVec3) -> bool {
        (self.wood)((self.get)(p))
    }

    fn cell(&self, at: IVec3, a: i32, b: i32, along: i32) -> IVec3 {
        let mut p = at;
        p[self.axes[0]] += along;
        p[self.axes[1]] += a;
        p[self.axes[2]] += b;
        p
    }

    fn slot(&self, a: i32, b: i32) -> Option<usize> {
        let side = 2 * self.reach + 1;
        let (a, b) = (a + self.reach, b + self.reach);
        ((0..side).contains(&a) && (0..side).contains(&b)).then(|| (b * side + a) as usize)
    }

    /// Where the blow meets the wood of the plane `along` cells up the grain.
    fn entry(&self, at: IVec3, dir: IVec3, along: i32) -> Option<IVec3> {
        let start = self.cell(at, 0, 0, along);
        let mut flat = dir;
        flat[self.axes[0]] = 0;
        let long = flat.abs().max_element();
        if long == 0 {
            return self.solid(start).then_some(start);
        }
        let step = |t: i32| start + IVec3::from_array([0, 1, 2].map(|i| (2 * flat[i] * t + long).div_euclid(2 * long)));
        let far = 8 * crate::res();
        if self.solid(start) {
            let back = (1..=far).find(|&t| !self.solid(step(-t))).unwrap_or(1);
            Some(step(1 - back))
        } else {
            (1..=far).map(step).find(|&p| self.solid(p))
        }
    }

    fn section(&self, at: IVec3, dir: IVec3, along: i32, seen: &mut [u32], mark: u32) -> Option<Section> {
        let entry = self.entry(at, dir, along)?;
        let a0 = entry[self.axes[1]] - at[self.axes[1]];
        let b0 = entry[self.axes[2]] - at[self.axes[2]];
        let mut cells = vec![(a0, b0)];
        *seen.get_mut(self.slot(a0, b0)?)? = mark;
        let mut read = 0;
        while let Some(&(a, b)) = cells.get(read) {
            read += 1;
            for (a, b) in [(a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)] {
                let Some(i) = self.slot(a, b) else { continue };
                if seen[i] != mark && a * a + b * b <= self.reach * self.reach && self.solid(self.cell(at, a, b, along)) {
                    seen[i] = mark;
                    cells.push((a, b));
                }
            }
        }
        Some(Section { entry, cells })
    }

    fn open_or(&self, gone: &FastSet<IVec3>, at: IVec3, a: i32, b: i32, along: i32) -> bool {
        let p = self.cell(at, a, b, along);
        gone.contains(&p) || !self.solid(p)
    }

    /// A notch can part a section into islands, and the blow meets one of
    /// them or passes between. Everything that stands within the outline of
    /// the soundest section still carries the piece, so count it as well.
    /// The planes here are close enough to meet the notch of the blow
    /// before, even when the player looks down at it.
    fn complete(&self, at: IVec3, dir: IVec3, sections: &mut Vec<(i32, Section)>, seen: &mut [u32]) {
        let Some(outline) = sections.iter().max_by_key(|s| s.1.cells.len()).map(|s| s.1.cells.clone()) else { return };
        let [_, ka, kb] = self.axes;
        for (along, mark) in levels((crate::res() / 4).max(1)).zip(1000..) {
            let known = sections.iter().position(|s| s.0 == along);
            for &(a, b) in known.iter().flat_map(|&j| &sections[j].1.cells) {
                if let Some(slot) = self.slot(a, b) {
                    seen[slot] = mark;
                }
            }
            let fresh = |&(a, b): &(i32, i32)| self.slot(a, b).is_some_and(|j| seen[j] != mark) && self.solid(self.cell(at, a, b, along));
            let more: Vec<(i32, i32)> = outline.iter().copied().filter(fresh).collect();
            if let Some(j) = known {
                sections[j].1.cells.extend(more);
            } else {
                // The island nearest to the line of the blow, front first.
                let nearest = more.iter().min_by_key(|&&(a, b)| dir[ka] * a + dir[kb] * b + 2 * (dir[kb] * a - dir[ka] * b).abs());
                if let Some(&(a, b)) = nearest {
                    sections.push((along, Section { entry: self.cell(at, a, b, along), cells: more }));
                }
            }
        }
    }
}

// The grain runs along the longest stretch of wood through the blow.
// Chopping straight at an end cuts across it instead of down its length.
fn grain_axis(solid: impl Fn(IVec3) -> bool, at: IVec3, dir: IVec3) -> usize {
    let len2 = dir.length_squared();
    let limit = FELL_DM * crate::res();
    (0..3)
        .filter(|&k| 25 * dir[k] * dir[k] < 16 * len2)
        .max_by_key(|&k| {
            let run = |s: i32| (1..limit).take_while(|&t| solid(at + IVec3::AXES[k] * (s * t))).count();
            // Ties go to an upright trunk.
            (run(1) + run(-1), k == 1)
        })
        .unwrap_or(1)
}

/// Cells taken out by one blow of size `bite` at `at`, travelling along
/// `dir`. A break opens by `gap` cells. The second value tells whether the piece broke there.
pub(crate) fn blow(
    get: &impl Fn(IVec3) -> MaterialId,
    wood: &dyn Fn(MaterialId) -> bool,
    at: IVec3,
    dir: IVec3,
    bite: i32,
    gap: i32,
) -> (Vec<IVec3>, Option<(usize, i32)>) {
    if dir == IVec3::ZERO || dir.abs().max_element() > 1024 || !wood(get(at)) {
        return (vec![], None);
    }
    let r = crate::res();
    let k = grain_axis(|p| wood(get(p)), at, dir);
    let frame = Frame { get, wood, axes: [k, (k + 1) % 3, (k + 2) % 3], reach: FELL_DM * r };
    let side = (2 * frame.reach + 1) as usize;
    let mut seen = vec![0_u32; side * side];
    let mut sections: Vec<(i32, Section)> =
        levels(r).zip(1..).filter_map(|(along, mark)| frame.section(at, dir, along, &mut seen, mark).map(|s| (along, s))).collect();
    frame.complete(at, dir, &mut sections, &mut seen);
    // The middle one: spreading roots or a fork would make any trunk above
    // them look thin, and a notch makes its own section small.
    let mut sizes: Vec<usize> = sections.iter().map(|s| s.1.cells.len()).collect();
    sizes.sort_unstable();
    let sound = sizes.get(sizes.len() / 2).copied().unwrap_or(0);
    // Follow a notch that is already there rather than start beside it.
    let Some((along, cut)) = sections.iter().min_by_key(|(o, s)| s.cells.len() + sound * o.unsigned_abs() as usize / (12 * r) as usize) else {
        return (vec![], None);
    };
    let along = *along;
    let [_, ka, kb] = frame.axes;
    let (ea, eb) = (cut.entry[ka] - at[ka], cut.entry[kb] - at[kb]);
    let (da, db) = (dir[ka] as f32, dir[kb] as f32);
    let len = (da * da + db * db).sqrt();
    let (da, db) = if len > 0. { (da / len, db / len) } else { (0., 0.) };
    let (ga, gb) = (at[ka], at[kb]);
    // Bundles of fibre chip off unevenly. Keyed to world or body cells, so
    // the next blow meets the same grain.
    let fibre = |a: i32, b: i32, span: i32| grain(5 * (ga + a) + 2 * (gb + b), 5 * (gb + b) - 2 * (ga + a), (5 * span).max(2)) as f32 / 128.;
    let pressure = |a: i32, b: i32| {
        let (x, y) = ((a - ea) as f32, (b - eb) as f32);
        let across = x * db - y * da;
        let deep = x * da + y * db;
        // A blade is wider than the cut is deep.
        (deep * deep + across * across * 0.07).sqrt() * (1. + 0.24 * fibre(a, b, r / 2) + 0.15 * fibre(a, b, r * 3 / 2))
    };
    let mut depths: Vec<f32> = cut.cells.iter().map(|&(a, b)| pressure(a, b)).collect();
    let share = (sound * (40 * bite / (10 * r)).clamp(4, 40) as usize / 100).max((r * r) as usize);
    depths.sort_unstable_by(f32::total_cmp);
    let depth = depths[share.min(depths.len()) - 1].clamp(0.5, bite as f32);
    // The lower cheek of the notch is flat, the upper one slopes.
    let high = bite;
    let inside = |a: i32, b: i32, c: i32| {
        let rough = 1. + 0.22 * grain(3 * c + 7 * (ga + a), 3 * c + 7 * (gb + b), (4 * r).max(3)) as f32 / 128.;
        pressure(a, b) + c.abs() as f32 * if c > 0 { 1.05 } else { 2.1 } * rough <= depth
    };
    let mut gone = FastSet::default();
    // The blade spans a hole that is already there, to both sides of it.
    let mut open: Vec<(i32, i32, i32)> = cut.cells.iter().filter(|&&(a, b)| inside(a, b, 0)).map(|&(a, b)| (a, b, 0)).collect();
    while let Some((a, b, c)) = open.pop() {
        let p = frame.cell(at, a, b, along + c);
        if c.abs() > high || (a - ea).abs().max((b - eb).abs()) > 4 * bite || !inside(a, b, c) || !frame.solid(p) || !gone.insert(p) {
            continue;
        }
        open.extend([(a - 1, b, c), (a + 1, b, c), (a, b - 1, c), (a, b + 1, c), (a, b, c - 1), (a, b, c + 1)]);
    }
    // Chips fly off the cheeks as well, so the mouth of the notch opens a
    // little further with every blow: a wedge whose tip is the deepest cut.
    let ahead = |a: i32, b: i32| a as f32 * da + b as f32 * db;
    let columns: FastSet<(i32, i32)> = sections.iter().flat_map(|s| s.1.cells.iter().copied()).collect();
    let fresh = cut.cells.iter().filter(|&&(a, b)| gone.contains(&frame.cell(at, a, b, along)));
    let tip = fresh.map(|&(a, b)| ahead(a, b)).fold(f32::MIN, f32::max);
    let mut chips = vec![];
    for (a, b) in columns {
        let side = ((a - ea) as f32 * db - (b - eb) as f32 * da).abs();
        let back = (tip - ahead(a, b)) * (1. + 0.35 * fibre(a, b, r / 2) + 0.2 * fibre(a, b, r));
        // The mouth narrows towards its corners, like an eye.
        let back = back * (1. - (side / (4. * depth)).powi(2));
        if back <= 0. || !frame.open_or(&gone, at, a, b, along) {
            continue;
        }
        for (way, most) in [(1, (0.62 * back).min(2.4 * r as f32)), (-1, (0.45 * back).min(1.7 * r as f32))] {
            let Some(skin) = (1..=most as i32).find(|&c| !frame.open_or(&gone, at, a, b, along + way * c)) else { continue };
            let flake = skin + (r / 2).max(1);
            chips.extend((skin..=(most as i32).min(flake)).map(|c| frame.cell(at, a, b, along + way * c)).filter(|&p| frame.solid(p)));
        }
    }
    gone.extend(chips);
    let left = cut.cells.iter().filter(|&&(a, b)| !gone.contains(&frame.cell(at, a, b, along))).count();
    if left * 100 > sound * HINGE {
        return (gone.into_iter().collect(), None);
    }
    // Height of the tear over every column of the piece. Lower wood stays
    // below `lo`, upper wood above `hi`. Sides that are already open keep
    // their gap. Raise `hi` next to a splinter so that none of it bridges.
    const NONE: (i32, i32) = (i32::MAX, i32::MIN);
    let mut tear = vec![NONE; side * side];
    let reach = 4 * r;
    let mut columns = vec![];
    for (a, b) in sections.iter().flat_map(|s| s.1.cells.iter().copied()) {
        let Some(i) = frame.slot(a, b) else { continue };
        if tear[i] != NONE {
            continue;
        }
        let open = |c: i32| {
            let p = frame.cell(at, a, b, along + c);
            gone.contains(&p) || !frame.solid(p)
        };
        tear[i] = if open(0) {
            let lo = (1..=reach).find(|&c| !open(-c)).map_or(-reach, |c| 1 - c);
            let hi = (1..=reach).find(|&c| !open(c)).map_or(reach, |c| c - 1);
            (lo, hi)
        } else {
            let h = (0.35 + 1.25 * fibre(a, b, r) + 0.95 * fibre(a, b, (r / 3).max(1))) * r as f32;
            let lo = h.round() as i32;
            (lo, lo + gap.max(1) - 1)
        };
        columns.push((a, b, i));
    }
    for &(a, b, i) in &columns {
        let (lo, mut hi) = tear[i];
        for (a, b) in [(a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)] {
            if let Some((z, _)) = frame.slot(a, b).map(|j| tear[j]).filter(|t| *t != NONE) {
                hi = hi.max(z - 1);
            }
        }
        for c in lo..=hi {
            let p = frame.cell(at, a, b, along + c);
            if frame.solid(p) {
                gone.insert(p);
            }
        }
    }
    (gone.into_iter().collect(), Some((k, at[k] + along)))
}

/// Round wood that the cut lays bare. It shows pale under the dark bark.
pub(crate) fn skin(gone: &[IVec3], get: &impl Fn(IVec3) -> MaterialId) -> Vec<IVec3> {
    let cut: FastSet<IVec3> = gone.iter().copied().collect();
    let mut bare: Vec<IVec3> =
        gone.iter().flat_map(|&p| FACES.map(|d| p + d)).filter(|p| !cut.contains(p) && matches!(get(*p), LOG | BARK_BIRCH | BARK_PINE | BARK_PLANE)).collect();
    bare.sort_unstable_by_key(|p| (p.z, p.y, p.x));
    bare.dedup();
    bare
}

/// One blow at standing timber, and whether the trunk gave way. Planks next to a trunk are another piece.
pub(super) fn standing(world: &World, at: IVec3, dir: IVec3, bite: i32) -> (Writes, bool) {
    let start = world.material(at);
    if !timber(start) {
        return (vec![], false);
    }
    let last = std::cell::Cell::new((IVec3::MAX, None));
    let get = |p: IVec3| {
        let (c, l) = split_cell(p);
        if last.get().0 != c {
            last.set((c, world.chunk(c)));
        }
        last.get().1.map_or(AIR, |ch: &Chunk| ch.get(l))
    };
    let wood = |m| timber(m) && (m == PLANKS) == (start == PLANKS);
    let (gone, broke) = blow(&get, &wood, at, dir, bite, crate::res() / 2);
    let bare = skin(&gone, &get);
    (gone.into_iter().map(|p| (p, AIR)).chain(bare.into_iter().map(|p| (p, HEARTWOOD))).collect(), broke.is_some())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::VoxelBody;
    use crate::sim::{parse_replay, write_replay, Command, Sim};
    use glam::{Quat, Vec3};

    fn trunk(radius: i32) -> World {
        let mut w = World::with_chunks(IVec3::new(3, 3, 3));
        w.fill_box(IVec3::ZERO, IVec3::new(96, 10, 96), DIRT);
        for z in -radius..=radius {
            for x in -radius..=radius {
                if x * x + z * z <= radius * radius {
                    let p = IVec3::new(48 + x, 10, 48 + z);
                    w.fill_box(p, p.with_y(60) + IVec3::new(1, 0, 1), LOG);
                }
            }
        }
        w
    }

    // Swing at the first wood on a fixed line until the trunk comes loose.
    fn fell(sim: &mut Sim, y: i32, bite: i32) -> usize {
        for n in 1..60_u64 {
            // The blade also catches what stands beside the line.
            let near = [0, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6, 8, -8].into_iter().flat_map(|z| (20..80).map(move |x| IVec3::new(x, y, 48 + z)));
            let Some(at) = near.into_iter().find(|&p| matches!(sim.world.material(p), LOG | HEARTWOOD)) else { return n as usize - 1 };
            sim.submit(Command::Stroke { op_id: n, at, radius: bite, mode: Stroke::Hew { dir: IVec3::new(60, -14, 9) } });
            for _ in 0..12 {
                sim.step();
            }
            if !sim.bodies.is_empty() {
                return n as usize;
            }
        }
        panic!("the trunk never fell");
    }

    #[test]
    fn several_blows_fell_a_trunk_and_a_thick_one_takes_more() {
        let mut counts = vec![];
        for radius in [2, 4, 8] {
            let mut sim = Sim::new(trunk(radius));
            let total = sim.world.material_counts()[&LOG];
            counts.push(fell(&mut sim, 22, 3));
            let b = &sim.bodies[0];
            assert!(b.solid as u64 > total / 2, "the upper trunk must fall whole");
            assert!(timber(sim.world.material(IVec3::new(48, 14, 48))), "the stump stays");
        }
        assert!((4..=12).contains(&counts[0]), "{counts:?}");
        assert!(counts[2] > counts[0], "{counts:?}");
        let mut sim = Sim::new(trunk(4));
        assert!(fell(&mut sim, 22, 5) < counts[1].max(3));
    }

    #[test]
    fn a_break_leaves_an_uneven_stump() {
        let mut sim = Sim::new(trunk(7));
        fell(&mut sim, 24, 4);
        let top = |x: i32, z: i32| (10..70).rev().find(|&y| timber(sim.world.material(IVec3::new(x, y, z))));
        let tops: FastSet<i32> = (41..=55).flat_map(|x| (41..=55).map(move |z| (x, z))).filter_map(|(x, z)| top(x, z)).collect();
        assert!(tops.len() >= 3, "{tops:?}");
    }

    #[test]
    fn a_blow_spares_the_ground_and_the_next_tree() {
        let mut w = trunk(3);
        w.fill_box(IVec3::new(53, 10, 44), IVec3::new(58, 60, 52), PLANKS);
        let before = w.material_counts();
        let mut sim = Sim::new(w);
        fell(&mut sim, 12, 5);
        let after = sim.world.material_counts();
        assert_eq!(after[&DIRT], before[&DIRT]);
        assert_eq!(after[&PLANKS], before[&PLANKS]);
    }

    #[test]
    fn a_hull_is_holed_before_it_breaks_and_the_log_replays() {
        let mut cells = vec![];
        for x in 0..26 {
            for z in 0..14 {
                for y in 0..6 {
                    if y < 2 || z == 0 || z == 13 {
                        cells.push((IVec3::new(x, y, z), if y < 2 { PLANKS } else { LOG }));
                    }
                }
            }
        }
        let run = |commands: Option<Vec<_>>| {
            let mut sim = Sim::new(trunk(1));
            sim.spawn_body(VoxelBody::from_local(0, IVec3::new(26, 6, 14), &cells, Vec3::new(10., 12., 10.), Quat::IDENTITY));
            let replay = commands.is_some();
            for c in commands.into_iter().flatten() {
                sim.submit_timed(c);
            }
            let mut blows = 0;
            for _ in 0..30 {
                if !replay && sim.bodies.len() == 1 {
                    let b = &sim.bodies[0];
                    let hit = (0..14).flat_map(|z| [5, 4, 3, 2, 1, 0].map(|y| IVec3::new(12, y, z))).find(|&p| b.get(p) != AIR);
                    if let Some(local) = hit {
                        sim.submit(Command::Hew { body: 1, local, dir: IVec3::new(0, -20, 60), bite: 3 });
                        blows += 1;
                    }
                }
                sim.step();
            }
            (sim, blows)
        };
        let (sim, blows) = run(None);
        assert!((6..=20).contains(&blows), "{blows}");
        assert!(sim.bodies.len() >= 2);
        let log = parse_replay(&write_replay(&sim.log)).unwrap();
        assert_eq!(log, sim.log);
        assert_eq!(run(Some(log)).0.digest(), sim.digest());
    }

    #[test]
    fn a_hole_through_the_middle_does_not_count_as_a_break() {
        let mut w = trunk(12);
        // Two sound webs stand beside an opened notch with a loose sliver.
        w.fill_box(IVec3::new(0, 29, 42), IVec3::new(96, 32, 55), AIR);
        w.fill_box(IVec3::new(47, 29, 48), IVec3::new(48, 32, 49), LOG);
        let (writes, broke) = standing(&w, IVec3::new(47, 30, 48), IVec3::new(64, -10, 0), 3);
        assert!(!broke && !writes.is_empty());
        let mut w = trunk(12);
        w.fill_box(IVec3::new(0, 29, 37), IVec3::new(96, 32, 96), AIR);
        assert!(standing(&w, IVec3::new(48, 30, 36), IVec3::new(64, -10, 0), 3).1);
    }
}
