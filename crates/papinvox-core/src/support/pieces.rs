//! What a hole leaves of something that hung together.

use super::bricks::{first, flood, grow, spill, CellSet, WAYS};
use crate::bits::{and, any, block, count, less, meet, or, Bits, NONE};
use crate::fasthash::FastMap;
use crate::world::BRICK;
use glam::IVec3;

/// Cells found to be joined to each other so far.
#[derive(Default)]
struct Group {
    cells: Vec<(IVec3, Bits)>,
    /// Those whose neighbours in the next bricks are yet to be looked at.
    open: Vec<(IVec3, Bits)>,
    /// The group that took it in.
    into: Option<u32>,
}

/// Cells of a brick, and the group that found them.
type Found = (Bits, u32);

#[derive(Default)]
struct Groups {
    all: Vec<Group>,
    /// What was found in each brick: first, and since.
    found: FastMap<IVec3, (Found, Vec<Found>)>,
}

impl Groups {
    fn root(&self, mut g: u32) -> u32 {
        while let Some(next) = self.all[g as usize].into {
            g = next;
        }
        g
    }

    /// Two groups are one. The one with less in it goes into the other.
    fn join(&mut self, a: u32, b: u32) -> u32 {
        let size = |g: u32| self.all[g as usize].cells.len();
        let (keep, gone) = if (size(a), b) >= (size(b), a) { (a, b) } else { (b, a) };
        let was = std::mem::replace(&mut self.all[gone as usize], Group { into: Some(keep), ..Group::default() });
        let own = &mut self.all[keep as usize];
        own.cells.extend(was.cells);
        own.open.extend(was.open);
        keep
    }

    /// The cells `at` of brick `b`, and all that `solid` joins them to there,
    /// belong to `own` (to a group of their own each, if to none).
    fn reach(&mut self, b: IVec3, at: &Bits, solid: &Bits, mut own: Option<u32>) -> Option<u32> {
        let mut left = and(at, solid);
        if !any(&left) {
            return own;
        }
        let mut k = 0;
        while let Some((first, more)) = self.found.get(&b) {
            let Some(&(cells, by)) = (if k == 0 { Some(first) } else { more.get(k - 1) }) else { break };
            k += 1;
            if meet(&cells, &left) {
                left = less(&left, &cells);
                let by = self.root(by);
                own = own.map(|g| if g == by { g } else { self.join(g, by) });
            }
        }
        while let Some(one) = first(&left) {
            let cells = flood(&one, solid);
            left = less(&left, &cells);
            let g = own.unwrap_or_else(|| {
                self.all.push(Group::default());
                self.all.len() as u32 - 1
            });
            self.found.entry(b).and_modify(|f| f.1.push((cells, g))).or_insert(((cells, g), vec![]));
            let group = &mut self.all[g as usize];
            group.cells.push((b, cells));
            group.open.push((b, cells));
        }
        own
    }
}

/// The pieces that `hole` left, but for one: the rest, the largest one
/// or the one too large to go all through. `solid` has the cells of a brick.
///
/// Every piece touches the hole. So they grow from the cells next to it, all
/// in turn, until at most one still does: the others are complete by then.
pub(crate) fn round_a_hole(hole: &CellSet, solid: impl Fn(IVec3) -> Bits) -> Vec<CellSet> {
    let mut groups = Groups::default();
    for (b, beside) in hole.rim() {
        groups.reach(b, &beside, &solid(b), None);
    }
    let mut turn = 1;
    loop {
        let growing: Vec<u32> = (0..groups.all.len() as u32).filter(|&g| !groups.all[g as usize].open.is_empty()).collect();
        if growing.len() <= 1 {
            break;
        }
        for g in growing {
            // (the first round joins those side by side before any one of
            // them goes far)
            for _ in 0..turn {
                let mut own = g;
                let Some((b, cells)) = groups.all[g as usize].open.pop() else { break };
                for (way, d) in WAYS.into_iter().enumerate() {
                    let over = spill(&cells, way);
                    if any(&over) {
                        own = groups.reach(b + d, &over, &solid(b + d), Some(own)).unwrap_or(own);
                    }
                }
                if own != g {
                    break;
                }
            }
        }
        turn = (turn * 2).min(16);
    }
    let rest = groups.all.iter().position(|g| !g.open.is_empty());
    let whole = groups.all.into_iter().enumerate().filter(|(k, g)| Some(*k) != rest && g.into.is_none());
    let mut pieces: Vec<CellSet> = whole
        .map(|(_, g)| {
            let mut piece = CellSet::default();
            g.cells.iter().for_each(|(b, cells)| piece.add(*b, cells));
            piece
        })
        .collect();
    if rest.is_none() {
        // (one of several as large: the first of them in the body)
        let most = pieces.iter().map(CellSet::len).max();
        let largest = (0..pieces.len()).filter(|&k| Some(pieces[k].len()) == most).min_by_key(|&k| pieces[k].start().map(|c| (c.z, c.y, c.x)));
        largest.map(|k| pieces.swap_remove(k));
    }
    pieces
}

/// Leaves go with a twig that is no further off than so many bricks.
const HANGS: usize = 3;
/// Leaves without any wood are a clump if there are no more bricks of them.
const CLUMP: usize = 64;

/// The same of something with leaves on it. Those hold nothing: a limb that is
/// broken off has come loose however deep it is in the crown, and the leaves
/// round it go with it. `wood` has the cells of a brick that are none.
pub(crate) fn round_a_hole_in_leaves(hole: &CellSet, solid: impl Fn(IVec3) -> Bits, wood: impl Fn(IVec3) -> Bits) -> Vec<CellSet> {
    let mut limbs = round_a_hole(hole, &wood);
    // whose the leaves in a brick are: of the limb before the last one, or of
    // the rest (0)
    let mut whose: FastMap<IVec3, usize> = FastMap::default();
    let mut front: Vec<IVec3> = vec![];
    for (k, limb) in (1..).zip(&limbs) {
        for (b, own) in limb.sorted() {
            let alone = less(&wood(b), &own) == NONE;
            if whose.insert(b, if alone { k } else { 0 }).is_none() {
                front.push(b);
            }
        }
    }
    for _ in 0..HANGS {
        let mut next = vec![];
        for b in front {
            for d in WAYS {
                let q = b + d;
                if whose.contains_key(&q) || !any(&solid(q)) {
                    continue;
                }
                // (wood that is not known yet is the rest's)
                let of = if any(&wood(q)) { 0 } else { whose[&b] };
                whose.insert(q, of);
                next.push(q);
            }
        }
        front = next;
    }
    let mut leaves: Vec<(IVec3, usize)> = whose.iter().filter(|w| *w.1 > 0).map(|(b, k)| (*b, *k)).collect();
    leaves.sort_unstable_by_key(|(b, _)| (b.z, b.y, b.x));
    for (b, k) in leaves {
        limbs[k - 1].add(b, &less(&solid(b), &wood(b)));
    }
    // clumps that only hung on what is gone
    for (b, beside) in hole.rim() {
        if whose.contains_key(&b) || !any(&and(&solid(b), &beside)) {
            continue;
        }
        let (mut clump, mut k) = (vec![b], 0);
        whose.insert(b, 0);
        let mut held = any(&wood(b));
        while let Some(&b) = clump.get(k).filter(|_| !held && clump.len() <= CLUMP) {
            k += 1;
            let cells = solid(b);
            for (way, d) in WAYS.into_iter().enumerate() {
                if !any(&and(&spill(&cells, way), &solid(b + d))) || clump.contains(&(b + d)) {
                    continue;
                }
                held |= whose.contains_key(&(b + d)) || any(&wood(b + d));
                whose.insert(b + d, 0);
                clump.push(b + d);
            }
        }
        if !held && clump.len() <= CLUMP {
            let mut piece = CellSet::default();
            clump.iter().for_each(|&b| piece.add(b, &solid(b)));
            limbs.push(piece);
        }
    }
    limbs
}

/// The pieces that a crack makes of something, but for the rest as above, when
/// nothing is between its two sides: they touch. `crack` has the cells that it
/// runs along. None of those is lost: each goes with a piece that it touches,
/// or stays with the rest. (Where the crack ends in one of them, that is as
/// whole there as it was.)
///
/// In each brick they go to the piece that has most of it. Things collide by
/// the brick, and what has half of one fills it: of two halves, both would.
pub(crate) fn along_a_crack(crack: &CellSet, solid: impl Fn(IVec3) -> Bits) -> Vec<CellSet> {
    let beyond = |b: IVec3| less(&solid(b), &crack.of(b));
    let mut pieces = round_a_hole(crack, beyond);
    if pieces.is_empty() {
        return pieces;
    }
    // (the rest is number 0; what it has beyond the crack is what no piece has)
    let mut whose: FastMap<IVec3, Vec<(usize, Bits)>> = FastMap::default();
    for (k, piece) in pieces.iter().enumerate() {
        piece.sorted().into_iter().for_each(|(b, cells)| whose.entry(b).or_default().push((k + 1, cells)));
    }
    let mut left = crack.sorted();
    loop {
        let all = |at: IVec3| {
            let there = whose.get(&at).map_or(&[][..], Vec::as_slice);
            let rest = there.iter().fold(beyond(at), |rest, (_, cells)| less(&rest, cells));
            std::iter::once((0, rest)).chain(there.iter().copied()).filter(|(_, cells)| any(cells))
        };
        let mut new: Vec<(IVec3, usize, Bits)> = vec![];
        for (b, open) in &mut left {
            let mut near: Vec<(usize, Bits)> = all(*b).map(|(k, cells)| (k, grow(&cells))).collect();
            for (way, d) in WAYS.into_iter().enumerate() {
                near.extend(all(*b - d).map(|(k, cells)| (k, spill(&cells, way))));
            }
            let has = |k: usize| all(*b).filter(|s| s.0 == k).map(|(_, cells)| count(&cells)).sum::<usize>();
            near.sort_by_cached_key(|s| (std::cmp::Reverse(has(s.0)), s.0));
            for (k, near) in near {
                let own = flood(&and(open, &near), open);
                if any(&own) {
                    *open = less(open, &own);
                    new.push((*b, k, own));
                }
            }
        }
        if new.is_empty() {
            return pieces;
        }
        for (b, k, cells) in new {
            whose.entry(b).or_default().push((k, cells));
            if k > 0 {
                pieces[k - 1].add(b, &cells);
            }
        }
        left.retain(|(_, open)| any(open));
    }
}

/// The pieces that breaking the cells `gone` parted from the land: what they
/// leave with no solid face to anything outside their bounds, plus a margin
/// of `spare` cells. `solid` has the cells of a brick that hold together. Each
/// cell is looked at once, and a piece that is still part of the land is left
/// as soon as the way out of the bounds is found.
pub(crate) fn freed(gone: &CellSet, spare: i32, solid: impl Fn(IVec3) -> Bits) -> Vec<CellSet> {
    let (lo, hi) = gone.span();
    let (lo, hi) = (lo - spare, hi + spare + 1);
    let inside = |b: IVec3| block((lo - b * BRICK).max(IVec3::ZERO), (hi - b * BRICK).min(IVec3::splat(BRICK)));
    // what was gone through and holds, and what was parted
    let (mut land, mut parted) = (CellSet::default(), CellSet::default());
    let mut pieces = vec![];
    for (rim, beside) in gone.rim() {
        let mut left = less(&and(&beside, &solid(rim)), &or(&land.of(rim), &parted.of(rim)));
        while let Some(one) = first(&left) {
            let (mut piece, mut open) = (CellSet::default(), vec![(rim, one)]);
            let mut holds = false;
            while let Some((b, from)) = open.pop().filter(|_| !holds) {
                let from = less(&from, &piece.of(b));
                if !any(&from) {
                    continue;
                }
                let cells = flood(&from, &solid(b));
                holds = meet(&cells, &land.of(b)) || any(&less(&cells, &inside(b)));
                piece.add(b, &cells);
                open.extend((0..WAYS.len()).map(|way| (b + WAYS[way], spill(&cells, way))));
            }
            left = less(&left, &piece.of(rim));
            if holds {
                land.union(&piece);
            } else {
                parted.union(&piece);
                pieces.push(piece);
            }
        }
    }
    pieces.sort_by_cached_key(|p| p.start().map(|c| (c.z, c.y, c.x)));
    pieces
}
