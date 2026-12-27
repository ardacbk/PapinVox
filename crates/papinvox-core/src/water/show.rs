//! The water as cells of the world: what is drawn, dug past and heard.

use super::fall::{Air, Falling, Veil};
use super::ground::{layers, Column, Ground, SKY};
use super::net::{Net, Node};
use super::{River, PART};
use crate::crew::survey;
use crate::material::ids::WATER;
use crate::material::is_falling;
use crate::world::{MaterialId, Patch, World, AIR, BRICK};
use glam::IVec3;

/// Columns that may change in a tick. The ones that are furthest off
/// come first.
const MOST: usize = 900;

/// Ripples of one cell are drawn at 20 Hz, a third of the columns each tick.
pub(crate) fn ripples_now(c: Column, tick: u64) -> bool {
    (i64::from(c.0) + 2 * i64::from(c.1) + tick as i64).rem_euclid(3) == 0
}

fn put(out: &mut Vec<Patch>, brick: IVec3, cells: [u64; 8], material: MaterialId) {
    if cells != [0; 8] {
        out.push(Patch { brick, cells, material });
    }
}

/// How the cells of a column change as its water rises or falls.
#[derive(Default)]
struct Redrawn {
    patches: Vec<Patch>,
    /// Bricks of falling water that it went over.
    sunk: Vec<IVec3>,
    /// Bricks that it drew back in.
    bared: Vec<IVec3>,
}

/// Show node `n` up to layer `top`.
fn redraw(ground: &mut Ground, n: &Node, top: i32) -> Redrawn {
    let mut out = Redrawn::default();
    let was = n.shown;
    let (lo, hi) = (top.min(was), top.max(was));
    for by in lo.div_euclid(BRICK)..=(hi - 1).div_euclid(BRICK) {
        let at = IVec3::new(n.col.0, by, n.col.1);
        let rows = layers(lo - by * BRICK, hi - by * BRICK);
        let own = (at, ground.free(at));
        for (b, free) in std::iter::once(own).chain(ground.strips(at)) {
            // (land that is not loaded is not written either)
            let Some(brick) = ground.brick(b) else { continue };
            let cells = |now: [u64; 8]| std::array::from_fn(|z| free[z] & now[z] & rows);
            if top > was {
                if brick.bits_where(&is_falling) != [0; 8] {
                    out.sunk.push(b);
                }
                put(&mut out.patches, b, cells(brick.bits_where(&|k| !is_falling(k)).map(|w| !w)), WATER);
            } else {
                out.bared.push(b);
                put(&mut out.patches, b, cells(brick.bits_where(&|k| k == WATER)), AIR);
            }
        }
    }
    out
}

/// The writes that bring the world up to date with the water.
pub(crate) fn writes(net: &mut Net, air: &mut Air, world: &World, tick: u64) -> Vec<Patch> {
    let due = |n: u32, node: &Node| {
        // (as most of it is: seen without a look at what it stands in, of
        // which no layer holds more than a quarter of this)
        if node.level.round() as i32 == node.shown && node.vol > 4 * 256 * PART {
            return None;
        }
        let off = (node.top() - node.shown).abs();
        // a surface that quivers about the edge of a cell stays
        let quivers = || (node.level - node.shown as f32).abs() < 0.8 && node.span.hi >= SKY && node.shown > node.span.lo && node.calm.max(node.steady) < 8;
        // (a surge at once)
        let waits = off == 0 || off == 1 && (quivers() || !ripples_now(node.col, tick));
        (!waits).then(|| (-off, node.key(), n))
    };
    let due = net.first_awake(MOST, due);
    let drawn = survey(|| Ground::new(world), &due, |ground, &(.., n)| redraw(ground, &net.nodes[n as usize], net.nodes[n as usize].top()));
    let mut out = vec![];
    for ((.., n), mut drawn) in due.into_iter().zip(drawn) {
        let node = &mut net.nodes[n as usize];
        node.shown = node.top();
        out.append(&mut drawn.patches);
        air.sunk.extend(drawn.sunk.iter().map(|b| (b.x, b.y, b.z)));
        // (a fall may come out from under it)
        air.stale.extend(drawn.bared.into_iter().filter(|b| air.sunk.contains(&(b.x, b.y, b.z))));
    }
    out
}

/// Take the water out of the cells of `bricks` that no node shows it in.
pub(crate) fn clear(net: &Net, world: &World, bricks: &mut Vec<IVec3>, out: &mut Vec<Patch>) {
    bricks.sort_unstable_by_key(|b| b.to_array());
    bricks.dedup();
    let gone = survey(
        || Ground::new(world),
        bricks,
        |ground, &b| {
            let brick = ground.brick(b)?;
            let mut gone = [0; 8];
            for (c, free) in ground.shares(b) {
                for y in 0..BRICK {
                    let layer = b.y * BRICK + y;
                    if !net.find(c, layer).map_or(c != (b.x, b.z), |n| layer < net.nodes[n as usize].shown) {
                        gone.iter_mut().zip(free).for_each(|(g, f)| *g |= f & layers(y, y + 1));
                    }
                }
            }
            let wet = brick.bits_where(&|k| k == WATER);
            Some(std::array::from_fn(|z| gone[z] & wet[z]))
        },
    );
    for (b, cells) in bricks.drain(..).zip(gone) {
        put(out, b, cells.unwrap_or_default(), AIR);
    }
}

/// Show the water that falls: where it is now, and no longer where it was.
/// Standing water hides it.
pub(crate) fn falls(net: &Net, air: &mut Air, river: Option<&River>, world: &World, tick: u64, out: &mut Vec<Patch>) {
    let changed = air.changed(tick);
    let columns: Vec<_> = changed.chunk_by(|a, b| (a.0.x, a.0.z) == (b.0.x, b.0.z)).collect();
    let sheets = &air.sheets;
    let shown = survey(
        || Ground::new(world),
        &columns,
        |ground, bricks| {
            let at = (bricks[0].0.x, bricks[0].0.z);
            // ledges that nothing has touched go on as they were made
            let as_made = |v: &Veil| !sheets.contains_key(&v.lip(v.ledge(at))) && super::Water::untouched(net, world, v.ledge(at), v);
            let made: Vec<Veil> = river.into_iter().flat_map(|r| r.veils(at)).filter(as_made).collect();
            let mut patches = vec![];
            let sunk: Vec<_> = bricks.iter().map(|(b, want)| fall_in(net, ground, *b, *want, &made, &mut patches)).collect();
            (patches, sunk)
        },
    );
    for (bricks, (mut patches, sunk)) in columns.into_iter().zip(shown) {
        out.append(&mut patches);
        for ((b, _), sunk) in bricks.iter().zip(sunk) {
            match sunk {
                Some(true) => _ = air.sunk.insert((b.x, b.y, b.z)),
                Some(false) => _ = air.sunk.remove(&(b.x, b.y, b.z)),
                None => {}
            }
        }
    }
}

/// Bring brick `b` up to date with what falls there: `want`, and the natural
/// falls `made`. Tells whether standing water hides any of it.
fn fall_in(net: &Net, ground: &mut Ground, b: IVec3, mut want: Falling, made: &[Veil], out: &mut Vec<Patch>) -> Option<bool> {
    let brick = ground.brick(b)?;
    made.iter().for_each(|v| want.add(&v.bits(b.y * BRICK)));
    // (water that a node holds is where that shows it from this tick on)
    let wet = brick.bits_where(&|m| m == WATER);
    let mut under = wet;
    for (c, free) in ground.shares(b) {
        for n in net.spans(c) {
            let n = &net.nodes[n as usize];
            let of = |lo: i32, hi: i32| layers(lo - b.y * BRICK, hi - b.y * BRICK);
            let top = n.shown.clamp(n.span.lo, n.span.hi);
            let (on, off) = (of(n.span.lo, top), of(top, n.span.hi));
            under.iter_mut().zip(&free).for_each(|(u, f)| *u = *u & !(f & off) | f & on);
        }
    }
    let want = want.by_material();
    let any: [u64; 8] = std::array::from_fn(|z| want[0].1[z] | want[1].1[z]);
    let are = want.map(|(m, _)| brick.bits_where(&|k| k == m));
    let falling: [u64; 8] = std::array::from_fn(|z| are[0][z] | are[1][z]);
    let filled = brick.bits_where(&|_| true);
    for ((m, cells), are) in want.into_iter().zip(are) {
        // (in the open)
        let open = |z: usize| !filled[z] | wet[z] | falling[z];
        put(out, b, std::array::from_fn(|z| cells[z] & open(z) & !under[z] & !are[z]), m);
    }
    put(out, b, std::array::from_fn(|z| falling[z] & !any[z] & !under[z]), AIR);
    Some((0..8).any(|z| any[z] & under[z] != 0))
}
