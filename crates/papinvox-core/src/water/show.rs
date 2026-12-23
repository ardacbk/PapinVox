//! The water as cells of the world: what is drawn, dug past and heard.

use super::fall::{Air, Veil};
use super::ground::{layers, Column, Ground, SKY};
use super::net::{Net, Node};
use super::River;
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

/// Write what node `n` shows, if that is out of date.
fn redraw(ground: &mut Ground, n: &mut Node, top: i32, air: &mut Air, out: &mut Vec<Patch>) {
    let was = std::mem::replace(&mut n.shown, top);
    let (lo, hi) = (top.min(was), top.max(was));
    for by in lo.div_euclid(BRICK)..=(hi - 1).div_euclid(BRICK) {
        let at = IVec3::new(n.col.0, by, n.col.1);
        let rows = layers(lo - by * BRICK, hi - by * BRICK);
        let own = (at, ground.free(at));
        for (b, free) in std::iter::once(own).chain(ground.strips(at)) {
            // (land that is not loaded is not written either)
            let Some(brick) = ground.world().brick(b) else { continue };
            let cells = |now: [u64; 8]| std::array::from_fn(|z| free[z] & now[z] & rows);
            if top > was {
                if brick.bits_where(&is_falling) != [0; 8] {
                    air.sunk.insert((b.x, b.y, b.z));
                }
                put(out, b, cells(brick.bits_where(&|k| !is_falling(k)).map(|w| !w)), WATER);
            } else {
                // (a fall may come out from under it)
                if air.sunk.contains(&(b.x, b.y, b.z)) {
                    air.stale.push(b);
                }
                put(out, b, cells(brick.bits_where(&|k| k == WATER)), AIR);
            }
        }
    }
}

/// The writes that bring the world up to date with the water.
pub(crate) fn writes(net: &mut Net, air: &mut Air, world: &World, tick: u64) -> Vec<Patch> {
    let mut due: Vec<(i32, (i32, i32, i32), u32)> = vec![];
    for &n in &net.awake {
        let node = &net.nodes[n as usize];
        let top = node.top();
        let off = (top - node.shown).abs();
        if off == 0 {
            continue;
        }
        // a surface that quivers about the edge of a cell stays
        let edge = (node.level - node.shown as f32).abs();
        if off == 1 && edge < 0.8 && node.span.hi >= SKY && node.shown > node.span.lo && node.calm < 8 {
            continue;
        }
        // (a surge at once)
        if off == 1 && !ripples_now(node.col, tick) {
            continue;
        }
        due.push((-off, node.key(), n));
    }
    if due.len() > MOST {
        due.select_nth_unstable(MOST);
        due.truncate(MOST);
    }
    due.sort_unstable();
    let mut out = vec![];
    let mut ground = Ground::new(world);
    for (_, _, n) in due {
        let node = &mut net.nodes[n as usize];
        let top = node.top();
        redraw(&mut ground, node, top, air, &mut out);
    }
    out
}

/// Take the water out of the cells of `bricks` that no node shows it in.
pub(crate) fn clear(net: &Net, world: &World, bricks: &mut Vec<IVec3>, out: &mut Vec<Patch>) {
    let mut ground = Ground::new(world);
    bricks.sort_unstable_by_key(|b| b.to_array());
    bricks.dedup();
    for b in bricks.drain(..) {
        let Some(brick) = world.brick(b) else { continue };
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
        put(out, b, std::array::from_fn(|z| gone[z] & wet[z]), AIR);
    }
}

/// Show the water that falls: where it is now, and no longer where it was.
/// Standing water hides it.
pub(crate) fn falls(net: &Net, air: &mut Air, river: Option<&River>, world: &World, tick: u64, out: &mut Vec<Patch>) {
    let mut ground = Ground::new(world);
    let mut made: (Option<Column>, Vec<Veil>) = (None, vec![]);
    for (b, mut want) in air.changed(tick) {
        let Some(brick) = world.brick(b) else { continue };
        let at = (b.x, b.z);
        // ledges that nothing has touched go on as they were made
        if made.0 != Some(at) {
            let as_made = |v: &Veil| !air.sheets.contains_key(&v.lip(v.ledge(at))) && super::Water::untouched(net, world, v.ledge(at), v);
            made = (Some(at), river.into_iter().flat_map(|r| r.veils(at)).filter(as_made).collect());
        }
        made.1.iter().for_each(|v| want.add(&v.bits(b.y * BRICK)));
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
        if (0..8).any(|z| any[z] & under[z] != 0) {
            air.sunk.insert((b.x, b.y, b.z));
        } else {
            air.sunk.remove(&(b.x, b.y, b.z));
        }
        let are = want.map(|(m, _)| brick.bits_where(&|k| k == m));
        let falling: [u64; 8] = std::array::from_fn(|z| are[0][z] | are[1][z]);
        let filled = brick.bits_where(&|_| true);
        for ((m, cells), are) in want.into_iter().zip(are) {
            // (in the open)
            let open = |z: usize| !filled[z] | wet[z] | falling[z];
            put(out, b, std::array::from_fn(|z| cells[z] & open(z) & !under[z] & !are[z]), m);
        }
        put(out, b, std::array::from_fn(|z| falling[z] & !any[z] & !under[z]), AIR);
    }
}
