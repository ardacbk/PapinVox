//! The command log as plain text: `tick seq verb fields...`, one command a
//! line. Checkpoints keep their log in it, and a replay of the same commands
//! over the same world gives the same digest.

use crate::cast::{Cast, Form, Stock};
use crate::cloth::{Brush, Cut, Hanging, Hung, Weave};
use crate::field::Stroke;
use crate::flora::Grown;
use crate::joint::Drive;
use crate::nature::Event;
use crate::prefab::Prefab;
use crate::sim::{Command, Growth, TimedCommand, PUMP_LITRES};
use crate::world::{Brick, EditShape, MaterialId, AIR, BRICK, CELLS_PER_BRICK};
use glam::{IVec3, Vec3};
use std::collections::HashMap;
use std::fmt::{Display, Write as _};
use std::str::{FromStr, SplitWhitespace};
use std::sync::Arc;

/// Appends fields to a line, a space before each.
struct Line<'a>(&'a mut String);

impl Line<'_> {
    fn put(&mut self, v: impl Display) -> &mut Self {
        write!(self.0, " {v}").expect("a string takes all text");
        self
    }

    fn cell(&mut self, p: IVec3) -> &mut Self {
        self.put(p.x).put(p.y).put(p.z)
    }

    fn point(&mut self, p: Vec3) -> &mut Self {
        self.put(p.x).put(p.y).put(p.z)
    }

    /// Size, number of runs, runs of (count, material).
    fn prefab(&mut self, p: &Prefab) -> &mut Self {
        let runs = p.runs();
        self.cell(p.size).put(runs.len());
        for (n, m) in runs {
            self.put(n).put(m);
        }
        self
    }

    fn event(&mut self, e: &Event) -> &mut Self {
        match e {
            Event::Wind { toward, ramp } => self.put("wind").point(*toward).put(ramp),
            Event::Rain { mm_h } => self.put("rain").put(mm_h),
            Event::Tornado { at, going, speed, radius, seconds } => self.put("tornado").cell(*at).point(*going).put(speed).put(radius).put(seconds),
            Event::Quake { magnitude, km, along, seed, aftershocks } => self.put("quake").put(magnitude).put(km).put(along).put(seed).put(*aftershocks as u8),
            Event::Flood { a, b, m3_s, seconds } => self.put("flood").cell(*a).cell(*b).put(m3_s).put(seconds),
            Event::Slide { at, radius, depth, snow } => self.put("slide").cell(*at).put(radius).put(depth).put(*snow as u8),
            Event::Snow { at, radius, depth, seconds } => self.put("snow").cell(*at).put(radius).put(depth).put(seconds),
            Event::Lightning { at } => self.put("lightning").cell(*at),
            Event::Calm => self.put("calm"),
        }
    }

    /// Its kinds of brick, as runs of (count, material) over their cells,
    /// and its bricks: how far each is from the one before and its kind.
    fn cast(&mut self, c: &Cast) -> &mut Self {
        self.put(c.forms().len());
        for f in c.forms() {
            let Stock { mut cells, cut } = f.stock();
            for (i, m) in cells.iter_mut().enumerate().filter(|(i, _)| cut[i / 64] >> (i % 64) & 1 == 1) {
                debug_assert_eq!(*m, AIR, "cell {i} is cut and filled");
                *m = CUT;
            }
            let runs = cells.chunk_by(|a, b| a == b);
            self.put(runs.clone().count());
            runs.for_each(|r| {
                self.put(r.len()).put(r[0]);
            });
        }
        self.put(c.parts().len());
        let mut last = IVec3::ZERO;
        for &(at, form) in c.parts() {
            self.cell(at - last).put(form);
            last = at;
        }
        self
    }
}

/// Stands for a cell of a cast that is only cleared.
const CUT: MaterialId = MaterialId::MAX;

pub fn write_replay(cmds: &[TimedCommand]) -> String {
    let mut s = String::from("# voxel-engine replay v1\n");
    // Placements of one shared template copy the text of the first.
    let mut encoded: HashMap<*const Prefab, (usize, usize)> = HashMap::new();
    // A cast is given once, then goes by its number.
    let mut casts: Vec<*const Cast> = vec![];
    for c in cmds {
        write!(s, "{} {}", c.tick, c.seq).expect("a string takes all text");
        let mut l = Line(&mut s);
        match &c.cmd {
            Command::Edit { op_id, shape, material } => {
                l.put("edit").put(op_id).put(material);
                match *shape {
                    EditShape::Cell(p) => l.put("cell").cell(p),
                    EditShape::Sphere { center, radius } => l.put("sphere").cell(center).put(radius),
                    EditShape::Box { min, max } => l.put("box").cell(min).cell(max),
                };
            }
            Command::Undo { op_id, target } => {
                l.put("undo").put(op_id).put(target);
            }
            Command::Push { body, at, dir, speed } => {
                l.put("push").put(body).point(*at).point(*dir).put(speed);
            }
            Command::Strike { at, dir, energy } => {
                l.put("strike").point(*at).point(*dir).put(energy);
            }
            Command::Pull { body, at, target, force } => {
                l.put("pull").put(body).point(*at).point(*target).put(force);
            }
            Command::Hold { body, target } => {
                l.put("hold").put(body).point(*target);
            }
            Command::Throw { body, dir, speed } => {
                l.put("throw").put(body).point(*dir).put(speed);
            }
            Command::Object { op_id, at, lift } => {
                l.put("object").put(op_id).cell(*at).put(*lift as u8);
            }
            Command::Explode { op_id, center, radius } => {
                l.put("explode").put(op_id).cell(*center).put(radius);
            }
            Command::Ignite { at } => {
                l.put("ignite").cell(*at);
            }
            Command::Join { kind, a, b, length, axis, strength } => {
                l.put("join").put(kind).point(*a).point(*b).put(length).point(*axis).put(strength);
            }
            Command::Drive { joint, drive } => {
                l.put("drive").put(joint);
                match drive {
                    Drive::Free => l.put("free"),
                    Drive::Motor { speed, limit } => l.put("motor").put(speed).put(limit),
                    Drive::Elastic { stiffness, damping } => l.put("elastic").put(stiffness).put(damping),
                };
            }
            Command::Unjoin { joint } => {
                l.put("unjoin").put(joint);
            }
            Command::Stroke { op_id, at, radius, mode } => {
                l.put("stroke").put(op_id).cell(*at).put(radius).put(mode.name());
            }
            Command::Row { body, throttle, turn, brake } => {
                l.put("row").put(body).put(throttle).put(turn).put(*brake as u8);
            }
            Command::Tow { body, hand, length_m } => {
                l.put("tow").put(body).point(*hand).put(length_m);
            }
            Command::Crosscut { body, local } => {
                l.put("crosscut").put(body).cell(*local);
            }
            Command::Hew { body, local, dir, bite } => {
                l.put("hew").put(body).cell(*local).cell(*dir).put(bite);
            }
            Command::Transfer { from, to, litres } => {
                l.put("transfer").cell(*from).cell(*to).put(litres);
            }
            Command::Pump { at, drain, litres } => {
                l.put(if *drain { "drain" } else { "pour" }).cell(*at);
                if *litres < PUMP_LITRES {
                    l.put(litres);
                }
            }
            Command::Underway { until } => {
                l.put("underway").put(until);
            }
            Command::Focus { at } => {
                l.put("focus").cell(*at);
            }
            Command::Hang { op_id, hanging: h } => {
                l.put("hang").put(op_id).put(h.hung as u8).put(h.weave as u8).point(h.corner).point(h.along).point(h.down);
                l.put(h.full).put(h.weight).put(h.colours[0]).put(h.colours[1]);
            }
            Command::Cut(c) => {
                l.put("cut").point(c.at).point(c.along).point(c.into).put(c.radius);
            }
            Command::TakeDown { cloth } => {
                l.put("takedown").put(cloth);
            }
            Command::Brush(b) => {
                l.put("brush").point(b.at).point(b.vel).put(b.radius).put(b.height);
            }
            Command::Strain { on } => {
                l.put("strain").put(*on as u8);
            }
            Command::Nature(event) => {
                l.event(event);
            }
            Command::SprayWater { from, dir } => {
                l.put("spray").point(*from).point(*dir);
            }
            Command::Grow { op_id, at, from, into } => {
                l.put("grow").put(op_id).cell(*at).prefab(from);
                match into {
                    Growth::Shape { at, prefab } => l.put("shape").cell(*at).prefab(prefab),
                    Growth::Tree { kind, seed, base, rows } => l.put("tree").put(*kind as u8).put(seed).cell(*base).put(rows[0]).put(rows[1]),
                };
            }
            Command::Raise { op_id, cast } | Command::Raze { op_id, cast } => {
                l.put(if matches!(c.cmd, Command::Raise { .. }) { "raise" } else { "raze" }).put(op_id);
                let id = Arc::as_ptr(cast);
                match casts.iter().rposition(|&c| c == id) {
                    Some(i) => l.put("as").put(i),
                    None => {
                        casts.push(id);
                        l.put("cast").cast(cast)
                    }
                };
            }
            Command::Stamp { op_id, at, prefab } | Command::Unstamp { op_id, at, prefab } | Command::Launch { op_id, at, prefab } => {
                let word = match &c.cmd {
                    Command::Launch { .. } => "launch",
                    Command::Unstamp { .. } => "unstamp",
                    _ => "stamp",
                };
                l.put(word).put(op_id).cell(*at);
                let id = Arc::as_ptr(prefab);
                if let Some(&(lo, hi)) = encoded.get(&id) {
                    s.extend_from_within(lo..hi);
                } else {
                    let start = s.len();
                    Line(&mut s).prefab(prefab);
                    encoded.insert(id, (start, s.len()));
                }
            }
        }
        s.push('\n');
    }
    s
}

/// The fields of one line, read in order.
struct Fields<'a> {
    words: SplitWhitespace<'a>,
    /// Templates read so far: placements of the same one share it again.
    templates: &'a mut HashMap<(IVec3, Runs), Arc<Prefab>>,
    casts: &'a mut Vec<Arc<Cast>>,
}

type Runs = Vec<(u32, MaterialId)>;

impl<'a> Fields<'a> {
    fn word(&mut self, what: &str) -> Result<&'a str, String> {
        self.words.next().ok_or_else(|| format!("no {what}"))
    }

    fn get<T: FromStr>(&mut self, what: &str) -> Result<T, String> {
        let word = self.word(what)?;
        word.parse().map_err(|_| format!("bad {what} `{word}`"))
    }

    fn flag(&mut self, what: &str) -> Result<bool, String> {
        match self.word(what)? {
            "0" => Ok(false),
            "1" => Ok(true),
            word => Err(format!("bad {what} `{word}`")),
        }
    }

    fn cell(&mut self, what: &str) -> Result<IVec3, String> {
        Ok(IVec3::new(self.get(what)?, self.get(what)?, self.get(what)?))
    }

    fn point(&mut self, what: &str) -> Result<Vec3, String> {
        let p = Vec3::new(self.get(what)?, self.get(what)?, self.get(what)?);
        p.is_finite().then_some(p).ok_or_else(|| format!("{what} is not a number"))
    }

    fn prefab(&mut self) -> Result<Arc<Prefab>, String> {
        let size = self.cell("prefab size")?;
        let count: usize = self.get("number of runs")?;
        // (the count is not trusted with an allocation)
        let mut runs = Runs::new();
        for _ in 0..count {
            runs.push((self.get("run length")?, self.get("run material")?));
        }
        let key = (size, runs);
        if let Some(p) = self.templates.get(&key) {
            return Ok(p.clone());
        }
        let p = Arc::new(Prefab::from_runs(size, &key.1)?);
        // Only keep keys that cost less than the dense payload.
        if count < p.cells.len() / 4 {
            self.templates.insert(key, p.clone());
        }
        Ok(p)
    }

    fn cast(&mut self) -> Result<Arc<Cast>, String> {
        match self.word("cast")? {
            "as" => {
                let i: usize = self.get("number of a cast")?;
                self.casts.get(i).cloned().ok_or_else(|| format!("no cast {i}"))
            }
            "cast" => {
                let forms = (0..self.get("number of forms")?).map(|_| self.form()).collect::<Result<Vec<_>, String>>()?;
                let mut at = IVec3::ZERO;
                let mut part = |f: &mut Self| {
                    at += f.cell("brick")?;
                    Ok((at, f.get("form")?))
                };
                let parts = (0..self.get("number of bricks")?).map(|_| part(self)).collect::<Result<Vec<_>, String>>()?;
                let cast = Arc::new(Cast::from_parts(forms, parts)?);
                self.casts.push(cast.clone());
                Ok(cast)
            }
            other => Err(format!("unknown cast `{other}`")),
        }
    }

    fn form(&mut self) -> Result<Form, String> {
        let mut stock = Stock::EMPTY;
        let mut at = 0;
        for _ in 0..self.get("number of runs")? {
            let (n, m): (usize, MaterialId) = (self.get("run length")?, self.get("run material")?);
            if n > CELLS_PER_BRICK - at {
                return Err("a form of a cast is larger than a brick".into());
            }
            for i in at..at + n {
                let p = IVec3::new(i as i32 % BRICK, i as i32 / BRICK % BRICK, i as i32 / (BRICK * BRICK));
                if m == CUT {
                    stock.clear(p);
                } else {
                    stock.set(p, m);
                }
            }
            at += n;
        }
        if at != CELLS_PER_BRICK {
            return Err("a form of a cast is smaller than a brick".into());
        }
        Ok(Form { cells: Brick::of(&stock.cells), cut: stock.cut })
    }

    fn command(&mut self) -> Result<Command, String> {
        Ok(match self.word("command")? {
            "edit" => {
                let (op_id, material) = (self.get("operation")?, self.get("material")?);
                let shape = match self.word("shape")? {
                    "cell" => EditShape::Cell(self.cell("cell")?),
                    "sphere" => EditShape::Sphere { center: self.cell("centre")?, radius: self.get("radius")? },
                    "box" => EditShape::Box { min: self.cell("corner")?, max: self.cell("corner")? },
                    other => return Err(format!("unknown shape `{other}`")),
                };
                Command::Edit { op_id, shape, material }
            }
            "undo" => Command::Undo { op_id: self.get("operation")?, target: self.get("target")? },
            "push" => Command::Push { body: self.get("body")?, at: self.point("point")?, dir: self.point("direction")?, speed: self.get("speed")? },
            "strike" => Command::Strike { at: self.point("point")?, dir: self.point("direction")?, energy: self.get("energy")? },
            "pull" => Command::Pull { body: self.get("body")?, at: self.point("point")?, target: self.point("target")?, force: self.get("force")? },
            "hold" => Command::Hold { body: self.get("body")?, target: self.point("target")? },
            "throw" => Command::Throw { body: self.get("body")?, dir: self.point("direction")?, speed: self.get("speed")? },
            "object" => Command::Object { op_id: self.get("operation")?, at: self.cell("cell")?, lift: self.flag("lift")? },
            "explode" => Command::Explode { op_id: self.get("operation")?, center: self.cell("centre")?, radius: self.get("radius")? },
            "ignite" => Command::Ignite { at: self.cell("cell")? },
            "join" => Command::Join {
                kind: self.get("joint kind")?,
                a: self.point("anchor")?,
                b: self.point("anchor")?,
                length: self.get("length")?,
                axis: self.point("axis")?,
                strength: self.get("strength")?,
            },
            "drive" => {
                let joint = self.get("joint")?;
                let drive = match self.word("drive")? {
                    "free" => Drive::Free,
                    "motor" => Drive::Motor { speed: self.get("speed")?, limit: self.get("limit")? },
                    "elastic" => Drive::Elastic { stiffness: self.get("stiffness")?, damping: self.get("damping")? },
                    other => return Err(format!("unknown drive `{other}`")),
                };
                Command::Drive { joint, drive }
            }
            "unjoin" => Command::Unjoin { joint: self.get("joint")? },
            "stroke" => Command::Stroke {
                op_id: self.get("operation")?,
                at: self.cell("cell")?,
                radius: self.get("radius")?,
                mode: Stroke::parse(self.word("tool")?).ok_or("unknown tool")?,
            },
            "row" => Command::Row { body: self.get("body")?, throttle: self.get("throttle")?, turn: self.get("steering")?, brake: self.flag("brake")? },
            "tow" => Command::Tow { body: self.get("body")?, hand: self.point("hand")?, length_m: self.get("length")? },
            "crosscut" => Command::Crosscut { body: self.get("body")?, local: self.cell("cell")? },
            "hew" => Command::Hew { body: self.get("body")?, local: self.cell("cell")?, dir: self.cell("direction")?, bite: self.get("bite")? },
            "transfer" => Command::Transfer { from: self.cell("port")?, to: self.cell("port")?, litres: self.get("volume")? },
            verb @ ("pour" | "drain") => {
                let at = self.cell("cell")?;
                // a full stroke of the pump goes without its volume
                let litres = if self.at_end() { PUMP_LITRES } else { self.get("volume")? };
                Command::Pump { at, drain: verb == "drain", litres }
            }
            "underway" => Command::Underway { until: self.get("tick")? },
            "focus" => Command::Focus { at: self.cell("cell")? },
            "hang" => Command::Hang {
                op_id: self.get("operation")?,
                hanging: Hanging {
                    hung: Hung::from_u8(self.get("way to hang")?).ok_or("unknown way to hang")?,
                    weave: Weave::from_u8(self.get("weave")?).ok_or("unknown weave")?,
                    corner: self.point("corner")?,
                    along: self.point("edge")?,
                    down: self.point("way down")?,
                    full: self.get("fullness")?,
                    weight: self.get("weight")?,
                    colours: [self.get("colour")?, self.get("colour")?],
                },
            },
            "cut" => Command::Cut(Cut { at: self.point("point")?, along: self.point("line")?, into: self.point("way in")?, radius: self.get("radius")? }),
            "takedown" => Command::TakeDown { cloth: self.get("cloth")? },
            "brush" => {
                Command::Brush(Brush { at: self.point("point")?, vel: self.point("velocity")?, radius: self.get("radius")?, height: self.get("height")? })
            }
            "strain" => Command::Strain { on: self.flag("switch")? },
            "wind" => Command::Nature(Event::Wind { toward: self.point("wind")?, ramp: self.get("seconds")? }),
            "rain" => Command::Nature(Event::Rain { mm_h: self.get("rain")? }),
            "tornado" => Command::Nature(Event::Tornado {
                at: self.cell("cell")?,
                going: self.point("way")?,
                speed: self.get("speed")?,
                radius: self.get("radius")?,
                seconds: self.get("seconds")?,
            }),
            "quake" => Command::Nature(Event::Quake {
                magnitude: self.get("magnitude")?,
                km: self.get("distance")?,
                along: self.get("angle")?,
                seed: self.get("seed")?,
                aftershocks: self.flag("aftershocks")?,
            }),
            "flood" => Command::Nature(Event::Flood { a: self.cell("cell")?, b: self.cell("cell")?, m3_s: self.get("flow")?, seconds: self.get("seconds")? }),
            "slide" => {
                Command::Nature(Event::Slide { at: self.cell("cell")?, radius: self.get("radius")?, depth: self.get("depth")?, snow: self.flag("snow")? })
            }
            "snow" => {
                Command::Nature(Event::Snow { at: self.cell("cell")?, radius: self.get("radius")?, depth: self.get("depth")?, seconds: self.get("seconds")? })
            }
            "lightning" => Command::Nature(Event::Lightning { at: self.cell("cell")? }),
            "calm" => Command::Nature(Event::Calm),
            "spray" => Command::SprayWater { from: self.point("point")?, dir: self.point("direction")? },
            "grow" => {
                let (op_id, at, from) = (self.get("operation")?, self.cell("cell")?, self.prefab()?);
                let into = match self.word("growth")? {
                    "shape" => Growth::Shape { at: self.cell("cell")?, prefab: self.prefab()? },
                    "tree" => Growth::Tree {
                        kind: *Grown::ALL.get(self.get::<usize>("tree")?).ok_or("unknown tree")?,
                        seed: self.get("seed")?,
                        base: self.cell("base")?,
                        rows: [self.get("row")?, self.get("row")?],
                    },
                    other => return Err(format!("unknown growth `{other}`")),
                };
                Command::Grow { op_id, at, from, into }
            }
            "stamp" => Command::Stamp { op_id: self.get("operation")?, at: self.cell("cell")?, prefab: self.prefab()? },
            "unstamp" => Command::Unstamp { op_id: self.get("operation")?, at: self.cell("cell")?, prefab: self.prefab()? },
            "raise" => Command::Raise { op_id: self.get("operation")?, cast: self.cast()? },
            "raze" => Command::Raze { op_id: self.get("operation")?, cast: self.cast()? },
            "launch" => Command::Launch { op_id: self.get("operation")?, at: self.cell("cell")?, prefab: self.prefab()? },
            other => return Err(format!("unknown command `{other}`")),
        })
    }

    fn at_end(&self) -> bool {
        self.words.clone().next().is_none()
    }

    fn line(&mut self) -> Result<TimedCommand, String> {
        let c = TimedCommand { tick: self.get("tick")?, seq: self.get("sequence")?, cmd: self.command()? };
        match self.words.next() {
            None => Ok(c),
            Some(extra) => Err(format!("unexpected `{extra}`")),
        }
    }
}

pub fn parse_replay(text: &str) -> Result<Vec<TimedCommand>, String> {
    let mut templates = HashMap::new();
    let mut casts = vec![];
    let mut out = vec![];
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let command = Fields { words: line.split_whitespace(), templates: &mut templates, casts: &mut casts }.line();
        out.push(command.map_err(|e| format!("line {}: {e}: {}", i + 1, line.chars().take(120).collect::<String>()))?);
    }
    Ok(out)
}
