//! What every menu is made of: its frame and title, tabs and folders,
//! buttons, slots and keycaps, in the colour of the menu they belong to.
use super::*;

/// Where on the screen a menu opens. A menu keeps its place, so the player
/// knows it before reading a word of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Dock {
    /// A page in the middle.
    #[default]
    Centre,
    /// A workbench along the lower edge, with folders on top of it; the
    /// world stays in view above.
    Bottom,
    /// A drawer down the right side.
    Right,
}

impl Dock {
    /// The room for a menu's content, in logical pixels ([`MenuPanel`]).
    pub const fn room(self) -> (i32, i32) {
        match self {
            Self::Centre => (506, 216),
            Self::Bottom => (544, 168),
            Self::Right => (212, 256),
        }
    }
    /// The whole frame.
    const fn outer(self) -> (i32, i32) {
        match self {
            Self::Centre => (544, 300),
            Self::Bottom => (564, 230),
            Self::Right => (232, 318),
        }
    }
    /// The corner of the content in the frame.
    pub(super) const fn at(self) -> (i32, i32) {
        match self {
            Self::Centre => (19, 48),
            Self::Bottom => (10, 38),
            Self::Right => (10, 36),
        }
    }
    /// The top of the line with the keys.
    const fn foot(self) -> i32 {
        self.outer().1 - 22
    }
}

/// A menu of a game or of its build tool. Each one has an input, a place
/// and a colour of its own, apart from the pause menu, which only holds the
/// saves, the settings and the way out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MenuInfo {
    pub title: &'static str,
    /// The action that opens and closes it ([`crate::bindings::Bindings`]);
    /// this is also what it is known by.
    pub action: &'static str,
    /// The picture beside its title.
    pub icon: Tool,
    pub dock: Dock,
    /// Its colour, sRGB.
    pub accent: Color,
    /// Show its key beside the tool row.
    pub handle: bool,
}

/// The colour of the engine's own tool pages.
pub(super) const LEAF: Color = rgb(0x9fd873);
const OUTLINE: Color = rgb(0x05161a);

impl Canvas<'_> {
    /// Logical pixels: the largest whole scale the frames fit at.
    fn fitted(size: (u32, u32)) -> f32 {
        let fit = (size.0 as f32 / 572.).min(size.1 as f32 / 326.);
        if fit >= 1. && fit.fract() < 0.4 {
            fit.floor()
        } else {
            fit.max(0.1)
        }
    }

    /// The canvas of a frame in its place on the screen.
    pub(super) fn docked(ui: &mut Ui, lang: Language, dock: Dock) -> Canvas<'_> {
        let unit = Self::fitted(ui.size);
        let (w, h) = (ui.size.0 as f32, ui.size.1 as f32);
        let (fw, fh) = (dock.outer().0 as f32 * unit, dock.outer().1 as f32 * unit);
        let (x, y) = match dock {
            Dock::Centre => ((w - fw) * 0.5, (h - fh) * 0.5),
            Dock::Bottom => ((w - fw) * 0.5, h - fh - 6. * unit),
            Dock::Right => (w - fw - 8. * unit, (h - fh) * 0.5),
        };
        Canvas { x: x.round(), y: y.round(), ui, unit, lang }
    }

    /// A rectangle with `n` steps cut off its corners.
    pub(super) fn notched(&mut self, [x, y, w, h]: [i32; 4], n: i32, c: Color) {
        for i in 0..n {
            self.rect([x + n - i, y + i, w - 2 * (n - i), 1], c);
            self.rect([x + n - i, y + h - 1 - i, w - 2 * (n - i), 1], c);
        }
        self.rect([x, y + n, w, h - 2 * n], c);
    }

    /// A panel: its shadow, a rim tinted in `accent`, and a dark face that
    /// gets darker towards its foot.
    pub(super) fn panel(&mut self, [x, y, w, h]: [i32; 4], accent: Color) {
        let rim = mix(rgb(0x2a4a4c), accent, 0.34);
        self.notched([x + 3, y + 5, w, h], 3, fade(rgb(0x020c0f), 0.45));
        self.notched([x, y, w, h], 3, OUTLINE);
        self.notched([x + 1, y + 1, w - 2, h - 2], 2, rim);
        self.rect([x + 3, y + 1, w - 6, 1], mix(rim, LIGHT, 0.38));
        self.rect([x + 3, y + h - 2, w - 6, 1], mix(rim, INK, 0.55));
        self.rect([x + 3, y + 3, w - 6, h - 6], OUTLINE);
        let (top, foot) = (mix(rgb(0x14363d), accent, 0.05), rgb(0x0a2027));
        let (inner, bands) = (h - 8, ((h - 8) / 6).max(1));
        for i in 0..bands {
            let (a, b) = (inner * i / bands, inner * (i + 1) / bands);
            self.rect([x + 4, y + 4 + a, w - 8, b - a], mix(top, foot, i as f32 / bands as f32));
        }
        // a grain, as of slate
        for i in 0..w * h / 900 {
            let (gx, gy) = ((i * 7919 + 131) % (w - 14), (i * 4513 + 57) % (h - 14));
            self.rect([x + 7 + gx, y + 7 + gy, 1 + i % 3, 1], fade(if i % 2 == 0 { LIGHT } else { OUTLINE }, 0.05 + 0.05 * (i % 2) as f32));
        }
    }

    /// A raised face with a lip under it: a button, a plate, a tab.
    pub(super) fn raised(&mut self, [x, y, w, h]: [i32; 4], face: Color) {
        self.notched([x, y, w, h], 1, fade(OUTLINE, 0.9 * face[3]));
        self.rect([x + 1, y + 1, w - 2, h - 2], tint(face, 0.62));
        self.rect([x + 1, y + 1, w - 2, h - 4], face);
        self.rect([x + 2, y + 1, w - 4, 1], mix(face, [1., 1., 1., face[3]], 0.24));
    }

    /// A place for one thing, sunk into the panel: `on` it is in hand, `hot`
    /// pointed at.
    pub fn slot(&mut self, [x, y, w, h]: [i32; 4], on: bool, hot: bool, accent: Color) {
        let face = match (on, hot) {
            (true, _) => mix(rgb(0x10282f), accent, 0.30),
            (_, true) => mix(rgb(0x17393f), accent, 0.13),
            _ => rgb(0x0d2930),
        };
        let edge = if on {
            accent
        } else if hot {
            mix(face, accent, 0.62)
        } else {
            rgb(0x24474b)
        };
        self.notched([x, y, w, h], 1, edge);
        self.rect([x + 1, y + 1, w - 2, h - 2], face);
        if on {
            self.rect([x + 1, y + h - 3, w - 2, 2], accent);
        } else {
            self.rect([x + 1, y + 1, w - 2, 1], mix(face, OUTLINE, 0.6));
        }
    }

    /// The width of [`Canvas::cap`] for an input.
    pub fn cap_width(&self, input: &str) -> i32 {
        input.split('+').map(|k| if mouse(k).is_some() { 9 } else { Ui::label_width(self.lang.text(k), true) + 8 }).sum::<i32>()
            + 2 * input.matches('+').count() as i32
    }

    /// An input as the key it is on, 13 pixels high: a keycap each for
    /// `Shift+R`, a mouse for its buttons and wheel. Returns its width.
    pub fn cap(&mut self, x: i32, y: i32, input: &str) -> i32 {
        let mut at = x;
        for k in input.split('+') {
            if let Some(rows) = mouse(k) {
                self.sprite(at, y, 1, rows);
                at += 9 + 2;
                continue;
            }
            let k = self.lang.text(k).to_owned();
            let w = Ui::label_width(&k, true) + 8;
            self.notched([at, y, w, 13], 1, OUTLINE);
            self.rect([at + 1, y + 1, w - 2, 11], rgb(0x9d8b68));
            self.rect([at + 1, y + 1, w - 2, 9], rgb(0xeaddb8));
            self.rect([at + 2, y + 1, w - 4, 1], LIGHT);
            self.bold(at + 4, y + 2, 1, &k, rgb(0x1d3034));
            at += w + 2;
        }
        at - 2 - x
    }

    /// The width of [`Canvas::caps`].
    pub(super) fn caps_width(&self, items: &[(String, &str)]) -> i32 {
        items.iter().map(|(k, label)| self.cap_width(k) + Ui::label_width(self.lang.text(label), false) + 16).sum::<i32>() - 12
    }

    /// Inputs and what they do, in a line from `x`.
    pub(super) fn caps(&mut self, mut x: i32, y: i32, items: &[(String, &str)], ink: Color) {
        for (k, label) in items {
            x += self.cap(x, y, k) + 4;
            self.text(x, y + 3, 1, label, ink);
            x += Ui::label_width(self.lang.text(label), false) + 12;
        }
    }
}

/// The mouse with the button or the wheel an input names pressed.
fn mouse(input: &str) -> Option<&'static [&'static str]> {
    Some(match input {
        "LMB" | "Left click" => &[
            "..kkkkk..",
            ".kyykWWk.",
            "kyyykWWWk",
            "kyyykWWWk",
            "kyyykWWWk",
            "kkkkkkkkk",
            "kWWWWWWWk",
            "kWWWWWWWk",
            "kWWWWWWWk",
            "kwWWWWWwk",
            "kSwwwwwSk",
            ".kSSSSSk.",
            "..kkkkk..",
        ],
        "RMB" | "Right click" => &[
            "..kkkkk..",
            ".kWWkyyk.",
            "kWWWkyyyk",
            "kWWWkyyyk",
            "kWWWkyyyk",
            "kkkkkkkkk",
            "kWWWWWWWk",
            "kWWWWWWWk",
            "kWWWWWWWk",
            "kwWWWWWwk",
            "kSwwwwwSk",
            ".kSSSSSk.",
            "..kkkkk..",
        ],
        "MMB" | "Middle" | "Wheel" => &[
            "..kkkkk..",
            ".kWkykWk.",
            "kWWkykWWk",
            "kWWkykWWk",
            "kWWkykWWk",
            "kkkkkkkkk",
            "kWWWWWWWk",
            "kWWWWWWWk",
            "kWWWWWWWk",
            "kwWWWWWwk",
            "kSwwwwwSk",
            ".kSSSSSk.",
            "..kkkkk..",
        ],
        _ => return None,
    })
}

impl Menu {
    /// The frame of a menu with its title; `parent` is the page its arrow
    /// goes back to.
    pub(super) fn frame(&mut self, c: &mut Canvas, info: &MenuInfo, parent: Option<Page>) {
        self.accent = info.accent;
        self.dock = info.dock;
        self.keyed = false;
        let (w, h) = info.dock.outer();
        let accent = info.accent;
        let title = c.lang.text(info.title).to_owned();
        match info.dock {
            Dock::Bottom => {
                // the title is a folder too, the first
                c.raised([0, 1, 94, 34], accent);
                let (tw, scale) =
                    if Ui::label_width(&title, true) * 2 <= 62 { (2 * Ui::label_width(&title, true), 2) } else { (Ui::label_width(&title, true), 1) };
                c.item(8, 7, 1, info.icon);
                c.bold(28 + (62 - tw) / 2, 15 - 4 * scale, scale as u32, &title, INK);
                c.panel([0, 29, w, h - 29], accent);
            }
            Dock::Centre | Dock::Right => {
                c.panel([0, 0, w, h], accent);
                let high = info.dock.at().1 - 10;
                c.rect([4, 4, w - 8, high - 4], fade(mix(NIGHT, accent, 0.24), 0.9));
                c.rect([4, high, w - 8, 1], OUTLINE);
                c.rect([4, high + 1, w - 8, 1], fade(accent, 0.34));
                let mut x = 12;
                if let Some(page) = parent {
                    let hot = self.register(c, [6, 6, 22, high - 4], Action::Page(page));
                    c.chevron(13, high / 2 - 1, true, if hot { LIGHT } else { accent });
                    x += 14;
                }
                let y = (high - 20) / 2 + 2;
                c.raised([x, y, 22, 22], mix(DARK, accent, 0.34));
                match self.page {
                    Page::Settings | Page::Controls | Page::Saves => c.symbol(x + 3, y + 4, Action::Page(self.page), LIGHT),
                    _ => c.item(x + 3, y + 2, 1, info.icon),
                }
                c.bold(x + 30, y + 4, 2, &title, PAPER);
            }
        }
    }

    /// The line under the page: the keys it goes by, and the way back to
    /// the game.
    pub(super) fn foot(&mut self, c: &mut Canvas, e: &Engine, info: &MenuInfo, system: bool) {
        let (w, y) = (info.dock.outer().0, info.dock.foot());
        c.rect([10, y - 3, w - 20, 1], fade(LINE, 0.7));
        let key = if e.input.pad {
            "B".to_owned()
        } else if system {
            "Esc".to_owned()
        } else {
            e.bindings.first(info.action)
        };
        let word = match (system, self.entered || e.sim.tick > 0) {
            (false, _) => "Close",
            (true, true) => "Resume",
            (true, false) => "Play",
        };
        let wide = c.cap_width(&key) + 4 + Ui::label_width(c.lang.text(word), false);
        let hot = self.register(c, [w - wide - 16, y - 1, wide + 10, 17], Action::Resume);
        c.caps(w - wide - 11, y + 1, &[(key, word)], if hot { LIGHT } else { self.accent });
    }

    /// The line under the page if the page has not said anything there.
    pub(super) fn usual_keys(&mut self, c: &mut Canvas, e: &Engine, info: &MenuInfo) {
        if self.keyed || self.naming.is_some() || self.rebind.is_some() {
            return;
        }
        let y = info.dock.foot() + 1;
        let x = info.dock.at().0;
        if self.page == Page::Saves && !e.status.is_empty() {
            return c.text(x, y + 3, 1, &fit(&e.status, 405, false), MUTED);
        }
        let keys: &[(&str, &str)] = if e.input.pad {
            &[("D-pad", "Move"), ("A", "Select")]
        } else if matches!(self.page, Page::Tools | Page::Workshop | Page::Quick) {
            &[("LMB", "Take"), ("1-9", "Pin to the belt")]
        } else {
            &[("Arrows", "Move"), ("Enter", "Select")]
        };
        let keys: Vec<(String, &str)> = keys.iter().map(|&(k, v)| (k.to_owned(), v)).collect();
        c.caps(x, y, &keys, MUTED);
    }
}

impl MenuPanel<'_, '_> {
    /// The room there is, in logical pixels ([`Dock::room`]).
    pub fn room(&self) -> (i32, i32) {
        self.menu.dock.room()
    }

    /// The colour of this menu.
    pub fn accent(&self) -> [f32; 4] {
        self.menu.accent
    }

    /// Place for one thing at [x, y, width, height]: `on` it is in hand,
    /// `hot` pointed at ([`MenuPanel::hotspot`]).
    pub fn slot(&mut self, [x, y, w, h]: [i32; 4], on: bool, hot: bool) {
        self.canvas.slot([self.at.0 + x, self.at.1 + y, w, h], on, hot, self.menu.accent);
    }

    /// An area that takes up `tool` and closes the menu; the number keys
    /// pin the tool to the belt there. True while it is pointed at.
    pub fn tool_spot(&mut self, [x, y, w, h]: [i32; 4], tool: Tool) -> bool {
        self.menu.register(self.canvas, [self.at.0 + x, self.at.1 + y, w, h], Action::Equip(tool))
    }

    /// An input as its keycap or mouse button, 13 pixels high; returns its
    /// width.
    pub fn cap(&mut self, x: i32, y: i32, input: &str) -> i32 {
        self.canvas.cap(self.at.0 + x, self.at.1 + y, input)
    }

    /// Text at most `width` wide, broken at spaces, 11 pixels a line;
    /// returns how many lines there are.
    pub fn lines(&mut self, x: i32, y: i32, width: i32, text: &str, color: [f32; 4]) -> i32 {
        let rows = wrap(self.canvas.lang.text(text), width);
        for (i, row) in rows.iter().enumerate() {
            self.canvas.raw(self.at.0 + x, self.at.1 + y + 11 * i as i32, 1, row, color, false);
        }
        rows.len() as i32
    }

    /// The inputs this page goes by, in the line under it.
    pub fn keys(&mut self, items: &[(String, &str)]) {
        self.menu.keyed = true;
        self.canvas.caps(self.at.0, self.menu.dock.foot() + 1, items, MUTED);
    }

    /// A folder on top of a [`Dock::Bottom`] menu, from `x`: its name and
    /// room for a 16-pixel picture over it, whose corner is returned.
    pub fn folder(&mut self, x: i32, width: i32, id: u32, label: &str, active: bool) -> (i32, i32) {
        let a = self.action(id);
        let accent = self.menu.accent;
        let top = if active { 0 } else { 4 };
        let fx = self.at.0 + x;
        let hot = self.menu.register(self.canvas, [fx, top, width, 30 - top], a);
        let c = &mut *self.canvas;
        let rim = mix(rgb(0x2a4a4c), accent, if active { 0.75 } else { 0.2 });
        let face = if active {
            mix(rgb(0x14363d), accent, 0.05)
        } else if hot {
            mix(rgb(0x17393f), accent, 0.16)
        } else {
            rgb(0x0e2a31)
        };
        // the open one is of a piece with the bench under it
        let foot = if active { 33 } else { 29 };
        c.notched([fx, top, width, 3], 2, OUTLINE);
        c.rect([fx, top + 2, width, foot - top - 2 - if active { 3 } else { 0 }], OUTLINE);
        c.rect([fx + 2, top + 1, width - 4, 1], rim);
        c.rect([fx + 1, top + 2, width - 2, foot - top - 2], if active { rim } else { face });
        c.rect([fx + 2, top + 2, width - 4, foot - top - 2], face);
        if active {
            c.rect([fx + 2, top + 2, width - 4, 1], accent);
        }
        let name = fit(c.lang.text(label), width - 4, false);
        let ink = if active {
            LIGHT
        } else if hot {
            accent
        } else {
            MUTED
        };
        // (they all stand on one line, whichever is open)
        c.centre(fx + width / 2, 20, &name, ink);
        (x + width / 2 - 8, top.min(2) + 2 - self.at.1)
    }
}

/// Split `s` into lines of at most `width` pixels at its spaces.
pub(super) fn wrap(s: &str, width: i32) -> Vec<String> {
    let mut lines = vec![String::new()];
    for word in s.split_whitespace() {
        let line = lines.last_mut().expect("a line");
        let longer = if line.is_empty() { word.to_owned() } else { format!("{line} {word}") };
        if Ui::label_width(&longer, false) > width && !line.is_empty() {
            lines.push(word.to_owned());
        } else {
            *line = longer;
        }
    }
    lines
}
