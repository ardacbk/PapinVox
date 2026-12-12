//! The pause menu and equipment HUD share a pixel grid and a material atlas.
//! Hit boxes are recorded from the controls actually drawn in output pixels.
use super::regions::{BoxOp, BAR_SLOTS};
use super::*;
use crate::bindings::Slot;

type Color = [f32; 4];
const INK: Color = [0.065, 0.085, 0.12, 1.0];
const DARK: Color = [0.115, 0.15, 0.20, 1.0];
const PAPER: Color = [0.92, 0.91, 0.84, 1.0];
const TILE: Color = [0.98, 0.97, 0.91, 1.0];
const LINE: Color = [0.73, 0.75, 0.65, 1.0];
const MUTED: Color = [0.32, 0.39, 0.33, 1.0];
const LIGHT: Color = [0.91, 0.94, 0.84, 1.0];
const MINT: Color = [0.46, 0.9, 0.81, 1.0];
const GOLD: Color = [1.0, 0.76, 0.36, 1.0];

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Page {
    #[default]
    World,
    Inventory,
    Tools,
    /// What to do with the marked box (a tab of Tools).
    Box,
    Settings,
    Controls,
    Saves,
    Game,
    Exit,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Tool {
    #[default]
    Build,
    Paint,
    Ignite,
    Water,
    Blast,
    Select,
    Stamp,
    Line,
    Box,
    /// A hollow box.
    Room,
    Ball,
    Fill,
}

/// The order of the Tools page and of the next-tool key.
const TOOLS: [Tool; 12] =
    [Tool::Build, Tool::Paint, Tool::Line, Tool::Box, Tool::Room, Tool::Ball, Tool::Fill, Tool::Ignite, Tool::Water, Tool::Blast, Tool::Select, Tool::Stamp];

/// Lower edge of the HUD's status card, in design pixels.
const STATUS_CARD_BOTTOM: i32 = 38;

impl Tool {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Build => "Brush",
            Self::Paint => "Paint",
            Self::Ignite => "Fire",
            Self::Water => "Water jet",
            Self::Blast => "Blast",
            Self::Select => "Box select",
            Self::Stamp => "Stamp",
            Self::Line => "Line",
            Self::Box => "Box",
            Self::Room => "Room",
            Self::Ball => "Ball",
            Self::Fill => "Fill",
        }
    }
    pub(super) fn repeats(self) -> bool {
        matches!(self, Self::Build | Self::Paint | Self::Water)
    }
    /// Choosing a material leaves these equipped; others give way to the brush.
    fn uses_material(self) -> bool {
        self.is_shape() || matches!(self, Self::Build | Self::Paint | Self::Fill)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    Game(u32),
    Page(Page),
    Resume,
    Quit,
    Material(usize),
    Equip(Tool),
    BoxOp(BoxOp),
    ClearBox,
    /// One step down or up on a value of the Settings page.
    Dial(Dial, bool),
    Shape,
    Smaller,
    Larger,
    Undo,
    Redo,
    Copy,
    Rotate,
    Mirror,
    Fullscreen,
    Quality(u8),
    Vsync,
    Shadows,
    Ao,
    Taa,
    Bloom,
    Far,
    Shafts,
    Diagnostics,
    Options(bool),
    Flight,
    Support,
    Clock,
    Glow,
    Grass,
    Looks,
    Prev,
    Next,
    /// Rebind an action (its index in the table): key slot 0 or 1, or 2 the pad.
    Rebind(usize, u8),
    ResetBindings,
    /// The Controls page shows the bindings, or every key in a list.
    ControlsList(bool),
    Slot(usize),
    NewSlot,
    SaveSlot,
    LoadSlot,
    DeleteSlot,
    QuickSave,
}

/// The values the Settings page moves in steps.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Dial {
    Volume,
    Music,
    Ambience,
    Look,
    Fov,
    FlySpeed,
    Hour,
    Rain,
    Clouds,
    Autosave,
}

const AUTOSAVE_STEPS: [f32; 6] = [0.0, 1.0, 2.0, 5.0, 10.0, 15.0];

#[derive(Default)]
pub(super) struct Menu {
    page: Page,
    pub(super) tool: Tool,
    world_options: bool,
    spread: usize,
    pointer: Option<Vec2>,
    focus: Option<usize>,
    hits: Vec<(Action, [f32; 4])>,
    /// The Controls page lists every key instead of the binding table.
    controls_list: bool,
    /// Waiting for the input to bind: action index and slot.
    rebind: Option<(usize, Slot)>,
    /// The slots as found when the Saves page opened, the one picked, a
    /// name being typed for a new one, and a delete waiting for a second click.
    slots: Vec<crate::saves::SlotInfo>,
    slot: Option<usize>,
    naming: Option<String>,
    confirm_delete: bool,
    shift: bool,
    last_brush: Option<(MaterialId, i32, bool)>,
    hint_until: u64,
}

fn contains(rect: [f32; 4], p: Vec2) -> bool {
    p.x >= rect[0] && p.y >= rect[1] && p.x < rect[0] + rect[2] && p.y < rect[1] + rect[3]
}

fn material_name(id: MaterialId) -> String {
    let name = papinvox_core::material::get(id).map_or("Unknown", |m| m.name);
    let mut chars = name.chars();
    chars.next().map_or_else(String::new, |first| first.to_uppercase().chain(chars).collect())
}

fn tint(c: Color, v: f32) -> Color {
    [(c[0] * v).min(1.0), (c[1] * v).min(1.0), (c[2] * v).min(1.0), c[3]]
}

/// All layout coordinates are in design pixels. Drawing and hit testing use
/// the same transform, independently of the scene's trace resolution.
struct Canvas<'a> {
    ui: &'a mut Ui,
    x: f32,
    y: f32,
    unit: f32,
}
/// Content area of a game's pause page, 350 by 218 logical pixels.
/// The same transform maps drawing and hit testing at every display scale.
pub struct MenuPanel<'a, 'ui> {
    canvas: &'a mut Canvas<'ui>,
    menu: &'a mut Menu,
}

impl MenuPanel<'_, '_> {
    /// Filled rectangle at [x, y, width, height].
    pub fn rect(&mut self, [x, y, w, h]: [i32; 4], color: [f32; 4]) {
        self.canvas.rect([124 + x, 46 + y, w, h], color);
    }
    /// Text at the given multiple of the eight-pixel font.
    pub fn text(&mut self, x: i32, y: i32, scale: u32, label: &str, color: [f32; 4]) {
        self.canvas.text(124 + x, 46 + y, scale, label, color);
    }
    /// Register an interactive button delivering its id to [`Game::menu_button`].
    pub fn button(&mut self, [x, y, w, h]: [i32; 4], id: u32, label: &str, selected: bool) {
        self.menu.button(self.canvas, [124 + x, 46 + y, w, h], Action::Game(id), label, selected);
    }
}

impl Canvas<'_> {
    fn bounds(&self, b: [i32; 4]) -> [f32; 4] {
        [
            (self.x + b[0] as f32 * self.unit).round(),
            (self.y + b[1] as f32 * self.unit).round(),
            (b[2] as f32 * self.unit).round(),
            (b[3] as f32 * self.unit).round(),
        ]
    }
    fn rect(&mut self, b: [i32; 4], c: Color) {
        let [x, y, w, h] = self.bounds(b);
        self.ui.rect(x, y, w, h, c);
    }
    fn text(&mut self, x: i32, y: i32, scale: u32, s: &str, c: Color) {
        let [x, y, _, _] = self.bounds([x, y, 0, 0]);
        self.ui.glyphs(x, y, (self.unit * scale as f32).floor().max(1.0) as u32, c, s);
    }
    // Three pixel-stepped faces. The grass cap, bark rings and brick courses
    // distinguish common building materials even when their swatches are close.
    fn cube(&mut self, x: i32, y: i32, r: i32, id: MaterialId) {
        let c = papinvox_core::material::get(id).map_or([0.6; 3], |m| m.color);
        let top = [c[0].max(0.0).sqrt(), c[1].max(0.0).sqrt(), c[2].max(0.0).sqrt(), 1.0];
        let side = if id == ids::GRASS { [0.62, 0.43, 0.26, 1.0] } else { top };
        for i in 0..2 * r {
            let depth = i.min(2 * r - 1 - i) / 2;
            let top_y = y + r / 2 - depth;
            let side_y = y + r / 2 + depth + 1;
            self.rect([x + i, top_y, 1, side_y - top_y], top);
            let shade = if i < r { 0.83 } else { 0.62 };
            self.rect([x + i, side_y, 1, r], tint(side, shade));
            if id == ids::GRASS {
                self.rect([x + i, side_y, 1, 2], tint(top, shade));
            }
            if matches!(id, ids::BRICK | ids::PLANKS) {
                self.rect([x + i, side_y + r / 2, 1, 1], tint(side, shade * 0.7));
            }
        }
        if id == ids::LOG {
            self.rect([x + r - 3, y + r / 2 - 1, 6, 2], tint(top, 0.66));
        }
    }
    fn icon(&mut self, x: i32, y: i32, tool: Tool) {
        let (rows, c) = match tool {
            Tool::Ignite => ([0x08, 0x0c, 0x2c, 0x3e, 0x7f, 0x7e, 0x3c, 0x18], [0.94, 0.43, 0.16, 1.0]),
            Tool::Water => ([0x08, 0x18, 0x18, 0x3c, 0x7e, 0x7e, 0x3c, 0x18], [0.20, 0.59, 0.84, 1.0]),
            Tool::Blast => ([0x0e, 0x18, 0x3c, 0x7e, 0x66, 0x66, 0x7e, 0x3c], [0.82, 0.28, 0.20, 1.0]),
            Tool::Select => ([0xe7, 0x81, 0x81, 0, 0, 0x81, 0x81, 0xe7], [0.35, 0.56, 0.28, 1.0]),
            Tool::Stamp => ([0x3c, 0x3c, 0x18, 0x18, 0x7e, 0xff, 0, 0x7e], [0.58, 0.38, 0.24, 1.0]),
            Tool::Line => ([0xc0, 0xe0, 0x70, 0x38, 0x1c, 0x0e, 0x07, 0x03], [0.62, 0.48, 0.30, 1.0]),
            Tool::Box => ([0x00, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e, 0x00], [0.45, 0.55, 0.66, 1.0]),
            Tool::Room => ([0xff, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0xff], [0.45, 0.55, 0.66, 1.0]),
            Tool::Ball => ([0x3c, 0x7e, 0xff, 0xff, 0xff, 0xff, 0x7e, 0x3c], [0.66, 0.42, 0.52, 1.0]),
            Tool::Fill => ([0x81, 0x81, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7e], [0.60, 0.52, 0.22, 1.0]),
            Tool::Paint => ([0x03, 0x07, 0x0e, 0x1c, 0x38, 0x70, 0xe0, 0xc0], [0.62, 0.36, 0.72, 1.0]),
            Tool::Build => {
                self.cube(x, y, 8, ids::GRASS);
                return;
            }
        };
        for (j, row) in rows.iter().enumerate() {
            for i in 0..8 {
                if row & (1 << (7 - i)) != 0 {
                    self.rect([x + i * 2, y + j as i32 * 2, 2, 2], c);
                }
            }
        }
    }
}

impl Menu {
    fn page(&mut self, p: Page) {
        self.page = p;
        self.spread = 0;
        self.focus = None;
        self.hits.clear();
        self.rebind = None;
        self.naming = None;
        self.confirm_delete = false;
    }
    fn hit(&self) -> Option<Action> {
        self.pointer.and_then(|p| self.hits.iter().find(|(_, b)| contains(*b, p)).map(|(a, _)| *a))
    }
    fn register(&mut self, c: &Canvas, b: [i32; 4], a: Action) -> bool {
        let rect = c.bounds(b);
        let active = self.pointer.is_some_and(|p| contains(rect, p)) || self.focus == Some(self.hits.len());
        self.hits.push((a, rect));
        active
    }
    fn button(&mut self, c: &mut Canvas, b: [i32; 4], a: Action, label: &str, selected: bool) {
        let hover = self.register(c, b, a);
        let [x, y, w, h] = b;
        c.rect([x, y + 1, w, h], LINE);
        c.rect(
            [x, y, w, h - 1],
            if hover {
                MINT
            } else if selected {
                [0.82, 0.89, 0.70, 1.0]
            } else {
                TILE
            },
        );
        if selected {
            c.rect([x, y, 3, h - 1], MUTED);
        }
        c.text(x + 6, y + (h - 8) / 2, 1, label, INK);
    }
    fn draw(&mut self, ui: &mut Ui, e: &Engine, help: &[(String, String)], game: &impl Game) {
        let (width, height) = (ui.size.0 as f32, ui.size.1 as f32);
        let fit = (width / 500.0).min(height / 284.0);
        let unit = if fit >= 1.0 { fit.floor().min(4.0) } else { fit.max(0.1) };
        ui.rect(0.0, 0.0, width, height, [0.045, 0.085, 0.08, 0.60]);
        let mut c = Canvas { x: ((width - 492.0 * unit) / 2.0).floor(), y: ((height - 276.0 * unit) / 2.0).floor(), unit, ui };
        self.hits.clear();
        c.rect([4, 5, 492, 276], [0.035, 0.055, 0.045, 0.65]);
        c.rect([0, 0, 492, 276], INK);
        c.rect([2, 36, 488, 238], PAPER);
        c.cube(10, 5, 12, ids::GRASS);
        c.text(43, 10, 2, "PapinVox", LIGHT);
        c.rect([418, 15, 2, 7], GOLD);
        c.rect([422, 15, 2, 7], GOLD);
        c.text(431, 15, 1, "PAUSED", LIGHT);
        c.rect([2, 36, 107, 238], DARK);
        for (i, (page, label)) in [
            (Page::World, "World"),
            (Page::Inventory, "Inventory"),
            (Page::Tools, "Tools"),
            (Page::Settings, "Settings"),
            (Page::Controls, "Controls"),
            (Page::Saves, "Saves"),
            (Page::Game, game.menu_title().unwrap_or_default()),
        ]
        .into_iter()
        .enumerate()
        {
            let here = self.page == page || (self.page == Page::Box && page == Page::Tools);
            if !e.controls.editing && matches!(page, Page::Inventory | Page::Tools) {
                continue;
            }
            if label.is_empty() {
                continue;
            }
            let y = 40 + 24 * i as i32;
            let b = [7, y, 97, 23];
            let hover = self.register(&c, b, Action::Page(page));
            if here || hover {
                c.rect(b, if here { PAPER } else { tint(DARK, 1.4) });
            }
            if here {
                c.rect([7, y, 3, 23], MINT);
            }
            c.text(16, y + 8, 1, label, if here { INK } else { LIGHT });
        }
        let quit = [9, 211, 92, 21];
        if self.register(&c, quit, Action::Page(Page::Exit)) {
            c.rect(quit, tint(DARK, 1.4));
        }
        c.text(17, 218, 1, "Quit game", LIGHT);
        let b = [9, 239, 92, 25];
        let hover = self.register(&c, b, Action::Resume);
        c.rect(b, if hover { LIGHT } else { MINT });
        c.text(19, 248, 1, "Resume  >", INK);
        match self.page {
            Page::Game => game.menu_page(e, &mut MenuPanel { canvas: &mut c, menu: self }),
            Page::Exit => {
                c.text(125, 48, 2, "Leave world?", INK);
                c.text(125, 91, 1, "Unsaved changes will be lost.", MUTED);
                self.button(&mut c, [124, 126, 169, 27], Action::Page(Page::World), "Back to world menu", false);
                self.button(&mut c, [302, 126, 172, 27], Action::Quit, "Quit game", false);
            }
            Page::World => {
                c.text(125, 48, 2, "World", INK);
                if let Some(title) = game.menu_title() {
                    self.button(&mut c, [302, 44, 172, 23], Action::Page(Page::Game), &format!("F7   {title}"), false);
                }
                c.rect([124, 76, 350, 73], [0.24, 0.35, 0.29, 1.0]);
                // A little voxel landscape shares its materials with the palette.
                for (x, y, id) in [(376, 98, ids::STONE), (398, 105, ids::GRASS), (420, 94, ids::GRASS), (398, 81, ids::LOG), (396, 72, ids::LEAVES)] {
                    c.cube(x, y + 12, 11, id);
                }
                let title = match e.origin.scene {
                    Scene::Landscape => format!("VALLEY  {}", e.origin.seed),
                    Scene::Wildwood => format!("WILDWOOD  {}", e.origin.seed),
                    Scene::Gorge => format!("EMBER GORGE  {}", e.origin.seed),
                    Scene::Highlands => format!("HIGHLANDS  {}", e.origin.seed),
                    _ => "CURRENT WORLD".to_string(),
                };
                c.text(135, 93, 1, &title, MINT);
                let meters = e.camera.pos * papinvox_core::voxel_size_m();
                c.text(135, 114, 1, &format!("X {:.0}   Y {:.0}   Z {:.0} m", meters.x, meters.y, meters.z), LIGHT);
                self.button(&mut c, [124, 164, 169, 27], Action::Page(Page::Saves), "Save or load", false);
                if e.controls.quick_save.is_some() {
                    self.button(&mut c, [302, 164, 172, 27], Action::QuickSave, "Quick save", false);
                }
                if e.controls.editing {
                    self.button(&mut c, [124, 201, 169, 27], Action::Page(Page::Inventory), "Choose material", false);
                    self.button(&mut c, [302, 201, 172, 27], Action::Page(Page::Tools), "Choose tool", false);
                }
                let status = if e.status.is_empty() { "Esc to return to the world" } else { &e.status };
                c.text(125, 248, 1, &shorten(status, 43), MUTED);
            }
            Page::Inventory => {
                c.text(125, 48, 2, "Inventory", INK);
                // the bar's slots on top, the rest below in rows of nine
                let materials = &e.controls.materials;
                let rest = materials.len().saturating_sub(BAR_SLOTS);
                let pages = rest.div_ceil(2 * BAR_SLOTS).max(1);
                self.spread = self.spread.min(pages - 1);
                let below = BAR_SLOTS + self.spread * 2 * BAR_SLOTS;
                let mut named = e.controls.selected;
                for slot in (0..materials.len().min(BAR_SLOTS)).chain(below..materials.len().min(below + 2 * BAR_SLOTS)) {
                    let i = if slot < BAR_SLOTS { slot } else { slot - below + BAR_SLOTS };
                    let x = 124 + (i % BAR_SLOTS) as i32 * 39;
                    let y = 88 + (i / BAR_SLOTS) as i32 * 36 + if slot < BAR_SLOTS { 0 } else { 12 };
                    let b = [x, y, 36, 33];
                    let selected = self.tool.uses_material() && slot == e.controls.selected;
                    let hover = self.register(&c, b, Action::Material(slot));
                    if hover {
                        named = slot;
                    }
                    c.rect([x, y + 2, 36, 33], LINE);
                    c.rect(b, if hover || selected { MINT } else { TILE });
                    c.cube(x + 8, y + 5, 10, materials[slot]);
                    if slot < BAR_SLOTS {
                        c.text(x + 2, y + 2, 1, &(slot + 1).to_string(), MUTED);
                    }
                }
                c.text(125, 74, 1, "On the bar", MUTED);
                if rest > 0 {
                    c.text(125, 125, 1, "More: a click puts it in the slot in hand", MUTED);
                }
                if let Some(&id) = materials.get(named) {
                    c.text(300, 74, 1, &shorten(&material_name(id), 21), INK);
                }
                if pages > 1 {
                    self.pager(&mut c, pages, 209);
                }
                c.text(124, 233, 1, "Brush", MUTED);
                self.button(&mut c, [176, 226, 91, 22], Action::Shape, if e.controls.cube_brush { "Cube" } else { "Sphere" }, false);
                self.button(&mut c, [281, 226, 24, 22], Action::Smaller, "-", false);
                c.text(312, 233, 1, &format!("{} cells", 2 * e.controls.brush + 1), INK);
                self.button(&mut c, [389, 226, 24, 22], Action::Larger, "+", false);
                c.text(125, 256, 1, "Select a material to equip it.", MUTED);
            }
            Page::Tools => {
                c.text(125, 48, 2, "Tools", INK);
                self.tool_tabs(&mut c);
                for (i, t) in TOOLS.into_iter().enumerate() {
                    if (t == Tool::Blast && e.controls.blast_m <= 0.0) || (t == Tool::Water && !e.controls.materials.contains(&ids::WATER)) {
                        continue;
                    }
                    let x = 124 + (i % 3) as i32 * 118;
                    let y = 72 + (i / 3) as i32 * 27;
                    let b = [x, y, 113, 24];
                    let hover = self.register(&c, b, Action::Equip(t));
                    c.rect([x, y + 2, 113, 24], LINE);
                    c.rect(b, if hover || self.tool == t { MINT } else { TILE });
                    c.icon(x + 7, y + 4, t);
                    c.text(x + 29, y + 8, 1, t.label(), INK);
                }
                c.text(124, 184, 1, "Editing", MUTED);
                for (i, (a, label)) in
                    [(Action::Undo, "Undo"), (Action::Redo, "Redo"), (Action::Copy, "Copy box"), (Action::Rotate, "Turn stamp"), (Action::Mirror, "Flip stamp")]
                        .into_iter()
                        .enumerate()
                {
                    self.button(&mut c, [124 + (i % 3) as i32 * 118, 197 + (i / 3) as i32 * 27, 113, 23], a, label, false);
                }
                c.text(124, 255, 1, &shorten(&e.status, 43), MUTED);
            }
            Page::Box => self.box_page(&mut c, e),
            Page::Settings => self.settings(&mut c, e),
            Page::Saves => self.saves_page(&mut c, e),
            Page::Controls if !self.controls_list => self.bindings_page(&mut c, e),
            Page::Controls => {
                c.text(125, 48, 2, "Controls", INK);
                self.button(&mut c, [300, 46, 84, 18], Action::ControlsList(false), "Bindings", false);
                self.button(&mut c, [390, 46, 84, 18], Action::ControlsList(true), "All keys", true);
                let pages = help.len().div_ceil(6).max(1);
                self.spread = self.spread.min(pages - 1);
                for (i, (key, act)) in help.iter().skip(self.spread * 6).take(6).enumerate() {
                    let y = 78 + 26 * i as i32;
                    c.text(125, y, 1, &shorten(key, 42), INK);
                    c.text(125, y + 11, 1, &shorten(act, 44), MUTED);
                }
                self.pager(&mut c, pages, 242);
            }
        }
    }
    fn pager(&mut self, c: &mut Canvas, pages: usize, y: i32) {
        if self.spread > 0 {
            self.button(c, [124, y, 38, 18], Action::Prev, "<", false);
        }
        c.text(177, y + 5, 1, &format!("{} / {}", self.spread + 1, pages), MUTED);
        if self.spread + 1 < pages {
            self.button(c, [251, y, 38, 18], Action::Next, ">", false);
        }
    }
    fn settings(&mut self, c: &mut Canvas, e: &Engine) {
        c.text(125, 48, 2, "Settings", INK);
        self.button(c, [124, 77, 169, 21], Action::Options(false), "Display", !self.world_options);
        self.button(c, [302, 77, 172, 21], Action::Options(true), "World & sound", self.world_options);
        let on = |v| if v { "On" } else { "Off" };
        let s = &e.settings;
        let g = &e.gpu_info;
        if !self.world_options {
            c.text(124, 113, 1, "Trace", MUTED);
            for (i, (percent, label)) in [(100, "Native"), (75, "75%"), (50, "50%"), (0, "Auto")].into_iter().enumerate() {
                let selected = if percent == 0 { g.auto_scale } else { !g.auto_scale && (g.render_scale * 100.0).round() as u8 == percent };
                self.button(c, [177 + 75 * i as i32, 106, 70, 21], Action::Quality(percent), label, selected);
            }
        }
        let dials: &[Dial] = if self.world_options {
            &[Dial::Volume, Dial::Music, Dial::Ambience, Dial::Hour, Dial::Rain, Dial::Clouds, Dial::FlySpeed, Dial::Autosave]
        } else {
            &[Dial::Fov, Dial::Look]
        };
        let items = if self.world_options {
            vec![
                (Action::Clock, format!("Day cycle {}", on(e.day.is_some_and(|v| v.day_length_s > 0.0)))),
                (Action::Flight, if e.player.is_none() { "Mode  Fly".into() } else { "Mode  Walk".into() }),
                (Action::Support, format!("Support {}", on(e.sim.support_on_place))),
                (Action::Grass, format!("Grass {}", on(s.grass))),
                (Action::Glow, format!("Glow lights {}", on(s.glow_lights))),
            ]
        } else {
            vec![
                (Action::Fullscreen, format!("Fullscreen {}", on(g.fullscreen))),
                (Action::Vsync, format!("VSync {}", on(g.vsync))),
                (Action::Taa, format!("Anti-aliasing {}", on(s.taa))),
                (Action::Shadows, format!("Shadows {}", on(s.shadows))),
                (Action::Ao, format!("Occlusion {}", on(s.ao))),
                (Action::Bloom, format!("Bloom {}", on(s.bloom))),
                (Action::Shafts, format!("Sun shafts {}", on(s.shafts))),
                (Action::Far, format!("Far detail {}", on(s.far_filter))),
                (Action::Diagnostics, format!("Frame stats {}", on(e.diagnostics))),
                (Action::Looks, format!("Materials {}", on(g.looks_enabled))),
            ]
        };
        let top = if self.world_options { 104 } else { 131 };
        let place = |i: usize| [124 + (i % 2) as i32 * 177, top + (i / 2) as i32 * 20, 171, 18];
        for (i, &d) in dials.iter().enumerate() {
            self.dial(c, place(i), d, e);
        }
        for (i, (a, label)) in items.iter().enumerate() {
            self.button(c, place(dials.len() + i), *a, label, false);
        }
        if !self.world_options {
            c.text(124, 253, 1, &format!("Display {}x{}  /  Trace {}x{}", g.output_size.0, g.output_size.1, g.internal_size.0, g.internal_size.1), MUTED);
        }
    }
}

fn shorten(s: &str, limit: usize) -> String {
    if s.chars().count() <= limit {
        s.into()
    } else {
        s.chars().take(limit.saturating_sub(3)).chain("...".chars()).collect()
    }
}

impl Engine {
    pub(super) fn draw_menu<G: Game>(&mut self, game: &G) {
        let mut menu = std::mem::take(&mut self.menu);
        let mut ui = std::mem::take(&mut self.ui);
        let mut help = Vec::new();
        if menu.page == Page::Controls {
            help = self.builtin_help();
            help.extend(game.help());
        }
        menu.draw(&mut ui, self, &help, game);
        self.ui = ui;
        self.menu = menu;
    }
    /// Equip the next tool in [`TOOLS`] (` , the key left of 1), or with Shift
    /// held the one before; the stamp only once something is copied.
    pub(super) fn next_tool(&mut self) {
        let back = self.input.down(KeyCode::ShiftLeft) || self.input.down(KeyCode::ShiftRight);
        let step = if back { TOOLS.len() - 1 } else { 1 };
        let mut i = TOOLS.iter().position(|&t| t == self.menu.tool).unwrap_or(0);
        loop {
            i = (i + step) % TOOLS.len();
            let t = TOOLS[i];
            let usable = match t {
                Tool::Stamp => self.clipboard.is_some(),
                Tool::Blast => self.controls.blast_m > 0.0,
                _ => true,
            };
            if usable {
                self.menu.tool = t;
                self.anchor = None;
                self.status = format!("{} equipped", t.label());
                return;
            }
        }
    }

    /// Display pixels per design pixel of the in-game HUD.
    fn hud_unit(&self) -> f32 {
        let (w, h) = (self.ui.size.0 as f32, self.ui.size.1 as f32);
        (w / 385.0).min(h / 315.0).floor().clamp(1.0, 4.0)
    }

    /// Top-left corner, in display pixels, where a game can draw its own
    /// panel without covering the HUD's status card (walking or flying,
    /// the hour and the position).
    pub fn hud_free_top_left(&self) -> (f32, f32) {
        let unit = self.hud_unit();
        (6.0 * unit, (STATUS_CARD_BOTTOM + 6) as f32 * unit)
    }

    /// The heads-up display while playing: the reticle; the material bar
    /// (1-9) with the equipped tool beside it and what the buttons do above
    /// it; where the player is and which way it faces; and the keys (F1).
    pub(super) fn draw_equipment(&mut self) {
        if self.menu.tool == Tool::Blast && self.held.is_none() {
            if let Some((i, local)) = self.cut_target() {
                let b = &self.sim.bodies[i];
                let (lo, hi, k) = b.cross_section(local);
                let span = (hi - lo).as_vec3();
                let start = lo.as_vec3() + span * 0.5;
                let u = b.rot * Vec3::AXES[(k + 1) % 3] * span[(k + 1) % 3] * 0.5;
                let v = b.rot * Vec3::AXES[(k + 2) % 3] * span[(k + 2) % 3] * 0.5;
                let c = b.to_world(start);
                for side in [-1.0, 1.0] {
                    self.dotted(c + u * side - v, c + u * side + v, GOLD);
                    self.dotted(c + v * side - u, c + v * side + u, GOLD);
                }
            }
        } else if self.menu.tool == Tool::Water && self.held.is_none() {
            if let Some(at) = self.pump_target() {
                let side = 2 * papinvox_core::res();
                let lo = papinvox_core::water::wcell(at) * side;
                self.outline_box(lo, lo + IVec3::splat(side), if self.draining() { GOLD } else { MINT });
            }
        } else if self.menu.tool == Tool::Stamp && self.held.is_none() {
            self.stamp_preview();
        } else if self.menu.tool.is_shape() && self.held.is_none() {
            self.shape_preview();
        }
        if self.controls.editing
            && self.menu.tool == Tool::Build
            && self.held.is_none()
            && self.controls.materials.get(self.controls.selected) != Some(&ids::WATER)
            && !self.action_held(action::DIG)
        {
            if let Some((cell, normal)) = self.settings.selected.filter(|(_, n)| *n != IVec3::ZERO) {
                let r = self.controls.brush;
                let centre = cell + normal * (r + 1);
                let lo = centre - IVec3::splat(r);
                let hi = centre + IVec3::splat(r + 1);
                let shape =
                    if self.controls.cube_brush { EditShape::Box { min: lo, max: hi } } else { EditShape::Sphere { center: centre, radius: r as f32 + 0.5 } };
                let blocked = shape.contains(self.camera.pos.floor().as_ivec3()) || self.player.as_ref().is_some_and(|p| p.overlaps_shape(&shape));
                let color = if blocked { [1.0, 0.3, 0.17, 0.9] } else { [0.88, 1.0, 0.97, 0.72] };
                if self.controls.cube_brush || r == 0 {
                    self.outline_box(lo, hi, color);
                } else {
                    self.outline_ball(centre.as_vec3() + Vec3::splat(0.5), r as f32 + 0.5, color);
                }
            }
        }
        let (w, h) = (self.ui.size.0 as f32, self.ui.size.1 as f32);
        let unit = self.hud_unit();
        let (sw, sh) = ((w / unit).floor() as i32, (h / unit).floor() as i32);
        let small = (unit / 2.0).floor().max(1.0) as u32;
        let shade: Color = [0.032, 0.046, 0.065, 0.64];
        let glass: Color = [0.042, 0.058, 0.09, 0.76];
        // a marked box shows with every tool: Delete and Ctrl+X act on it
        if self.controls.editing && (self.menu.tool == Tool::Select || self.selected_box().is_some()) {
            if let Some((lo, hi)) = self.box_preview() {
                self.outline_box(lo, hi, if self.selected_box().is_some() { MINT } else { GOLD });
            }
        }
        let marked = self.selected_box();
        let shape_hint = if self.menu.tool.is_shape() || self.menu.tool == Tool::Fill { self.shape_hint() } else { String::new() };
        let mut c = Canvas { ui: &mut self.ui, x: 0.0, y: 0.0, unit };
        // Draw the reticle at display resolution, after temporal AA and bloom.
        let (cx, cy) = ((w / (2.0 * unit)).round() as i32, (h / (2.0 * unit)).round() as i32);
        let (gap, colour) = self
            .brush_pulse
            .and_then(|(tick, dig)| {
                let elapsed = self.sim.tick.saturating_sub(tick);
                (elapsed < 6).then(|| (3 - elapsed as i32 / 2, if dig { GOLD } else { MINT }))
            })
            .unwrap_or((0, LIGHT));
        for (dx, dy, sx, sy) in [(-4 - gap, 0, 2, 1), (3 + gap, 0, 2, 1), (0, -4 - gap, 1, 2), (0, 3 + gap, 1, 2)] {
            c.rect([cx + dx - 1, cy + dy - 1, sx + 2, sy + 2], [0.07, 0.1, 0.09, 0.7]);
            c.rect([cx + dx, cy + dy, sx, sy], colour);
        }

        // where: walking or flying, the hour, the position and the heading
        let cpm = Self::cells_per_metre();
        let p = self.camera.pos / cpm;
        let (f, _, _) = self.camera.basis();
        let deg = f.x.atan2(-f.z).to_degrees().rem_euclid(360.0);
        let dir = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][((deg + 22.5) / 45.0) as usize % 8];
        let mode = if !self.controls.movement {
            "Camera"
        } else if self.player.as_ref().is_some_and(|p| p.swimming) {
            "Swimming"
        } else if self.player.is_some() {
            "Walking"
        } else {
            "Flying"
        };
        let hour = self.day.as_ref().map(|d| d.hour);
        let lines = [
            match hour {
                Some(hr) => format!("{mode}  {:02}:{:02}", hr as u32 % 24, ((hr.fract()) * 60.0) as u32),
                None => mode.to_owned(),
            },
            format!("{dir:<2} {:>3.0}  {:.0} {:.0} {:.0} m", deg, p.x, p.y, p.z),
        ];
        let card_w = lines.iter().map(|l| l.len() as i32).max().unwrap_or(0) * 8 + 14;
        if self.hud_keys {
            c.rect([6, 6, card_w, STATUS_CARD_BOTTOM - 6], glass);
            c.rect([6, 6, 2, STATUS_CARD_BOTTOM - 6], if self.player.is_some() { MINT } else { GOLD });
            c.text(12, 9, 1, &lines[0], LIGHT);
            c.text(12, 24, 1, &lines[1], MINT);
        }

        // the keys, top right (F1 hides them)
        if self.controls.pause_menu && self.hud_keys {
            let n = |a: &str| self.bindings.describe(a);
            let mut keys: Vec<(String, &str)> = vec![("Esc".into(), "menu"), (n(action::HIDE_KEYS), "hide keys")];
            if self.controls.movement {
                keys.push((n(action::FLY), if self.player.is_some() { "fly" } else { "walk" }));
            }
            if self.controls.editing {
                keys.extend([
                    (n(action::INVENTORY), "inventory"),
                    (format!("{}-{}", n(action::MATERIALS[0]), n(action::MATERIALS[8])), "material"),
                    (n(action::PICK_MATERIAL), "pick material"),
                    (n(action::NEXT_TOOL), "next tool"),
                    (format!("{} {}", n(action::BRUSH_SMALLER), n(action::BRUSH_LARGER)), "brush size"),
                    (n(action::BREAK_OBJECT), "break object"),
                ]);
            }
            if self.controls.carrying {
                keys.push((n(action::PICK_UP), "pick up / drop"));
            }
            // keys in one column, what they do in the next
            let kcol = keys.iter().map(|(k, _)| k.len() as i32).max().unwrap_or(0) * 8 + 10;
            let kw = kcol + keys.iter().map(|(_, v)| v.len() as i32).max().unwrap_or(0) * 8 + 8;
            let x0 = sw - kw - 6;
            c.rect([x0, 6, kw, keys.len() as i32 * 12 + 6], shade);
            for (i, (k, v)) in keys.iter().enumerate() {
                let y = 9 + i as i32 * 12;
                c.rect([x0 + 3, y - 1, k.len() as i32 * 8 + 4, 10], [0.91, 0.94, 0.84, 0.18]);
                c.text(x0 + 5, y, 1, k, MINT);
                c.text(x0 + kcol, y, 1, v, LIGHT);
            }
        }

        if !self.controls.editing {
            return;
        }
        let tool = self.menu.tool;
        let mats: Vec<MaterialId> = self.controls.materials.iter().copied().take(BAR_SLOTS).collect();
        let id = self.controls.materials.get(self.controls.selected).copied().unwrap_or(ids::STONE);
        let (name, hint) = match tool {
            Tool::Build => (
                material_name(id),
                if id == ids::WATER {
                    "Left: dig   Right: spray".to_owned()
                } else {
                    format!("{} {}   Left: dig   Right: place", if self.controls.cube_brush { "Cube" } else { "Sphere" }, 2 * self.controls.brush + 1)
                },
            ),
            Tool::Ignite => ("Fire".into(), "Click to ignite".into()),
            Tool::Water => ("Water jet".into(), "LMB jet  RMB fill  Shift+RMB drain".into()),
            Tool::Blast => ("Blast".into(), "Left: blast  Right: split body".into()),
            Tool::Paint => (material_name(id), format!("Paint {}   Left: paint   Right: pick", 2 * self.controls.brush + 1)),
            Tool::Select => match marked {
                Some((lo, hi)) => {
                    let m = (hi - lo).as_vec3() * papinvox_core::voxel_size_m();
                    (format!("{:.1}x{:.1}x{:.1} m", m.x, m.y, m.z), "Ctrl+C copy  X cut  B fill  Wheel: height".into())
                }
                None => ("Box select".into(), "Left: corner 1   Right: corner 2".into()),
            },
            Tool::Line | Tool::Box | Tool::Room | Tool::Ball | Tool::Fill => (format!("{}: {}", tool.label(), material_name(id)), shape_hint),
            Tool::Stamp => ("Stamp".into(), "Left: fix  Right: drop  Wheel: turn".into()),
        };
        // the bar: one slot per material, a gap, the tool slot
        let n = mats.len() as i32;
        let bar_w = n * 24 + 2 + 30;
        let (bx, by) = ((sw - bar_w) / 2, sh - 32);
        c.rect([bx, by, bar_w, 28], [0.012, 0.016, 0.018, 0.48]);
        for (i, &m) in mats.iter().enumerate() {
            let x = bx + 3 + i as i32 * 24;
            let on = tool.uses_material() && i == self.controls.selected;
            if on {
                c.rect([x - 1, by + 1, 24, 25], GOLD);
            }
            c.rect([x, by + 2, 22, 23], if on { [0.14, 0.094, 0.047, 0.96] } else { [0.023, 0.022, 0.026, 0.67] });
            c.cube(x + 3, by + 6, 8, m);
        }
        let tx = bx + 3 + n * 24 + 4;
        if tool != Tool::Build {
            c.rect([tx - 2, by + 1, 26, 26], GOLD);
        }
        c.rect([tx, by + 3, 22, 22], if tool != Tool::Build { INK } else { DARK });
        if tool == Tool::Build {
            // the brush itself: its shape and size
            let r = (self.controls.brush + 1).clamp(1, 8);
            if self.controls.cube_brush {
                c.rect([tx + 11 - r, by + 14 - r, 2 * r, 2 * r], LINE);
            } else {
                for k in -r..r {
                    let half = (((r * r) as f32 - (k as f32 + 0.5).powi(2)).max(0.0).sqrt()).round() as i32;
                    c.rect([tx + 11 - half, by + 14 + k, 2 * half, 1], LINE);
                }
            }
        } else {
            c.icon(tx + 3, by + 6, tool);
        }
        // slot numbers and the tool key, in small type
        let [ox, oy, _, _] = c.bounds([0, 0, 0, 0]);
        for i in 0..n {
            let x = ox + (bx + 4 + i * 24) as f32 * unit;
            c.ui.glyphs(x, oy + (by + 4) as f32 * unit, small, [0.91, 0.94, 0.84, 0.75], &(i + 1).to_string());
        }
        let tool_key = self.bindings.describe(action::NEXT_TOOL);
        c.ui.glyphs(ox + (tx + 1) as f32 * unit, oy + (by + 4) as f32 * unit, small, [1.0, 0.76, 0.36, 0.9], &tool_key);
        // Briefly show brush changes in the compact HUD. F1 pins the legend.
        let brush = (id, self.controls.brush, self.controls.cube_brush);
        if self.menu.last_brush.replace(brush).is_some_and(|old| old != brush) {
            self.menu.hint_until = self.sim.tick + 90;
        }
        if !self.hud_keys && tool == Tool::Build && id != ids::WATER && self.sim.tick >= self.menu.hint_until {
            return;
        }
        // what is in hand and what the buttons do, just above the bar
        let hint = shorten(&hint, ((sw / 8 - 6 - name.len().min(22) as i32).max(1)) as usize);
        let label = format!("{}   {}", shorten(&name, 22), hint);
        let lw = label.len() as i32 * 8 + 12;
        let lx = (sw - lw) / 2;
        c.rect([lx, by - 15, lw, 12], shade);
        c.text(lx + 6, by - 13, 1, &shorten(&name, 22), LIGHT);
        c.text(lx + 6 + (shorten(&name, 22).len() as i32 + 3) * 8, by - 13, 1, &hint, MINT);
    }
    fn drop_origin(&self, size: IVec3) -> IVec3 {
        let centre = self.camera.pos + self.camera.forward() * (3.0 * Self::cells_per_metre());
        centre.floor().as_ivec3() - size / 2
    }

    /// The box the stamp would fill, red where it may not.
    fn stamp_preview(&mut self) {
        let Some(p) = self.clipboard.clone() else { return };
        let drop = self.drop_origin(p.size);
        let blocked = self.stamp_blocked(&p, drop) || self.sim.rigid.body_in_box(drop.as_vec3(), (drop + p.size).as_vec3()).is_some();
        // The floating preview only marks the corners. The full wireframe
        // belongs to the fixed stamp on the targeted surface.
        let color = if blocked { [1.0, 0.3, 0.18, 1.0] } else { GOLD };
        for i in 0..8 {
            let side = IVec3::new(i & 1, (i >> 1) & 1, i >> 2);
            let corner = (drop + side * p.size).as_vec3();
            let edge = (IVec3::ONE - 2 * side).as_vec3() * p.size.as_vec3() * 0.14;
            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                self.dotted(corner, corner + edge * axis, color);
            }
        }
        if let Some((cell, normal)) = self.settings.selected {
            let at = Self::stamp_origin(cell, normal, p.size);
            let color = if self.stamp_blocked(&p, at) { [1.0, 0.36, 0.24, 1.0] } else { MINT };
            self.outline_box(at, at + p.size, color);
        }
    }

    pub(crate) fn menu_resized(&mut self) {
        self.menu.hits.clear();
    }
    pub(crate) fn menu_pointer(&mut self, p: Option<Vec2>) {
        self.menu.pointer = p;
        self.menu.focus = None;
    }
    fn open_menu(&mut self, page: Page) {
        self.input.release_all();
        self.throw_click = false;
        self.menu.page(page);
    }
    /// Whether the game's custom pause page is visible.
    pub fn game_page_open(&self) -> bool {
        self.paused() && self.menu.page == Page::Game
    }
    /// Show the custom pause page for a game with a menu title.
    pub fn open_game_page(&mut self) {
        self.open_menu(Page::Game);
    }
    /// Equip the jet and pump directly from a game page.
    pub fn equip_water(&mut self) {
        self.menu.tool = Tool::Water;
        self.resume_menu();
        self.status = "Water  |  Right to fill, Shift+right to drain".into();
    }

    fn cut_target(&self) -> Option<(usize, IVec3)> {
        let reach = self.controls.reach_m;
        let max_t = self.pick(reach).map_or(reach * Self::cells_per_metre(), |h| h.t);
        self.sim
            .bodies
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.raycast(self.camera.pos, self.camera.forward(), max_t).filter(|hit| hit.t < max_t).map(|hit| (i, hit)))
            .min_by(|a, b| a.1.t.total_cmp(&b.1.t))
            .map(|(i, h)| (i, h.local_cell))
    }

    fn pump_target(&self) -> Option<IVec3> {
        let reach = self.controls.reach_m;
        let h = papinvox_core::raycast::pick_liquid(&self.sim.world, self.camera.pos, self.camera.forward(), reach * Self::cells_per_metre())
            .or_else(|| self.pick(reach))?;
        if self.pick_body(reach).is_some_and(|(_, t, _)| t < h.t) {
            return None;
        }
        if h.material == ids::WATER {
            Some(h.cell)
        } else if self.draining() || h.normal == IVec3::ZERO {
            None
        } else {
            let world = if self.sim.world.is_loaded(h.cell) { &self.sim.world } else { &self.near.as_ref()?.world };
            papinvox_core::water::pump_outlet(world, h.cell, h.normal)
        }
    }

    fn draining(&self) -> bool {
        self.input.down(KeyCode::ShiftLeft) || self.input.down(KeyCode::ShiftRight)
    }

    /// Equip a building plan for placement with the stamp tool.
    pub fn equip_stamp(&mut self, plan: Arc<Prefab>) {
        self.clipboard = Some(plan);
        self.menu.tool = Tool::Stamp;
        self.resume_menu();
    }
    pub(crate) fn lose_focus(&mut self) {
        self.open_menu(Page::World);
        self.menu.pointer = None;
    }
    pub(crate) fn toggle_fullscreen(&mut self) {
        self.prefs.dirty = true;
        self.view.fullscreen = Some(!self.view.fullscreen.unwrap_or(self.gpu_info.fullscreen));
    }
    fn resume_menu(&mut self) {
        self.input.release_all();
        self.input.captured = true;
        self.menu.page(Page::World);
        self.menu.pointer = None;
    }
    pub(crate) fn menu_click<G: Game>(&mut self, game: &mut G) {
        if let Some(a) = self.menu.hit() {
            self.menu_action(game, a);
        }
    }
    /// Modal input belongs to the menu, including keys without a binding there.
    pub(crate) fn menu_key<G: Game>(&mut self, game: &mut G, key: KeyCode, pressed: bool) -> bool {
        if !self.controls.pause_menu {
            return false;
        }
        let inventory = self.controls.editing && self.bindings.action_for(crate::bindings::Binding::Key(key)) == Some(action::INVENTORY);
        let game_key = key == KeyCode::F7 && game.menu_title().is_some();
        if !self.paused() {
            if pressed && game_key {
                self.open_game_page();
                return true;
            }
            if pressed && (key == KeyCode::Escape || inventory) {
                self.open_menu(if key == KeyCode::Escape { Page::World } else { Page::Inventory });
                return true;
            }
            return false;
        }
        if matches!(key, KeyCode::ShiftLeft | KeyCode::ShiftRight) {
            self.menu.shift = pressed;
        }
        if !pressed {
            return true;
        }
        if self.rebind_key(key) || self.naming_key(game, key) {
            return true;
        }
        if self.game_page_open() && game.menu_input(key) {
            return true;
        }
        match key {
            KeyCode::Escape => self.resume_menu(),
            _ if game_key => {
                if self.game_page_open() {
                    self.resume_menu();
                } else {
                    self.menu.page(Page::Game);
                }
            }
            _ if inventory => {
                if self.menu.page == Page::Inventory {
                    self.resume_menu();
                } else {
                    self.menu.page(Page::Inventory);
                }
            }
            KeyCode::ArrowUp | KeyCode::ArrowLeft | KeyCode::ArrowDown | KeyCode::ArrowRight => {
                let n = self.menu.hits.len();
                if n > 0 {
                    let forward = matches!(key, KeyCode::ArrowRight | KeyCode::ArrowDown);
                    self.menu.focus = Some(self.menu.focus.map_or(if forward { 0 } else { n - 1 }, |i| if forward { (i + 1) % n } else { (i + n - 1) % n }));
                    self.menu.pointer = None;
                }
            }
            KeyCode::Enter | KeyCode::Space => {
                if let Some((a, _)) = self.menu.focus.and_then(|i| self.menu.hits.get(i)).copied() {
                    self.menu_action(game, a);
                }
            }
            _ => match self.bindings.action_for(crate::bindings::Binding::Key(key)) {
                Some(action::QUICK_SAVE) => self.quick_save(game, true),
                Some(action::QUICK_LOAD) => self.quick_save(game, false),
                _ => {}
            },
        }
        true
    }
    pub(super) fn select_material(&mut self, i: usize) {
        self.controls.selected = i;
        if !self.menu.tool.uses_material() {
            self.menu.tool = Tool::Build;
        }
    }
    fn menu_action<G: Game>(&mut self, game: &mut G, a: Action) {
        match a {
            Action::Game(id) => game.menu_button(self, id),
            Action::Page(p) => {
                self.menu.page(p);
                if p == Page::Saves {
                    self.refresh_slots();
                }
            }
            Action::Resume => self.resume_menu(),
            Action::Quit => self.view.quit = true,
            Action::QuickSave => self.quick_save(game, true),
            Action::Material(i) => {
                self.take_material(i);
                self.resume_menu();
            }
            Action::Equip(t) => {
                if t == Tool::Stamp && self.clipboard.is_none() {
                    self.status = "Select two corners and copy the box first".into();
                    return;
                }
                self.menu.tool = t;
                self.anchor = None;
                self.resume_menu();
            }
            Action::BoxOp(op) => {
                // back to the world to see it done
                if self.box_op(op) {
                    self.resume_menu();
                }
            }
            Action::ClearBox => self.selection = [None; 2],
            Action::Dial(d, up) => self.turn_dial(d, up),
            Action::Shape => self.controls.cube_brush = !self.controls.cube_brush,
            Action::Smaller => self.controls.brush = (self.controls.brush - 1).max(0),
            Action::Larger => self.controls.brush = (self.controls.brush + 1).min(self.controls.max_brush),
            Action::Copy => self.clipboard_key(KeyCode::KeyC),
            Action::Rotate => self.clipboard_key(KeyCode::KeyR),
            Action::Mirror => self.clipboard_key(KeyCode::KeyM),
            Action::Undo => {
                self.undo_last();
            }
            Action::Redo => {
                self.redo_last();
            }
            Action::Fullscreen => self.toggle_fullscreen(),
            Action::Quality(percent) => {
                self.view.render_scale = Some(if percent == 0 { 1.0 } else { f32::from(percent) / 100.0 });
                self.view.auto_scale = Some(percent == 0);
            }
            Action::Vsync => self.view.vsync = Some(!self.view.vsync.unwrap_or(self.gpu_info.vsync)),
            Action::Shadows => self.settings.shadows = !self.settings.shadows,
            Action::Ao => self.settings.ao = !self.settings.ao,
            Action::Taa => self.settings.taa = !self.settings.taa,
            Action::Far => self.settings.far_filter = !self.settings.far_filter,
            Action::Shafts => self.settings.shafts = !self.settings.shafts,
            Action::Bloom => self.settings.bloom = !self.settings.bloom,
            Action::Options(world) => {
                self.menu.world_options = world;
                self.menu.hits.clear();
                self.menu.focus = None;
            }
            Action::Diagnostics => self.diagnostics = !self.diagnostics,
            Action::Flight => self.toggle_flight(),
            Action::Support => self.sim.support_on_place = !self.sim.support_on_place,
            Action::Clock => {
                let day = self.day.get_or_insert(DayNight::at(papinvox_render::DEFAULT_HOUR));
                day.day_length_s = if day.day_length_s > 0.0 { 0.0 } else { 600.0 };
            }
            Action::Grass => self.settings.grass = !self.settings.grass,
            Action::Glow => self.settings.glow_lights = !self.settings.glow_lights,
            Action::Looks => self.view.looks_enabled = Some(!self.view.looks_enabled.unwrap_or(self.gpu_info.looks_enabled)),
            Action::Prev => {
                self.menu.spread = self.menu.spread.saturating_sub(1);
                self.menu.hits.clear();
            }
            Action::Next => {
                self.menu.spread += 1;
                self.menu.hits.clear();
            }
            Action::Rebind(..) | Action::ResetBindings | Action::ControlsList(_) => self.bindings_action(a),
            Action::Slot(..) | Action::NewSlot | Action::SaveSlot | Action::LoadSlot | Action::DeleteSlot => self.slots_action(game, a),
        }
        // the player's choices are kept (written at the end of the frame if they changed)
        self.prefs.dirty = true;
    }
    pub(super) fn apply_equipped(&mut self, left: bool) {
        self.last_edit_tick = self.sim.tick;
        match self.menu.tool {
            Tool::Build => self.use_tool(left),
            Tool::Paint if left => self.paint_target(),
            Tool::Paint => {
                self.pick_material();
            }
            Tool::Ignite => self.ignite_target(),
            Tool::Water if !left => {
                let drain = self.draining();
                let Some(at) = self.pump_target() else {
                    self.status = if drain { "Aim at water to drain" } else { "Aim inside a basin" }.into();
                    return;
                };
                self.sim.submit(Command::Pump { at, drain });
            }
            Tool::Water => self.sim.submit(Command::SprayWater { from: self.camera.pos, dir: self.camera.forward() }),
            Tool::Blast if !left => {
                let Some((i, local)) = self.cut_target() else {
                    self.status = "Aim at a loose build to split it".into();
                    return;
                };
                let b = &self.sim.bodies[i];
                let at = b.to_world(local.as_vec3() + Vec3::splat(0.5));
                self.sim.submit(Command::Crosscut { body: b.id, local });
                self.builtin_sound(Sound::Dig, Some(at), 1.0);
                self.brush_pulse = Some((self.sim.tick, true));
            }
            Tool::Blast => {
                self.blast_target();
            }
            Tool::Select => self.mark_corner(usize::from(!left)),
            Tool::Stamp if left => self.clipboard_key(KeyCode::KeyV),
            Tool::Stamp => {
                let Some(prefab) = self.clipboard.clone() else { return };
                let at = self.drop_origin(prefab.size);
                if self.stamp_blocked(&prefab, at) || !self.sim.can_launch(&prefab, at) {
                    self.status = "Aim at open space above water or ground".into();
                    return;
                }
                let op_id = self.next_op();
                self.sim.submit(Command::Launch { op_id, at, prefab });
            }
            Tool::Line | Tool::Box | Tool::Room | Tool::Ball => self.shape_click(left),
            Tool::Fill if left => self.use_tool(true),
            Tool::Fill => self.fill_click(),
        }
    }
    pub(super) fn mark_corner(&mut self, index: usize) {
        if let Some(h) = self.pick_unblocked() {
            self.selection[index] = Some(h.cell);
            self.status = if self.selection.iter().all(Option::is_some) {
                "Box marked: wheel sets its height, Ctrl+C copies, Ctrl+X cuts".into()
            } else {
                format!("Corner {} set", index + 1)
            };
        }
    }
}
/// Rows of the binding table and of the slot list per page.
const BIND_ROWS: usize = 7;
const SLOT_ROWS: usize = 6;

impl Menu {
    /// Controls: each action with its two keys and its pad button; a click
    /// waits for the input to put there.
    fn bindings_page(&mut self, c: &mut Canvas, e: &Engine) {
        c.text(125, 48, 2, "Controls", INK);
        self.button(c, [300, 46, 84, 18], Action::ControlsList(false), "Bindings", true);
        self.button(c, [390, 46, 84, 18], Action::ControlsList(true), "All keys", false);
        c.text(125, 72, 1, "Action", MUTED);
        c.text(260, 72, 1, "Key", MUTED);
        c.text(342, 72, 1, "Key 2", MUTED);
        c.text(424, 72, 1, "Pad", MUTED);
        let actions = e.bindings.actions();
        let pages = actions.len().div_ceil(BIND_ROWS).max(1);
        self.spread = self.spread.min(pages - 1);
        for (row, (i, a)) in actions.iter().enumerate().skip(self.spread * BIND_ROWS).take(BIND_ROWS).enumerate() {
            let y = 84 + 20 * row as i32;
            c.text(125, y + 5, 1, &shorten(&a.label, 16), INK);
            for slot in 0..3u8 {
                let waiting = self.rebind.is_some_and(|(j, s)| j == i && s == slot_of(slot));
                let label = if waiting {
                    "...".to_string()
                } else if slot < 2 {
                    a.keys[slot as usize].map_or_else(|| "-".to_string(), |b| b.label())
                } else {
                    a.pad.map_or("-", crate::bindings::pad_label).to_string()
                };
                let (x, w) = [(258, 78), (340, 78), (422, 52)][slot as usize];
                self.button(c, [x, y, w, 18], Action::Rebind(i, slot), &shorten(&label, if slot < 2 { 9 } else { 6 }), waiting);
            }
        }
        self.pager(c, pages, 228);
        self.button(c, [390, 226, 84, 20], Action::ResetBindings, "Reset all", false);
        let hint = match self.rebind.and_then(|(i, s)| actions.get(i).map(|a| (a, s))) {
            Some((a, Slot::Pad)) => format!("Press a pad button for {} (Start cancels)", a.label),
            Some((a, _)) => format!("Press a key or button for {} (Esc cancels, Backspace clears)", a.label),
            None if e.status.is_empty() => "Click a key to change it; a key in use is swapped".into(),
            None => e.status.clone(),
        };
        c.text(124, 255, 1, &shorten(&hint, 43), MUTED);
    }

    /// Saves: the slots, newest first, and what to do with the one picked.
    fn saves_page(&mut self, c: &mut Canvas, e: &Engine) {
        c.text(125, 48, 2, "Saves", INK);
        let pages = self.slots.len().div_ceil(SLOT_ROWS).max(1);
        self.spread = self.spread.min(pages - 1);
        if self.slots.is_empty() {
            c.text(125, 84, 1, "No saves yet. New save writes the first one.", MUTED);
        }
        let rows: Vec<(usize, crate::saves::SlotInfo)> = self.slots.iter().cloned().enumerate().skip(self.spread * SLOT_ROWS).take(SLOT_ROWS).collect();
        for (row, (i, s)) in rows.into_iter().enumerate() {
            let y = 72 + 21 * row as i32;
            let b = [124, y, 350, 19];
            let picked = self.slot == Some(i);
            let hover = self.register(c, b, Action::Slot(i));
            c.rect(b, if hover || picked { MINT } else { TILE });
            if picked {
                c.rect([124, y, 3, 19], MUTED);
            }
            let t = s.play_time_s() as u64;
            let when = if s.damaged.is_some() { "damaged".to_string() } else { crate::saves::age(s.modified) };
            c.text(131, y + 6, 1, &shorten(&s.name, 17), INK);
            c.text(275, y + 6, 1, &shorten(&when, 11), if s.damaged.is_some() { [0.6, 0.2, 0.15, 1.0] } else { MUTED });
            c.text(372, y + 6, 1, &format!("{}:{:02} {:>4.1}M", t / 60, t % 60, s.bytes as f64 / (1 << 20) as f64), MUTED);
        }
        if pages > 1 {
            self.pager(c, pages, 200);
        }
        let picked = self.slot.is_some_and(|i| i < self.slots.len());
        let naming = self.naming.is_some();
        self.button(c, [124, 222, 84, 22], Action::NewSlot, "New save", naming);
        if picked {
            self.button(c, [213, 222, 84, 22], Action::SaveSlot, "Save here", false);
            self.button(c, [302, 222, 84, 22], Action::LoadSlot, "Load", false);
            self.button(c, [391, 222, 83, 22], Action::DeleteSlot, if self.confirm_delete { "Sure?" } else { "Delete" }, self.confirm_delete);
        }
        let line = if let Some(name) = &self.naming {
            format!("Name: {name}_   Enter saves, Esc cancels")
        } else if !e.status.is_empty() {
            e.status.clone()
        } else {
            match e.saves.autosave_in() {
                Some(s) => format!("Next autosave in {}:{:02}", s as u32 / 60, s as u32 % 60),
                None => "Autosave is off (Settings, World & sound)".into(),
            }
        };
        c.text(124, 255, 1, &shorten(&line, 43), if self.naming.is_some() { INK } else { MUTED });
    }
}

fn slot_of(i: u8) -> Slot {
    if i < 2 {
        Slot::Key(i as usize)
    } else {
        Slot::Pad
    }
}

/// The character a key types in a slot name.
fn typed(key: KeyCode, shift: bool) -> Option<char> {
    let label = crate::bindings::key_label(key);
    let mut chars = label.chars();
    let ch = chars.next()?;
    if chars.next().is_some() {
        return match key {
            KeyCode::Space => Some(' '),
            _ => None,
        };
    }
    match ch {
        'A'..='Z' => Some(if shift { ch } else { ch.to_ascii_lowercase() }),
        '0'..='9' => Some(if shift && ch == '9' {
            '('
        } else if shift && ch == '0' {
            ')'
        } else {
            ch
        }),
        '-' => Some(if shift { '_' } else { '-' }),
        '.' => Some('.'),
        _ => None,
    }
}

impl Engine {
    /// Waiting on the Controls page for the input to bind.
    pub(crate) fn menu_rebinding(&self) -> bool {
        self.paused() && self.menu.rebind.is_some()
    }

    fn bind(&mut self, input: Option<crate::bindings::SlotInput>) {
        let Some((i, slot)) = self.menu.rebind.take() else { return };
        let Some(a) = self.bindings.actions().get(i).map(|a| (a.id.clone(), a.label.clone())) else { return };
        self.status = match self.bindings.set(&a.0, slot, input) {
            Ok(Some(other)) => {
                format!("{}: {} (swapped with {})", a.1, self.bindings.describe(&a.0), self.bindings.get(&other).map_or(other.as_str(), |o| o.label.as_str()))
            }
            Ok(None) => format!("{}: {}", a.1, self.bindings.describe(&a.0)),
            Err(e) => e,
        };
        self.menu.hits.clear();
        self.prefs.dirty = true;
    }

    /// A key while an action waits for one: bind it (Escape cancels,
    /// Backspace or Delete clears the slot).
    fn rebind_key(&mut self, key: KeyCode) -> bool {
        let Some((_, slot)) = self.menu.rebind else { return false };
        match key {
            KeyCode::Escape => {
                self.menu.rebind = None;
                self.status = "not changed".into();
            }
            KeyCode::Backspace | KeyCode::Delete => self.bind(None),
            _ if slot == Slot::Pad => {}
            _ => self.bind(Some(crate::bindings::SlotInput::Bind(crate::bindings::Binding::Key(key)))),
        }
        true
    }

    /// A mouse button while an action waits for one: bind it.
    pub(crate) fn menu_mouse(&mut self, button: MouseButton) -> bool {
        match self.menu.rebind {
            Some((_, Slot::Key(_))) if self.paused() => {
                self.bind(Some(crate::bindings::SlotInput::Bind(crate::bindings::Binding::Mouse(button))));
                true
            }
            _ => false,
        }
    }

    /// A pad button while the menu is open (or Start, which opens it): it
    /// moves through the menu, or goes to the pad slot waiting for one.
    pub(crate) fn menu_pad<G: Game>(&mut self, game: &mut G, b: PadButton, pressed: bool) -> bool {
        if !(self.paused() || (self.controls.pause_menu && b == PadButton::Start)) {
            return false;
        }
        if let Some((_, slot)) = self.menu.rebind.filter(|_| self.paused()) {
            if pressed {
                if b == PadButton::Start {
                    self.menu.rebind = None;
                    self.status = "not changed".into();
                } else if slot == Slot::Pad {
                    self.bind(Some(crate::bindings::SlotInput::Pad(b)));
                }
            }
            return true;
        }
        let key = match b {
            PadButton::B | PadButton::Start => KeyCode::Escape,
            PadButton::A => KeyCode::Enter,
            PadButton::DPadUp | PadButton::LeftBumper | PadButton::DPadLeft => KeyCode::ArrowUp,
            PadButton::DPadDown | PadButton::RightBumper | PadButton::DPadRight => KeyCode::ArrowDown,
            _ => return true,
        };
        self.menu_key(game, key, pressed);
        true
    }

    fn bindings_action(&mut self, a: Action) {
        match a {
            Action::Rebind(i, slot) => {
                let s = slot_of(slot);
                // a second click on the slot waiting clears the wait
                self.menu.rebind = if self.menu.rebind == Some((i, s)) { None } else { Some((i, s)) };
                self.menu.hits.clear();
            }
            Action::ResetBindings => {
                self.bindings.reset();
                self.menu.rebind = None;
                self.status = "every control back to its default".into();
            }
            Action::ControlsList(list) => {
                self.menu.controls_list = list;
                self.menu.spread = 0;
                self.menu.rebind = None;
                self.menu.hits.clear();
                self.menu.focus = None;
            }
            _ => {}
        }
    }

    /// Read the saves folder again for the Saves page.
    fn refresh_slots(&mut self) {
        let picked = self.menu.slot.and_then(|i| self.menu.slots.get(i)).map(|s| s.name.clone());
        self.menu.slots = self.list_slots();
        self.menu.slot = picked.and_then(|n| self.menu.slots.iter().position(|s| s.name == n));
        self.menu.hits.clear();
    }

    /// The next free "Save N" name.
    fn new_slot_name(&self) -> String {
        (1..).map(|i| format!("Save {i}")).find(|n| !self.menu.slots.iter().any(|s| s.name.eq_ignore_ascii_case(n))).unwrap()
    }

    fn slots_action<G: Game>(&mut self, game: &mut G, a: Action) {
        if a != Action::DeleteSlot {
            self.menu.confirm_delete = false;
        }
        let picked = self.menu.slot.and_then(|i| self.menu.slots.get(i)).map(|s| s.name.clone());
        match a {
            Action::Slot(i) => {
                self.menu.slot = Some(i);
                self.menu.naming = None;
            }
            Action::NewSlot => self.menu.naming = if self.menu.naming.is_some() { None } else { Some(self.new_slot_name()) },
            Action::SaveSlot => {
                if let Some(name) = picked {
                    self.save_named(game, &name);
                }
            }
            Action::LoadSlot => {
                if let Some(name) = picked {
                    self.status = match self.load_slot(game, &name) {
                        Ok(l) if l.from_backup => format!("'{name}' was damaged; loaded its backup (tick {})", self.sim.tick),
                        Ok(_) => format!("loaded '{name}' (tick {})", self.sim.tick),
                        Err(e) => format!("cannot load '{name}': {e}"),
                    };
                    self.refresh_slots();
                }
            }
            Action::DeleteSlot => {
                if let Some(name) = picked {
                    if self.menu.confirm_delete {
                        self.menu.confirm_delete = false;
                        self.status = match self.delete_slot(&name) {
                            Ok(()) => format!("deleted '{name}'"),
                            Err(e) => e,
                        };
                        self.menu.slot = None;
                        self.refresh_slots();
                    } else {
                        self.menu.confirm_delete = true;
                    }
                }
            }
            _ => {}
        }
    }

    fn save_named<G: Game>(&mut self, game: &G, name: &str) {
        self.status = match self.save_slot(game, name) {
            Ok(s) => format!("saved '{}' (tick {}, {:.1} MiB)", s.name, s.tick, s.bytes as f64 / (1 << 20) as f64),
            Err(e) => format!("cannot save: {e}"),
        };
        self.refresh_slots();
        self.menu.slot = self.menu.slots.iter().position(|s| s.name == name.trim());
    }

    /// A key while a slot name is typed: letters, digits, space, `-`, `_`,
    /// `.`, brackets; Backspace, Enter saves, Escape cancels.
    fn naming_key<G: Game>(&mut self, game: &mut G, key: KeyCode) -> bool {
        let Some(name) = &mut self.menu.naming else { return false };
        match key {
            KeyCode::Escape => self.menu.naming = None,
            KeyCode::Backspace => {
                name.pop();
            }
            KeyCode::Enter | KeyCode::NumpadEnter => {
                let name = self.menu.naming.take().unwrap_or_default();
                self.save_named(game, &name);
            }
            _ => {
                if let Some(ch) = typed(key, self.menu.shift).filter(|_| name.chars().count() < 40) {
                    name.push(ch);
                }
            }
        }
        true
    }
}

impl Menu {
    /// The two tabs of the Tools page.
    fn tool_tabs(&mut self, c: &mut Canvas) {
        self.button(c, [300, 46, 84, 18], Action::Page(Page::Tools), "Equip", self.page == Page::Tools);
        self.button(c, [390, 46, 84, 18], Action::Page(Page::Box), "Box", self.page == Page::Box);
    }

    /// What can be done with the marked box and the copy in hand.
    fn box_page(&mut self, c: &mut Canvas, e: &Engine) {
        c.text(125, 48, 2, "Box", INK);
        self.tool_tabs(c);
        let metres = |s: IVec3| {
            let m = s.as_vec3() * papinvox_core::voxel_size_m();
            format!("{:.1} x {:.1} x {:.1} m", m.x, m.y, m.z)
        };
        let marked = e.selected_box().map_or("none (Box select: two clicks)".into(), |(lo, hi)| metres(hi - lo));
        c.text(124, 77, 1, &format!("Marked  {marked}"), INK);
        c.text(124, 90, 1, &format!("Copied  {}", e.clipboard.as_ref().map_or("nothing".into(), |p| metres(p.size))), INK);
        let m = e.material_in_hand();
        let name = shorten(&material_name(m), 11);
        let rows = [
            (Action::Equip(Tool::Select), "Mark a box".to_string()),
            (Action::ClearBox, "Unmark".into()),
            (Action::BoxOp(BoxOp::Copy), "Copy     Ctrl+C".into()),
            (Action::BoxOp(BoxOp::Cut), "Cut      Ctrl+X".into()),
            (Action::BoxOp(BoxOp::Fill(m)), format!("Fill {name}")),
            (Action::BoxOp(BoxOp::Repaint(m)), format!("Repaint {name}")),
            (Action::BoxOp(BoxOp::Delete), format!("Delete   {}", e.bindings.describe(action::DELETE_BOX))),
            (Action::Equip(Tool::Stamp), "Place the copy".into()),
            (Action::Rotate, "Turn     Ctrl+R".into()),
            (Action::Mirror, "Mirror   Ctrl+M".into()),
        ];
        for (i, (a, label)) in rows.into_iter().enumerate() {
            self.button(c, [124 + (i % 2) as i32 * 177, 107 + (i / 2) as i32 * 27, 170, 23], a, &label, false);
        }
        c.text(124, 255, 1, &shorten(&e.status, 43), MUTED);
    }

    /// A value with a step down on its left, a step up on its right and a
    /// bar for how far along it is.
    fn dial(&mut self, c: &mut Canvas, [x, y, w, h]: [i32; 4], d: Dial, e: &Engine) {
        let (label, share) = e.dial(d);
        c.rect([x, y + 1, w, h], LINE);
        c.rect([x, y, w, h - 1], TILE);
        c.rect([x + 20, y + h - 4, w - 40, 2], LINE);
        c.rect([x + 20, y + h - 4, ((w - 40) as f32 * share.clamp(0.0, 1.0)).round() as i32, 2], MUTED);
        for (bx, sign, up) in [(x, "-", false), (x + w - 18, "+", true)] {
            if self.register(c, [bx, y, 18, h - 1], Action::Dial(d, up)) {
                c.rect([bx, y, 18, h - 1], MINT);
            }
            c.text(bx + 5, y + (h - 8) / 2, 1, sign, INK);
        }
        c.text(x + 22, y + (h - 12) / 2, 1, &label, INK);
    }
}

impl Engine {
    /// A settings value as text, and how far along its range it is.
    fn dial(&self, d: Dial) -> (String, f32) {
        let percent = |name: &str, v: f32| (format!("{name} {:.0}%", v * 100.0), v);
        match d {
            Dial::Volume => percent("Volume", self.volume),
            Dial::Music => percent("Music", self.sound.music_volume),
            Dial::Ambience => percent("Ambience", self.ambience_volume),
            Dial::Rain => percent("Rain", self.settings.rain),
            Dial::Clouds => percent("Clouds", self.settings.clouds),
            Dial::Look => {
                let v = self.controls.look_speed / 0.0025;
                (format!("Look {v:.1}x"), (v - 0.2) / 2.8)
            }
            Dial::Fov => {
                let v = self.camera.fov_y.to_degrees();
                (format!("View {v:.0} deg"), (v - 40.0) / 70.0)
            }
            Dial::FlySpeed => (format!("Fly {:.0} m/s", self.controls.fly_speed), (self.controls.fly_speed - 2.0) / 18.0),
            Dial::Hour => {
                let h = self.day.map_or(papinvox_render::DEFAULT_HOUR, |v| v.hour);
                (format!("Hour {h:.0}"), h / 24.0)
            }
            Dial::Autosave => {
                let v = self.saves.autosave_minutes;
                (if v > 0.0 { format!("Autosave {v} min") } else { "Autosave Off".into() }, v / 15.0)
            }
        }
    }

    /// One step down or up; every value stops at its ends except the hour,
    /// which goes round.
    fn turn_dial(&mut self, d: Dial, up: bool) {
        let step = |v: f32, by: f32, lo: f32, hi: f32| ((v / by).round() * by + if up { by } else { -by }).clamp(lo, hi);
        match d {
            Dial::Volume => self.volume = step(self.volume, 0.1, 0.0, 1.0),
            Dial::Music => self.sound.music_volume = step(self.sound.music_volume, 0.1, 0.0, 1.0),
            Dial::Ambience => self.ambience_volume = step(self.ambience_volume, 0.1, 0.0, 1.0),
            Dial::Rain => self.settings.rain = step(self.settings.rain, 0.25, 0.0, 1.0),
            Dial::Clouds => self.settings.clouds = step(self.settings.clouds, 0.25, 0.0, 1.0),
            Dial::Look => self.controls.look_speed = step(self.controls.look_speed, 0.0005, 0.0005, 0.0075),
            Dial::Fov => {
                let fov = step(self.camera.fov_y.to_degrees(), 5.0, 40.0, 110.0);
                self.controls.fov = Some(fov);
                self.camera.fov_y = fov.to_radians();
                self.view.reset_history = true;
            }
            Dial::FlySpeed => self.controls.fly_speed = step(self.controls.fly_speed, 2.0, 2.0, 20.0),
            Dial::Hour => {
                let day = self.day.get_or_insert(DayNight::at(papinvox_render::DEFAULT_HOUR));
                day.hour = (if up { day.hour.floor() + 1.0 } else { day.hour.ceil() - 1.0 }).rem_euclid(24.0);
            }
            Dial::Autosave => {
                let now = self.saves.autosave_minutes;
                let next = if up { AUTOSAVE_STEPS.iter().find(|&&s| s > now) } else { AUTOSAVE_STEPS.iter().rev().find(|&&s| s < now) };
                self.saves.autosave_minutes = next.copied().unwrap_or(now);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pad::PadButton;

    fn scene() -> Engine {
        let mut world = World::with_chunks(IVec3::splat(1));
        world.fill_box(IVec3::ZERO, IVec3::new(32, 5, 32), ids::PLANKS);
        let mut e = Engine::new(world).unwrap();
        e.camera = Camera::look_at(Vec3::new(16.5, 16.0, 14.0), Vec3::new(16.5, 5.0, 16.5), 60.0);
        e.gpu_info.output_size = (1280, 720);
        e
    }

    fn click(e: &mut Engine, action: Action) {
        e.frame(&mut (), 0.0);
        let (_, [x, y, w, h]) = *e.menu.hits.iter().find(|(a, _)| *a == action).expect("visible button");
        e.menu_pointer(Some(Vec2::new(x + w / 2.0, y + h / 2.0)));
        e.menu_click(&mut ());
    }

    #[test]
    fn right_blast_cuts_a_rotated_deck_in_its_own_frame() {
        let mut e = scene();
        let cells: Vec<_> = (0..13).flat_map(|x| (0..5).map(move |z| (IVec3::new(x, 0, z), ids::PLANKS))).collect();
        let deck = VoxelBody::from_local(0, IVec3::new(13, 1, 5), &cells, Vec3::new(10.0, 11.0, 16.0), glam::Quat::from_rotation_y(0.85));
        let centre = deck.to_world(Vec3::new(6.5, 0.5, 2.5));
        e.camera = Camera::look_at(centre + Vec3::new(0.01, 9.0, 0.01), centre, 60.0);
        e.sim.spawn_body(deck);
        e.menu.tool = Tool::Blast;
        e.apply_equipped(false);
        e.step(&mut ());
        assert_eq!(e.sim.bodies.len(), 2);
        assert!(e.sim.bodies.iter().all(|part| part.solid == 30));
        assert!(e.history.is_empty());
    }

    #[test]
    fn right_stamp_drops_a_body_and_rejects_a_second_copy_inside_it() {
        let mut e = scene();
        e.camera = Camera::look_at(Vec3::new(1.0, 16.0, 16.0), Vec3::new(30.0, 16.0, 16.0), 60.0);
        let mut p = Prefab::new(IVec3::splat(2));
        p.cells.fill(ids::PLANKS);
        e.equip_stamp(Arc::new(p));
        e.apply_equipped(false);
        e.sim.step();
        assert_eq!(e.sim.bodies.len(), 1);
        e.apply_equipped(false);
        e.sim.step();
        assert_eq!(e.sim.bodies.len(), 1);
        assert!(e.status.contains("open space"));
    }

    #[test]
    fn fire_and_leaf_changes_coalesce_grass_scans() {
        let mut e = scene();
        e.take_terrain_change();
        for m in [ids::LEAVES, ids::EMBER, AIR, ids::STONE] {
            e.edit(EditShape::Cell(IVec3::new(10, 5, 10)), m);
            e.step(&mut ());
            assert_eq!(e.take_terrain_change(), if m == ids::STONE { papinvox_render::TerrainChange::Ground } else { papinvox_render::TerrainChange::Unknown });
        }
    }

    #[test]
    fn stamps_allow_empty_space_but_never_fill_the_player() {
        let mut e = scene();
        let at = IVec3::new(8, 5, 8);
        let mut p = Prefab::new(IVec3::new(16, 20, 16));
        e.player = Some(Player::new(Vec3::new(16.0, 5.0, 16.0)));
        p.set(IVec3::ZERO, ids::STONE);
        assert!(!e.stamp_blocked(&p, at));
        p.set(IVec3::new(8, 1, 8), ids::STONE);
        assert!(e.stamp_blocked(&p, at));
        e.fly();
        assert!(!e.stamp_blocked(&p, at));
        p.set(e.camera.pos.floor().as_ivec3() - at, ids::STONE);
        assert!(e.stamp_blocked(&p, at));
    }

    #[test]
    fn game_page_pauses_routes_clicks_and_resumes() {
        struct Journal(u32);
        impl Game for Journal {
            fn menu_title(&self) -> Option<&str> {
                Some("Journal")
            }
            fn menu_page(&self, _: &Engine, c: &mut MenuPanel<'_, '_>) {
                c.button([8, 10, 90, 22], 42, "Track", false);
            }
            fn menu_button(&mut self, _: &mut Engine, id: u32) {
                self.0 = id;
            }
        }
        let mut e = scene();
        let mut g = Journal(0);
        e.input.captured = true;
        assert!(e.menu_key(&mut g, KeyCode::F7, true));
        assert!(e.game_page_open());
        e.frame(&mut g, 0.0);
        let (_, [x, y, w, h]) = *e.menu.hits.iter().find(|(a, _)| *a == Action::Game(42)).unwrap();
        e.menu_pointer(Some(Vec2::new(x + w / 2.0, y + h / 2.0)));
        e.menu_click(&mut g);
        assert_eq!(g.0, 42);
        assert!(e.menu_key(&mut g, KeyCode::F7, true));
        assert!(!e.paused());
        assert!(!e.menu_key(&mut (), KeyCode::F7, true));
    }

    #[test]
    fn inventory_and_tools_equip_without_sending_the_menu_click_to_the_world() {
        let mut e = scene();
        e.frame(&mut (), 0.0);
        e.menu_pointer(Some(Vec2::ZERO));
        e.menu_click(&mut ());
        assert!(e.paused());
        click(&mut e, Action::Page(Page::Inventory));
        let cube = e.controls.cube_brush;
        click(&mut e, Action::Shape);
        assert_ne!(e.controls.cube_brush, cube);
        click(&mut e, Action::Material(3));
        assert!(!e.paused());
        assert_eq!(e.controls.selected, 3);
        assert!(e.history.is_empty());
        e.menu_key(&mut (), KeyCode::Escape, true);
        click(&mut e, Action::Page(Page::Tools));
        click(&mut e, Action::Equip(Tool::Ignite));
        assert!(!e.paused());
        e.mouse(&mut (), MouseButton::Left, true);
        assert_eq!(e.status, "fire!");
        e.mouse(&mut (), MouseButton::Left, false);
        e.menu_key(&mut (), KeyCode::Tab, true);
        click(&mut e, Action::Material(0));
        assert!(e.menu.tool == Tool::Build);
    }

    #[test]
    fn fixed_quality_exits_auto_and_fullscreen_toggles_share_pending_state() {
        let config = crate::Config::default();
        assert_eq!(config.render_scale, 1.0);
        assert!(config.auto_scale);
        let mut e = scene();
        click(&mut e, Action::Page(Page::Settings));
        for (percent, scale, auto) in [(0, 1.0, true), (75, 0.75, false), (100, 1.0, false)] {
            click(&mut e, Action::Quality(percent));
            assert_eq!(e.view.render_scale.take(), Some(scale));
            assert_eq!(e.view.auto_scale.take(), Some(auto));
        }
        click(&mut e, Action::Fullscreen);
        assert_eq!(e.view.fullscreen, Some(true));
        e.toggle_fullscreen();
        assert_eq!(e.view.fullscreen, Some(false));
    }

    #[test]
    fn pad_inputs_belong_to_the_open_menu_until_the_trigger_is_released() {
        let mut e = scene();
        e.frame(&mut (), 0.0);
        e.pad_button(&mut (), PadButton::DPadDown, true);
        e.pad_button(&mut (), PadButton::DPadDown, true);
        e.pad_button(&mut (), PadButton::A, true);
        assert!(e.menu.page == Page::Inventory);
        e.pad_axes(&mut (), Vec2::ONE, Vec2::ONE, 0.0, 1.0);
        assert_eq!(e.input.stick_move, Vec2::ZERO);
        e.pad_button(&mut (), PadButton::Start, true);
        e.pad_axes(&mut (), Vec2::ZERO, Vec2::ZERO, 0.0, 1.0);
        assert!(e.history.is_empty());
        e.pad_axes(&mut (), Vec2::ZERO, Vec2::ZERO, 0.0, 0.0);
        e.pad_axes(&mut (), Vec2::ZERO, Vec2::ZERO, 0.0, 1.0);
        assert_eq!(e.history.len(), 1);
    }

    #[test]
    fn controls_page_rebinds_by_pressing_a_key() {
        let mut e = scene();
        click(&mut e, Action::Page(Page::Controls));
        let jump = e.bindings.actions().iter().position(|a| a.id == action::JUMP).unwrap();
        click(&mut e, Action::Rebind(jump, 0));
        assert!(e.menu_rebinding());
        // Escape cancels and the menu stays open
        e.menu_key(&mut (), KeyCode::Escape, true);
        assert!(e.paused() && !e.menu_rebinding());
        assert_eq!(e.bindings.action_for(Binding::Key(KeyCode::Space)), Some(action::JUMP));
        // W is forward's: the two swap
        click(&mut e, Action::Rebind(jump, 0));
        e.menu_key(&mut (), KeyCode::KeyW, true);
        assert_eq!(e.bindings.action_for(Binding::Key(KeyCode::KeyW)), Some(action::JUMP));
        assert_eq!(e.bindings.action_for(Binding::Key(KeyCode::Space)), Some(action::FORWARD));
        assert!(e.status.contains("swapped"), "{}", e.status);
        // a mouse button into the second slot, Backspace clears it again
        click(&mut e, Action::Rebind(jump, 1));
        assert!(e.menu_mouse(MouseButton::Back));
        assert_eq!(e.bindings.get(action::JUMP).unwrap().keys[1], Some(Binding::Mouse(MouseButton::Back)));
        click(&mut e, Action::Rebind(jump, 1));
        e.menu_key(&mut (), KeyCode::Backspace, true);
        assert_eq!(e.bindings.get(action::JUMP).unwrap().keys[1], None);
        // the pad slot takes a pad button; Start cancels
        click(&mut e, Action::Rebind(jump, 2));
        e.pad_button(&mut (), PadButton::RightStick, true);
        assert_eq!(e.bindings.get(action::JUMP).unwrap().pad, Some(PadButton::RightStick));
        click(&mut e, Action::ResetBindings);
        assert_eq!(e.bindings, crate::bindings::Bindings::defaults());
        click(&mut e, Action::ControlsList(true));
        click(&mut e, Action::ControlsList(false));
        assert!(e.paused());
    }

    #[test]
    fn saves_page_names_saves_and_loads_them() {
        let dir = std::env::temp_dir().join(format!("papinvox-menu-saves-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut e = scene();
        e.saves.dir = Some(dir.clone());
        click(&mut e, Action::Page(Page::Saves));
        click(&mut e, Action::NewSlot);
        assert_eq!(e.menu.naming.as_deref(), Some("Save 1"));
        e.menu_key(&mut (), KeyCode::Backspace, true);
        e.menu_key(&mut (), KeyCode::ShiftLeft, true);
        e.menu_key(&mut (), KeyCode::KeyA, true);
        e.menu_key(&mut (), KeyCode::ShiftLeft, false);
        e.menu_key(&mut (), KeyCode::KeyB, true);
        e.menu_key(&mut (), KeyCode::Enter, true);
        assert!(e.paused(), "Enter saves, the menu stays");
        assert_eq!(e.list_slots()[0].name, "Save Ab");
        assert_eq!(e.menu.slot, Some(0));
        e.step(&mut ());
        click(&mut e, Action::SaveSlot);
        click(&mut e, Action::LoadSlot);
        assert_eq!(e.sim.tick, 1);
        click(&mut e, Action::DeleteSlot);
        assert!(dir.join("Save Ab.vxs").exists(), "the first click only asks");
        click(&mut e, Action::DeleteSlot);
        assert!(!dir.join("Save Ab.vxs").exists() && !dir.join("Save Ab.vxs.bak").exists());
        // Escape while naming cancels without leaving the menu
        click(&mut e, Action::NewSlot);
        e.menu_key(&mut (), KeyCode::Escape, true);
        assert!(e.paused() && e.menu.naming.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A step of the loading screen (see [`draw_loading`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadStep {
    Done,
    Now,
    Later,
}

/// The loading screen in the pause menu's style over the whole of `ui`:
/// the steps in order, each done, under way or still to come, and how
/// long it has been loading. It covers the frame (nothing is drawn under it).
pub fn draw_loading(ui: &mut Ui, steps: &[(&str, LoadStep)], seconds: f32) {
    let (width, height) = (ui.size.0 as f32, ui.size.1 as f32);
    let fit = (width / 500.0).min(height / 284.0);
    let unit = if fit >= 1.0 { fit.floor().min(4.0) } else { fit.max(0.1) };
    ui.rect(0.0, 0.0, width, height, [0.045, 0.085, 0.08, 1.0]);
    let (w, h) = (300, 64 + 16 * steps.len() as i32);
    let mut c = Canvas { x: ((width - w as f32 * unit) / 2.0).floor(), y: ((height - h as f32 * unit) / 2.0).floor(), unit, ui };
    c.rect([4, 5, w, h], [0.035, 0.055, 0.045, 0.65]);
    c.rect([0, 0, w, h], INK);
    c.rect([2, 36, w - 4, h - 38], PAPER);
    c.cube(10, 5, 12, ids::GRASS);
    c.text(43, 10, 2, "PapinVox", LIGHT);
    c.text(w - 76, 15, 1, "LOADING", LIGHT);
    // a bar by the steps done, half of the one under way
    let done = steps.iter().filter(|s| s.1 == LoadStep::Done).count() as f32;
    let now = steps.iter().any(|s| s.1 == LoadStep::Now);
    let n = steps.len().max(1) as f32;
    let full = (w - 24) as f32;
    let bar = ((done + if now { 0.5 } else { 0.0 }) / n * full) as i32;
    c.rect([12, 46, w - 24, 6], LINE);
    c.rect([12, 46, bar.max(2), 6], MINT);
    for (i, (label, step)) in steps.iter().enumerate() {
        let y = 62 + 16 * i as i32;
        let (mark, color) = match step {
            LoadStep::Done => ("+", MUTED),
            LoadStep::Now => (">", INK),
            LoadStep::Later => (" ", LINE),
        };
        c.text(14, y, 1, mark, if *step == LoadStep::Now { GOLD } else { color });
        c.text(26, y, 1, label, color);
    }
    let secs = format!("{seconds:.0} s");
    c.text(w - 12 - 8 * secs.len() as i32, h - 14, 1, &secs, MUTED);
}
