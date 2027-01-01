//! The pause menu and equipment HUD share a pixel grid and a material atlas.
//! Hit boxes are recorded from the controls actually drawn in output pixels.
use super::regions::{BoxOp, BAR_SLOTS};
use super::*;
use crate::bindings::Slot;

mod art;
mod blocks;
mod frame;
mod gear;
mod hud;
mod icons;
mod language;
use language::Language;
mod layout;
mod options;
mod shelf;
use art::*;
use frame::{wrap, LEAF};
pub use frame::{Dock, MenuInfo};
use options::SettingsTab;

type Color = [f32; 4];
const fn rgb(hex: u32) -> Color {
    [((hex >> 16) & 255) as f32 / 255., ((hex >> 8) & 255) as f32 / 255., (hex & 255) as f32 / 255., 1.]
}
fn fade(mut c: Color, alpha: f32) -> Color {
    c[3] = alpha.clamp(0.0, 1.0);
    c
}

const INK: Color = rgb(0x091d21);
const NIGHT: Color = rgb(0x09232a);
const DARK: Color = rgb(0x123339);
const TILE: Color = rgb(0x1b4346);
const LINE: Color = rgb(0x335855);
const PAPER: Color = rgb(0xffefc8);
const LIGHT: Color = rgb(0xfff6dc);
const MUTED: Color = rgb(0xa2c4ba);
const MINT: Color = rgb(0xaddec0);
const GOLD: Color = rgb(0xffc154);
const CORAL: Color = rgb(0xff8b63);

/// What is open while the game is paused: the pause menu and its pages
/// (saves, settings, controls, leaving), or one of the other menus, each
/// behind a key of its own.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Page {
    #[default]
    World,
    Inventory,
    Quick,
    Tools,
    Workshop,
    /// What to do with the marked box (a tab of Tools).
    Box,
    Settings,
    Controls,
    Saves,
    /// A menu of the game's own, by its action ([`MenuInfo::action`]).
    Game(&'static str),
    /// The build tool's catalogue ([`BuildTool::menu_page`]).
    Build,
    Exit,
}

/// The implement in the player's hand. The two halves of the pack cover
/// field work and building respectively.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Tool {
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
    Room,
    Ball,
    Fill,
    Earth,
    Level,
    /// Dig loose ground into the stock, or heap earth from it.
    Shovel,
    Trail,
    Garden,
    Axe,
    Grove,
    Lantern,
    Bridge,
    Skiff,
    Rope,
    Hook,
    Beacon,
    Sculpt,
    Glow,
    /// Construction slot for the game's BuildTool.
    Modules,
}
const FIELD: &[Tool] = &[
    Tool::Sculpt,
    Tool::Earth,
    Tool::Level,
    Tool::Shovel,
    Tool::Trail,
    Tool::Axe,
    Tool::Rope,
    Tool::Hook,
    Tool::Beacon,
    Tool::Garden,
    Tool::Grove,
    Tool::Bridge,
    Tool::Skiff,
];
const WORKSHOP: &[Tool] = &[Tool::Water, Tool::Ignite, Tool::Blast, Tool::Select, Tool::Stamp];
const OBJECTS: &[Tool] = &[Tool::Modules, Tool::Glow, Tool::Lantern, Tool::Skiff, Tool::Bridge, Tool::Grove, Tool::Garden];

const TOOLS: [Tool; 25] = [
    Tool::Earth,
    Tool::Level,
    Tool::Shovel,
    Tool::Trail,
    Tool::Garden,
    Tool::Axe,
    Tool::Grove,
    Tool::Lantern,
    Tool::Bridge,
    Tool::Skiff,
    Tool::Rope,
    Tool::Hook,
    Tool::Beacon,
    Tool::Build,
    Tool::Paint,
    Tool::Line,
    Tool::Box,
    Tool::Room,
    Tool::Ball,
    Tool::Fill,
    Tool::Ignite,
    Tool::Water,
    Tool::Blast,
    Tool::Select,
    Tool::Stamp,
];

const STATUS_CARD_BOTTOM: i32 = 38;

impl Tool {
    /// Short name displayed in the pack and on the HUD.
    pub fn label(self) -> &'static str {
        match self {
            Self::Sculpt => "Sculpt",
            Self::Glow => "Glowstone",
            Self::Modules => "Build",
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
            Self::Earth => "Earthshift",
            Self::Level => "Grader",
            Self::Shovel => "Shovel",
            Self::Trail => "Path",
            Self::Garden => "Wildflowers",
            Self::Axe => "Wood axe",
            Self::Grove => "Sapling",
            Self::Lantern => "Lantern",
            Self::Bridge => "Footbridge",
            Self::Skiff => "Skiff",
            Self::Rope => "Tow rope",
            Self::Hook => "Grapple",
            Self::Beacon => "Waystone",
        }
    }

    pub(super) fn repeats(self) -> bool {
        matches!(
            self,
            Self::Sculpt | Self::Build | Self::Paint | Self::Water | Self::Axe | Self::Earth | Self::Level | Self::Shovel | Self::Trail | Self::Garden
        )
    }

    /// A tool that works the land or wood by hand, stroke by stroke: the
    /// axe, Sculpt and the land tools. Their strokes are counted in
    /// [`crate::Effort`] and slowed by [`crate::Controls::work_pace`].
    pub fn works(self) -> bool {
        matches!(self, Self::Axe | Self::Sculpt | Self::Earth | Self::Level | Self::Shovel | Self::Trail)
    }

    pub(super) fn repeat_delay(self, ticks: u32) -> u64 {
        match self {
            Self::Sculpt | Self::Modules => 4,
            Self::Axe => 20,
            Self::Earth | Self::Level | Self::Shovel => 12,
            Self::Trail | Self::Garden => 6,
            _ => u64::from(ticks.max(1)),
        }
    }
    fn uses_material(self) -> bool {
        self.is_shape() || matches!(self, Self::Build | Self::Paint | Self::Fill)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    Game(u32),
    Build(u32),
    Page(Page),
    Resume,
    Language(Language),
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
    Shelf,
    Plan(usize),
    KeepPlan,
    UsePlan,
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
    Options(SettingsTab),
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
    ConfirmName,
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
    settings: SettingsTab,
    shelf: Option<shelf::Shelf>,
    preview: shelf::Preview,
    seconds: f32,
    entered: bool,
    spread: usize,
    wheel: f32,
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
    last_tool: Option<Tool>,
    /// The colour and the place of the open menu, and whether its page has
    /// said which keys it goes by.
    accent: Color,
    dock: Dock,
    keyed: bool,
    /// The menus with a key beside the tool row.
    handles: Vec<MenuInfo>,
}

fn contains(rect: [f32; 4], p: Vec2) -> bool {
    p.x >= rect[0] && p.y >= rect[1] && p.x < rect[0] + rect[2] && p.y < rect[1] + rect[3]
}

fn binding_name(e: &Engine, action: &str) -> String {
    match e.bindings.describe(action).as_str() {
        "Mouse Left" => "Left click".into(),
        "Mouse Right" => "Right click".into(),
        "Mouse Middle" => "Middle".into(),
        key => key.into(),
    }
}

pub(super) fn material_name(id: MaterialId) -> String {
    let name = papinvox_core::material::get(id).map_or("Unknown", |m| m.name);
    let mut chars = name.chars();
    chars.next().map_or_else(String::new, |first| first.to_uppercase().chain(chars).collect())
}

fn tint(c: Color, v: f32) -> Color {
    [(c[0] * v).min(1.0), (c[1] * v).min(1.0), (c[2] * v).min(1.0), c[3]]
}

/// All layout coordinates are in design pixels. Drawing and hit testing use
/// the same transform, independently of the scene's trace resolution.
pub struct Canvas<'a> {
    ui: &'a mut Ui,
    lang: Language,
    x: f32,
    y: f32,
    unit: f32,
}
/// Content area of a menu, as large as its [`Dock::room`]. The same
/// transform maps drawing and hit testing at every display scale.
pub struct MenuPanel<'a, 'ui> {
    canvas: &'a mut Canvas<'ui>,
    menu: &'a mut Menu,
    /// The corner of the content in the frame.
    at: (i32, i32),
    /// The build tool's page: buttons go to it, not to the game.
    build: bool,
}

impl MenuPanel<'_, '_> {
    /// Filled rectangle at [x, y, width, height].
    pub fn rect(&mut self, [x, y, w, h]: [i32; 4], color: [f32; 4]) {
        self.canvas.rect([self.at.0 + x, self.at.1 + y, w, h], color);
    }
    /// Text at the given multiple of the eight-pixel font.
    pub fn text(&mut self, x: i32, y: i32, scale: u32, label: &str, color: [f32; 4]) {
        self.canvas.text(self.at.0 + x, self.at.1 + y, scale, label, color);
    }
    /// Bold proportional lettering in the same face as the menu.
    pub fn bold(&mut self, x: i32, y: i32, scale: u32, label: &str, color: [f32; 4]) {
        self.canvas.bold(self.at.0 + x, self.at.1 + y, scale, label, color);
    }
    /// Centre a short caption under an image.
    pub fn centre(&mut self, x: i32, y: i32, label: &str, color: [f32; 4]) {
        self.canvas.centre(self.at.0 + x, self.at.1 + y, label, color);
    }
    /// Draw a tool at a multiple of its native 16-pixel size.
    pub fn item(&mut self, x: i32, y: i32, scale: i32, tool: Tool) {
        self.canvas.item(self.at.0 + x, self.at.1 + y, scale, tool);
    }
    /// Select a section in the header, to the right of the page title.
    pub fn tab(&mut self, x: i32, width: i32, id: u32, label: &str, active: bool) {
        let a = self.action(id);
        self.menu.tab(self.canvas, x + self.at.0, width, a, label, active);
    }
    fn action(&self, id: u32) -> Action {
        if self.build {
            Action::Build(id)
        } else {
            Action::Game(id)
        }
    }
    /// A material as a small cube, `size` pixels wide.
    pub fn swatch(&mut self, x: i32, y: i32, size: i32, material: MaterialId) {
        self.canvas.cube(self.at.0 + x, self.at.1 + y, size / 2, material);
    }
    /// A clickable area without a drawn face, delivering `id`; true while
    /// the pointer or the keyboard focus is on it.
    pub fn hotspot(&mut self, [x, y, w, h]: [i32; 4], id: u32) -> bool {
        let a = self.action(id);
        self.menu.register(self.canvas, [self.at.0 + x, self.at.1 + y, w, h], a)
    }
    /// Pixel art, one string per row: `r` pixels a character, `.` clear
    /// (the letters are the menu's own palette).
    pub fn sprite(&mut self, x: i32, y: i32, r: i32, rows: &[&str]) {
        self.canvas.sprite(self.at.0 + x, self.at.1 + y, r, rows);
    }
    /// Register an interactive button delivering its id to [`Game::menu_button`].
    pub fn button(&mut self, [x, y, w, h]: [i32; 4], id: u32, label: &str, selected: bool) {
        let a = self.action(id);
        self.menu.button(self.canvas, [self.at.0 + x, self.at.1 + y, w, h], a, label, selected);
    }
}

impl Canvas<'_> {
    fn bounds(&self, b: [i32; 4]) -> [f32; 4] {
        [
            (self.x + b[0] as f32 * self.unit).round(),
            (self.y + b[1] as f32 * self.unit).round(),
            (self.x + (b[0] + b[2]) as f32 * self.unit).round() - (self.x + b[0] as f32 * self.unit).round(),
            (self.y + (b[1] + b[3]) as f32 * self.unit).round() - (self.y + b[1] as f32 * self.unit).round(),
        ]
    }
    pub fn rect(&mut self, b: [i32; 4], c: Color) {
        let [x, y, w, h] = self.bounds(b);
        self.ui.rect(x, y, w, h, c);
    }
    pub fn text(&mut self, x: i32, y: i32, scale: u32, s: &str, c: Color) {
        self.raw(x, y, scale, self.lang.text(s), c, false);
    }
    fn raw(&mut self, x: i32, y: i32, scale: u32, s: &str, c: Color, bold: bool) {
        let [x, y, _, _] = self.bounds([x, y, 0, 0]);
        self.ui.label(x, y, self.unit * scale as f32, c, s, bold);
    }
}

impl Menu {
    pub(super) fn page(&mut self, p: Page) {
        self.page = p;
        self.shelf = None;
        self.spread = 0;
        self.wheel = 0.;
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
}

impl Engine {
    pub(super) fn draw_menu<G: Game>(&mut self, game: &G, dt: f32) {
        self.menu.seconds = (self.menu.seconds + dt.clamp(0.0, 0.1)) % 3600.0;
        let mut menu = std::mem::take(&mut self.menu);
        // pages drawn from the engine still see the tool in hand
        self.menu.tool = menu.tool;
        let mut ui = std::mem::take(&mut self.ui);
        let mut help = Vec::new();
        if menu.page == Page::Controls {
            help = self.builtin_help();
            // (a game with a tool menu of its own has none of the engine's)
            let menus = game.menus();
            let own = menus.iter().any(|m| matches!(m.action, action::PACK | action::INVENTORY));
            help.retain(|(k, _)| !(own && k.starts_with("Tools / ") || menus.iter().any(|m| *k == self.bindings.describe(m.action))));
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
        let mut order = Vec::new();
        let tools = if self.controls.sculpting {
            order.extend_from_slice(FIELD);
            order.extend_from_slice(WORKSHOP);
            order.extend([Tool::Glow, Tool::Lantern, Tool::Modules]);
            order.as_slice()
        } else {
            &TOOLS[..]
        };
        // a game that chose its tools cycles its belt
        let belt: Vec<Tool> = self.field.pins.iter().flatten().copied().collect();
        let tools = if self.field.offered.is_some() && !belt.is_empty() { &belt[..] } else { tools };
        let step = if back { tools.len() - 1 } else { 1 };
        let current = self.menu.tool;
        let mut i = tools.iter().position(|&t| t == current).unwrap_or(0);
        loop {
            i = (i + step) % tools.len();
            let t = tools[i];
            let usable = match t {
                Tool::Stamp => self.clipboard.is_some(),
                Tool::Blast => self.controls.blast_m > 0.0,
                _ => true,
            };
            if usable {
                self.equip_tool(t);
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

    fn inventory_label(&self) -> &'static str {
        if self.controls.sculpting {
            "Objects"
        } else {
            "Materials"
        }
    }
    fn world_guides(&mut self) {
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
                let side = papinvox_core::RES;
                let lo = at.div_euclid(IVec3::splat(side)) * side;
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
        if (self.menu.tool == Tool::Select || self.selected_box().is_some()) && self.controls.editing {
            if let Some((lo, hi)) = self.box_preview() {
                self.outline_box(lo, hi, if self.selected_box().is_some() { MINT } else { GOLD });
            }
        }
    }
    fn drop_origin(&self, size: IVec3) -> IVec3 {
        let centre = self.camera.pos + self.camera.forward() * (3.0 * Self::cells_per_metre());
        centre.floor().as_ivec3() - size / 2
    }

    /// The box the stamp would fill, red where it may not.
    fn stamp_preview(&mut self) {
        let Some(p) = self.clipboard.clone() else { return };
        let drop = self.drop_origin(p.size);
        let blocked = self.stamp_blocked(&p, drop) || self.sim.body_in_box(drop.as_vec3(), (drop + p.size).as_vec3()).is_some();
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
    /// Open a specific section, releasing all held gameplay inputs.
    pub fn open_menu(&mut self, page: Page) {
        self.input.release_all();
        self.throw_click = false;
        self.turn_to(page);
    }
    /// Show `page` of the menu.
    fn turn_to(&mut self, page: Page) {
        // (the catalogue is the build tool's)
        if page == Page::Build && self.tool() != Tool::Modules {
            self.equip_tool(Tool::Modules);
        }
        self.menu.page(page);
        if page == Page::Saves {
            self.refresh_slots();
        }
    }
    /// The menu of the game's own that is open, by its action.
    pub fn game_page(&self) -> Option<&'static str> {
        match self.menu.page {
            Page::Game(menu) if self.paused() => Some(menu),
            _ => None,
        }
    }
    /// Open a menu of the game's own ([`Game::menus`]), by its action.
    pub fn open_game_page(&mut self, menu: &'static str) {
        self.open_menu(Page::Game(menu));
    }
    /// Equip the jet and pump directly from a game page.
    pub fn equip_water(&mut self) {
        self.equip_tool(Tool::Water);
        self.resume_menu();
        self.status = "Water  |  Right to fill, Shift+right to drain".into();
    }

    pub(super) fn cut_target(&self) -> Option<(usize, IVec3)> {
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
        let h = self.pick_liquid()?;
        if h.material == ids::WATER {
            Some(h.cell)
        } else if self.draining() || h.normal == IVec3::ZERO {
            None
        } else {
            let world = if self.sim.world.is_loaded(h.cell) { &self.sim.world } else { &self.near()?.world };
            papinvox_core::water::pump_outlet(world, h.cell, h.normal)
        }
    }

    fn draining(&self) -> bool {
        self.input.down(KeyCode::ShiftLeft) || self.input.down(KeyCode::ShiftRight)
    }

    /// Equip a building plan for placement with the stamp tool.
    pub fn equip_stamp(&mut self, plan: Arc<Prefab>) {
        self.clipboard = Some(plan);
        self.equip_tool(Tool::Stamp);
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
    /// Close the menu and return control to the player.
    pub fn resume_menu(&mut self) {
        self.menu.entered = true;
        self.input.release_all();
        self.input.captured = true;
        self.menu.page(Page::World);
        self.menu.pointer = None;
    }
    pub(crate) fn menu_click<G: Game>(&mut self, game: &mut G) {
        if let Some(a) = self.menu.hit() {
            self.menu_action(game, a);
        } else if self.menu.page == Page::Quick {
            self.resume_menu();
        }
    }
    pub(crate) fn menu_scroll<G: Game>(&mut self, game: &mut G, delta: f32) {
        if self.menu.rebind.is_some() || self.menu.naming.is_some() {
            return;
        }
        self.menu.wheel += delta;
        if self.menu.wheel.abs() >= 1. {
            let a = if self.menu.wheel > 0. { Action::Prev } else { Action::Next };
            self.menu.wheel = 0.;
            if self.menu.hits.iter().any(|h| h.0 == a) {
                self.menu_action(game, a);
            }
        }
    }

    fn assign_slot(&mut self, key: KeyCode) -> bool {
        let Some(id) = self.bindings.action_for(Binding::Key(key)) else { return false };
        let Some(i) = action::MATERIALS.iter().position(|&m| m == id).filter(|&i| i < self.controls.materials.len()) else { return false };
        match self.menu.page {
            Page::Inventory if !self.controls.sculpting => self.controls.selected = i,
            Page::Inventory | Page::Tools | Page::Workshop | Page::Quick | Page::Game(_) => {
                let m = &self.menu;
                let Some(Action::Equip(t)) = m.hit().or_else(|| m.focus.and_then(|j| m.hits.get(j)).map(|h| h.0)) else { return false };
                if t == Tool::Stamp || (t == Tool::Blast && self.controls.blast_m <= 0.) {
                    return false;
                }
                let pins = &mut self.field.pins;
                let remove = pins[i] == Some(t);
                for pin in &mut *pins {
                    if *pin == Some(t) {
                        *pin = None;
                    }
                }
                if !remove {
                    pins[i] = Some(t);
                }
            }
            _ => return false,
        }
        true
    }

    /// The menu that `id` opens and closes: one of the game, the build
    /// tool's catalogue, or the engine's own pages of tools.
    fn action_page<G: Game>(&self, game: &G, id: &str) -> Option<Page> {
        let menus = game.menus();
        let of_game = |id: &str| menus.iter().find(|m| m.action == id).map(|m| Page::Game(m.action));
        if let Some(page) = of_game(id) {
            return Some(page);
        }
        if !self.controls.editing {
            return None;
        }
        if self.builder.as_ref().and_then(|b| b.menu()).is_some_and(|m| m.action == id) {
            return Some(Page::Build);
        }
        match id {
            // a game that hands out the tools itself does so for both keys
            action::PACK => of_game(action::INVENTORY).or(Some(Page::Tools)),
            action::INVENTORY => of_game(action::PACK).or(Some(Page::Inventory)),
            action::CATALOGUE if self.controls.sculpting => Some(Page::Quick),
            _ => None,
        }
    }

    /// Modal input belongs to the menu, including keys without a binding there.
    pub fn menu_key<G: Game>(&mut self, game: &mut G, key: KeyCode, pressed: bool) -> bool {
        if !self.controls.pause_menu {
            return false;
        }
        let page = self.bindings.action_for(Binding::Key(key)).and_then(|id| self.action_page(game, id));
        if !self.paused() {
            let Some(page) = page.or((key == KeyCode::Escape).then_some(Page::World)).filter(|_| pressed) else { return false };
            if matches!(page, Page::Build | Page::Quick) && (self.input.down(KeyCode::ShiftLeft) || self.input.down(KeyCode::ShiftRight)) {
                // in and out of the build tool without its catalogue
                if self.tool() == Tool::Modules {
                    self.swap_tool()
                } else {
                    self.equip_tool(Tool::Modules);
                }
                return true;
            }
            self.open_menu(page);
            return true;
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
        if let Some(menu) = self.game_page() {
            if game.menu_input(menu, key) {
                return true;
            }
        }
        match key {
            KeyCode::Escape => self.resume_menu(),
            _ if page == Some(self.menu.page) => self.resume_menu(),
            _ if page.is_some() => self.turn_to(page.unwrap()),
            _ if self.assign_slot(key) => {}
            KeyCode::ArrowUp | KeyCode::ArrowLeft | KeyCode::ArrowDown | KeyCode::ArrowRight => {
                self.menu.navigate(key);
            }
            KeyCode::Backspace if self.menu.shelf.is_some() => self.menu.page(Page::Box),
            KeyCode::Backspace => match self.menu.page {
                Page::Settings | Page::Controls | Page::Saves | Page::Exit => self.menu.page(Page::World),
                Page::World => {}
                _ => self.resume_menu(),
            },
            KeyCode::Enter | KeyCode::Space => {
                if let Some((a, _)) = self.menu.focus.or_else(|| self.menu.default_focus()).and_then(|i| self.menu.hits.get(i)).copied() {
                    self.menu_action(game, a);
                }
            }
            _ => match self.bindings.action_for(Binding::Key(key)) {
                Some(action::QUICK_SAVE) => self.quick_save(game, true),
                Some(action::QUICK_LOAD) => self.quick_save(game, false),
                _ => {}
            },
        }
        true
    }
    pub(super) fn select_material(&mut self, i: usize) {
        if self.controls.sculpting {
            self.equip_tool(self.field.slots().get(i).copied().flatten().unwrap_or(Tool::Sculpt));
            return;
        }
        self.controls.selected = i;
        if !self.menu.tool.uses_material() {
            self.equip_tool(Tool::Build);
        }
    }
    fn menu_action<G: Game>(&mut self, game: &mut G, a: Action) {
        let before = self.settings_now();
        self.act_on_menu(game, a);
        // (a game's own page says itself what is for this run only)
        if !matches!(a, Action::Game(_)) {
            self.chosen_since(&before);
        }
    }
    fn act_on_menu<G: Game>(&mut self, game: &mut G, a: Action) {
        match a {
            Action::Game(id) => game.menu_button(self, id),
            Action::Build(id) => {
                if let Some(mut tool) = self.builder.take() {
                    tool.menu_button(self, id);
                    self.builder.get_or_insert(tool);
                }
            }
            Action::Page(p) => self.turn_to(p),
            Action::Resume => self.resume_menu(),
            Action::Language(lang) => {
                let next = if lang == Language::English { "en" } else { "tr" };
                self.set_setting("ui.language", next);
            }
            Action::Quit => self.view.quit = true,
            Action::QuickSave => self.quick_save(game, true),
            Action::Material(i) => {
                self.take_material(i);
                self.field.pins[self.controls.selected] = None;
                self.resume_menu();
            }
            Action::Equip(t) => {
                if t == Tool::Stamp && self.clipboard.is_none() {
                    self.status = "Select two corners and copy the box first".into();
                    return;
                }
                self.equip_tool(t);
                self.resume_menu();
            }
            Action::BoxOp(op) => {
                if self.box_op(op) {
                    if op == BoxOp::Copy {
                        self.menu.page(Page::Box);
                    } else {
                        self.resume_menu();
                    }
                }
            }
            Action::ClearBox => self.selection = [None; 2],
            Action::Dial(d, up) => self.turn_dial(d, up),
            Action::Shape => self.controls.cube_brush = !self.controls.cube_brush,
            Action::Smaller => self.controls.brush = (self.controls.brush - 1).max(0),
            Action::Larger => self.controls.brush = (self.controls.brush + 1).min(self.controls.max_brush),
            Action::Shelf | Action::Plan(_) | Action::KeepPlan | Action::UsePlan => self.plans_action(a),
            Action::Rotate => self.clipboard_key(KeyCode::KeyR),
            Action::Mirror => self.clipboard_key(KeyCode::KeyM),
            Action::Undo => self.take_back(false),
            Action::Redo => self.take_back(true),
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
            Action::Options(tab) => {
                self.menu.page(Page::Settings);
                self.menu.settings = tab;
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
            Action::Slot(..) | Action::NewSlot | Action::ConfirmName | Action::SaveSlot | Action::LoadSlot | Action::DeleteSlot => self.slots_action(game, a),
        }
        // the player's choices are kept (written at the end of the frame if they changed)
        self.prefs.dirty = true;
    }
    pub(super) fn apply_equipped(&mut self, left: bool) {
        // (the axe sees to that itself, once it swings)
        if self.menu.tool != Tool::Axe {
            self.ready = (self.menu.tool, self.clock() + self.stroke_delay());
        }
        // (what takes something away cuts the cloth in front of it)
        if left && matches!(self.menu.tool, Tool::Build | Tool::Fill | Tool::Sculpt | Tool::Axe) && self.cut_cloth(self.menu.tool == Tool::Axe) {
            return;
        }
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
                self.sim.submit(Command::Pump { at, drain, litres: papinvox_core::sim::PUMP_LITRES });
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
                self.brush_pulse = Some((self.clock(), true));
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
            t => self.field_use(t, left),
        }
    }
    pub(super) fn mark_corner(&mut self, index: usize) {
        if let Some(h) = self.pick_unblocked() {
            self.selection[index] = Some(h.cell);
            self.status = if self.selection.iter().all(Option::is_some) {
                "Box marked: wheel sets its height, Copy and Cut are in the tool panel".into()
            } else {
                format!("Corner {} set", index + 1)
            };
        }
    }
}
/// Rows of the binding table and of the slot list per page.
const BIND_ROWS: usize = 8;
const SLOT_ROWS: usize = 6;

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
        if !self.paused() {
            let page = self.bindings.action_for_pad(b).and_then(|id| self.action_page(game, id));
            match page.filter(|_| self.controls.pause_menu) {
                Some(page) if pressed => self.open_menu(page),
                Some(_) => {}
                None if self.controls.pause_menu && b == PadButton::Start => _ = self.menu_key(game, KeyCode::Escape, pressed),
                None => return false,
            }
            return true;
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
            PadButton::DPadUp => KeyCode::ArrowUp,
            PadButton::DPadDown => KeyCode::ArrowDown,
            PadButton::LeftBumper | PadButton::DPadLeft => KeyCode::ArrowLeft,
            PadButton::RightBumper | PadButton::DPadRight => KeyCode::ArrowRight,
            _ => {
                // the button of a menu opens it, and closes it or goes over
                // to it from another
                let page = self.bindings.action_for_pad(b).and_then(|id| self.action_page(game, id));
                match page.filter(|_| pressed) {
                    Some(page) if page == self.menu.page => self.resume_menu(),
                    Some(page) => self.turn_to(page),
                    None => {}
                }
                return true;
            }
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
        (1..).map(|i| format!("{} {i}", self.ui_text("Save"))).find(|n| !self.menu.slots.iter().any(|s| s.name.eq_ignore_ascii_case(n))).unwrap()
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
            Action::ConfirmName => {
                if let Some(name) = self.menu.naming.take() {
                    self.save_named(game, &name);
                }
            }
            Action::SaveSlot => {
                if let Some(name) = picked {
                    self.save_named(game, &name);
                }
            }
            Action::LoadSlot => {
                if let Some(name) = picked {
                    self.status = match self.load_slot(game, &name) {
                        Ok(l) if l.from_backup => format!("{}    {name}", self.ui_text("Previous save restored")),
                        Ok(_) => format!("{}    {name}", self.ui_text("Loaded")),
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
                            Ok(()) => format!("{}    {name}", self.ui_text("Deleted")),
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
            Ok(s) => format!("{}    {}   {:.1} MiB", self.ui_text("Saved"), s.name, s.bytes as f64 / (1 << 20) as f64),
            Err(e) => format!("cannot save: {e}"),
        };
        self.refresh_slots();
        self.menu.slot = self.menu.slots.iter().position(|s| s.name == name.trim());
    }

    // Window events have already applied the user's layout. Keep the
    // physical key fallback for scripts and devices without text events.
    pub(crate) fn menu_text(&mut self, text: &str) -> bool {
        if !self.paused() || text.is_empty() || text.chars().all(char::is_control) {
            return false;
        }
        let Some(name) = &mut self.menu.naming else { return false };
        for ch in text.chars() {
            if name.chars().count() >= 40 {
                break;
            }
            if ch.is_alphanumeric() || " -_()".contains(ch) || ch == '.' && !name.is_empty() {
                name.push(ch);
            }
        }
        true
    }

    /// A key while a slot name is typed: letters, digits, space, `-`, `_`,
    /// `.`, brackets; Backspace, Enter saves, Escape cancels.
    fn naming_key<G: Game>(&mut self, game: &mut G, key: KeyCode) -> bool {
        let Some(name) = &mut self.menu.naming else { return false };
        match key {
            KeyCode::Escape => self.menu.naming = None,
            KeyCode::Delete => name.clear(),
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

impl Engine {
    /// A settings value as text, and how far along its range it is.
    fn dial(&self, d: Dial) -> (String, f32) {
        let percent = |name: &str, v: f32| (format!("{} {:.0}%", self.ui_text(name), v * 100.0), v);
        match d {
            Dial::Volume => percent("Volume", self.volume),
            Dial::Music => percent("Music", self.sound.music_volume),
            Dial::Ambience => percent("Ambience", self.ambience_volume),
            Dial::Rain => percent("Rain", self.settings.rain),
            Dial::Clouds => percent("Clouds", self.settings.clouds),
            Dial::Look => {
                let v = self.controls.look_speed / 0.0025;
                (format!("{} {v:.1}x", self.ui_text("Look")), (v - 0.2) / 2.8)
            }
            Dial::Fov => {
                let v = self.camera.fov_y.to_degrees();
                (format!("{} {v:.0} {}", self.ui_text("View"), self.ui_text("deg")), (v - 40.0) / 70.0)
            }
            Dial::FlySpeed => (format!("{} {:.0} m/s", self.ui_text("Fly"), self.controls.fly_speed), (self.controls.fly_speed - 2.0) / 18.0),
            Dial::Hour => {
                let h = self.day.map_or(papinvox_render::DEFAULT_HOUR, |v| v.hour);
                (format!("{} {h:.0}", self.ui_text("Hour")), h / 24.0)
            }
            Dial::Autosave => {
                let v = self.saves.autosave_minutes;
                (if v > 0.0 { format!("{} {v} {}", self.ui_text("Autosave"), self.ui_text("min")) } else { "Autosave Off".into() }, v / 15.0)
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
        let mut world = World::with_chunks(IVec3::new(4, 6, 4));
        world.fill_box(IVec3::ZERO, IVec3::new(128, 5, 128), ids::PLANKS);
        let mut e = Engine::new(world).unwrap();
        e.camera = Camera::look_at(Vec3::new(64.5, 16.0, 62.0), Vec3::new(64.5, 5.0, 64.5), 60.0);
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
        let r = papinvox_core::RES;
        let size = IVec3::new(13, 1, 5) * r;
        let cells: Vec<_> = (0..size.element_product()).map(|i| (IVec3::new(i % size.x, i / size.x % size.y, i / (size.x * size.y)), ids::PLANKS)).collect();
        let deck = VoxelBody::from_local(0, size, &cells, Vec3::new(12.0, 60.0, 92.0), glam::Quat::from_rotation_y(0.85));
        let centre = deck.to_world(size.as_vec3() * 0.5);
        e.camera = Camera::look_at(centre + Vec3::new(0.01, (9 * r) as f32, 0.01), centre, 60.0);
        e.sim.spawn_body(deck);
        e.menu.tool = Tool::Blast;
        e.apply_equipped(false);
        e.step(&mut ());
        assert_eq!(e.sim.bodies.len(), 2);
        let (a, b) = (e.sim.bodies[0].solid as f32, e.sim.bodies[1].solid as f32);
        assert!(a + b < cells.len() as f32 && (a / b - 1.0).abs() < 0.1, "{a} and {b} of {} cells", cells.len());
        assert!(e.history.is_empty());
    }

    /// A round brush against a step and a flower fills the open cells and
    /// the flower but never the step, and the player's own cells stay open.
    #[test]
    fn placing_fills_open_cells_and_never_the_ground() {
        use papinvox_core::player::Player;
        let mut e = scene();
        e.sim.world.fill_box(IVec3::new(66, 5, 58), IVec3::new(80, 9, 80), ids::DIRT);
        e.sim.world.fill_box(IVec3::new(63, 5, 64), IVec3::new(64, 7, 65), ids::FLOWER_RED);
        e.step(&mut ());
        let before: Vec<_> = (0..32 * 16 * 32).map(|i| IVec3::new(48 + i % 32, (i / 32) % 16, 48 + i / 512)).map(|p| (p, e.sim.world.material(p))).collect();
        e.camera = Camera::look_at(Vec3::new(64.5, 16.0, 64.5), Vec3::new(64.5, 4.0, 64.6), 60.0);
        e.menu.tool = Tool::Build;
        e.controls.materials = vec![ids::STONE];
        e.controls.brush = 3;
        e.apply_equipped(false);
        e.step(&mut ());
        let mut placed = 0;
        for (p, m) in before {
            let now = e.sim.world.material(p);
            if now != m {
                assert!(papinvox_core::field::open_for_building(m), "overwrote {m} at {p}");
                assert_eq!(now, ids::STONE);
                placed += 1;
            }
        }
        assert!(placed > 20, "{placed} cells, {}", e.status);
        assert_ne!(e.sim.world.material(IVec3::new(63, 5, 64)), ids::FLOWER_RED, "the flower gives way");
        // standing where the brush lands: the rest is built around the player
        assert!(e.undo_last());
        e.step(&mut ());
        let mut pl = Player::new(Vec3::new(64.5, 8.0, 64.5));
        pl.on_ground = true;
        let (lo, hi) = pl.occupied_bounds();
        e.player = Some(pl);
        let shape = EditShape::Sphere { center: lo.with_z(64), radius: 3.5 };
        let prefab = e.placement(&shape, ids::STONE).expect("built around the player");
        let corner = shape.bounds().0;
        for (p, _) in prefab.cells_at(corner) {
            assert!(!(p.cmpge(lo).all() && p.cmplt(hi).all()), "built into the player at {p}");
        }
        // nothing but the player's cells: say so instead of doing nothing
        let inside = EditShape::Cell(lo);
        assert_eq!(e.placement(&inside, ids::STONE).err(), Some("Step back to build here"));
    }

    #[test]
    fn right_stamp_drops_a_body_and_rejects_a_second_copy_inside_it() {
        let mut e = Engine::new(World::with_chunks(IVec3::new(12, 3, 3))).unwrap();
        e.camera = Camera::look_at(Vec3::new(8.0, 60.0, 48.0), Vec3::new(300.0, 60.0, 48.0), 60.0);
        let mut p = Prefab::new(IVec3::splat(8));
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
        let at = IVec3::new(32, 5, 32);
        let mut p = Prefab::new(IVec3::new(64, 160, 64));
        e.player = Some(Player::new(Vec3::new(64.0, 5.0, 64.0)));
        p.set(IVec3::ZERO, ids::STONE);
        assert!(!e.stamp_blocked(&p, at));
        p.set(IVec3::new(32, 1, 32), ids::STONE);
        assert!(e.stamp_blocked(&p, at));
        e.fly();
        assert!(!e.stamp_blocked(&p, at));
        p.set(e.camera.pos.floor().as_ivec3() - at, ids::STONE);
        assert!(e.stamp_blocked(&p, at));
    }

    #[test]
    fn a_curated_tool_row_and_a_build_catalogue() {
        #[derive(Default)]
        struct Shop {
            bought: Vec<u32>,
            turned: u32,
        }
        impl BuildTool for Shop {
            fn event(&mut self, _: &mut Engine, event: BuildEvent) {
                if event == BuildEvent::Key(KeyCode::KeyR) {
                    self.turned += 1;
                }
            }
            fn captures(&self, key: KeyCode) -> bool {
                key == KeyCode::KeyR
            }
            fn menu(&self) -> Option<MenuInfo> {
                Some(MenuInfo { title: "Shop", action: action::CATALOGUE, icon: Tool::Modules, dock: Dock::Bottom, accent: GOLD, handle: true })
            }
            fn menu_page(&self, _: &Engine, p: &mut MenuPanel<'_, '_>) {
                p.button([0, 0, 80, 20], 7, "Buy", false);
                p.hotspot([0, 30, 40, 40], 8);
                p.swatch(4, 34, 16, ids::BRICK);
            }
            fn menu_button(&mut self, e: &mut Engine, id: u32) {
                self.bought.push(id);
                if id == 8 {
                    e.equip_tool(Tool::Bridge);
                    e.resume_menu();
                }
            }
        }
        let shop = |e: &mut Engine| e.build_tool_mut::<Shop>().map(|s| (s.bought.clone(), s.turned)).unwrap();
        let mut e = scene();
        e.input.captured = true;
        e.set_build_tool(Shop::default());
        e.enable_sculpting();
        e.offer_tools(&[Tool::Modules, Tool::Axe, Tool::Sculpt], &[Tool::Bridge, Tool::Level]);
        assert_eq!(e.tool(), Tool::Sculpt, "a tool on offer stays in hand");
        assert!(e.offers(Tool::Level) && !e.offers(Tool::Earth) && !e.offers(Tool::Garden));
        // the numbers pick from the row, the next-tool key cycles it
        e.action(&mut (), action::MATERIALS[2], true);
        assert_eq!(e.tool(), Tool::Sculpt);
        for t in [Tool::Modules, Tool::Axe, Tool::Sculpt] {
            e.action(&mut (), action::NEXT_TOOL, true);
            assert_eq!(e.tool(), t);
        }
        // R belongs to the build tool in hand, and only there
        e.action(&mut (), action::MATERIALS[0], true);
        e.key(&mut (), KeyCode::KeyR, true);
        e.key(&mut (), KeyCode::KeyR, false);
        assert_eq!(shop(&mut e).1, 1);
        assert_eq!(e.tool(), Tool::Modules, "R did not swap tools");
        // B opens the catalogue; its buttons go to the tool, not the game
        e.action(&mut (), action::MATERIALS[1], true);
        assert!(e.menu_key(&mut (), KeyCode::KeyB, true));
        assert!(e.paused() && e.menu.page == Page::Build);
        assert_eq!(e.tool(), Tool::Modules, "the catalogue is the build tool's");
        click(&mut e, Action::Build(7));
        assert_eq!(shop(&mut e).0, [7]);
        assert!(e.paused());
        click(&mut e, Action::Build(8));
        assert_eq!(shop(&mut e).0, [7, 8]);
        assert!(!e.paused());
        // a tool a menu hands out has the slot after the belt's, until
        // another takes it
        assert_eq!(e.tool(), Tool::Bridge);
        assert_eq!(e.field.slots(), [Tool::Modules, Tool::Axe, Tool::Sculpt, Tool::Bridge].map(Some));
        e.action(&mut (), action::MATERIALS[1], true);
        e.action(&mut (), action::MATERIALS[3], true);
        assert_eq!(e.tool(), Tool::Bridge);
        e.equip_tool(Tool::Level);
        assert_eq!(e.field.slots().last(), Some(&Some(Tool::Level)));
        e.frame(&mut (), 0.0);
        assert!(e.menu.handles.iter().any(|m| m.title == "Shop"), "its key is beside the row");
        // the pack shows the offered tools only
        e.open_menu(Page::Tools);
        e.frame(&mut (), 0.0);
        let shown: Vec<Tool> = e.menu.hits.iter().filter_map(|h| if let Action::Equip(t) = h.0 { Some(t) } else { None }).collect();
        assert!(shown.contains(&Tool::Level) && !shown.contains(&Tool::Earth), "{shown:?}");
        // the row belongs to the game: a save from an older pack keeps it
        struct Keeper;
        impl Game for Keeper {
            fn save_player(&self) -> bool {
                true
            }
        }
        e.resume_menu();
        e.action(&mut (), action::MATERIALS[1], true);
        assert_eq!(e.tool(), Tool::Axe);
        let data = e.save(&Keeper);
        e.load(&mut Keeper, &data).unwrap();
        assert_eq!(e.field.pins[..4], [Some(Tool::Modules), Some(Tool::Axe), Some(Tool::Sculpt), None]);
        assert!(e.offers(Tool::Level) && !e.offers(Tool::Earth));
        assert_eq!(e.tool(), Tool::Axe, "the tool in hand comes back");
    }

    #[test]
    fn menus_of_a_game_have_keys_of_their_own_and_stay_out_of_the_pause_menu() {
        struct Journal(u32);
        impl Game for Journal {
            fn start(&mut self, e: &mut Engine) {
                let keys = [KeyCode::KeyJ, KeyCode::F7].map(|k| Some(Binding::Key(k)));
                e.bindings.add_keys("journal", "Journal", keys, Some(PadButton::RightStick));
            }
            fn menus(&self) -> Vec<MenuInfo> {
                let menu = |title, action, dock| MenuInfo { title, action, icon: Tool::Beacon, dock, accent: MINT, handle: true };
                vec![menu("Journal", "journal", Dock::Centre), menu("Satchel", action::INVENTORY, Dock::Right)]
            }
            fn menu_page(&self, menu: &str, _: &Engine, c: &mut MenuPanel<'_, '_>) {
                match menu {
                    "journal" => c.button([8, 10, 90, 22], 42, "Track", false),
                    _ => _ = c.tool_spot([0, 0, 40, 40], Tool::Hook),
                }
            }
            fn menu_button(&mut self, _: &mut Engine, id: u32) {
                self.0 = id;
            }
        }
        let mut e = scene();
        let mut g = Journal(0);
        g.start(&mut e);
        // the pause menu leads to its own pages and nowhere else
        e.input.captured = true;
        assert!(e.menu_key(&mut g, KeyCode::Escape, true));
        e.frame(&mut g, 0.0);
        for (a, _) in &e.menu.hits {
            assert!(matches!(a, Action::Resume | Action::Language(_) | Action::Page(Page::Saves | Page::Settings | Page::Controls | Page::Exit)));
        }
        // from one menu straight to another, and out with the same key
        assert!(e.menu_key(&mut g, KeyCode::Tab, true));
        assert_eq!(e.game_page(), Some(action::INVENTORY));
        e.frame(&mut g, 0.0);
        e.menu.focus = e.menu.hits.iter().position(|h| h.0 == Action::Equip(Tool::Hook));
        assert!(e.menu.focus.is_some());
        e.menu_key(&mut g, KeyCode::Digit3, true);
        assert_eq!(e.field.pins[2], Some(Tool::Hook), "pinned from the game's own menu");
        // (the engine's pages of tools give way to it)
        assert!(e.menu_key(&mut g, KeyCode::KeyG, true));
        assert!(!e.paused());
        // the pad: a button for each, which also closes it
        e.pad_button(&mut g, PadButton::RightStick, true);
        assert_eq!(e.game_page(), Some("journal"));
        e.pad_button(&mut g, PadButton::RightStick, true);
        assert!(!e.paused());
        assert!(e.menu_key(&mut g, KeyCode::F7, true));
        assert_eq!(e.game_page(), Some("journal"));
        e.frame(&mut g, 0.0);
        let (_, [x, y, w, h]) = *e.menu.hits.iter().find(|(a, _)| *a == Action::Game(42)).unwrap();
        e.menu_pointer(Some(Vec2::new(x + w / 2.0, y + h / 2.0)));
        e.menu_click(&mut g);
        assert_eq!(g.0, 42);
        assert!(e.menu_key(&mut g, KeyCode::KeyJ, true));
        assert!(!e.paused());
        assert!(!e.menu_key(&mut (), KeyCode::F7, true), "no such menu in this game");
    }

    #[test]
    fn quick_drawer_equips_and_pins_from_the_field() {
        let mut e = scene();
        e.enable_sculpting();
        e.resume_menu();
        assert!(e.menu_key(&mut (), KeyCode::KeyB, true));
        assert_eq!(e.menu.page, Page::Quick);
        e.frame(&mut (), 0.);
        assert_eq!(e.menu.hits.iter().filter(|h| matches!(h.0, Action::Equip(_))).count(), 21);
        e.menu.focus = e.menu.hits.iter().position(|h| h.0 == Action::Equip(Tool::Hook));
        assert!(e.menu_key(&mut (), KeyCode::Digit2, true));
        assert_eq!(e.field.pins[1], Some(Tool::Hook));
        click(&mut e, Action::Equip(Tool::Hook));
        assert!(!e.paused());
        assert_eq!(e.tool(), Tool::Hook);
    }

    #[test]
    fn belt_shortcuts_follow_the_pointer_or_focus_and_restore_the_block() {
        let mut e = scene();
        e.open_menu(Page::Tools);
        e.frame(&mut (), 0.0);
        let axe = e.menu.hits.iter().position(|h| h.0 == Action::Equip(Tool::Axe)).unwrap();
        let [x, y, w, h] = e.menu.hits[axe].1;
        e.menu_pointer(Some(Vec2::new(x + w * 0.5, y + h * 0.5)));
        assert!(e.menu_key(&mut (), KeyCode::Digit2, true));
        assert_eq!(e.field.pins[1], Some(Tool::Axe));
        assert!(e.paused());
        e.menu_pointer(None);
        e.menu.focus = Some(axe);
        e.menu_key(&mut (), KeyCode::Digit4, true);
        assert_eq!(e.field.pins[1], None);
        assert_eq!(e.field.pins[3], Some(Tool::Axe));
        e.menu_key(&mut (), KeyCode::Digit4, true);
        assert_eq!(e.field.pins[3], None);
        e.menu_key(&mut (), KeyCode::Digit4, true);
        e.resume_menu();
        e.action(&mut (), action::MATERIALS[3], true);
        assert_eq!(e.tool(), Tool::Axe);
        e.open_menu(Page::Inventory);
        e.menu_key(&mut (), KeyCode::Digit4, true);
        let block = e.controls.materials[12];
        click(&mut e, Action::Material(12));
        assert_eq!(e.field.pins[3], None);
        assert_eq!(e.controls.materials[3], block);
        assert_eq!(e.tool(), Tool::Build);
        e.action(&mut (), action::MATERIALS[3], true);
        assert_eq!(e.material_in_hand(), block);
    }

    #[test]
    fn menu_scrolling_stops_at_the_last_page_and_leaves_the_brush_alone() {
        let mut e = scene();
        e.controls.materials.resize(BAR_SLOTS * 5, ids::GRASS);
        e.open_menu(Page::Inventory);
        for (dy, page) in [(-0.5, 0), (-0.5, 1), (-2., 1), (1., 0)] {
            e.frame(&mut (), 0.0);
            e.menu_scroll(&mut (), dy);
            assert_eq!(e.menu.spread, page);
        }
        assert_eq!(e.input.wheel, 0.);
    }

    #[test]
    fn menu_language_takes_the_chosen_side_even_on_a_second_click() {
        let mut e = scene();
        for language in [Language::Turkish, Language::Turkish, Language::English] {
            click(&mut e, Action::Language(language));
            assert!(e.language() == language);
        }
    }

    #[test]
    fn inventory_and_tools_equip_without_sending_the_menu_click_to_the_world() {
        let mut e = scene();
        e.frame(&mut (), 0.0);
        e.menu_pointer(Some(Vec2::ZERO));
        e.menu_click(&mut ());
        assert!(e.paused());
        e.menu_key(&mut (), KeyCode::Tab, true);
        let cube = e.controls.cube_brush;
        click(&mut e, Action::Shape);
        assert_ne!(e.controls.cube_brush, cube);
        click(&mut e, Action::Material(3));
        assert!(!e.paused());
        assert_eq!(e.controls.selected, 3);
        assert!(e.history.is_empty());
        e.menu_key(&mut (), KeyCode::KeyG, true);
        click(&mut e, Action::Page(Page::Workshop));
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
        assert!(e.menu.page == Page::Settings);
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
        e.set_setting("ui.language", "en");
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

impl Engine {
    pub(crate) fn loading_page(&mut self, steps: &[(&str, LoadStep)], seconds: f32) {
        let lang = self.language();
        art::loading(&mut self.ui, steps, seconds, lang, self.brand);
    }
}

/// A step of the loading screen (see [`draw_loading`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadStep {
    Done,
    Now,
    Later,
}

/// A landscape with the current load step and overall progress.
pub fn draw_loading(ui: &mut Ui, steps: &[(&str, LoadStep)], seconds: f32) {
    branded_loading(ui, steps, seconds, None);
}
pub(crate) fn branded_loading(ui: &mut Ui, steps: &[(&str, LoadStep)], seconds: f32, brand: Option<&str>) {
    art::loading(ui, steps, seconds, Language::system(), brand);
}
