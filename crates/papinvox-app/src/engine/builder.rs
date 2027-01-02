//! Per-world construction tools. Games own the designs and input policy.
use super::*;
use papinvox_core::cast::Cast;
use papinvox_core::world::Brick;
use std::any::Any;
use std::sync::LazyLock;

/// Input and lifecycle events for the Build slot. True selects the primary
/// button in Apply and the larger brush in Resize. Slots start at zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildEvent {
    Apply(bool),
    EndStroke,
    Pick,
    Scroll(i32),
    Resize(bool),
    Slot(usize),
    Key(KeyCode),
    Preview,
    Deselect,
    /// An edit is about to be taken back or the world to be saved: whatever
    /// the tool still has in hand is to be sent off now.
    Settle,
    /// The player takes the last step back, or brings it back, while the tool
    /// is [`busy`](BuildTool::busy): it calls [`Engine::undo_last`] or
    /// [`Engine::redo_last`] behind what it has in hand.
    Undo,
    Redo,
    /// The world was replaced. Drop cached references to the old command log.
    Reset,
}

/// A game-defined construction tool. Use Engine::stamp or Engine::edit for
/// persistent changes. Preview should only update transient state and UI.
pub trait BuildTool: Any + Send {
    fn event(&mut self, engine: &mut Engine, event: BuildEvent);
    fn guide(&self, _engine: &Engine) -> [&'static str; 4] {
        Tool::Modules.guide()
    }
    fn captures(&self, _key: KeyCode) -> bool {
        false
    }
    fn repeat(&self, _engine: &Engine, _primary: bool) -> bool {
        false
    }
    /// Does the tool still draw something up that it was asked for? Then
    /// [`BuildEvent::Settle`] has everybody wait for that, and undo comes to
    /// the tool ([`BuildEvent::Undo`]) so that nobody has to.
    fn busy(&self) -> bool {
        false
    }
    fn hud(&self, _engine: &Engine, _canvas: &mut BuildCanvas, _width: i32, _height: i32, _hint: bool) {}
    /// The tool's own menu, its catalogue, if it has one
    /// ([`action::CATALOGUE`] otherwise opens the tools drawer).
    fn menu(&self) -> Option<MenuInfo> {
        None
    }
    /// Draw the catalogue page; its buttons come back to [`BuildTool::menu_button`].
    fn menu_page(&self, _engine: &Engine, _panel: &mut MenuPanel<'_, '_>) {}
    /// A button of the catalogue page was activated.
    fn menu_button(&mut self, _engine: &mut Engine, _id: u32) {}
}

/// The default tool uses the same brush and collision checks as the editor.
pub(super) struct Brush;
impl BuildTool for Brush {
    fn event(&mut self, e: &mut Engine, event: BuildEvent) {
        let n = e.controls.materials.len();
        match event {
            BuildEvent::Apply(primary) => e.use_tool(primary),
            BuildEvent::Slot(i) if i < n => e.controls.selected = i,
            BuildEvent::Scroll(step) if n > 0 => e.controls.selected = (e.controls.selected as i32 - step).rem_euclid(n as i32) as usize,
            BuildEvent::Resize(larger) => e.controls.brush = (e.controls.brush + if larger { 1 } else { -1 }).clamp(0, e.controls.max_brush.max(0)),
            BuildEvent::Pick => {
                e.pick_material();
            }
            BuildEvent::Preview => {
                if let Some(h) = e.pick_unblocked() {
                    let r = IVec3::splat(e.controls.brush.max(0));
                    let p = h.cell + h.normal * (r.x + 1);
                    e.outline_box(p - r, p + r + IVec3::ONE, [0.28, 1., 0.82, 0.92]);
                }
            }
            _ => {}
        }
    }
    fn repeat(&self, _: &Engine, _: bool) -> bool {
        true
    }
    fn hud(&self, e: &Engine, c: &mut BuildCanvas, w: i32, h: i32, _: bool) {
        if let Some(&id) = e.controls.materials.get(e.controls.selected) {
            c.note(w / 2, h - 46, &menu::material_name(id), [1.; 4]);
        }
        c.ribbon(w / 2, h - 22, &[(e.key_label(action::DIG), "Dig"), (e.key_label(action::BUILD), "Place")]);
    }
}

/// The land to be read on another thread while the game goes on: what the
/// simulation holds, as it is once the works under way are done
/// ([`papinvox_core::sim::Coming`]), and round that the far land drawn in
/// fine cells.
pub struct Land {
    world: LazyLock<World, Box<dyn FnOnce() -> World + Send>>,
    near: Option<World>,
}

/// A world that is all there is.
impl From<World> for Land {
    fn from(world: World) -> Self {
        Self { world: LazyLock::new(Box::new(move || world)), near: None }
    }
}

impl Land {
    /// The brick at brick coordinates `k`; None where nothing is loaded.
    pub fn brick(&self, k: IVec3) -> Option<&Brick> {
        let there = self.world.brick(k).or_else(|| self.near.as_ref()?.brick(k));
        there.or_else(|| self.sky(k.div_euclid(IVec3::splat(BRICKS_PER_AXIS))).then_some(&Brick::Empty))
    }

    /// Whether all of a chunk is air, its bricks [`Brick::Empty`]: a whole
    /// step for who looks for the ground from above.
    pub fn clear(&self, chunk: IVec3) -> bool {
        let there = self.world.chunk(chunk).or_else(|| self.near.as_ref()?.chunk(chunk));
        there.map_or_else(|| self.sky(chunk), |c| c.is_air())
    }

    /// Whether a chunk that is not loaded is sky: over what is loaded in its
    /// column there is nothing else, however high it is.
    fn sky(&self, chunk: IVec3) -> bool {
        self.world.loaded_under(chunk) || self.near.as_ref().is_some_and(|near| near.loaded_under(chunk))
    }

    /// The material of a cell, air where nothing is loaded.
    pub fn material(&self, p: IVec3) -> MaterialId {
        let size = IVec3::splat(BRICK);
        self.brick(p.div_euclid(size)).map_or(AIR, |b| b.get(papinvox_core::world::cell_index_in_brick(p)))
    }

    /// The simulation's part of it, for the checks that take a world.
    pub fn world(&self) -> &World {
        &self.world
    }
}

impl Engine {
    /// The land for work on another thread. Cheap: nothing is copied until
    /// it is changed, and what is still to come of works under way is done
    /// by who reads it first.
    pub fn land(&self) -> Land {
        let (mut world, coming) = (self.sim.world.snapshot(), self.sim.coming());
        let done = move || {
            coming.finish(&mut world);
            world
        };
        Land { world: LazyLock::new(Box::new(done)), near: self.near().map(|n| n.world.snapshot()) }
    }

    /// Put up a cast on the next tick (see [`Command::Raise`]). Recorded in
    /// [`Engine::history`] like an edit; returns the op id.
    pub fn raise(&mut self, cast: Arc<Cast>) -> u64 {
        let op_id = self.next_op();
        self.sim.submit(Command::Raise { op_id, cast });
        self.history.push(op_id);
        op_id
    }

    /// Take away what [`Engine::raise`] put there and is still there, on the
    /// next tick. Recorded like an edit; returns the op id.
    pub fn raze(&mut self, cast: Arc<Cast>) -> u64 {
        let op_id = self.next_op();
        self.sim.submit(Command::Raze { op_id, cast });
        self.history.push(op_id);
        op_id
    }

    /// Install a tool for this engine only. Loading a checkpoint sends Reset.
    pub fn set_build_tool(&mut self, tool: impl BuildTool) {
        self.builder = Some(Box::new(tool));
    }
    /// The registered tool, outside its event callback.
    pub fn build_tool<T: BuildTool>(&self) -> Option<&T> {
        (self.builder.as_deref()? as &dyn Any).downcast_ref()
    }
    /// Access a registered tool outside its event callback.
    pub fn build_tool_mut<T: BuildTool>(&mut self) -> Option<&mut T> {
        (self.builder.as_deref_mut()? as &mut dyn Any).downcast_mut()
    }
    /// Dispatch once. Nested events are ignored during a callback.
    pub fn build_event(&mut self, event: BuildEvent) {
        if let Some(mut tool) = self.builder.take() {
            tool.event(self, event);
            self.builder.get_or_insert(tool);
        }
    }
    pub(crate) fn builder_busy(&self) -> bool {
        self.builder.as_ref().is_some_and(|b| b.busy())
    }
    /// The player's undo, or `redo`: at once, or behind what the tool still
    /// draws up.
    pub(super) fn take_back(&mut self, redo: bool) {
        match (self.builder_busy(), redo) {
            (true, false) => self.build_event(BuildEvent::Undo),
            (true, true) => self.build_event(BuildEvent::Redo),
            (false, false) => _ = self.undo_last(),
            (false, true) => _ = self.redo_last(),
        }
    }
    /// Open the build tool's catalogue page (see [`BuildTool::menu`]).
    /// Returns false when the tool has none.
    pub fn open_build_menu(&mut self) -> bool {
        if self.builder.as_ref().and_then(|b| b.menu()).is_none() {
            return false;
        }
        self.open_menu(menu::Page::Build);
        true
    }
    pub fn pulse_brush(&mut self, dig: bool) {
        self.brush_pulse = Some((self.clock(), dig));
    }
    /// A fine brick at brick coordinates. Unknown terrain is distinct from air.
    pub fn site_brick(&self, k: IVec3) -> Option<&papinvox_core::world::Brick> {
        self.sim.world.brick(k).or_else(|| self.near()?.world.brick(k)).or_else(|| {
            let chunk = k.div_euclid(IVec3::splat(BRICKS_PER_AXIS));
            self.sim.stream.as_ref()?.above_loaded(chunk).then_some(&papinvox_core::world::Brick::Empty)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Probe(Vec<BuildEvent>);
    impl BuildTool for Probe {
        fn event(&mut self, e: &mut Engine, event: BuildEvent) {
            self.0.push(event);
            if event == BuildEvent::Apply(true) {
                e.edit(EditShape::Cell(IVec3::ONE), ids::STONE);
            }
        }
        fn captures(&self, key: KeyCode) -> bool {
            key == KeyCode::KeyV
        }
    }

    /// A tool that puts up a tower of blocks once it is asked to go on.
    #[derive(Default)]
    struct Tower(bool);
    impl BuildTool for Tower {
        fn event(&mut self, e: &mut Engine, event: BuildEvent) {
            match event {
                BuildEvent::Apply(true) => self.0 = true,
                BuildEvent::Settle if std::mem::take(&mut self.0) => {
                    let mut stock = papinvox_core::cast::Stock::EMPTY;
                    stock.cells.fill(ids::STONE);
                    let mark = e.history.len();
                    let part = |y: i32| Command::Raise { op_id: e.next_op(), cast: Arc::new(Cast::of(block(y).map(|b| (b, stock.clone())))) };
                    let work: Vec<_> = (0..6).map(part).collect();
                    e.history.extend(work.iter().filter_map(Command::op_id));
                    e.group_since(mark);
                    e.sim.submit_work(work);
                }
                _ => {}
            }
        }
    }

    /// The bricks of block `y` of the tower: as many as go up in a tick.
    fn block(y: i32) -> impl Iterator<Item = IVec3> {
        let wide = 12;
        let high = (papinvox_core::sim::WORK_SHARE as i32 - 1) / (wide * wide) + 1;
        (0..high).flat_map(move |k| (0..wide * wide).map(move |i| IVec3::new(2 + i % wide, y * high + k, 2 + i / wide)))
    }

    #[test]
    fn what_goes_up_over_several_ticks_is_one_edit_to_take_back_and_to_save() {
        let chunks = IVec3::new(4, 32, 4);
        let mut e = Engine::new(World::with_chunks(chunks)).unwrap();
        e.set_build_tool(Tower::default());
        let high = |e: &Engine| (0..6).filter(|&y| e.sim.world.material(block(y).next().unwrap() * BRICK) == ids::STONE).count();
        e.build_event(BuildEvent::Apply(true));
        e.build_event(BuildEvent::Settle);
        for _ in 0..2 {
            e.step(&mut ());
        }
        assert_eq!((high(&e), e.history.len()), (2, 1), "part of it");
        // who reads the land elsewhere has it as it will be
        let land = e.land();
        let data = e.save(&());
        let mut copy = Engine::new(World::with_chunks(chunks)).unwrap();
        copy.load(&mut (), &data).unwrap();
        let done = |e: &mut Engine| {
            while e.sim.at_work() {
                e.step(&mut ());
            }
            high(e)
        };
        assert_eq!(done(&mut copy), 6, "a save has all of it");
        // taken back while it goes up, and brought back meanwhile
        assert!(e.undo_last() && e.redo_last() && e.undo_last());
        assert_eq!(done(&mut e), 0);
        assert!(e.redo_last());
        assert_eq!(done(&mut e), 6);
        let top = block(5).last().unwrap();
        assert_eq!((land.material(top * BRICK), land.material((top + IVec3::Y) * BRICK)), (ids::STONE, AIR));
        assert!(land.brick(IVec3::splat(900)).is_none());
        assert_eq!(land.brick(IVec3::new(4, 900, 4)), Some(&Brick::Empty), "the sky over it");
        let clear = [IVec3::new(1, 225, 1), IVec3::splat(225), top.div_euclid(IVec3::splat(4))].map(|c| land.clear(c));
        assert_eq!(clear, [true, false, false], "only what is known to be air");
        // and as an edit by itself
        let op = Cast::of([(IVec3::ONE, papinvox_core::cast::Stock { cells: [ids::BRICK; 512], cut: [0; 8] })]);
        let op = Arc::new(op);
        e.raise(op.clone());
        e.step(&mut ());
        assert_eq!(e.sim.world.material(IVec3::splat(9)), ids::BRICK);
        e.raze(op);
        e.step(&mut ());
        assert_eq!(e.sim.world.material(IVec3::splat(9)), AIR);
        assert!(e.undo_last());
        e.step(&mut ());
        assert_eq!(e.sim.world.material(IVec3::splat(9)), ids::BRICK);
    }

    /// What undo keeps has room for so many towers. Those of longer ago
    /// stay, whole.
    #[test]
    fn undo_takes_a_work_back_whole_or_not_at_all() {
        let mut e = Engine::new(World::with_chunks(IVec3::new(4, 32, 4))).unwrap();
        e.set_build_tool(Tower::default());
        let done = |e: &mut Engine| {
            while e.sim.at_work() {
                e.step(&mut ());
            }
            (0..6).filter(|&y| e.sim.world.material(block(y).next().unwrap() * BRICK) == ids::STONE).count()
        };
        let clear = |e: &mut Engine| {
            let (mark, stock) = (e.history.len(), papinvox_core::cast::Stock { cut: [u64::MAX; 8], ..papinvox_core::cast::Stock::EMPTY });
            (0..6).for_each(|y| _ = e.raise(Arc::new(Cast::of(block(y).map(|b| (b, stock.clone()))))));
            e.group_since(mark);
            e.step(&mut ());
            done(e)
        };
        let build = |e: &mut Engine| {
            e.build_event(BuildEvent::Apply(true));
            e.build_event(BuildEvent::Settle);
            done(e)
        };
        assert_eq!(build(&mut e), 6);
        // room for two and a half
        let one = e.sim.undo_bytes();
        e.sim.set_undo_room(one * 5 / 2);
        assert_eq!((clear(&mut e), build(&mut e), e.history.len()), (0, 6, 3));
        assert!(e.sim.undo_bytes() <= one * 5 / 2);
        assert!(e.undo_last() && e.undo_last());
        assert_eq!(done(&mut e), 6);
        assert!(!e.undo_last(), "the first one is too long ago");
        assert_eq!((done(&mut e), e.history.len()), (6, 0));
        assert!(e.redo_last() && e.redo_last());
        assert_eq!(done(&mut e), 6);
        assert!(e.undo_last());
        assert_eq!(done(&mut e), 0);
    }

    #[test]
    fn tools_are_per_world_and_survive_checkpoint_replacement() {
        let mut e = Engine::new(World::with_chunks(IVec3::splat(2))).unwrap();
        e.set_build_tool(Probe::default());
        e.input.captured = true;
        assert!(e.equip_tool(Tool::Modules));
        e.key(&mut (), KeyCode::KeyV, true);
        e.mouse(&mut (), MouseButton::Left, true);
        e.mouse(&mut (), MouseButton::Left, false);
        e.step(&mut ());
        assert_eq!(e.sim.world.material(IVec3::ONE), ids::STONE);
        let data = e.save(&());
        e.load(&mut (), &data).unwrap();
        let events = &e.build_tool_mut::<Probe>().unwrap().0;
        assert!(events.contains(&BuildEvent::Key(KeyCode::KeyV)));
        assert_eq!(events.last(), Some(&BuildEvent::Reset));
        let mut other = Engine::new(World::with_chunks(IVec3::splat(2))).unwrap();
        assert!(other.build_tool_mut::<Probe>().is_none());
        assert!(other.equip_tool(Tool::Modules));
        other.build_event(BuildEvent::Slot(1));
        assert_eq!(other.controls.selected, 1);
    }
}
