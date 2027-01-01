# Making a game

The `papinvox-app` crate gives a game a window, the fixed-step loop and built-in walking, flying, digging and building controls (each group can be switched off). A game implements the `Game` trait and gets the world, the camera and the player through `Engine`:

```rust
use papinvox_app::prelude::*;

struct Rain;

impl Game for Rain {
    // 60 times a second, before the simulation steps
    fn tick(&mut self, engine: &mut Engine) {
        if engine.sim.tick.is_multiple_of(60) {
            // a 30 cm block of sand, 4 m above the player: it falls and tumbles
            let m = Engine::cells_per_metre();
            let at = (engine.camera.pos + Vec3::Y * 4.0 * m).as_ivec3();
            let n = (0.3 * m) as i32;
            let cells: Vec<_> = (0..n * n * n).map(|i| (at + IVec3::new(i % n, i / n % n, i / (n * n)), ids::SAND)).collect();
            engine.spawn_body(&cells);
        }
    }
}

fn main() -> Result<(), String> {
    // generator parameters (or any `World` built in code)
    run(Config::default(), GenParams::default, Rain)
}
```

The window layer also gives every game:

- **On-screen text and panels.** `engine.ui` is cleared each frame; `Game::frame` draws text, rectangles and panels into it, in pixels from the top left. `engine.status = "..."` shows a message for a few seconds.
- **A pause screen.** Escape frees the mouse and pauses the simulation. It holds the way back into the world, the saves, the settings and the controls, with the bindings from `Game::help`, and nothing else: whatever is used while playing has a menu of its own (see [Menus of your own](#menus-of-your-own)).
- **Tools and materials.** Tab opens a drawer on the right with the tools and the material inventory. The world goes on beside it.
- **Saves.** `Engine::save` / `load` (or `save_to` / `load_from` a file) write and read the whole state at one tick, together with the game's own data (`Game::save_data` / `load_data`). F5 and F9 do this for the player (`Controls::quick_save`). Named slots live in `Config::saves_dir`: `Engine::save_slot`, `load_slot`, `list_slots` (newest first, with tick, play time and size) and `delete_slot`, and the Saves page of the menu offers the same. A slot keeps its previous save as `<name>.vxs.bak` and loads from it when the file is damaged (`Loaded::from_backup`). `Engine::saves.autosave_minutes` (5 by default, 0 for never) saves every few minutes of unpaused play into `autosave-1` and `autosave-2` in turn. A world generated from `GenParams` stores only what changed; a world built in code is stored whole.
- **Time of day and weather.** `engine.day = Some(DayNight::at(17.5).lasting(1440.0))` moves the sun on its own (a day in 24 minutes here); `engine.settings` sets the clouds, the wind, the rain and the light of glowing blocks. A material registered with `MaterialDef::new(..).glowing([r, g, b])` gives off light; add `.burning(0.3)` for a flame 30 cm tall on it, or make it `.glass([r, g, b], frost)` or `.polished(roughness, metal)`.
- **Key bindings and settings.** Built-in controls are actions (`papinvox_app::bindings::action`) bound to up to two keys or mouse buttons and one gamepad button; `engine.bindings.add("jetpack", "Jetpack", Some(Binding::Key(KeyCode::KeyG)), Some(PadButton::RightStick))` adds a game's own, and `Game::action(engine, "jetpack", pressed)` hears it from whatever the player bound it to. The player rebinds on the Controls page. `Config::settings` (`saves/settings.txt` by default) keeps the bindings and the menu's settings between runs; `Engine::setting` / `set_setting` store a game's own values there.
- **Sound.** Digging, building, footsteps (soft on grass, hard on stone), jumps, landings, pieces hitting the ground, splashes, swimming strokes and throws make sounds, synthesised while the game runs and placed by distance and direction. Still water laps, flowing water babbles and rain patters for as long as they are nearby (`Engine::ambience`); water is bright and bubbly rather than a low rumble. `Engine::play(Sound::.., at, volume)` plays them, or a tone, from game code; `Controls::sounds` turns the built-in ones off. `Engine::load_sound(path)` reads an `.ogg` (Vorbis) or `.wav` file once and `Engine::play_clip(id, at, volume, speed)` plays it, placed like the built-in sounds; `Engine::play_music(path, fade_s, looped)` streams a track with a fade-in and `stop_music(fade_s)` fades it out. Under water, in enclosed spaces and behind terrain every placed sound is muffled, echoes or dulls on its own (`Engine::sound.acoustics`).
- **Display resolution.** The default traces at the full output size in windowed and fullscreen play. Display settings offer fixed native, 75% and 50% scales. Auto adjusts the trace scale to target 60 FPS and ignores CPU-bound frames. Games can opt in with `Config::auto_scale`. The menu, reticle and equipment HUD always draw at output resolution.
- **Gamepads.** The left stick walks, the right stick looks, the triggers dig and build, A jumps and Start pauses. Pad buttons fire the actions bound to them and arrive as the keys and mouse buttons those actions are bound to, so game code needs nothing extra (the bindings are in `papinvox_app::bindings`; the Controls page rebinds them).

On Windows, copy `app.manifest` and `build.rs` from `crates/papinvox-demo` into the game: they select the segment heap, which gives memory back as the land round the player changes.

Any `World` can take the place of the generated valley: `World::with_chunks` and `World::fill_box` build one in code, and MagicaVoxel models can be imported. A game can also bring its own terrain: a `Generator` makes each chunk from the seed and the chunk's coordinates (`chunk_from_fn` builds one from a function of the cell, with a shortcut for whole bricks of air or rock), `register_generator` gives it a scene, and the engine generates the chunks on all cores; its saves store only what changed, and a save made with another version of the generator is refused. A game can add its own materials at start-up with `register(MaterialDef { .. })` (density, friction, foliage, hardness against blasts, burn time) and give them a look in `Config::extra_looks`; saves record the registered keys. `Offscreen` runs the same frame loop into a texture, for screenshots and benchmarks. The demo itself is a game on `papinvox-app`. `Engine` holds no window or GPU objects, so game logic can be stepped and tested headless. The examples show the rest:

```sh
cargo run --release -p papinvox-app --example hello_valley   # the valley with the built-in controls
cargo run --release -p papinvox-app --example sandbox        # a world built in code; B drops a crate, T grows a column
cargo run --release -p papinvox-app --example headless       # game logic without a window
cargo run --release -p papinvox-app --example glow_hunt      # a small complete game: find the crystals before time runs out
cargo run --release -p papinvox-app --example caves          # a game's own generator: hills over winding caves with glowing ore
cargo run --release -p papinvox-app --example glass_hall     # torches, stained glass and a polished floor
```

## Starting, measuring and the rest of a program

`args::Args` reads a command line (`has`, `value`, `parse`, with an
error that names the flag) and `args::refuse` ends the program with it.
`run_loading(config, make)` opens the window at once and makes the world
behind the loading screen, and the shaders beside it. Register materials
in `Game::register`, which is called first: the shaders are compiled for
the materials there are. `Engine::open(params)` takes a landscape from
the land cache or generates it; `Engine::with_chunks` holds a world
built in code. `Config::keep_scale` holds the display scale the command
line asked for against the one in the settings file.

`measure::benchmark` plays the stretches of `papinvox-demo --bench` in a
game's own world, and `Offscreen::measure` times any stretch of play.
`diagnostics::InfoPanel` draws the frame and tick times over a game, and
`Engine::development_key` gives it the demo's debugging keys.
`weather::Weather` brings snow and thaw. `Controls::time_pace` is how fast
time goes: 0.25 is slow motion, for the player as for the water.

## Menus of your own

A game can have several menus, each with a key, a place and a colour of its
own. Return them from `Game::menus` as `MenuInfo`s:

```rust
fn menus(&self) -> Vec<MenuInfo> {
    vec![MenuInfo {
        title: "Map",
        action: "map", // added with `engine.bindings.add("map", "Map", ..)`
        icon: Tool::Look,
        dock: Dock::Centre,
        accent: [0.5, 0.8, 1.0, 1.0],
        handle: true, // show its key beside the tool row
    }]
}
```

`Dock::Centre` is a page in the middle, `Dock::Bottom` a workbench along the
lower edge and `Dock::Right` a drawer down the right side. The action opens
and closes the menu and is what it is known by. One that has the name of a
built-in action takes the place of that menu (`action::INVENTORY` is the tools
drawer). `Bindings::add_keys` gives an action two keys from the start.

Draw in `Game::menu_page`, in logical pixels; `MenuPanel::room` tells how many
there are. `folder`, `button`, `slot`, `swatch`, `sprite`, `cap` and `keys`
draw the parts that the engine's own menus are made of, in the colour of the
menu. Buttons dispatch their numeric IDs to `Game::menu_button` for mouse,
keyboard and pad activation. Use `Game::menu_input` for text entry. Cache
expensive work in `Game::frame` while `Engine::game_page` names the menu, and
open one from code with `Engine::open_game_page`.

Games launched through `run_loading` can return a one-shot `WorldBuilder`
from `Game::take_world`. Confirm any loss of unsaved changes first.
The runtime keeps the existing window and graphics device, drops the
old world and builds the replacement on the loading thread at the current
resolution. Use `Engine::equip_stamp` to equip a prefab.

## Custom construction

Implement `BuildTool` in your own crate and register it with
`Engine::set_build_tool` when creating each world. Use `Tool::Modules`
to equip it. The demo uses a simple brush when no tool is registered.

Handle `BuildEvent::Preview` by putting what is to be built into
`engine.ui.blueprint`: `block` for a box, `model` for a prefab, each with
a `Tint` for what is placed, cut or removed. `Engine::pick_unblocked` gives
the cell aimed at, `Engine::pick_liquid` stops at water too.
Use `Engine::site_brick` to distinguish air from unloaded terrain.
Submit changes through `Engine::stamp` or `Engine::edit` on apply, and
take a stamp back with `Engine::unstamp`.
Use `Engine::group_since` for a single undo step across multiple edits.
Clear cached world references on `BuildEvent::Reset`. Store persistent
tool data in your game's save payload.

A tool can bring its own catalogue: return a `MenuInfo` from
`BuildTool::menu` and draw tiles with `MenuPanel::hotspot`,
`swatch` and `sprite` in `BuildTool::menu_page`; clicks arrive in
`BuildTool::menu_button`. The action `action::CATALOGUE` (B unless the
player chose another key) or `Engine::open_build_menu` opens it. It is for
what the tool builds: other tools have their place in the drawer.
`Engine::offer_tools(row, more)` limits the player to a row of up to nine
tools on the number keys and to `more`, which are handed out by the game's
menus (`Engine::offers`). The choice outlives loading a save. While the build tool is in hand, keys it captures (such as R) go to
it before any binding.

## Cloth

`Engine::hang_cloth(Hanging { .. })` hangs up a curtain on rings, a flag at a
pole, washing on a line or an awning by its corners (`cloth::Hung`), plain,
striped, checked or bordered in two colours (`cloth::Weave`). `corner`, `along`
and `down` say where its edges go, `full` how much wider it is than the room it
hangs in, `weight` what it weighs in kg/m². It sways in `Sim::nature`'s wind
and a light breeze of its own, gives way to the player and to bodies, and lets
go where what it is tied to is taken away. `Engine::pick_cloth` finds the one
under the crosshair and `cut_cloth` cuts a hole as wide as the brush into it, or
a slash; `Command::Cut(Cut { .. })` takes any other shape out, and blasts go
through it by themselves. What is cut off all round comes down as a cloth with an
id of its own. All of these are commands like an edit: they are replayed and
saved, and hanging one up is undone too.

## Disasters

`Command::Strain { on: true }` makes what is built carry its loads; set it
once, before or after building. `Command::Nature(event)` sets something off
(`nature::Event`), and `Event::Calm` ends all of it. Both are commands like an
edit, so they are in replays and saves. `Sim::nature` answers what a game may
want to show: `air` (the wind at a place), `rain`, `shake`, `vortices`,
`snowfall`. `Sim::strain` has `standing` (each structure with its mass, period
and highest load) and `strained` (the face nearest to its limit), and
`Engine::show_loads` draws them. Register a material of your own with
`MaterialDef::standing` if none of the strengths that follow from its density
and the way it breaks fits it. The engine brings the sky, the rain, the
sounds, the sway of the view and the push of the wind on the player.

## Gathering and spending

`Sim::taken` lists, after every step, what the commands of that step took
out of the world (positive) and put into it (negative), in cells by
material: digging, building, taking down, undo and redo, and the trunk of
a felled tree when it comes loose. Leaves, water and air are not counted.
`Engine::take_harvest` hands a game the sum since it last asked, so a
stock of materials only has to add it up every tick; building and taking
down then balance by themselves.

`Engine::set_supply` gives the built-in tools a check (`Supply`) to ask
before they put material into the world: raising ground with the chisel,
a bridge, a lantern, a crystal, a planted tree, a skiff. It answers with
the cells it needs by material and refuses with the message to show. A
build tool asks the same check with `Engine::can_supply`.
`Engine::set_tally` shows a game's counters at the bottom right (`Tally`:
a material cube, a value, coral when short); a change of a value slides
out beside it for a moment.

## Needs, sleep and growing things

`Engine::set_gauge` shows one need (`Gauge`: a material icon, how full,
its colour, and whether it is short, edged in coral) above the counters.
`Engine::set_edge_tint` creeps a colour in from the corners of the view
(alpha: how far), drawn by the renderer so it follows the light of the
scene; `Engine::set_veil` covers the whole view, for a fade through sleep
or a faint. The game decides what the need is and how it changes.
`Engine::set_gauges` shows several, one row each from the top down
(warmth, stamina, what was eaten).

What the player's body does is the game's to charge for:
`Engine::take_effort` hands it the strokes of the working tools (the axe,
Sculpt, the land tools: `Tool::works`), the jumps and the seconds of
running since it last asked (`Effort`). `Controls::run_factor` (1.6) and
`Controls::work_pace` (1) are how the game makes a tired player feel
tired: 1 takes running away, 2 works half as fast, and clicking faster
does not get round it. `Controls::swim_speed` (2.4 m/s) is the pace in
water, the same with Shift held. `Game::reach` hears Pick up aimed at a cell before
the engine tries to lift it, so a game can let the player take a berry or
a herb its own way: `Engine::take_object` takes a whole object (a
mushroom), `Engine::swap_cells` changes the cells of one material (the
berries of a bush into leaves), neither of them an undo step.
`Engine::launch` throws a body of loose cells (a stone from a sling) and
`Engine::remove_body` takes one out of the world again.

With `Engine::set_sapling_size` the grove tool plants young trees of that
size, and `Engine::take_plantings` reports each (`Planting`: where, which
kind, which size and turn). The game decides when they grow: `Engine::grow`
replaces a young tree with a larger one, `Engine::grow_tree` with a full
tree of its kind that rises from the roots over a few ticks, round what
was built beside it. Both are commands of the simulation, so they replay
with a save; `Engine::trees_growing` tells whether any is still rising.
The setting outlives loading a save.

Use `Game::brand` for the short menu title and
`Engine::set_turkish_translations` for game-specific captions.

[ARCHITECTURE.md](ARCHITECTURE.md) explains the engine internals.
[ROADMAP.md](ROADMAP.md) lists planned work.
