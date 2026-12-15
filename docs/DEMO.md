# The demo

The demo opens on foot in Silver Vale. Follow the stream through rolling
meadows, find a clearing for a house or head east to the snow belt.
Wildwood and its rock towers are available in the Atlas. Chop through a trunk
above its roots to fell a tree. Its branches take the impact
while the leaves give way.

## Requirements

- Rust 1.92. `rust-toolchain.toml` pins this version, and rustup installs it on the first build.
- A GPU that supports Vulkan, DirectX 12 or Metal.
- On Linux, the ALSA and udev headers for sound and gamepads (`libasound2-dev libudev-dev` on Debian and Ubuntu, `alsa-lib-devel systemd-devel` on Fedora). Without them, build `papinvox-app` with `--no-default-features` (no sound, no gamepads).

## Running it

```sh
cargo run --release -p papinvox-demo
```

Choose **Play**. Use EN/TR on the home screen to change the language.
**Esc** pauses or resumes. **G** opens the pack. The Field and Workshop
tabs show each tool's actions. Point at a tool or focus it with the arrow
keys and press **1–9** to pin it. Repeat to unpin it. The clipboard stamp
is temporary. **Tab** opens Objects. Each object has its own form and
placement rules. Click once on clear ground to set down a glowstone.
**R** switches between your last two tools. **F1** shows coordinates and hints.

### Sculpting

Start with **Sculpt** or press the middle mouse button. Hold left to
cut a tunnel, which turns with your view. Hold right to pull on the
connected surface of the ground or a cliff. Once a ledge stands clear of
the wall, its free end follows the crosshair in a rounded curve: rest on
it and it comes towards you, look to the side and it bends, look at the
ground below and it arches down and joins it. A ring marks the free end.
Press again on the end to go on from there. The new surface takes its
material from the ground.
Shift + right steers straight down, or grows the underside of a lip.
Scroll for a wider or narrower stroke.
The soft clay sound follows each stroke. The surface moves without
a burst of dust or loose chips.
For volume-preserving work, switch to Earthshift.

Press **B** to open the side drawer. Click a tool to equip it, or
hover and press 1–9 to pin it to the strip on the right. Press the
same number again to unpin it. B or Escape closes the drawer.

The starting belt holds Sculpt, Earthshift, Wood axe, Glowstone, Water
jet, Sapling, Footbridge, Skiff and Lantern in that order.

### Building a house

Press **Shift+B** to equip Build or return to your previous tool. You can
also choose Build in the drawer. The belt now shows the parts. Scroll to
change parts or use the shortcuts below. The numbers follow your key bindings.

| Key | Part | Placement |
| --- | --- | --- |
| 1 | Floor | A 2 m square. The first tile finds the high ground under it and sets the level. Hold left and aim along that plane to lay more tiles in one undo step. |
| 2, 3, 4 | Wall, doorway, window | Aim near any of the four edges. Neighbouring walls can share a post. A doorway has a 1 m by 2.1 m opening. |
| 5 | Stairs | The top meets the next floor 2.6 m up. Leave 40 cm clear in front of the tile for the bottom treads. |
| 6, 7 | Roof, gable | Aim at a wall from the ground. Use two opposing slopes for a 4 m span. Shift + right click mirrors a gable. |
| 8, 9 | Railing, post | Aim at a tile edge or corner. |
| `[` | Beam | Spans one tile, with the grain running along the beam. |
| `]` | Chisel | Left removes a voxel, right adds one. Middle samples the surface. Hold to carve or fill and undo the stroke in one step. |

Left click places the preview. Gold outlines mark the piece and the mint
line marks its base. Red hatching and a message explain blocked placement.
Right click turns the part. On walls this locks the axis for a straight run.
Middle click cycles the infill between timber, brick and sandstone.
The posts and beams stay wooden. **Shift + wheel** changes height in
10 cm steps. **Shift + right click** resets height, floor level and wall
alignment. Hold **Alt** to align a piece freely against the surface under
the crosshair, including walls and ceilings. Undo with **Ctrl+Z**
and redo with **Ctrl+Y**. Aim at a wall's top beam with Floor to start
the next storey. Dragging a row stays on its original level.

Hold **X** to highlight an intact part in amber. Use **X + middle click**
to pick up its design and finish or **X + left click** to dismantle it.
Shared corner posts stay with the neighbouring panel. Undo restores a
whole part. This shortcut is available when X has no custom binding.

Press **V** to switch between two parts pages. On the second page,
1–9 select a raised deck, low wall, arch, slatted wall, porch steps,
hip roof, roof valley, awning and pergola. The steps reach the deck's
1.2 m surface. Hip and valley pieces join perpendicular roof slopes.
An awning slopes out from the selected edge.

For a larger build, point at the first floor, panel or beam and press
**Z**. Aim at the opposite corner of a floor or the far end of a wall.
The first piece fixes the height and direction. The preview shows the
whole layout and part count. Left click places it as one undo step.
Right click or Z cancels it. Shorten long runs to fit the preview, up
to nine parts or 64 boxes. If any piece is blocked, nothing is placed.
The kit uses unbound X, V and Z locally. Switch tools to use those
keys for rain, vsync and glow lighting again.

To change an existing grid wall, select a wall, doorway or window with
zero height offset. Hold **Shift** and aim at the panel or its jamb. The
refit preview marks the cut with mint hatching. Left click to apply the
change or release Shift to cancel the preview. A refit checks the entire
old panel and opening so it leaves hand-carved walls alone.

### Snow

Silver Vale's snow belt is marked in pale blue on the **F7** map. During
each 150 seconds of world time, flakes fall for the first 55 seconds.
Snow stays on exposed surfaces after the shower, starts melting at 68
seconds and clears by 120. The cycle pauses with the game. Cover is visual.
It leaves the solid grid, water volume and footing unchanged.

Press **F12** in any scene to try a shorter local shower. It stops after
23 seconds and melts away by 45 seconds. Press again for a ten-second
thaw or once more to restore regional weather immediately. The test
also ends on its own. On slow frames the game emits fewer flakes while
the ground continues to accumulate and melt at the same rate.

### Field tools

| Tool | Use |
| --- | --- |
| Earthshift | Left moves soil out to the rim. Right pulls it in. Roll the wheel for a 20–100 cm radius. Obstructed plants and water limit the move. |
| Grader | Left redistributes high spots into low ones. Right makes a finer pass. |
| Path | Left lays a trail. Right restores turf. Roll the wheel to set the width. |
| Wildflowers / Sapling | Roll to choose a species. Left plants a cluster or tree. Right plants a single bloom or spruce. |
| Wood axe | Click or hold to chop. Each blow widens the notch a little and bares the pale wood inside, and the trunk splinters once too little wood is left. Right swings harder but slower. Logs, boats and other loose timber break the same way. |
| Lantern | Left builds a post. Right sets a small light. |
| Footbridge | Left click two banks up to 18 m apart. Roll to switch rails. Right cancels. Undo removes the entire span. |
| Tow rope | Left attaches to a loose body. Roll to reel in or pay out. The line sags, drapes over the ground and pulls taut. Right releases it. |
| Grapple | On foot, aim at a ledge and left click. Release with right click or jump. |
| Waystone | Left remembers your position. Right returns there if clear. |

Under **Selection**, copy a marked box and preview its rotation and mirror
before placing it. **My plans** holds eight copies in `saves/plans` shared
by worlds at the same resolution. Replacing a model needs a second click.
World saves keep the player pose, belt, field settings, return point and
boat seat. A temporary clipboard is separate from the save.

The default voxel is 2.5 cm. Saves are separate per resolution. Use `--res 8` to reopen 1.25 cm worlds. Other options include `--res 1` (10 cm) and `--res 2` (5 cm); the demo tools below accept it too. `--scale 0.67` traces at two thirds of the window size and upscales over time. New installations start at native resolution. Use `--native` to override a saved scale on startup. Auto in Display targets 60 FPS and keeps at least 75% of each dimension. A lower fixed scale remains available. The game starts in borderless fullscreen (F11 or `--windowed` for a window). The determinism example defaults to 10 cm. Physics uses 10 cm colliders. Water groups 10 cm subcells into 20 cm flow cells. Use the startup example to time generation locally.

## Exploring and building

Press **F7** in a landscape to pause and open the Atlas. North is up.
The white square marks you and its gold pointer shows your heading.
Blue marks water, sand marks the shore, and green gives way to rock at
higher elevations. The map shows the generated terrain. Trees, buildings
and later edits are omitted. Zoom switches between 138 m and 46 m across.
Targets beyond the view sit on its edge.

Select a numbered destination to track its compass direction and distance
while playing. Walk within 3 m horizontally and 2.5 m vertically of each
site with your feet on the ground. Any order works. **Set camp** marks
your current position. **Track C** points the way back. The marker stays
until you move it. Saves include the marker, discoveries, tracking and zoom.

| Site | Plan unlocked |
| --- | --- |
| Narrows (Footbridge on older maps) | A luminous lantern on a wooden post |
| Ridge | Five steps with a 1 m rise |
| River bend, beyond the initial valley | An open shelter with a built-in ceiling lamp |

Choose an unlocked plan in the Atlas to replace the clipboard and equip
Stamp. Aim at the ground. The dotted box previews placement. Red means
you or the camera would be inside a solid cell. **Ctrl+R** turns the plan,
**Ctrl+M** mirrors it, a left click builds it and **Ctrl+Z** undoes it.

### Fill a well and release the water

Choose **F7 → Plans → Water jet** or **G → Workshop → Water jet**. Aim at the floor inside
a hole. Hold right mouse to pour, or Shift + right mouse over water to
drain. The marker follows the surface and turns gold when draining. Each
pulse transfers up to 1,024 litres. The counter reports the actual amount.
Left mouse fires the narrow jet. Pumping is recorded and is not undoable.

For a ready-made test, choose **F7 → Plans → Sluice** and left click on clear,
level ground. Fill the stone basin from above. Press the middle mouse
button and dig through the lower wooden gate. Water runs out
through the hole and the level drops. The water grid resolves 10 cm
openings, so make the hole at least 20 cm wide for a strong flow.

### Launch a skiff or a custom build

Choose **G → Skiff** or **F7 → Plans → Skiff**. Aim at clear water at
least 40 cm deep. The wheel turns the launch guide. Left click launches
and boards a boat. W/S row, A/D steer, Space brakes and the wheel zooms.
E or right click leaves the boat. Aim at an existing floating build and
click with Skiff to board it. To launch a copy, use Stamp and right click.
Its materials determine its mass. Undo applies only to fixed stamps.

Press **F8** aboard or use **F7 → River cup**. The course needs room
for three flags and clear water between them. Row close to each flag
in order for two laps. The clock starts with motion. Best times are
stored per course. Press F8 again or leave the boat to end the race.

With **Workshop → Blast**, aim at a loose build. The gold rectangle follows
its local cross section. Right click cuts through that section, removing
one voxel layer. Each surviving piece moves and floats independently.
Left click blasts the nearest build or terrain. A cut on a moving build
cannot be undone. For a sequence of test frames, create a `frames`
subdirectory in the output folder before running `--atlas-shot`.

## Creating a world

Open **Atlas → New world**. Choose **Silver Vale**, **Wildwood**, **Gorge**, **River valley** or **Highlands**.
Type a seed from 0 to 4294967295 or choose **Shuffle seed**. The 92 m
preview samples the terrain around the centre without building the world.
Choose **Create world** and confirm to leave the current game. Save first
if you want to keep changes. You can also start directly from the terminal.

```sh
cargo run --release -p papinvox-demo -- --scene vale --seed 42
cargo run --release -p papinvox-demo -- --scene wildwood
cargo run --release -p papinvox-demo -- --scene highlands --seed 42
cargo run --release -p papinvox-demo -- --scene gorge
cargo run --release -p papinvox-demo -- --scene valley
cargo run --release -p papinvox-demo -- --seed 42
```

The original valley with seed 1337 uses the existing saves folder.
Other worlds use separate folders under `saves/<scene>-<seed>-r<res>`
(0 for valley, 6 for highlands, 7 for gorge, 8 for Wildwood, 9 for Silver Vale). To revisit one, start with the same
landscape, seed and resolution, then open Saves or press F9 to load the quick save.
Older valley checkpoints from generator v7 start with an empty survey.

## Controls

| Input | Action |
| --- | --- |
| Esc | Open the world menu, or resume play. Built-in actions can be changed on the Controls page (Bindings); they are the defaults. |
| Tab | Choose a finished object, including the glowing crystal, lantern, skiff or footbridge |
| G / R | Open field tools / return to the previous tool |
| F7 / F8 | Open the Atlas / start or end a race aboard a boat |
| ` (left of 1) | Cycle through available tools. Shift reverses the order. |
| Workshop → Fire / Water jet | Fire ignites. Water sprays with left, fills with right and drains with Shift + right |
| Workshop → Box select | Left and right click mark opposite corners, the wheel raises or lowers the top. Copying or cutting equips Stamp: left click fixes the copy, right click drops it as a body, the wheel turns it. |
| Selection | Copy, cut or delete the marked box (at most 2 m cubed at 1.25 cm), turn or mirror the copy |
| Settings → Display | Toggle fullscreen, choose a fixed trace size or Auto, set the field of view and look speed |
| WASD | Walk (hold Shift to run) |
| Space | Jump (swim up in deep water) |
| C / Ctrl | Crouch |
| E | Pick up the loose piece under the crosshair, or lift a whole object out of the world (a flower, a mushroom, a stump, a bush) / drop it (while held: left click throws, wheel moves it nearer / further) |
| Q | Break the whole object under the crosshair (a flower, a log, a bush) and nothing around it |
| F | Free camera (WASD, Space / C up / down) or back on foot |
| Left / right mouse | With Sculpt, hold to dig into a surface or extend it towards you |
| Shift + right mouse | Grow down from a ledge |
| B | Open or close the tool drawer |
| Shift+B | Equip the building kit or return to the previous tool |
| Middle mouse | Cycle the building finish, sample with the chisel or return to Sculpt with other tools |
| Backspace | Blast at the crosshair (1 m) |
| Ctrl + left / right mouse | Mark the two corners of a box to copy |
| Ctrl+C / Ctrl+V | Copy the box / paste it on the surface under the crosshair (Ctrl+R turns it, Ctrl+M mirrors it) |
| Ctrl+X / Delete | Cut or delete the marked box |
| 0 or Ctrl+F | Set fire to what is under the crosshair |
| 1–9 | Choose a building part with Build or equip a pinned tool or object otherwise |
| Wheel or `[` `]` | Change sculpt radius from 10 to 80 cm |
| Ctrl+Z / Ctrl+Y | Undo the last edit / bring it back (a shape is one step) |
| K | Support check on placement (blocks placed in mid-air fall) |
| T / Y | Time of day: half an hour back / on |
| U | Let the day run (ten minutes a day) / stop the clock |
| I | Clouds: none, few, many, overcast |
| X | Rain: none, drizzle, rain, downpour |
| Z | Light from glowing blocks on / off |
| F1–F4, F6 | Shaded · ray-step heatmap · normals · depth · surface colour (albedo); F1 toggles the key list and persistent brush details. With these hidden, changing the brush briefly displays its details |
| M | Appearance recipes on / off (catalog colours) |
| O / H / L / J / N / V | Ambient occlusion / temporal anti-aliasing / distant filtering / light shafts / bloom / vsync. Shadows and resolution are in Settings → Display. |
| F5 / F9 | Quick save / load (`saves/quick.vxs`); named saves and autosaves are on the menu's Saves page |
| F10 | Show frame times, output and trace sizes, position, upload bytes and body counts |
| F11 | Toggle borderless fullscreen on the current monitor |
| F12 | Local snow shower, early thaw, regional weather |
| Gamepad | Sticks walk and look, RT / LT dig and build, A jump, B crouch, Y fly, X pick up, D-pad left break whole, bumpers adjust the tool, Start pause |
| P | Print counters to the console |

## Importing a Blender object

Open a saved Blender scene as editable voxels, or select one mesh by name.

```sh
cargo run --release -p papinvox-demo -- --import "bench.blend"
cargo run --release -p papinvox-demo -- --import "bench.blend" --object "Seat"
cargo run --release -p papinvox-demo -- --import "bench.obj" --at 30 14 32
```

The native-file importer runs Blender in the background, applies mesh
modifiers and world transforms, and converts scene units to metres. Set the
`BLENDER` environment variable to the executable if it is installed outside
the standard location and unavailable on PATH. A triangulated, Y-up OBJ in
metres can also be opened directly with `--import "bench.obj"`. Keep its
MTL file alongside it.

`--at X Y Z` places the model's minimum corner at those world coordinates
in metres in the playable valley. Without it the demo frames the model on
a small inspection floor.

Name Blender materials after catalog keys such as `planks`, `stone`,
`leaves` or `glow` to preserve their behaviour. Other diffuse colours map
to the nearest ordinary solid material. The importer reads static geometry
and material colours. Enclosed meshes get solid interiors, and the scene
opens in free camera with the usual editing controls. F5 and F9 use
`saves/import.vxs` for the imported scene. Add
`--shot output/bench` to render a preview, or `--res 2` for 5 cm cells.
Games can load the same geometry with `papinvox_core::mesh::import_obj`.

## Tools and benchmarks

```sh
cargo run --release -p papinvox-demo -- --build-shot output/build      # build a cabin, refit a wall and time a local snowfall and thaw
cargo run --release -p papinvox-demo -- --weather-shot output/snow     # snow belt, kit and cabin at 100%, 75%, 50%. Add --native for 1080p
cargo run --release -p papinvox-demo -- --bench                       # fixed camera path at 1920×1080, frame-time stats and CSV
cargo run --release -p papinvox-demo -- --play --live                 # selected landscape, window tick budget, dynamic resolution and dropped time
cargo run --release -p papinvox-demo -- --play --live --native        # same route, fixed 1920 x 1080
cargo run --release -p papinvox-demo -- --play                        # fixed-scale stress test on the original landscape. Walk from a meadow
                                                                      # into the woods, turn, dig, cut a tree, walk away and back; frame times,
                                                                      # GPU passes, slowest tick and input-to-screen latency per phase
                                                                      # (--record DIR also writes every third frame; VOX_SHAFTS=0 / VOX_BLOOM=0 run it without light shafts / bloom)
                                                                      # (VOX_BENCH_ROWS="near water,full" runs only matching rows)
cargo run --release -p papinvox-demo -- --shot shots                  # render the screenshot set offscreen
cargo run --release -p papinvox-demo -- --surface-shot shots          # close views of stone, dirt, sandstone and bricks with their GPU time (--looks FILE as below)
cargo run --release -p papinvox-demo -- --material-shot shots         # every solid material as a rough block, four to a picture (--looks FILE tries other recipes)
                                                                      # (VOX_SHOTS=flora renders only the overview and the plant close-ups)
cargo run --release -p papinvox-demo -- --scene forest                # the forest scene (--shot DIR --scene forest: its stills and timings)
cargo run --release -p papinvox-demo -- --shot shots --scene shafts   # the woods against a low and a high sun, light shafts on and off, with timings
cargo run --release -p papinvox-demo -- --shot shots --scene look     # the same views of woods and meadow for comparing light and colour, with timings
cargo run --release -p papinvox-demo -- --shot shots --scene trees    # a row of tree specimens, with and without leaves (--scene trees: walk among them)
cargo run --release -p papinvox-demo -- --tool-shot shots --only axe # the axe, boat, line or sculpt scene
cargo run --release -p papinvox-demo -- --shot shots --scene terrain  # four seeds from above and from the bridge, without and with plants
cargo run --release -p papinvox-demo -- --looks my_looks.txt          # use another recipe file (default crates/papinvox-render/assets/looks.txt), reloaded on save
cargo run --release -p papinvox-core --example determinism            # GPU-free simulation, three runs, digests compared
cargo run --release -p papinvox-core --example determinism -- --scenario river     # water load scenario
cargo run --release -p papinvox-core --example determinism -- --checkpoint-at 300  # save mid-run, load, compare with the uninterrupted run
cargo run --release -p papinvox-demo -- --scene acceptance            # small test scene: a dam opens, a walkway's post is cut, the plank drifts (--free: no script)
cargo test --release --workspace                                      # GPU tests are skipped when no adapter is available
```
