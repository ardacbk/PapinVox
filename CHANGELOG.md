# Changelog

All notable changes to this project are listed here. The project follows
[semantic versioning](https://semver.org) from its first published release;
until then, anything may change between commits.

## Unreleased

## 0.8.1 (2027-01-02)

### Fixed

- Light bodies in shallow water were thrown about, harder every tick: the limb
  of a felled tree could leave a stream at hundreds of m/s, and the land that
  was made ready on its way took all the memory there was. What flows past a
  body and is turned aside by it now counts for no more than the body can take
  up, as the change of the water's own speed did before.
- The head of water pushed a body that let it through as if it were a wall. It
  counts as far as the body is in its way, and a light board that keeps water in
  still bears all of it.

## 0.8.0 (2027-01-02)

### Added

- Trees sway in the wind: whole, from their roots to the tip of the crown, near
  and far, their shadows with them. Gusts travel over the land, and crowns,
  grass, leaves in the air and a pale sheen over the meadows all follow the same
  ones (`sway.rs`, `Renderer::gust_at`, `GpuInfo::gust`). What stands still, as
  ground, rock and houses, holds what grows beside it.
- `Touched::still`: an edit changed what stands still in the wind.
- `FrameSettings::debug_mode` 5 shows how much of the sun gets to each surface,
  through glass and water.
- Ferns in the woods, and young trees among the old ones.

### Changed

- All trees are grown anew. Pines have drooping boughs with sprays of needles,
  birches long tresses, and broad trees a crown of many masses with shade
  between them. The needles and small leaves are a new shape (`Shape::Spray`).
  `GENERATOR_VERSION` is 16: the land of older saves would have other trees, so
  they are not loaded.
- The light has more colour: a golden low sun, cooler shade, a deeper sky,
  brighter clouds that turn red and mauve around sunrise and sunset, leaves and
  blades of grass that glow against the sun, and haze between the hills in the
  morning and the evening. No two trees have quite the same green.
- Clouds are made of solid cubes. They were half clear, and the edges of those
  behind lay over the ones in front as a lattice.
- Twice as many leaves and more pollen in the air, and they go with the gusts.

### Fixed

- Stripes across sunlit slopes. The smooth normal of the ground was worked out
  from how full its bricks are: 9 to 37 degrees on an even hill of 19. It
  comes from the height of the ground now, and gives 18 to 22.
- Tufts of grass on a slope sank into it on the uphill side, and only stripes of
  their blades showed.
- A blade of grass right before the eye covered the picture. Blades nearer than
  30 cm are left out of it, as leaves are.
- The sun lit the walls of a closed room where it shone along them.
- The graphics card kept a second copy of the whole coarse land for good once
  something was built higher than the land went: 0.5 GB for a large world.
- Frames drawn by `Offscreen` piled up before the graphics card, and the
  driver kept over 1 GB for them in a long run.

## 0.7.0 (2027-01-02)

### Added

- Cloth: curtains, flags, washing on a line and awnings, made of voxels
  (`cloth.rs`, `Engine::hang_cloth`, `pick_cloth`, `cut_cloth`). They sway in
  the wind and as somebody walks through them, go with the pole they hang on
  and lie over what is there once nothing holds them. Ten cost 0.6 ms of a tick.
  Each of their cells is there by itself: `Command::Cut` and blasts take cells
  out, one sees through the hole, and what is cut off comes down as a cloth of
  its own.
- The limbs of a tree that comes down break where the ground asks too much of
  them, and its twigs snap in the ground.
- Its leaves come off like leaves: they drift down in the wind, land where they
  are seen to, cover the ground and float on water as cells of the world
  (`leaves.rs`). Before, they vanished within two and a half seconds. The crash
  shakes some of them off and the rest wilt on the twigs for minutes.
- A game can have several menus, each with a key, a place on the screen and a
  colour of its own: `Game::menus`, `MenuInfo`, `Dock`, `MenuPanel::room`,
  `folder`, `slot`, `cap`, `keys` and `lines`.
- `Bindings::add_keys` gives an action two keys, `Bindings::first` names the one
  to show.

### Changed

- The pause menu only holds the saves, the settings, the controls and the way
  out. Tools and materials are in a drawer beside the world on Tab, and what a
  tool builds is on a workbench of its own.
- The head-up display, the tool row, the messages and all pages are drawn anew.
  The font has capitals with marks.
- `Game::menu_title` and `BuildTool::menu_title` are gone: return a `MenuInfo`
  from `Game::menus` and `BuildTool::menu`. `Game::menu_page` and `menu_input`
  take the action of the menu. `Engine::game_page` tells which one is open,
  `open_game_page` takes its action, and `Engine::under_build` is gone.
- Saves are of format 26. Those from format 21 on are still read.

### Fixed

- A body collides as something that reaches down to its centre of mass,
  whichever way it lies. A sprig stood on its bit of wood alone, above the
  middle of its leaves: it sank into the ground, was brought up and sank again
  for good. A pine that had lost its leaves on one side rolled on without end.
- A felled tree lies on its crown until it has come to rest. The crushed crown
  held it up for four seconds only: then the trunk fell once more and rocked on
  its limbs for as long again.
- A floor no longer breaks because something light was fixed to a column below
  it. To the solver a floor on six columns is as well off on four of them, and
  for some ticks after it woke up it was; the others were taken for not being
  there, and it broke over the gap (3 houses of 24 that had three boxes of 3 kg
  hung up). Whatever a body touches can bear it now.
- What an earthquake cuts off a building comes down about a second later. It hung
  in the air for up to 17 s, for as long as rubble came down near it: whatever
  was put in where the search for loose parts had looked made it start over.
- A heavy piece is asked first whether it bears a blow. It waited its turn behind
  hundreds of single bricks, 36 t of a house for eight seconds, until the blow
  was forgotten.
- A piece that is squeezed is no longer taken for one that has borne a blow. How
  hard it was hit was the sum of all that pressed on it, 85 times its weight for
  one that lay still, and every true blow after that seemed mild.
- All the earth of a landslide becomes ground again. A clod that hung over the
  end of the land, or had its middle in a thin thing the solver lets it into,
  stayed a body for good: 6 clods in 4 of 20 slides, now none.
- What is brought up out of the ground keeps its contacts. It was put to sleep
  by hand, which the solver does not honour beside anything awake, and fell
  through the ground every few ticks.
- A tree that loses leaves, twigs and limbs has the bricks that changed patched,
  however often that happens between two looks at it. Its collider, its picture
  and the water's hull were made anew at every tick: a large lime took 18 ms of a
  tick on its way down and takes 6.
- What breaks off something large is looked through by itself. Every limb took
  all that was known of its tree along and went through it: 10 to 30 ms for what
  was to be there in 3, and the simulation fell 0.8 s behind within two seconds
  of a large lime coming down. It takes 1 to 5 ms now and nothing waits for it.
- A tuft of leaves collides as a few balls. A hundred sprigs as boxes, each with
  all of its corners in among the others, took the solver 7 to 9 ms of a tick
  and take it 4 to 5.

## 0.6.1 (2026-12-30)

### Fixed

- A part of a building that a few cells in a crack join to the rest is loaded
  like all else. Where such a crumb lay between the places that are looked at,
  the part belonged to nothing that stands, while the search for what is loose
  found it held: the upper storey of a house, forty tonnes, hung on a dozen
  cells above its broken walls and nothing ever asked whether they bear it.
- What a loose body bore before it cracked no longer counts for what is left
  of it, and one that slides keeps its place among those that wait to be asked
  whether they hold. Large pieces lay on their edges for half a minute.
- Whether a piece lies in its place is told in metres and no longer in cells.
  With cells of 1.25 cm one that was wedged in and shuffled by a centimetre was
  on its way for good and kept the heap round it awake: 24 houses that fell
  over came to rest after 23.3 s on average, one of them not in a minute, and
  do so after 16.4 s now, 22 at most.

## 0.6.0 (2026-12-30)

### Added

- Water sloshes when the ground shakes: it stays behind where the ground
  goes, piles up at the banks, comes back and goes over a sill or a dam. A
  quake wakes whole pools of up to 9,000 columns, and its waves die out in
  the larger waters beside them (`water/sheet.rs`, `Water::shake`).
- Wind beats rings on open water and so does ground that shakes. A crown that
  is shaken sways and lets go of leaves.
- A downpour washes earth into the water and a flood brings it along: water is
  brown and murky then, from above, from below and where it falls, and clears
  within minutes (`Storm::silt`).
- A tornado over water takes up a spout of spray in the place of dust.

### Fixed

- Land that changes near falling water no longer stops the simulation. Every
  sheet was gone through for every brick that changed: 1.4 s in one tick as a
  house came down beside a dam, now 13 ms.

### Changed

- Keys made of arrays are hashed by the word and not by the byte, and contacts
  are gathered in one table for all pairs of bodies.
- `papinvox_render::Storm` has two more fields, `tremor` and `silt`.

## 0.5.2 (2026-12-29)

### Fixed

- No water is lost at a wall. Whether something was in the way was looked for
  at the end of the steps added up, and the water put down where it was going
  to: far from the origin those are half a thousandth of a cell apart, and it
  could come down inside of the wall it had just missed (`water/fall.rs`).
- A piece that leans on others does not become ground while something that may
  still go bears a good part of its weight.

## 0.5.1 (2026-12-29)

### Fixed

- The two sides of a crack with teeth stay in one another. An inner corner
  counted as solid where neither had a cell, and the upper part of a wall that
  just stood there went up by 20 cm in three seconds. Now it stays within a
  centimetre (`physics/cells.rs`).
- A chip that is caught under a wall no longer keeps the wall, and all that
  lies on it, awake. What lies is loose when something could lift it or tip it
  over its foot, not whenever something loose touches it from below: a chip of
  3 kg stirred a piece of 3 t with 70 others every 20 ticks.
- A board that lies on its foot tips when something heavy enough comes to lie
  on its end, however gently.

### Changed

- Saves have format 25. Those of formats 21 to 24 open.

## 0.5.0 (2026-12-27)

### Added

- Loads (`strain`, `Command::Strain`): what is built carries its weight, the
  wind, water, snow, what lies on it and the shaking of the ground, and
  cracks where it is asked for more than its material stands
  (`material::Strength`, `MaterialDef::standing`). The equations of every
  structure are solved on other threads when its shape changes. Masonry gives
  where its own weight strains it, as mortar does, to pressure, bending and
  sliding each by itself, and trees carry what they grew. A crack that is
  pulled opens and carries nothing. A tick adds up the answers. `Sim::strain` tells how each face is
  loaded, `Engine::show_loads` marks it in the world.
- A joint of a wall that cracks while it is pressed stays shut and bears on
  by friction. It parts when all of the wall that stands on it has slid or
  tipped by a third of its thickness. Joints that run up a wall stand more
  than level ones, because the bricks are laid across them
  (`Strength::bonded`).
- Natural disasters (`nature`, `Command::Nature`): wind and storms with
  gusts, whirlwinds, earthquakes with aftershocks, floods, landslides,
  avalanches, snow that drifts, and lightning that a metal rod leads into
  the ground. They push bodies by what the wind sees of them and structures
  by their own rhythm, are deterministic, and go on where they were in a
  loaded save.
- Earth that slid flows like a heap of grains and becomes ground again where
  it comes to rest (`sim/heap.rs`), as many cells as it was. Of 25 m³ on a
  slope of 38 degrees 22 are at its foot after four seconds. It lies where it
  can get to, before a wall and not on it, and nowhere steeper than such stuff
  stands: off a steep roof it runs down over the eaves.
- What comes off the land falls into the parts that its cracks have made of it.
  A crack that does not go all through stays shut and bears what presses on it,
  and iron that goes through a crack holds it shut until it yields.
  What has come loose breaks under its loads, too (`strain/loose.rs`): a
  brick house of 28 t stays whole when it is set down and goes into 300
  pieces when it falls on its side. A joint holds it where it is tied, and
  what hangs from it pulls there with its weight: a beam of brick bears 70 kg
  on a rope and breaks under three tonnes.
- `World::of_columns` makes a land out of what each of its columns holds, on
  all threads. `Engine::begin_here` lets what stands now be how the world
  begins, with no history. `Game::register` is where a game names its
  materials, before anything is made of them.
- Slanting rain, dust and leaves, driven snow, storm light and thunder, the sway
  of the view and the push of the wind on the walker come with them, all of
  it in cubes. Snow that a gale drives hides the sky and what is far away.
- Snow drifts behind walls, ends in a slope at every edge and does not pile
  up on twigs and wires.

### Changed

- No frame waits for the solver any more. A tick can be run in two halves
  (`Sim::begin`, `Sim::finish`) with the bodies on other threads in between,
  while frames are drawn and the player walks and works on. `Sim::step` is
  both, with the same result. `Counters::solver_us` is what the solver took.
- The axe keeps its beat however late the world is: a blow is heard and seen
  when it lands, and the next one does not wait to learn what it cut.
- What falls in a world that is late falls more slowly instead of stuttering.
- The solver for bodies runs on up to four threads of its own
  (`crew::solve`) and gives the same result on any number of them. 126 clods
  of a slide took 8.7 ms a tick and take 5.3 ms.
- A heap costs what moves in it and not what lies in it: a piece that has
  lain in its place for half a second is ground to the others until something
  comes at it or pushes it, or until what it lies on is loose itself
  (`physics/bed.rs`). The passes
  of a tick share the steps of the solver, and in a crowd it goes over the
  contacts less often and begins with the forces that those at rest had in
  the last step. 700 pieces of a house
  that fell took 22 to 34 ms a tick for as long as one of them moved, and take
  17 ms until they lie.
- Contacts between two shapes made of cells are looked for in the bits of
  their surfaces, with the same result as before. A tower of 67,000 cells
  that lies on the ground takes 0.12 ms and took 0.79 ms.
- When something big loses cells on its way out of the world, what it comes
  apart into is worked out on another thread. In a strong earthquake that
  had held up a tick for 1.4 s.
- Floods take much less time. 157,000 columns of water on the move, half of
  them too fast for one step a tick, are stepped in 25 ms and took 67 ms:
  what is too fast is found on all cores and no longer by one, and openings
  with only plain water beside them are worked out many at a time
  (`cargo run --release -p papinvox-core --example flood`).
- `Sight::rapids` has only some of the fast columns where there are more
  than 16,384, spread over all of them.
- Loads, water and what the ticks ahead need have threads of their own
  (`crew::queue`, `crew::pour`, `crew::spawn`). A small structure is known
  soon even while a large one is worked out: in an earthquake ticks waited
  0.9 s in 14 s for the loads and wait 0.02 s.
- `World::write_patches` tells which cells changed where something solid
  came or went. It told of none, as it was made for water.
- Changes to the world are passed on by the brick (`ChangeSet::by_brick`,
  `world::Swap`) and no longer by runs of cells, which `ChangeSet::runs`
  still tells. Bodies are parted and dug by the brick too. The cells that a
  blow breaks are looked for a brick at a time (`impact::Matter::bricks`), on
  all threads where it is a hard one.
- All that strikes in a tick is worked out on all threads, and what several
  bodies break out of the land leaves it at once.
- `Command::Strike` pushes what it falls on, as 10 kg that come with its
  energy do, and what its cracks part from the land takes the push the land
  had. A wall cut off at its foot goes over and does not stand on.
- What nothing breaks (`hardness` 1.0) is ground to loads, and holds what is
  built on it or into it as well as that holds together: a shelf of iron
  stays in such a wall.
- A cut into a large body copies the part of its cells that it is in, not all
  of them. The body knows its last eight cuts, so its collider and its bricks
  on the GPU are changed there and not made anew, also where several blows
  fall on it in a tick or several ticks in a frame.
- Parts of any size come loose without a tick that waits for them.
- Flames lie over in a strong wind where it gets to them, and those of a
  hearth stand (`Renderer::shelter_flames`). Indoors there is next to no wind
  (`Sim::shelter`).
- A fire is looked at a chunk at a time, by the brick and on all threads, and
  no longer all of it in every sixth tick. Of what burns on something loose
  only that is gone over which has burned up. Two roofs on fire took a tick
  8 ms on average and up to 130.
- How many passes a tick of the bodies has goes by what a pass costs, most of
  all by the points at which they touch, and not by how many there are. One
  splinter that turned fast had the 45 large pieces of a fallen roof solved
  eight times over, for 55 ms.
- What follows the world goes by what changed in it. The GPU's grid is brought
  up to date by the page and sent in a few long pieces (18,000 of them are 93
  when a tower goes), copies of the world follow it by the chunk
  (`World::follow_bricks`), and the solver's picture of the land looks only at
  bricks that were hit.
- A search for support whose cut is on its way out of the world already is
  not made again: it waits for that one, and is through when it is.
- A game is on the screen sooner. The shaders of the effects, grass, sun,
  mirrors and blueprints are kept from one run to the next, as those of the
  tracer were, and all of them are made ready beside the world, not after it
  (`Renderer::without_world`, `Renderer::take_world`). A small world took
  8.0 s to its first picture and takes 4.2 s. The window answers meanwhile,
  also the first time, when the shaders have yet to be compiled.
- Rays that a polished surface mirrors are listed first and traced
  together. Tiles of the picture that meet no body do not look for one.
- Saves have format 24. Those of formats 21 to 23 still load.

### Fixed

- What flies past in a frame is seen in full. Raindrops, flakes and spray
  were averaged over the frames like the land behind them, which left a
  twentieth of each, so that rain could hardly be seen. The faster a cube
  goes for its size, the more of it is shown as it is now.
- The letters â, î and û, the signs ², ³, ×, · and the rest of ASCII are in
  the pixel face. `Ui::draws` tells whether a letter is.
- No pollen hangs in the air right before the eye, or in bad weather.
- Deep water stands over a hole in the ground as it does beside it and runs
  out of it from below. There used to be a pit in it down to the hole, and
  when that was shut the water round it rushed in and leapt up, over the rim
  of a tank with 20 cm to spare. What stood on ground that is taken away
  stays up in the same way, where it is deep enough for the hole, and does
  not drop out all at once. A tank runs out at 0.6 A √(2 g h) by the head it
  has, not by the one left beside the pit.
- Water is pressed out of a hole at √(2 g h) and falls on from there, and
  hits a wheel or a pool under it that hard (`Sheet::down`). It used to start
  from rest, whatever stood over it.
- A hole lets through no more than there is room for under it. A pit that
  filled up had more water on its way down than it could take, and threw that
  up when it was full.
- What a hole or a crack lets through is in the save, too (`Edge::hole`).
  Water that had run shallow over one since went through it faster after a
  load.
- What plunges into deep water spreads on its way down. All of it used to
  come up where it went in and meet what fell after it, so that a steady
  stream threw the pool it fell into up and down for good: a litre a tick by
  9 cells either way, now by 0.1, 16 litres by 60, now by 5.
- Who stands where the land rises (snow, a heap of earth, a gate that shuts)
  comes out of it by the shortest way instead of being held fast.
- Only a tree is helped over when it comes loose. Everything taller than wide
  was given a push, and what had a cell of wood at its foot, such as a house
  with a door, was pushed on like a felled trunk until it lay, in one piece.
  Walls, towers and houses now stand or fall by their weight and what they
  stand on.
- Where two boxes touched, the solver kept the contact of the step before
  beside the new one, or looked for it where there was none any more: its
  place among all others was lost when it was worked out anew.
- Blows drive what they strike no faster than 2 m/s, all of them together and
  not each. A wall that was cut from its foot by 13 blows took the push of
  every one, spun over itself with 10.7 rad/s and now and then came down on
  its head and stood there.
- A debugging key that was hit while the diagnostics showed switched the
  light of glowing blocks off for good: what such keys do was written to the
  settings. It now lasts for the run (`Engine::for_this_run`).

## 0.4.0 (2026-12-25)

### Added

- Casts (`cast::Cast`, `cast::Stock`, `cast::Form`): forms of any size and
  shape, such as a wall drawn round a yard, kept by the bricks of the world
  with each kind of brick held once. `Command::Raise` puts one up and digs
  out what it clears in the same step, `Command::Raze` takes away what is
  still as it left it. `Engine::raise`, `Engine::raze`, `Blueprint::cast`
  and `Blueprint::cuts` do the same for a construction tool.
- `Engine::land` (`Land`): the land as it is now, to be read on another
  thread while the game goes on, with the far land round it and the open sky
  over it. `Background::Draft` is a thread for what is drawn up there.
- Works of many commands (`Sim::submit_work`): spread over ticks, 2000
  bricks in each (`sim::WORK_SHARE`), so that a castle that goes up or is
  taken back holds nothing up. One is one step to undo, and while it goes on
  nothing is asked for its support (`Command::Underway`). `Sim::at_work` tells
  whether one goes on, `Sim::coming` what is still to come of it, to plan by
  the land as it will be, and `Sim::queued` its commands. A save in the
  middle of one goes on where it was. `BuildEvent::Settle` has a tool finish
  what it draws up before a save.
- `Engine::clock`: the player's own clock, 60 steps a second also while the
  world is late.
- `Sim::parted`: whether an axe stroke that cut through what it met brought
  a tree down or only a limb. `Sim::waits_for` names what the next tick
  waits for.
- `VoxelBody::rest`: the force of the water a body came to rest under.
- What is seen from under water goes through one pass over the finished
  picture (`FrameSettings::under_water`, `PassTimes::water`,
  `World::water_over`).
- `papinvox-demo --bench` fells trees, too, and tells how even the blows of
  the axe come, and puts up a tower of 165,000 bricks and takes it back.
- `Engine::dotted` is public: a dotted line between two places in the world.
  The font has `⌀`. A test looks for every sign that has a face in the atlas.

### Changed

- A frame no longer waits for the world. Ticks run while the graphics card
  draws, the walker steps on the clock, and the water, the support search
  and the bodies of a felled tree have their turn on a second crew of threads
  (`crew`).
- Tools go by the player's clock. A blow of the axe comes as soon as the
  last is over, also while a tree is falling: the time between two, over
  what the axe takes, is 1.03 for 95 of 100 and 1.09 at most.
- The axe goes on when only a limb fell. After any cut that went through it
  had waited for a new press, as after a tree.
- What is taken out of the land no longer makes a support search start over
  (`support::search`): one that looked at it goes on with the land as it
  was. Cutting on while a tree came loose had put its fall off again and
  again.
- The land past the box is ordered 20 ticks ahead (`stream.rs`), so
  that a tick shares no lock with the threads that generate it.
- Edits, the support search, strokes, water and bodies go by the brick.
  Chunks lie 4 x 4 x 4 together, and a snapshot of the world shares them.
- The water solver steps its records in place on all cores, and twice a tick
  only where deep water runs fast.
- The land's shadows come from maps of one moment each, the next traced
  behind the ones in use. They changed by jumps every second or two while
  the sun moved. Clouds are fixed to the world.
- Grass is kept by the tile, and only what came into view or changed is
  scanned again.
- One tone curve in place of four corrections one after another, natural
  greens, sunlit blades that no longer glow.
- Glass lends a faint mirror image to three pixels beside it. A quarter of
  the pixels had none.
- Embers in water go out one tick later, as water has its turn last.
- `Engine::save`, `save_to` and `save_slot` take `&mut self`.
  `ChangeSet::runs` is shared. `Engine::set_markers` takes a shared `Model`.
  `gen::Background` is `crew::Background`.
- Save format 22. Worlds of format 21 go on.

### Removed

- `Offscreen::frame`, `Stream::made_around`, `World::prepare_runs`,
  `World::apply_prepared`, `support::crown_reach`, `raycast::BodyFormat`,
  `raycast::FLAT_BIT`, `Lod::build_with_workers`,
  `ChangeSet::boundary_neighbors`, `gen::as_background`, `sim::UndoRuns`.

### Fixed

- A tree or a wall that fell into a river kept the river awake for good, and
  every tick after it took 4.7 ms for water alone. A stream round something
  that lies in it now comes to rest as well: 1.6 ms while it settles, and
  nothing after that. That a river runs is in the save.
- Felling trees made the world run late, by up to a second in ten, and the
  axe with it. The slowest tick is 14 ms, 33 ms before.
- Undo of a large work took up to 463 ms in one tick, and as much again to
  redo. Both take their turn over ticks as the work did, the slowest of them
  13 ms. What undo keeps of a work goes by the brick, a thirteenth of
  what its rows took, and of a dig a third.
- What undo keeps grew without end, by some gigabytes in an hour of digging.
  It has 512 MiB (`sim::UNDO_ROOM`, `Sim::forgot`); the oldest edits go
  first, and a work can be taken back whole or not at all.
- Undo waited for what a construction tool was still drawing up, and the
  picture with it. A tool that is `BuildTool::busy` gets it in its turn
  (`BuildEvent::Undo`, `BuildEvent::Redo`), and an autosave waits until it is
  done.
- A hill taken away from its foot up over several ticks left the rest of it
  in the air, which came down as a body.
- The coarse levels of the distant land could wait for a core as long as
  land nearer by was made: the core that was kept for them went back to
  whoever had just let go of it.
- A thread that a game began itself had what it shared out done by the
  threads for ticks, and ticks waited for its long jobs, 120 to 145 ms each.
  Only whoever draws the frames or steps a simulation has them.
- A long body at rest in a river was woken by every ripple, crept on a
  little each time and kept the water around it from coming to rest: a turn
  was felt with the same arm of 10 cm by a stone and by a trunk of 6 m. It
  now counts by what it takes to turn the body.
- The frame after the eye had jumped to another place by a river took 41 ms,
  now 12: the lines of the river were worked out again and again for the
  widest chart of its water (`Sim::watch`), and all of it on one core.
- Ö and Ü were lower than the other capitals.
- A trunk struck once from the side could split along its length.
- A body asleep in water that rose slowly never woke, however heavy the load
  on it grew: each tick was compared with the one before. It is compared with
  the load the body came to rest under.
- A blow on a ledge counted for a sixth of its energy when the body slid
  down a wall on its way: the faces of a contact weighed as much as they had
  points. Each weighs as much as it pushes.
- Shallow water beside deep water that ran fast drained half as fast as it
  should have.
- Leaves in a 5 cm cube that two crowns share go with the tree that falls.
- A program could end with an error on its way out, once in some runs, when
  the OpenGL driver was unloaded (`papinvox_render::instance`).

## 0.3.0 (2026-12-23)

### Added

- Water written anew. The shallow-water equations run at 60 Hz on the
  10 cm columns of the land, in whole units that add up to the last one
  (`water::LITRE`). It replaces the 20 cm volume cells, the parcels
  and their special cases.
- Rivers run. They come down their valley in pools with waterfalls
  between them (`River`, `river::Fall`) and have a current everywhere.
  A river that nothing touches costs nothing; what is dammed, dug or
  built in is worked out until it runs again as it was made.
- Falling water is material: `ids::WATERFALL`, the clear body of a fall,
  in a coat of `ids::WHITEWATER` that grows on the way down and heaps up
  at the foot. A fall has thickness, folds and lumps, all of it cubes.
- Water and bodies give each other what they take. A wheel loads the
  stream that turns it, a gate carries the head behind it, and an oar
  gets its thrust. Buckets, tubs and boats carry water by weight in
  their own frame and spill it over their rims.
- The surface shows the current: ripples and foam move with the water,
  faster where it is shallow or falls.
- Water carried in a body lies in each hollow of its cells by itself,
  behind boards a cell thick and slanting. A wheel's buckets keep what
  falls in them: 67 % of the power of the fall on the axle, 27 % before.
- `Blueprint::model` and `Blueprint::block`: previews that are the model
  itself in its own materials, tinted by `blueprint::Tint` (placed, cut,
  removed) and outlined where it really ends.
- `Command::Unstamp`, `Engine::unstamp`: take back the cells of a stamp
  that are still as it left them.
- `Engine::pick_liquid`: what the crosshair is on, water included.
- `Engine::build_tool`: the registered tool, to read from.
- `Drive::Elastic` with no stiffness is a brake that grows with speed,
  such as a generator.

### Changed

- Grass stands in tufts of voxel blades that fan out of one foot and arch
  over, thick where a meadow does well and absent where it does not. The
  turf between them goes by the same field, down to bare earth. It was
  one straight blade every 5 cm, everywhere.
- Still water mirrors what is round it cube by cube: trees, reeds and the
  far bank are told apart in it. Gusts go over it and ruffle one place
  while the next lies like glass, the light on the bed falls in cells, and
  a line of froth laps at the bank in place of a drawn net. It takes as
  long on the graphics card as before (18.7 ms a frame over ten views).
- `Game::save_data` is given the engine.
- A prefab may be 200 cells on a side, 2.5 m (`prefab::MAX_CELLS`).
- Falling water is a cluster of small cubes in one piece, and a drop
  that lands wets all the ground under it instead of one 10 cm column.
- What pours down through a hole goes by the size of the hole and the
  head over it, 0.6 A √(2 g h). A pump's outlet is as wide as its flow
  needs at 6 m/s and shuts no water up into a column.
- Water is written into the world by the brick (`World::write_patches`,
  `Patch`) and on several threads, ripples of a fall at 20 Hz: 15-26 ms a
  tick down to 5-7 ms with 50 falls and 5,000 columns running at once.
  Bricks unpack five times and pack twice as fast.
- Save format 21, generator 15, catalogue 11: worlds of older versions
  are refused with a message.

### Fixed

- Water placed deeper than 10 cm fell from where it was put, a layer at a
  time, and threw waves over the brim. It stands where it is placed.
- A body that nearly filled the depth of the water and turned in it was
  spun up and flung away at 30 m/s: water that two of its sides had hold
  of passed forces between them like a rod.
- Water that a body barely touched ran past the limits of its opening.
- A fall that a wheel lets through now and then was drawn whole for a
  tick and gone the next. It is shown where there is water on its way.
- A loaded world drew a natural fall that something had touched otherwise
  than the world that was saved.
- What was built in a dry column, or well over the water, was not there
  for water that came later: it ran through lids and stopped at decks,
  and could leave a save that did not load.
- Water that stood in a chink or among crooked stones changed its volume
  by some cells when it was first stirred. It is worth its cells.
- What came down hard on water heaped up under itself, up to 1.7 m under
  a cubic metre a second. No column takes more than a litre a tick.
- Snow left the upper edge of every step of a stepped roof bare.
- A tick with a very large loose body took 140 to 190 ms: water listed
  every cell of it. It now goes by the masks of its bricks: 1.8 ms when
  the body comes loose and 0.06 ms a tick after that.

## 0.2.0 (2026-12-23)

### Added

- Climbing: with jump held against a wall the player takes hold of its
  edge and pulls up (`player::LEDGE`, `Player::climbing`), 1.8 m from the
  ground, and out of the water onto a bank (`player::BANK`).
- `Controls::time_pace`: slow motion.
- `action::CATALOGUE`: the key of the build catalogue can be changed.
- `args`, `measure`, `diagnostics`, `weather`, `Engine::open`,
  `Config::keep_scale`: what every game's `main` needs, from the demo.
- `papinvox-demo --bench` prints frame and tick times of four stretches
  of play.
- `Scene::Alpine` (`--scene alpine`, the demo's default): snow-capped
  mountains with gullied slopes round a wooded valley.
- `papinvox-demo --shot DIR` takes stills of the near and far country
  from chosen places (`--views "name:east,south,up,yaw,pitch ..."`).
- Springs, sliders and motor drives (`Engine::drive`). Motors can
  reverse or brake under a force or torque limit. `Joint::load` reports
  the mean reaction force. A point grip accounts for the full inertia
  of the body. Suspended loads keep moving through slow reversals.
  A taut rope resists bending at its attachments.
- Falling water follows the open area of the outlet and transfers
  momentum where it meets a moving blade. `Command::Transfer` moves
  water between ports. Each `Command::SprayWater` pulse splits its
  volume across 49 trajectories with separate voxel contacts.
- Fire stays with a moving block of fuel. Water quenches the faces
  it reaches and releases steam. A shared heat and fuel field feeds
  the visible flame cubes at twice the world's linear resolution.
  `GpuGrid::light_sources` preserves gaps between coals within one
  brick. `Renderer::fuel_load` counts the dry boxes and their upload
  groups. Distant fires no longer split a nearby light source.
  Flame tips cool as gas rises above each source. Compare
  silhouettes and changes in area across four identical fuel beds
  with `--fireline`, or time a burning tree with `--burn` in
  `papinvox-demo`.
- Fracture fronts follow connected material and spend impact work
  on new cracks. Timber sheds splinters, air gaps stop cracks in
  glass and thin fragments keep their footing.
- Free shafts retain their speed. An asymmetric top precesses
  under its own angular momentum. Fast turns sweep terrain and
  moving bodies between ticks. Damage follows the struck faces
  even when the parts have already moved apart. A broad impact
  can detach brittle surface flakes and strike the rim of an opening.
- Falling water is parcels with their own velocity. A wheel turned against the fall throws the water back and
  is braked by exactly that momentum (6.0 to -5.7 rad/s in 2 s in
  `tests/drops.rs`). Water leaves an edge at the speed it ran at. A
  draining vessel keeps a level surface: its deep layers move under
  pressure. Open water is shown as one slope between its columns
  instead of a terrace per cell, and a puddle on a floor stays one
  row of cells deep.
- A heap of thousands of loose pieces is solved in as many passes as
  fit a fixed budget: 4050 pieces in contact, 160 ms to 90 ms a tick.
  A body at rest wakes when its support is dug away in the first
  tick after a load.
- Checkpoint format 17 stores joint loads, drive settings, moving
  fuel and falling water velocities. Format 18 also keeps solver
  positions in metres.

- Every material breaks its own way (`material::Fracture`,
  `impact::Damage::natural`). Glass cracks in spokes that run four times as far as cracks in stone, wander, fork and
  are joined by rings; brick parts along courses 10 cm high into whole
  bricks; wood splits along its grain into splinters, and only under a
  blow that crushes a ball 20 cm across (`impact::SPLIT_FROM_M`); stone
  breaks into lumps as before; soil only dents. The grain is the way a
  post or a beam is turned, else the way the wood runs furthest. A
  registered material says how it breaks with `MaterialDef::breaking`.
- Breaks are worked out cell by cell at any resolution, with cracks one
  cell wide: a stone wall struck at 2.5 cm loses 10 % of the cells in
  reach where it lost 28 %. The pieces keep to the 10 cm collider blocks
  of what they broke from (`VoxelBody::from_world_cells_on`), so that
  what a thin crack parted does not overlap and push itself apart.
- `Command::Strike` / `Engine::strike`: a blow of so many joules at a
  point, on the land or on a body, without anything having to hit it.
- Water pushes things. Loose bodies stand in the way
  of the water they fill (`Water::obstruct`): a block across a channel
  holds a surge back (138 L past it in 3 s before, 53 L now) and is leant
  on by the step in the level it makes (47 N before, 963 N now). Water
  moves bodies at the speed it really runs at (`Water::current`), so a
  thin fast stream turns a paddle wheel on a hinge, and the player is
  carried along by a current (`sim::CURRENT_CARRY`). After loading a save, water round a body that is touching
  something can differ from the unbroken run, as the solver's contact
  cache is not saved.
- Joints hold under a heavy load. Bodies on a joint are solved
  with `physics::JOINT_ITERATIONS` more iterations: a ball 270 times the
  weight of a link, twelve links down, hung 87 cm low and never came to
  rest, and now hangs 5 mm low and still. What a ball joint, a hinge or
  a weld holds together no longer collides with itself, so rings that
  pass through each other or a pin in its socket (which overlap as
  colliders of 10 cm blocks) do not push themselves apart. A joint with
  a strength snaps under the load it carries over
  `physics::SNAP_SECONDS`, not under the shock of one step.
- Falling water is drawn as drops, as many as there is water, instead of
  a thin layer in every cell it passes. Drops splash off loose
  bodies and the land instead of passing through bodies.
- `Command::Pump` has `litres` (`sim::PUMP_LITRES` at most,
  `Water::pump_up_to`): a smaller amount is a steady trickle, is not
  listed in `Sim::pumped`, and when draining takes nothing from above
  the nozzle.
- Hard collisions break things (`papinvox_core::impact`).
  A contact that closes faster than 3 m/s takes energy out of the motion;
  the two sides share it, the weaker more, and it crushes material where
  they met (`material::toughness`). Stone, brick and glass also crack
  round the blow (`material::brittle`): a block of stone dropped from high
  up lands in pieces, something heavy goes through a thin wall and stops
  in a thick one, wood and earth only dent. `Sim::blows` lists the hard
  contacts of a tick (where, how much energy, what was hit, how many cells
  broke) for a game's sound, dust or score.
- Joints (`papinvox_core::joint`, `Engine::join`, `Engine::unjoin`,
  `Command::Join`, `Command::Unjoin`): a rope, a ball joint, a hinge or a
  weld between two loose bodies or a body and a point of the world, with
  a strength above which it snaps. A joint follows its cell when the body
  is cut, lets go when the cell is destroyed (`Sim::snapped`), and is part
  of replays and saves (save format 16).
- `Command::Pull` (`Physics::pull`): pull a body by one of its points
  towards a target with a force limit, to swing a hanging weight or drag
  a piece by where it was grabbed.
- Finer than 10 cm, impact breaking works on the 10 cm grid the physics
  collides on, so pieces and craters are never thinner than a collider
  cell.
- `cargo run --release -p papinvox-core --example pile` times the
  simulation with 250 to 4000 small loose pieces.

### Fixed

- Trees are drawn into a new world in a quarter to a half of the time, cell
  for cell as before: the valley is made in 12 s instead of 20, the
  landscape in 26 instead of 59 (eight threads). A leaf cluster is tested a
  row at a time and once for all the columns it reaches.
- The models of the distant trees are drawn a slab at a time. Each took
  200 to 400 MB while it was drawn, one on every core.
- The grid the graphics card reads is laid out at its final size. It grew by
  doubling, and held up to 1.6 GB on the way for 0.8 GB of data.
- A braked joint holds its load. A motor kept to its speed so loosely that
  a beam with two tonnes on it sank 37 degrees in five seconds on a brake
  strong enough to lift it; now it stays put (`Drive::Motor`).
- A blast gives an impulse, not a speed whatever the mass
  (`physics::BLAST_PUSH_NS`): it throws a brick and shoves a block of a
  tonne.
- Distant land no longer goes white when the sun stands behind it. Light
  shafts laid the glow of the whole way to the horizon over it; now only
  air in the shade of something takes light away from the haze.
- Compiled shaders are kept for the next start in full. Those for glass
  were thrown away at the end, so a start could spend 45 s compiling them
  again, and the file grew with every version of the shaders.
- Rain wets land beyond the simulated box too.
- Water shed over a sill keeps the speed it ran at.

### Changed

- The drawn land takes much less memory. Over five jumps of 4 to 9 km at
  1.25 cm the demo peaked at 9.8 GB and now peaks at 6.3 GB, 7.1 to 4.4 GB
  of it in RAM. Worlds share generated chunks instead of copying them, rock
  is one chunk however deep, the coarse levels left behind are freed before
  the new ones are made, and the table of brick records is a fraction of
  its size. On Windows the demo runs on the segment heap (`app.manifest`).
- `FarTerrain::column` gives `Arc<Chunk>`s, compact and passed through
  `Chunk::shared`. `near_level` and `Lod::build_lending` take the cells of
  earlier windows (`Lod::cells`, `Lod::take_cells`), `cache::lod_bytes`
  too.
- Cells are 1.25 cm, in every program (`RES` is a constant). There is no
  `--res`, no simulation rules to choose from and no reading of saves of
  other sizes or earlier formats: a save of another version is refused
  with a message. The branches that kept five sizes and sixteen revisions
  alive are gone, some 8500 lines in all.
- The renderer is one module a job (`bind`, `pipelines`, `screen`,
  `mirror`, `frame`, `lod`), its shaders share one walk through the fine,
  near and coarse grids, and every material is shaded in one place.
  `Renderer::internal_size` and `Renderer::uploads` are functions,
  `Renderer::apply_near_upload` takes the change the upload came from,
  `upload_lod` and `upload_near` no device, and ripples go through
  `render_frame`. `Gfx::draw` takes no time step: it is
  `FrameSettings::dt`. Gone: `update_ripples`, `apply_near_upload_as`,
  `FrameSettings::{hotbar, crosshair, lod}`, `VOX_SHARPEN`,
  `Stroke::Chop`. `Scene::has_caves` is `Scene::is_landscape`.
- Continuous integration checks, tests and builds side by side and keeps
  the dependencies it built. Tests that draw share the driver's compiled
  shaders: `papinvox-app`'s take 90 s instead of 330 s.
- Rays walk the fine grid and all coarse levels in one loop, cross empty
  bricks by a mask in front of each index page, and reuse the light worked
  out for places that have not changed. At 1.25 cm and 1920 x 1080 the
  ground benchmark went from 19.9 to 18.0 ms a frame (p95 24.7 to 21.7).
- Distant crowns keep their outline. One leaf cell in eight no longer
  fills the coarser cell, so trees stop growing with distance. The air is
  clearer and bluer, clouds stand at 560 m with lighter undersides, and
  leaves, needles, grass and earth have calmer colours.

- Falling water costs less while it moves exactly as before. What the
  parcels in the air meet and where they will land is worked out on
  several cores, open air is passed a brick at a time, and only bodies
  near the water are looked at. With 5000 to 9000 parcels over a turning
  wheel a tick takes 10.8 ms instead of 13.6 ms.
- Many small loose pieces cost about a tenth of what they did. A
  piece of up to 64 collider cells that falls into at most six boxes
  collides as those boxes instead of as a grid of cells: 1000 pieces of
  rubble take 2.8 ms a step instead of 15.8 ms, 2000 take 7.6 ms instead
  of 65 ms, and the worst step of the 2000 goes from 640 ms to 33 ms.
- The contacts of a fast body are found a step ahead, so it
  meets a wall at its face: a block at 14 m/s used to end up inside a wall
  of two cells without touching it.

- `Controls::swim_speed` (2.4 m/s by default) sets how fast the player
  swims. Running and crouching no longer change it: Shift in water was
  1.6 times faster and spent no running. `player::SWIM_PACE` names the
  share of the wished velocity the water lets through (0.6).
- `Engine::launch` makes a body of loose cells and throws it once the
  physics has it, a step later (a body thrown in the step it was made
  stood still); `Engine::remove_body` takes a loose body out of the world
  whole and says what it was made of. A game can sling stones and pick
  them up again.
- A body that tires, for a game to charge: `Engine::take_effort`
  (`Effort`) reports the strokes of the working tools that reached what
  they work (`Tool::works`: the axe, Sculpt and the land tools), the
  jumps off the ground and the seconds of running since the game last
  asked. `Controls::run_factor` (1.6 by default) sets how much faster
  running is, `Controls::work_pace` (1) how much longer a working tool
  takes between strokes, held or clicked. Several needs show at once
  (`Engine::set_gauges`, `gauges`; `set_gauge` shows one or none), and
  `Game::reach` lets a game take a cell aimed at with Pick up (a berry, a
  herb) before the engine tries to lift it; `Engine::take_object` and
  `Engine::swap_cells` take a whole object or change the cells of one
  material (berries off a bush leave leaves) without an undo step, so
  undo cannot give back what the game already counted.
- `gen::frame_thread`: the thread that draws the frames and steps the
  simulation runs above normal priority on Windows; `run_engine` and
  `run_loading` call it. In flight at 30 m/s over new land it had
  waited for a core 1.4 to 1.6 s in all over 1,500 frames (up to
  275 ms at once): now not at all. Frames over 33 ms at 30 m/s 1 to 7
  instead of 44 to 50 in 600, the 99th percentile 18 to 35 ms instead
  of 74; the simulation keeps 75 ticks a second there instead of 60.
- Natural caves (`caves` module, `GenParams::caves`, off by default):
  winding tunnels two to three metres across under land three metres or
  more over the water, with two metres of rock over them except where a
  mouth breaks through a hillside, gravel floors and moss near the
  mouths. The fields are sampled on a 40 cm lattice fixed in the world,
  so the box, the far land and the near land carve the same tunnels at
  every voxel size. The generator version is 12; a save stores the
  setting (save format v15). Columns with caves cost 198 ms instead of 138 ms for 225 at
  10 cm; the home box at 2.5 cm 4.4 s instead of 4.1 s.
- A shovel (`Tool::Shovel`, `Stroke::Scoop`, `Stroke::Heap`): left click
  digs loose ground (`field::loose`: earth, grass, sand, gravel, moss,
  path, snow) into the stock and refuses rock, right click heaps earth
  back. Its guide, icon and model come with it.
- Saplings that grow: `Engine::set_sapling_size` plants the grove tool's
  trees small (`young_tree`) and reports each one (`take_plantings`,
  `Planting`); `Engine::grow` turns a young tree into a larger one and
  `Engine::grow_tree` into a full tree of its kind, which grows from the
  roots up a slice of rows a tick round whatever was built beside it
  (`Command::Grow`, `Growth`, recorded and replayed like any command).
  The full trees are drawn once per kind and seed on another thread and
  kept as sorted runs (`flora::grown`, `grown_ready`, `GrownTree`,
  `Grown`); `World::runs_where` keeps only the runs that meet a condition
  on what is there. A growth tick costs 2.7 ms in the median at 2.5 cm
  and under 12 ms in all but one tick of 230 (26 ms), from 259 ms when
  whole trees were stamped at once.
- Needs and their feel for a game: `Engine::set_gauge` (`Gauge`: an icon
  and a bar over the counters, edged in coral when short),
  `Engine::set_edge_tint` (`FrameSettings::edge`: frost or heat creeping
  in from the corners of the view, rounded and grainy, darker at night)
  and `Engine::set_veil` (a fade over everything, for sleep or a faint).
- A ledger of what the player gathers and spends: `Sim::taken` per step
  (digging, building, taking down, undo, the trunk of a felled tree),
  summed for the game by `Engine::take_harvest`. `Engine::set_supply`
  (`Supply`) lets a game refuse what the built-in tools would put into the
  world when its stock cannot pay, with its own message, and
  `Engine::can_supply` asks the same for a build tool. `Engine::set_tally`
  (`Tally`) shows a game's counters at the bottom right, with each change
  sliding out beside them.

- Glass (`MaterialDef::glass`, `Finish::Glass`): clear, tinted or frosted.
  The faint mirror images of panes are traced in a pass of their own, one
  ray for four pixels at full occupancy (`finish_lend`): two panes over the
  whole view went from 12.5 to 7.3 ms of glass work and a pane seen at a
  slant from 6.4 to 4.4 ms (RTX 3050 Ti Laptop, 1440x810).
  What is behind shows through in its colour, the sun shines through it and
  leaves that colour on the floor, and it mirrors at a slant.
- Polished stone and metal (`MaterialDef::polished`, `Finish::Polished`)
  mirror the voxels, the sky and the flames around them by ray tracing; the
  recipe output `gloss` dulls part of a surface (joints, worn spots).
- Flames made of voxels (`MaterialDef::burning`): they leap, lean in the
  wind, throw sparks and smoke, crackle, light what is near with a flicker
  and show in water, glass and polished floors. Embers burn with one too.
  `papinvox_core::lights::Flame`, `Engine::fires`, `Ambience::fire`.
- The `glass_hall` example: torches, a brazier, stained and frosted windows
  and a polished floor at dusk.
- A build tool's own catalogue page (`BuildTool::menu_title`, `menu_page`,
  `menu_button`, `Engine::open_build_menu`, `MenuPanel::hotspot`, `swatch`,
  `sprite`) and a curated tool row (`Engine::offer_tools`, `offers`,
  `under_build`): the row sits at the bottom centre with the B tab beside
  it, and tool names and hints show only after a change of tool.
- The axe blade turns in 15 degree steps with the wheel; a dotted line on
  the bark shows the cut and the axe in hand leans with it.
- MagicaVoxel glass and metal import as see-through and mirroring materials.
- Line, box, room and ball tools that build or dig between two clicks, with
  an outline and the size in metres; a fill tool for pits and trenches; redo
  on Ctrl+Y (`Engine::undo_last`, `Engine::redo_last`).
- Paint tool (`Engine::paint`) that recolours surfaces without changing their
  shape, a material picker on the middle button (`Engine::pick_material`;
  the blast moves to Backspace), and cut, fill, repaint and delete for the
  marked box (`Engine::box_op`), with its outline on screen.
- Inventory with 27 materials, field of view (`Controls::fov`) and flying
  speed in the settings, values that step down as well as up.
- `voxel-app`: a crate for building games on the engine. It provides a window,
  the fixed-step frame loop, built-in walk/fly and dig/build controls that can
  be switched off, and a `Game` trait with `start`, `tick`, `frame`, `key` and
  `mouse` hooks. `Engine` runs without a window, so game logic can be tested
  headless.
- Examples: `hello_valley` (the generated valley), `sandbox` (a world built in
  code, crates to drop, a column that grows tick by tick) and `headless` (game
  logic without a window).
- `World::with_chunks` and `World::fill_box` for building worlds in code.
- Runtime material registry: `material::register(MaterialDef)` adds a
  game's own materials (ids from 64) with density, friction and foliage;
  `lookup` finds them by key. Checkpoints (format v8) store the registered
  keys and refuse a save whose materials are not registered the same way.
- `voxel-app`: `Offscreen` (the frame loop drawn into a texture, with
  read-back), `run_engine` (run an engine built beforehand), `Engine::view`
  requests to the renderer, `Config::extra_looks`, `watch_looks`, `vsync` and
  `show_fps`.
- License files (MIT and Apache-2.0), contributing guide, code of conduct, security policy,
  architecture overview, roadmap, issue and pull request templates.
- CI builds the documentation with warnings as errors and runs the headless
  example.
- On-screen text and panels: `voxel_render::ui::Ui` (an 8×8 pixel font,
  rectangles, panels) drawn over the frame; `Engine::ui` in `voxel-app`.
  `Engine::status` messages show on screen and fade out.
- A pause screen: Escape stops the simulation and lists the controls,
  the built-in ones and the game's own (`Game::help`).
- Saves for every game: `Engine::save`, `load`, `save_to`, `load_from`, and
  F5 / F9 (`Controls::quick_save`). `Engine::generate` and `run` with
  `GenParams` record how the world was made, so its saves store only the
  changes; worlds built in code are saved whole (scene kind `Stored`).
- Sound: synthesised effects for digging, building, footsteps by ground
  material, jumps, landings, splashes and throws, placed by distance and
  direction (`voxel_app::audio`, on `cpal`). `Engine::play` for game sounds.
- The demo shows its counters in an on-screen panel (F10) instead of the
  window title.
- The game's own state in saves: `Game::save_data` / `load_data`
  (checkpoint format v9).
- Gamepads (`gilrs`, the `gamepad` feature): analog walking and looking,
  triggers dig and build, buttons map to the built-in keys.
- Sounds for loose pieces hitting the ground, by how hard and how heavy.
- Sound and gamepads are Cargo features (`audio`, `gamepad`), on by default.
- Turkish letters (ğ Ğ ş Ş ı İ) in the on-screen font.
- `glow_hunt`: a small complete game as an example.
- A guide to the appearance recipe language (`docs/APPEARANCE_RECIPES.md`).
- Light from glowing materials, with ray-traced soft shadows: one light per
  brick of glowing cells, laid out on a coarse grid; each pixel samples one.
  `Material::light`, `MaterialDef::glowing`, `FrameSettings::glow_lights`.
- Day and night: `voxel_app::DayNight` (`Engine::day`) moves the sun;
  dusk, a night sky with stars and the moon, moonlight.
  `voxel_render::sun_at` and `key_light`.
- Voxel clouds drifting with the wind, lit per face, with square shadows on
  the ground (`FrameSettings::clouds`, `wind`).
- Rain: GPU raindrops around the camera that stop on the ground, rings on
  the water, a grey sky and wet ground (`Effects::rain`,
  `FrameSettings::rain`).
- Demo keys: T / Y time of day, U the day running, I clouds, X rain, Z glow
  lights. `glow_hunt` starts at dusk and night falls while it is played.
- Whole objects: E lifts a flower, a mushroom, a stump or a bush out of the
  world into the hand, Q breaks one whole and nothing around it (undoable).
  `voxel_core::object` finds an object (the touching cells of one family:
  wood, foliage, flower, mushroom, reeds, or one registered material);
  `Command::Object`, `Engine::grab`, `break_object`, `object_at`.
- Water sounds: a splash with the plop of the cavity, spray, bubbles and
  drops falling back; swimming strokes; and beds that play while still
  water, flowing water or rain are nearby (`audio::Ambience`,
  `Engine::ambience`, `Water::flowing`).
- Grass and leaves sway smoothly in the wind: blades lean instead of
  stepping cell by cell, and leaf cells are drawn moved by a fraction of a
  cell (`FrameSettings::sway`).
- The object E or Q would take is outlined under the crosshair: the whole
  object in the world or the loose piece (`FrameSettings::highlight`,
  `voxel_render::Highlight`). `voxel_core::object::ObjectSearch` finds an
  object in steps of bounded work, a few frames for a big one.
- Dynamic resolution: the trace scale steps down when frames are slower
  than 60 FPS and back up when there is room, ignoring frames that are slow
  on the CPU (`Config::auto_scale`, on by default).
- Save slots: `Engine::save_slot`, `load_slot`, `list_slots` (newest first,
  with tick, play time and size) and `delete_slot` in `Config::saves_dir`,
  and a Saves page in the menu to name, save, load and delete them. Saving
  over a slot keeps the previous save as `<name>.vxs.bak`; a damaged or
  cut-short file loads from it (`Loaded::from_backup`, `SlotInfo::damaged`).
  F5 / F9 keep the same backup. Autosave every `Saves::autosave_minutes`
  (5 by default) of unpaused play, taking turns between two files.
- Key bindings (`voxel_app::bindings`): every built-in control is an action
  bound to up to two keys or mouse buttons and one gamepad button.
  `Bindings::add` gives a game its own actions, heard in the new
  `Game::action` hook. The Controls page rebinds them: press the new key,
  Escape cancels, a key another action uses swaps over.
- A settings file (`Config::settings`, `saves/settings.txt`): bindings,
  volumes, look speed, display scale, fullscreen, vsync, the render toggles
  and the autosave interval come back at the next start; `Engine::setting`
  / `set_setting` keep a game's own values there.
- `VoxScene`: whole MagicaVoxel files with every model placed by the scene
  graph (`nTRN` / `nGRP` / `nSHP`, frame-0 translation and rotation, hidden
  nodes and layers left out) and the materials (`MATL`, `MATT`).
  `VoxScene::material_def`, `look` and `import` turn them into registered
  materials (emission glows; metal, glass and roughness set density,
  hardness and friction), appearance recipes and a prefab; `VoxScene::write`
  writes one. `VoxModel::parse` reads files as before.
- Sound: muffled and lower under water, with a crossfade at the surface;
  reverb in enclosed spaces, its length from the size of the room measured
  with rays; sources behind terrain low-passed. `.ogg` and `.wav` files
  (`Engine::load_sound`, `play_clip`, `play_file`) and a streamed music track
  with fades (`play_music`, `stop_music`, a Music volume on the menu).
  Decoding uses `lewton` and `hound`.

- `Renderer::with_looks`: a renderer whose trace is compiled once, with
  the given appearance recipes, from and into an optional
  `wgpu::PipelineCache`; `Renderer::pipeline_cache_data` gives what the
  cache holds, to keep it for the next start.

### Changed

- The daylight under cover looks again for walls only in the 32 frames
  after the land changed (an edit, a body, the land past the grid), not
  every frame: 0.6 ms a frame less on a laptop GPU when nothing changes,
  walking in a window 14.7 down to 14.0 ms a frame (median). A shaft
  dug open and filled again lights and darkens the room as before,
  frame for frame.
- The ground keeps its sun shadows from the sun map while the day goes
  by: once the sun has turned 0.1 degrees a second map is traced for
  where it is now, an eighth a frame, and copied over the first. Before,
  every pixel cast its own ray to the sun whenever the sun moved: the
  shading pass 8.1 down to 3.5 ms at 1080p on a laptop GPU, frames
  walking at sunrise 16.5 down to 14.8 ms (median), frames over 20 ms
  32 to 107 down to 9 to 13 in 1,500. The second map takes 8 MB more (16 MB with glass).
- The grass scans every column again once the eye has climbed or
  dropped 6 m instead of 3, and reaches 14 m over where its rows were
  set instead of 8: full grass scans in a ride over hills 13 down to 6,
  the slowest effect frame walking 9.4 down to 4.4 ms.
- The far land in fine cells round the eye moving on no longer makes
  the grass scan every column on it again: the columns the old window
  reached keep their blades. Effect frames over 5 ms riding and
  flying 39 down to 19 to 23 in 3,000.
- The first frame after the camera jumps (a new start, a teleport) no
  longer takes 34 to 38 ms on a laptop GPU: the daylight under cover
  spreads 40 times then, and each time the same eighth of its points
  looked again for walls. Now a point looks once a round of 16 frames;
  that frame takes 19 to 22 ms.
- On Windows the threads of background land work (the parallel maps
  run under `gen::as_background`) give way to the frame's: their
  priority is below normal while they work, but for the land the
  simulation loads next (`Background::Ahead`), which a tick waits for. In fast flight over new
  land the frame's thread had waited for the cores up to half a second
  between frames; now at most 80 ms. Frames over 33 ms at 30 m/s: 6 to
  8 instead of 16 to 25 in 600, the slowest 62 to 87 ms instead of 212
  to 513.
- A focus whose nearest land is not made yet waits up to half a second
  for the generating threads (`Stream::made_around`) instead of having
  it made on the simulation's thread in the middle of a tick, and the
  next columns are made on the cores background work may use. In fast
  flight (30 m/s) the slowest tick takes 25 ms instead of 100 to 300,
  the slowest frame 80 to 100 ms instead of 290; riding at 12 m/s,
  frames over 33 ms drop from 22-39 to 10-19 in 900.
- The daylight on the sky probes under cover is found in a pass of its
  own (`cover_skylight`) instead of inside every probe's trace, whose
  registers it crowded: the sky probes over open land at 1080p take 0.7
  to 1.1 ms instead of 1.0 to 2.0, a frame 10.5 to 12.0 ms instead of
  11.5 to 12.7. The walk to the sky looks up each brick once for all its
  cells on the way.
- The grass over the near land crosses bricks without grass at once, as the
  scan in the box already did: rescanning it as the near land moves takes 3
  ms instead of 8 at the 99th percentile while walking, 9 ms instead of
  22 at worst; frames over 33 ms on a walk drop from 9 to 4 in 900.
- The axe no longer takes an angle: `Stroke::Hew`, `Command::Hew` and
  the hull's cut lose their `edge`, and the axe props and prompts that set
  it are gone. Old recordings with an angle still read.
- Chips thrown by digging and building scale with the cells changed, so
  a small cut no longer throws a large burst.
- The near land keeps the rock round anything dug past the box and round
  natural caves (`FarTerrain::hollow`), down to a chunk under them: the
  walls of a deep dig or a cave no longer open onto the sky.
- With no coarse levels built yet (a new world, a far jump) the box is
  traced to its end instead of to the camera's reach, so land past twelve
  metres no longer shows the sky. Coarse faces under a roof take their
  skylight from the daylight field, so a tunnel stays dark past the fine
  cells (shading in the open +0.1 ms).
- Daylight under cover blends its points without the walks to them where
  they hold about the same light: in a tunnel the sky probes went from
  2.9 to 0.9 ms a frame at 1440 x 810.
- `Gauge` has a `trend` (-1, 0, 1): a chevron at the end of its bar, up
  in mint while it fills, down in coral while it empties, so a player
  sees at once whether a fire or a roof works. The bar is 8 px shorter
  to leave it room. A game building a `Gauge` sets the new field.

- On-screen prompts follow the device used last. A paired pad lying idle
  (or a driver's virtual one) turned every prompt into pad buttons ("RT",
  "Down Up") for good while the player used keys and mouse, since its
  still sticks were read as use each frame. A pad now takes the prompts
  when a button is pressed, a stick leaves the dead zone or a trigger is
  pulled; a key, a mouse button, the wheel or moving the mouse gives them
  back (`Engine::keyboard_used`).

- `Engine::group_since` and `Engine::join_edits` take a step that is
  already a group in whole. Grouping two joined pairs, or joining a pair
  to the step before it, kept only the last op of each pair, so one undo
  left the others in the world.

- A window starts in a fraction of the time. The trace was compiled
  twice, first with the built-in recipes and again with the program's
  own (some 85 s on a laptop's RTX 3050 Ti, 60 of them the second time);
  it is now compiled once, and its pipelines are kept in the land cache's folder where the
  driver allows (Vulkan), checksummed and dropped past 48 MiB. The first
  view of a game came up 76 s after the start, now in 20 s at the first
  start and 8 s at the next (warm caches).
- A message said again once it has faded (a second refusal, a key
  pressed twice) shows again; it used to show only when the words changed.
- A felled tree tips over away from the blow, clears the crowns it
  brushes, sheds its leaves once it lies and its twigs rot away
  (`papinvox_core::fall`). A trunk cut through that only leans on a
  neighbour by a few branches tears free (`support::fell`). Pieces that
  lie still settle and stop costing physics time. Saves are format 14.
- Grass no longer floats where the ground under it was dug or built over,
  and the water surface no longer shows repeating stepped waves.
- Caves and closed rooms are dark: daylight under cover spreads from the
  openings (`World::open_sky`) instead of lighting everything below ground.
- Glass costs less where it is not in view: a scene with windows draws at
  8.5 ms until panes come near; two full-screen panes of ruby glass take
  26.5 ms at 1440x810 on an RTX 3050 Ti Laptop, down from 47.2 ms.
- Brick mortar sits two cells deep, so the courses read in relief from
  across a room and not only up close.
- `material::emitters` is now `material::glows` and lists flames and finishes
  next to light; `Ambience` and `BrickLight` have new fields.
- Light from glowing cells uses an even noise pattern, so its soft shadows
  settle with less grain.
- The axe takes several blows (`Stroke::Hew`, `Command::Hew`). Each one
  knocks a few chips out of a trunk, log or hull, so the notch grows little
  by little and shows pale fresh wood (`HEARTWOOD`, material catalog 9). Once too little wood is left, the
  rest tears along its grain and leaves splinters. Right click swings harder.
- The grapple and the tow rope draw a twisted line that flies out, sags,
  drapes over the ground and reels back in, instead of a dotted one.
- Sculpting follows the look (`Stroke::Sweep`): a pulled ledge bends with the
  crosshair and joins the ground below, and a tunnel turns with the view.
- Dynamic resolution is on by default and goes by the GPU's own frame
  time (timestamps read back without waiting), so waiting for the display
  no longer counts as a slow frame: on an RTX 3050 Ti Laptop at 1080p the
  game runs at 64–76 FPS at 67–75 % instead of 29 FPS at full size.
  `Config::target_fps` sets the rate it aims for. The settings file keeps
  the chosen scale, not the one it was at.
- Upscaling (render scale below 1): the history is read with a
  Catmull-Rom filter and, while the view moves, clipped to the spread of
  the traced colours; pixels with no history take a weighted blend of the
  samples round them instead of a bilinear lookup; the image is sharpened
  in proportion to the upscaling. At 75 % the edges are as strong as at
  full size (they were 20-35 % weaker, and blurred while turning) and the
  still view flickers less than at full size. About 0.5 ms more GPU time.
- The search for what a cut left hanging runs on another thread, on a
  snapshot of the world (chunks are now shared copy-on-write, so the
  snapshot costs about 2 ms for 45 000 chunks): cutting the 2.3 million
  cell plane tree at 2.5 cm costs the simulation thread 1-3 ms a tick
  while the search runs instead of 7-36 ms. What it finds leaves the world
  one tick after the search ends. `Sim::support_jobs` returns
  `SupportRecord`s.
- Cell sets of the search are bit masks of bricks: the search itself is
  about 10 % faster.
- A felled big tree no longer stalls the tick it leaves the world in:
  its bodies are built, and the clearing of its cells worked out on
  copies of the chunks, on other threads over the next ticks; the tick
  then swaps the written chunks in and keeps the record made ahead
  (chunks changed in between are written as usual, with the same result).
  With ticks at 60 Hz, the longest tick after cutting the 2.3 million
  cell plane tree at 2.5 cm is 12-13 ms instead of 65-110 ms (the tick
  it falls in: 8-10 ms); the tree falls five ticks later
  (`sim::PUBLISH_DELAY`). `World::prepare_runs`,
  `World::apply_prepared`. Packed bricks unpack in one pass.
- The collider of a big detached part is built with its body, off the
  simulation thread; a change on dry land with no water near skips the
  water update (felled plane tree: water 7 ms to 1-2 ms, collider sync
  9-14 ms to 5-7 ms on the tick it falls).
- A window's grid takes a big detached part's bricks encoded for the GPU
  on the build thread (`Sim::encode_bodies`, `Sim::take_ready_bricks`,
  `GpuGrid::encode_body_bricks`, `GpuGrid::set_bodies_prepared`): the
  frame the plane tree falls in spends 5-7 ms on it instead of 13-19 ms.
- A rigid body keeps its cells in 8³ bricks over its box, the all-air
  bricks not stored (`body_cells::BodyCells`, `VoxelBody::cells`): a
  felled plane tree at 2.5 cm takes 7.3 MB instead of 42 MB. Saves are
  unchanged.
- Sunlight on the sides of blocks and on leaves near the eye is read from
  the sun's shadow map, as on the ground, instead of tracing a ray for each
  pixel (about 1 ms less GPU time at 1080p on an RTX 3050 Ti Laptop; the
  shadows look the same).
- A felled big tree leaves the world faster: the cells are cleared without
  a set lookup per row and without copying bricks that are already empty
  (35-44 ms to 28 ms for a plane tree of 2.3 million cells at 2.5 cm).
- Vsync uses mailbox where the display offers it (no tearing, no queue of
  old frames); frames are limited to the display's refresh rate when
  nothing else holds them back (`Config::max_fps`). The title shows the
  scale and the GPU time.
- Fast flight (Shift) is 20 m/s (`Controls::fly_fast_speed`) instead of
  49: the land past the world's start loads ahead of the eye at that
  speed with full detail all the way, where at 49 m/s 944 columns were
  made on the spot.
- Crates renamed to papinvox-core, papinvox-render, papinvox-app and
  papinvox-demo; `voxel-core` is taken on crates.io.
- The determinism check is an example of `papinvox-core`
  (`cargo run --release -p papinvox-core --example determinism`) instead
  of a `headless` binary, so the library installs no program.
- The README is short; the full feature list, the demo's controls and tools
  and the guide to making a game are in `docs/FEATURES.md`, `docs/DEMO.md`
  and `docs/GAMES.md`. Each crate has its own README and license files.
- The project is dual licensed under MIT OR Apache-2.0.
- The demo is now a game on `voxel-app` (its own window loop, input and
  renderer set-up are gone); the scripted play run uses `Offscreen`.
- Messages, errors and material names are in English.
- Leaf masses have lobes and bays instead of being round (generator v6).
- Digging into a large loose piece no longer stalls the game: only the
  cells around the cut are searched to find what broke off (80 → 13–28 ms
  for a fallen tree), and its lights are found while it is encoded.
- Many loose pieces: they fall asleep sooner once nearly still, parts of
  at most a 10 cm cube crumble instead of becoming bodies, and the frame
  loop drops ticks past 25 ms in a frame rather than freezing.
- A click that throws the piece in hand no longer digs into it while the
  button is held.
- Grass no longer disappears under a block placed above it: the scan for
  grass looks past solid cells up to 2 m thick.
- Water sounds are brighter (splash, swimming strokes, the still and
  flowing water beds), without the low rumble.
- A cut tree tips over from its foot as it comes loose
  (`VoxelBody::felling_tip`), so it is down in about 2.5 s instead of
  balancing on its stump for five.
- The demo's F5 / F9 use the engine's saves; the replay text file is no
  longer written next to the checkpoint.
- Files: the shaders are in `voxel-render/src/shaders/`, the default
  recipes in `voxel-render/assets/looks.txt` and the forest model in
  `voxel-core/assets/` (each crate holds what it embeds); the renderer and
  the demo are split into modules; `ARCHITECTURE.md` and `ROADMAP.md` moved
  to `docs/`.
- Hills and trees past the editable grid shade the ground, the leaves and the
  sunlit haze: no more glow through a hill, nor flat, bright crowns outside
  the starting area. The haze round a low sun no longer hides the land behind
  it. A world starts at 16:00, with the sun over the western hills.
- Light through leaves fades with the thickness of the crown and keeps its
  creases, instead of one flat bright colour towards the sun; the shadow of a
  far hill ends softly across trees and ground.
- `Engine::hud_free_top_left`: where a game's own panel clears the status card.

## 0.1.0

The engine as developed up to this point: direct voxel ray tracing, packed
brick storage, a generated valley with seven kinds of tree, editing,
structural support, voxel rigid bodies, volumetric water, GPU particles and
grass, deterministic simulation with replays and checkpoints, and a walking
player.
