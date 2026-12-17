# Appearance recipes

A material's id says what it *is*: its density, whether it blocks light, whether grass grows through it. How it *looks* is a separate **recipe**, written in a small language and compiled into the ray-tracing shader. The recipes the engine ships with are in [`looks.txt`](../crates/papinvox-render/assets/looks.txt). A game adds its own in `Config::extra_looks`, and the demo reads another file with `--looks my_looks.txt`.

A recipe runs once at the centre of every visible cell. A cell therefore always has a single colour, but the patterns (noise, stripes, checkers) run on across cells, bricks and chunks as if the world were one block of material. Materials without a recipe keep the colour from the material catalog.

## Contents

- [A first recipe](#a-first-recipe)
- [The file](#the-file)
- [Inputs](#inputs)
- [Numbers, sizes and colours](#numbers-sizes-and-colours)
- [Operators and fields](#operators-and-fields)
- [Functions](#functions)
- [Outputs](#outputs)
- [Gradients](#gradients)
- [Worked examples](#worked-examples)
- [Errors and reloading](#errors-and-reloading)
- [Cost](#cost)

## A first recipe

```text
look grass {
    albedo = base * (0.8 + 0.4 * noise(cell, 20cm))
}
```

This recipe takes the catalog colour of `grass` (`base`) and makes it lighter and darker in soft blobs about 20 cm across.

## The file

A file holds two kinds of block, in any order: `gradient` lines and `look` blocks. `#` or `//` starts a comment that runs to the end of the line, except where `#` begins a colour such as `#a0c060`.

```text
gradient moss = 0 #2b5a2e, 0.6 #3f8a45, 1 #79b95a

look leaves_pink, leaves_copper {        # one recipe for two materials
    let n = noise(cell, 10cm)
    albedo = base * (0.8 + 0.4 * n)
}
```

- `look key, key, ... { ... }` names one or more materials by their **key** in the catalog (`stone`, `grass`, `planks`, and so on), including materials a game registered with `material::register`. A material can have only one recipe.
- Inside a block, every line is a statement:
  - `let name = expression` defines a local value. Assigning a `let` name again (with or without `let`) gives it a new value of the same type.
  - `albedo = expression` sets the colour.
  - `emission = expression` sets the light the cell gives off.
  - `gloss = expression` dulls part of a polished material.

  Statements end at the end of the line or at `;`.

## Inputs

| Name | Type | What it is |
| --- | --- | --- |
| `cell` | vec3 | Centre of the cell, in world cells. On a piece that broke off and moves, the position is fixed to the material, so the pattern travels and turns with it. |
| `face` | vec3 | Local face normal before rotation. Use it to orient a grain along a beam. |
| `normal` | vec3 | Face normal in world space. |
| `surface` | vec3 | Continuous hit point for custom materials. The shipped recipes use `cell` to keep the face pixelated. |
| `base` | vec3 | The material's catalog colour (linear). |
| `time` | number | Seconds since start. A recipe that reads it is animated: its cells are treated as changing every frame. |
| `res` | number | Cells per 10 cm (1 at 10 cm voxels, 4 at 2.5 cm). |
| `pi` | number | 3.14159… |

## Numbers, sizes and colours

- **Numbers** are plain: `0.5`, `3`, `.25`.
- **Sizes** take a unit: `m`, `cm` or `mm`. The value becomes a number of cells at the current voxel size, so `noise(cell, 20cm)` makes blobs 20 cm across at any resolution. A number without a unit stays as it is.
- **Colours** are written `#rrggbb` (sRGB, like on the web) and become linear values. Every colour inside a recipe is linear, including `vec3(1, 0.85, 0.55)`. A colour picked in an image editor therefore belongs in `#rrggbb` form.

## Operators and fields

- `+ - * /` work on numbers and vec3s, and a number mixes with a vec3 component-wise (`base * 0.8`). `-x` negates.
- `v.x`, `v.y`, `v.z` read one component of a vec3. `.r`, `.g`, `.b` are the same thing.
- Parentheses group as usual.

## Functions

| Function | Gives | Notes |
| --- | --- | --- |
| `noise(p, size)` | number 0..1 | Smooth 3D noise: blobs about `size` across, with finer detail inside. It repeats every 4 × `size`, at an angle to the grid so the repeat does not line up with it. Far away it fades to its average instead of flickering. |
| `chips(p, size)` | 0 to 1 | One random value per angular fragment about `size` wide: rock facets, pebbles, bark plates. It never repeats, and fades to 0.5 once a fragment is smaller than a pixel. |
| `seams(p, size)` | 0 and up | 0 on the border between the same fragments, rising inwards. Use it for cracks and gaps. It fades to 0.3 far away. |
| `flecks(p, size)` | 0 to 1 | Irregular grains sampled in blocks of the given size. The value fades to the mean once a grain becomes too small to resolve. Stretch the input along an axis to make wood fibres. |
| `checker(p, size)` | 0 or 1 | 3D checkerboard of blocks `size` wide. It fades to 0.5 once a block is smaller than a pixel. |
| `hash(p)` | number 0..1 | A random value per whole cell of `p`. `hash(cell)` varies cell by cell; `hash(floor(cell / 2.5cm))` varies in 2.5 cm blocks. |
| `gradient(name, s)` | vec3 | The colour at `s` (0..1) on a [gradient](#gradients) defined above the recipe. |
| `hsv(h, s, v)` | vec3 | Hue (0..1, wraps), saturation and value, giving a linear colour. |
| `vec3(x, y, z)`, `vec3(a)` | vec3 | Builds a vector; one number fills all three. `rgb(...)` is the same. |
| `mix(a, b, t)` | as a, b | Linear blend: `a` at t = 0, `b` at t = 1. |
| `clamp(x, lo, hi)` | as x | Keeps x between lo and hi. |
| `smoothstep(lo, hi, x)` | as x | 0 below lo, 1 above hi, a smooth S between. |
| `step(edge, x)` | as x | 0 below edge, 1 from it on. |
| `min(a, b)`, `max(a, b)`, `pow(a, b)` | as a, b | |
| `dot(a, b)` | number | Dot product of two vec3s. |
| `length(v)` | number | Length of a vec3. |
| `sin`, `cos`, `abs`, `fract`, `floor`, `sqrt`, `exp` | as the argument | One argument, number or vec3. |

When a function takes two or three values and one of them is a vec3, the numbers are widened to vec3.

## Outputs

- `albedo`: the surface colour, linear RGB. Before the recipe runs it is `base`, so a recipe that only sets `emission` keeps the catalog colour.
- `emission`: light the cell gives off, linear RGB, added on top of the lit colour. It starts at zero. Values above 1 glow brighter and feed the bloom.
- `gloss`: a number from 0 (dull) to 1 (as polished as the material is). It starts at 1 and only matters for a material registered with `MaterialDef::polished`: `gloss = 1 - joint` keeps the mortar between polished tiles dull.

A statement can read `albedo` or `emission` once they are set, for example `emission = albedo * 0.3`.

## Gradients

```text
gradient name = position #colour, position #colour, ...
```

Positions run from 0 to 1 and must not go down. Between two stops the colour is blended linearly; before the first and after the last stop the end colours hold. A gradient may continue over several lines after a comma. A file can have up to 64 gradients, and a recipe can use only the gradients defined above it.

Gradients are the easiest way to get natural colour: feed noise into one, `gradient(stone_g, noise(cell, 25cm))`, and the result stays within a chosen palette.

## Worked examples

### Copper with a patina

From [`sandbox.rs`](../crates/papinvox-app/examples/sandbox.rs), for a material the game registered as `copper`:

```text
gradient patina_g = 0 #8a4f2a, 0.55 #b8743e, 0.8 #5f9a7c, 1 #7fc0a0

look copper {
    albedo = gradient(patina_g, noise(cell, 8cm) * 0.85 + hash(cell) * 0.15)
}
```

- `patina_g` runs from dark copper through bright copper to two greens. The greens sit at the top, so only the highest noise values turn green.
- `noise(cell, 8cm)` gives patches about 8 cm across. Most of the surface is copper, with green where the noise is high.
- `hash(cell) * 0.15` adds a little cell-to-cell grain, so flat faces do not look airbrushed. The weights add up to 1 and keep the value in 0..1.

### A lantern that flickers

```text
look lantern {
    albedo = vec3(1.0, 0.85, 0.55)
    emission = vec3(1.0, 0.7, 0.35) * (0.9 + 0.1 * sin(time * 3))
}
```

`emission` makes the lantern bright on screen. Because it reads `time`, it counts as animated. Emission in a recipe does not light anything around it: a material casts light when it is registered with `MaterialDef::glowing` (or has `light` set in the catalog), as the sandbox's lantern is.

### Bricks that stand out

`relief` sinks the surface by a depth, in whole voxels:

```text
look brick {
    let row = floor(cell.y / 8.75cm)
    let run = cell.x / 23.75cm + row * 0.5
    let left = min(fract(run), 1 - fract(run)) * 23.75cm
    let top = min(fract(cell.y / 8.75cm), 1 - fract(cell.y / 8.75cm)) * 8.75cm
    let gap = 1 - step(0.9cm, min(left, top))
    relief = gap * 3cm + 1cm * step(0.6, hash(vec3(floor(run), row, 9)))
    albedo = mix(#b25636, #8f7a62, gap)
}
```

- Near the camera the ray goes on into the sunken voxels, so a joint has sides, a floor and a shadow. The depth is rounded to whole voxels and stops at 4 of them.
- Only the picture changes. Digging, walking and the world itself still use the flat face, and the outline of a block stays straight.
- The lines above `relief` run again for each voxel that comes into view. Put `relief` as early as you can, and the lines that only give colour below it.
- It fades out as a voxel shrinks to about a pixel, so give the gaps their own colour too.

### Trodden earth

A shorter form of `path` in the shipped `looks.txt`:

```text
look path {
    let wear = noise(cell, 1.4m) - 0.5
    let grit = noise(cell, 21mm) - 0.5
    let id = chips(cell, 53mm)
    let stone = step(0.93, id) * smoothstep(0.08, 0.2, seams(cell, 53mm))
    let earth = gradient(path_g, 0.52 + wear * 0.36 + grit * 0.36)
    albedo = mix(earth, gradient(stone_g, 0.7 + grit * 0.4), stone * 0.7)
}
```

- `wear` drifts over metres and `grit` varies every cell or two. Keep the weight of each soft layer low: one strong soft layer looks like a stain.
- `chips` gives every 5 cm fragment its own random value. `step(0.93, id)` picks about one in fourteen as a small stone.
- `seams` is 0 at the edge of a fragment, so `smoothstep` trims the stones and leaves earth between them.

## Errors and reloading

A mistake is reported with its line and column, for example `2:12: unknown function 'nosie'`. Some other messages:
- `no material 'x'`: the key is not in the catalog, or the material was not registered before the renderer started.
- `no gradient 'x' above this line`
- `'x' changes type`: a `let` value was a number and is now a vec3.
- `unknown unit 'in' (m, cm or mm)`

The demo watches its recipe file and swaps the new recipes in as soon as the file is saved; a game gets the same with `Config::looks` and `Config::watch_looks`. When a new version does not compile, the message is printed and the last good recipes stay on screen. In the demo, M switches all recipes off to show the catalog colours.

## Cost

All recipes compile into one `switch` in the trace shader, and only the visible cell's case runs. Flat recipes cost little. `relief` costs more the more of the screen is close to the camera: rock filling a 1280 × 720 view traces in 5.8 ms instead of 4.5 ms on an RTX 3050 Ti, soil in 4.6 ms instead of 4 ms, a brick wall in 2.7 ms instead of 2.1 ms. The depth of a surface voxel is worked out once and kept in a cache for the frames that follow, so a long recipe costs no more than a short one while the camera stands still. A relief that reads `time` cannot be kept and is worked out for every pixel. `noise` is one texture read; `checker`, `hash` and the arithmetic are a few instructions each. `chips` and `seams` look at eight neighbouring fragments with arithmetic only; they cost more than `noise`, so use a few per recipe. `chips` and `seams` with the same arguments share one search.
