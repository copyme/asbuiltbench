# asbuiltbench

Turn an IFC building model into simulated laser-scan point clouds where **every
point is labelled with the element it came from**, then score a detection method
against them. Built on [HELIOS++](https://github.com/3dgeo-heidelberg/helios).

Real scans carry no such labels, and for a 2000-element building nobody is going
to annotate them by hand. Here each IFC element becomes its own scene part and
the simulator records that part's id on every return — so the benchmark's answer
is known by construction rather than by annotation.

## What it does

**Extracts** each IFC element as its own mesh, keeping the original face
polygons instead of triangulating them, and shifts georeferenced models so
float32 tools don't collapse them.

**Fabricates a plausible as-built model** — elements displaced off their
gridlines, leaning out of plumb, cast the wrong section — either at real
construction tolerances (~25 mm, EN 13670 / ACI 117) or exaggerated enough to be
unmistakable in a scan. Only some elements are touched, and every change is
recorded exactly.

**Reconstructs the construction sequence** from the geometry, working out which
element bears on which so columns precede the slabs they carry, then produces
the model as it stood on any given day. Reads `IfcTask` dates if the model has
them.

**Plans where to put the scanner**, following Noichl et al. (2024): candidate
stations on every standable surface, ray-cast visibility, the published quality
criteria (range, incidence angle, point density), and a minimal set chosen by
greedy or oscillating search.

**Simulates the scan** with a FARO Focus S 350 profile built from the published
tech sheet, choosing indoor or outdoor settings per station automatically, and
collects the result as one labelled cloud — optionally with exact per-point
surface normals, which the simulator itself does not provide.

**Scores any detection method** against the result: detection, point labelling,
translation, rotation, dimension and deviation flagging, each 0–100, written to
CSV and Excel. Method-independent by construction — a method takes part by
naming elements and saying what it found.

Each stage is optional and they compose: skip the deviations for a
purely-geometric detection test, skip the schedule for a finished building, or
use the extraction alone to get per-element meshes out of an IFC.

---

## Installation

HELIOS++ comes from conda-forge — it is not on PyPI:

```bash
conda create -n helios python=3.12
conda activate helios
conda install -c conda-forge helios          # or: mamba install -c conda-forge helios
python -m pip install -e ~/Claude/Projects/autohelios   # this package + deps
python -m pip install openpyxl                         # optional: .xlsx reports
```

Installing with `-e` puts `asbuiltbench` on the path from any directory, which
matters because the benchmark is usually run from the *detection method's*
working directory, not from here. Without it, `python -m asbuiltbench` only
works when the parent of the package directory happens to be on `sys.path`;
`PYTHONPATH=~/Claude/Projects/autohelios python -m asbuiltbench ...` is the
one-off equivalent.

Check it worked:

```bash
helios --test                                # runs HELIOS++'s own test suite
echo $?                                      # 0 means everything passed
python -c "import ifcopenshell; print(ifcopenshell.version)"
```

`helios --test` prints a list of `[PASSED]` checks (ray intersection, scene part
splitting, asset loading and so on) and is the proper way to confirm the install.
For the option list use `helios -h` — the short form; `--help` is not recognised.

Use `python -m pip`, not a bare `pip` — in a conda environment a bare `pip` can
install into a different Python than the one you are running, and the package
will then report that `ifcopenshell` is missing even though pip says it is
installed.

There is no HELIOS++ directory to configure. The conda package puts `helios` on
your path and ships no asset files; the `scan` step builds a self-contained
workspace and points HELIOS++ at it.

## The pipeline

```bash
# 1. IFC -> one PLY per element, plus elements.csv (IFC GlobalIds, classes)
python -m asbuiltbench ifc-to-ply model.ifc -o As_Designed/

# 2. optional: as-built version with per-element deviations
python -m asbuiltbench deviate As_Designed/ -o As_Built/ \
    --ruleset detection_test --seed 42

# 3. optional: construction schedule, and the model at a point in time
python -m asbuiltbench schedule As_Built/ --ifc model.ifc \
    --at 60 --at 200 --at 400 --epoch-dir epochs/

# 4. where to put the scanner
python -m asbuiltbench plan As_Built/ -o positions.txt \
    --coverage 0.9 --min-separation 8

# 5. simulate, and collect labelled point clouds
python -m asbuiltbench scan As_Built/ positions.txt \
    --workspace helios_ws --job-name demo --density fast --run
```

**Every stage takes a sceneparts directory and produces one**, so steps 2 and 3
are optional and the argument to the next stage is simply whatever the last
stage you ran produced:

| stages you ran | argument to `plan` and `scan` |
|---|---|
| 1 only | `As_Designed/` |
| 1, 2 | `As_Built/` |
| 1, 2, 3 | `epochs/day_200/` |
| 1, 3 | `epochs/day_200/` (schedule applied to `As_Designed/`) |

Both `plan` and `scan` must be given the **same** directory — the planner works
out where the scanner can see from, so pointing it at different geometry than
the simulation would place stations against a building that isn't the one being
scanned.

Add `--progress` for a live bar, `-q` to silence it. Ctrl+C stops cleanly at the
next element and keeps what it has.

---

## 1. `ifc-to-ply` — extract the geometry

One PLY per IFC element, plus `elements.csv` mapping each file to its IFC
GlobalId, class and name.

**Face polygons are preserved.** IfcOpenShell normally returns triangles; a flat
6-face wall becomes 36 of them, coplanar edges appear as fake geometric features,
and any per-face reasoning has to undo the split. This uses IfcOpenShell's
polyhedral output instead, so a quad stays a quad. Curved surfaces still
tessellate — `--linear-deflection` controls how finely (1e-3 default; raising it
to 5e-3 collapsed a round column to a square, so only ever lower it).

**Openings.** A wall with a window is a face with a hole, which PLY has no
concept of. `--hole-policy` decides:

| policy | what it does |
|---|---|
| `bridge` (default) | stitches the hole into the outer boundary — correct area, renders everywhere |
| `outer` | drops holes; the window gets filled in |
| `triangulate` | triangulates only the faces that have holes |

**Georeferenced models get shifted.** Projected coordinates (easting in the hundreds of thousands is
typical) are fine in the double precision written here, but most mesh
tools store float32, where the spacing at that easting is 6 cm while elements are
as small as 9 mm. Measured: 890 of 39,652 faces collapsed to zero area, which is
what MeshLab reports as "degenerated faces". `--origin auto` (default) subtracts
a rounded offset when coordinates exceed 10 km, records it in `origin.json`, and
the collapse count goes to zero. Fully reversible.

Output is ASCII PLY (`--binary` for the compact form). Degenerate slivers from
IfcOpenShell are dropped and counted.

---

## 2. `deviate` — make the building differ from the design

Per element, at most: a horizontal displacement, a vertical one, a tilt, a spin,
and independent scaling of its thickness / width / length. Only a fraction of
elements are touched.

Tilt is applied about the element's **base**, not its centre — a column leans
from where it is cast in, so the top swings and the base stays put. Scaling uses
the element's own axes, so "narrower column" doesn't also mean "shorter column".

| | column XY | column Z | tilt | section | elements touched |
|---|---|---|---|---|---|
| `as_built` | ≤25 mm | 0 | ≤0.5° | ±2% | ~31% |
| `detection_test` | ≤500 mm | 0 | ≤2° | ±10% | ~31% |

`as_built` is real construction tolerance (EN 13670 / ACI 117 territory) — use it
to ask whether a method can *measure* as-built error. Those deviations are
mostly sub-centimetre and at or below the scan's noise floor at range.
`detection_test` is deliberately visible — use it to ask whether a method
*detects* displaced objects at all. Vertical movement is zero for columns and
walls: an element can be set out off its gridline, it cannot float.

`--probability-scale` changes how many elements are affected (0 = none),
`--seed` makes it reproducible.

**Storage.** Only the changed meshes are written, into `As_Built/parts/`, with a
`layer.json` naming the base directory. The other ~69% resolve through to
`As_Designed/`, which is never modified. On a ~1900-element model with 600 deviated,
that is 600 stored meshes instead of 1918 — under half the disk. Every stage accepts a layer
exactly like a plain directory; `--full-copy` opts out.

<details>
<summary>Why deviations are baked into the meshes, not into HELIOS++ scene transforms</summary>

HELIOS++ scene parts accept `translate`, `rotation` and `scale` filters, so the
obvious approach is to leave the meshes alone and write the deviation into
`scene.xml`. Four reasons that doesn't work here:

1. **Rotation turns about the scene origin, not the element.** A 2° tilt applied
   to an element 100 m from the origin swings it several metres sideways instead
   of leaning it in place. A base-pivot tilt would need translate-rotate-
   translate, which the filter chain can't express cleanly per part.
2. **Scale is uniform and origin-centred.** Cross-section deviation means
   scaling thickness while leaving length alone, in the element's own frame. One
   scalar about the scene origin scales the column's height along with its width,
   and moves it at the same time.
3. **The planner would see the wrong building.** Viewpoint planning computes
   occlusion from the meshes. If deviations lived only in `scene.xml`, the
   planner would place stations against as-designed geometry while HELIOS++
   scanned as-built — a column that moved 0.5 m would still be treated as
   visible from a station it no longer faces.
4. **There would be no as-built model to look at.** Nothing to open in a viewer,
   diff, or hand to a colleague; the as-built state would exist only inside an
   XML file that only HELIOS++ interprets.

</details>

---

## 3. `schedule` — build it in the right order, scan it part-built

Reads `IfcTask`/`IfcTaskTime` from the model if present (most models have none)
and otherwise infers a schedule from the geometry. `--at DAY` writes the
sceneparts that exist on that day.

**Support order is geometric, not by class.** Element B is supported by A when
A's top meets B's underside and their footprints overlap — so *this* column comes
before *that* slab, and it applies to every pair. Measured on a multi-storey
steel-and-concrete model: 8766 support relations across 33 class pairs (wall→slab, beam→slab, slab→wall,
slab→column, column→beam, wall→wall …), all respected, zero violations. Class
order only breaks ties within a storey.

**No partial construction.** An element is present or absent — nothing is
half-built. Splitting a half-poured slab along a plausible pour line is a
modelling problem in its own right and would produce ground truth nobody could
check.

Useful knobs: `--crew-size` and `--duration-scale` set the pace (not the order),
`--support-tol` how close two elements must be to count as bearing on each other,
`--level-tol` the minimum storey separation.

> **Join on `master_id` or `global_id`, never `part_id`.** Scene part ids come
> from sorted filenames, so when elements are absent everything after them
> renumbers. Between two consecutive epochs, *every* element changed `part_id`
> (959 of 959) while `master_id` changed for none. Both are in every epoch's
> `links.csv` and in `ground_truth.csv`.

---

## 4. `plan` — where to put the scanner

Implements the scan planning of Noichl et al. (2024): sample the surfaces that
must be covered, treat everything as an occluder, put candidate stations on every
standable surface at scanner height, test visibility, apply the quality criteria
(range 1.5–50 m, incidence ≤70°, ≥2500 pts/m²), and select a minimal set.

Output is a commented `positions.txt` that `scan` reads directly. You can also
write one by hand — `name x y z` per line, `z` being the height of the scanner's
mirror.

Knobs that change the result:

| flag | effect |
|---|---|
| `--coverage` | target fraction, of *reachable* surface by default |
| `--min-separation` | forbid stations closer than this |
| `--spacing` | candidate grid resolution; cost grows with its square |
| `--heights` | scanner heights, repeatable — one per storey level you want |
| `--classes` | which IFC classes must be covered (`all` for everything) |
| `--algorithm` | `oscillating` (default) or `greedy` |

**Read the coverage report, not just the position count.** It states how much
surface is *unreachable* from any candidate — the real ceiling. On a real multi-storey model that was ~20–30%, largely slab soffits that need a station on the level
below, so adding a second `--heights` value matters more than adding stations.

It also prints the redundancy distribution and names the worst-covered elements:

```
  redundancy (stations seeing each m2):
     0 x :  43.5%      1 x :  31.0%     2-3 x :  20.3%
   4-7 x :   3.9%     8+ x :   1.4%
  elements under 50% covered: 328 of 619
    IfcSlab_Floor_150mm_THICK_R.C._SLAB_-_SLOPE_...   0.0% of 382.2 m2
```

Coverage is uneven by nature: the search counts a surface as done the moment one
station sees it, with no term for seeing it *well*. Note also that only 5.3% of
surface is seen by 4+ stations — dense patches in a rendered cloud are mostly the
1/d² falloff *within* one scan, not overlapping scans.

Stations do cluster, and that is mostly legitimate — forcing them apart costs
real coverage, because columns and slabs occlude enough that two positions 5 m
apart see different things:

| `--min-separation` | stations | % reachable covered |
|---|---|---|
| 0 m | 70 | 75.2% |
| 8 m | 61 | 70.4% |
| 15 m | 33 | 51.6% |
| 25 m | 18 | 35.1% |

Around 8 m is usually the right trade. These are heuristics, not optima — against
an exact solver the published comparison finds them 1–2 stations short of optimal
about half the time.

---

## 5. `scan` — simulate and collect

Assembles a self-contained workspace and runs HELIOS++:

```
helios_ws/
  data/scanners_faro.xml        FARO Focus S 350 profile (shipped)
  data/platforms_tls.xml        tripod (shipped)
  data/sceneparts/<job>/*.obj   converted from your PLY
  data/scenes/<job>/scene.xml   + links.csv, ground_truth.csv
  data/surveys/<job>/survey.xml
  output/<job>/<timestamp>/     HELIOS++ writes here
```

There is no HELIOS++ install directory to configure. `conda install -c
conda-forge helios` puts `helios` on the path and ships no assets; everything
needed is in the workspace and passed with `--assets`.

**Indoor and outdoor stations get different settings**, decided automatically
from whether a position sits in enclosed space:

| | resolution | vertical field | azimuth |
|---|---|---|---|
| indoor | 1/4 (6.1 mm @10 m) | −60°…+90°, full dome | full 360° |
| outdoor | 1/2 (3.1 mm @10 m) | −30°…+60° | only the sector containing the building |

Outdoor uses a *finer* angular step because the binding case is 50 m range, where
1/4 drops to ~1060 pts/m² and misses the density requirement. Outdoor legs sweep
only the azimuth that actually subtends the building, which turns a 12-minute leg
into a typical 2–3 minute one.

### Output size — read this before a long run

Point count is quadratic in the angular step, and the standards-compliant setting
is enormous: **2.7 GB of ASCII per indoor scan, 6.5 GB per outdoor one**. Forty
stations at `survey` density is a few hundred GB. `--density` picks a level and
the command prints the estimate before running:

| level | indoor | outdoor | ASCII/scan (indoor) | density at max range |
|---|---|---|---|---|
| `preview` | 1/20 | 1/20 | 0.11 GB | 472 pts/m² |
| `fast` | 1/16 | 1/10 | 0.17 GB | 738 pts/m² |
| `balanced` | 1/8 | 1/5 | 0.68 GB | 2951 pts/m² indoor |
| `survey` (default) | 1/4 | 1/2 | 2.71 GB | meets 2500 |

`survey` is the only level meeting the point-density requirement; coarser levels
say so in their output rather than quietly claiming a standard they don't meet.
`preview` is ~53× smaller overall. For bulk training data, `fast` is usually
right — per-point labels are unaffected by density.

The scanner profile models a real FARO Focus S 350 from its published tech sheet.
Two settings are deliberate and worth knowing: beam divergence is entered as the
1/e² full angle (0.42 mrad, not the datasheet's 0.3 mrad at 1/e), and returns are
capped at one per pulse because the Focus is a phase-shift instrument that
physically cannot resolve multiple returns — without that cap the simulation
produces clean multi-return edges a real Focus never delivers.

---

### Merging the per-position files

HELIOS++ writes one ASCII file per scan position. `scan` converts them to PLY
and, by default, also writes a merged cloud:

```
output/<job>/<timestamp>/ply/
  <job>_merged.ply              all positions, one cloud
  <job>_points_per_object.csv   per-object point counts and mesh paths
```

`collect` also deletes the zero-length `legNNN_trajectory.txt` files HELIOS++
leaves behind. A tripod is a *static* platform, so there is no trajectory to
record, but one empty file per leg is created regardless — a hundred stations
means a hundred of them. Only zero-length files are removed; `--keep-empty`
disables this.

Only the merged cloud is written by default — the per-station clouds are
recoverable from it at any time through the `scan_position` field, so keeping
both is duplication. `--per-position` writes them out as separate files too;
`--no-merge` skips the merged one.

### Colour

`--colour` adds `red green blue` to the clouds — white columns, grey slabs,
orange walls, from `CLASS_COLOURS`. Each element is shifted from its class base
by a fixed amount derived from its own id, so fifty adjacent white columns do
not merge into one white mass: across 50 columns that gives ~36 distinguishable
shades while all of them still read as white. The shift is deterministic, so the
same element is the same shade in every epoch and every re-run — which is what
makes two clouds comparable side by side.

**HELIOS++ exports no colour.** Its point record is `X Y Z intensity echoWidth
returnNumber numberOfReturns fullwaveIndex hitObjectId class gpsTime`, and no
material information survives the simulation. These values are assigned
afterwards from each point's known element, so they are decoration for looking
at the cloud — anything measured from them would be measuring the colouring
function.

### Per-point normals

HELIOS++ does not export normals. Its point record is

```
X Y Z intensity echoWidth returnNumber numberOfReturns fullwaveIndex hitObjectId class gpsTime
```

and LAS output adds none. `--normals` computes them here instead, adding
`nx ny nz incidence_deg` to the clouds.

These are **exact, not estimated**. The usual approach — PCA over each point's
k nearest neighbours — is an approximation that is worst precisely where it
matters: at edges, on thin members, and wherever two elements meet. None of that
is needed here, because every point already carries the id of the element it hit,
so the normal can be *looked up*: find the nearest face of that element's own
mesh and take its face normal. That makes it usable as a reference for evaluating
normal estimation itself.

Normals are oriented toward the station that saw the point, and `incidence_deg`
is the angle between the beam and the surface — the quantity the planner's
quality criteria are expressed in, so simulated and planned incidence can be
compared directly.

**The merge is not plain concatenation — the labels are made consistent first.**
HELIOS++ reports `hitObjectId` as a *scene-local* part id, numbered by sorted
filename within that one scene. Any scene missing elements — every scheduled
epoch — numbers them differently. By default `--id-field master` rewrites each
point's `object_id` to the **stable** id before merging, so a merged cloud from
day 200 and one from day 400 use the same number for the same element. Use
`--id-field part` only if you are working with a single scene and want HELIOS++'s
own numbering.

Every point also gets a `scan_position` field, so a merged cloud can still be
split back into stations.

The merge checks that every id it saw exists in the scene's `links.csv`. If one
doesn't, it **refuses to write** rather than warning: an unexpected id means the
labels are wrong throughout, and a silently mislabelled dataset is worse than no
dataset.

## 6. `benchmark` — score a detection method

```bash
python -m asbuiltbench benchmark \
    helios_ws/data/scenes/<job>/ground_truth.csv detections.csv \
    --points-per-object .../\<job\>_points_per_object.csv -o results/method_a
```

Writes `method_a_scores.csv`, `method_a_per_element.csv` and, if `openpyxl` is
installed, a three-sheet `method_a.xlsx` (scores / detail / per element).

**It is method-independent.** Nothing in it knows about any particular detector.
A method takes part by writing a table with two required columns and any of the
optional ones — each optional column unlocks one scoring category:

| column | required | unlocks |
|---|---|---|
| `element` | yes | matched by GlobalId, object id, or mesh filename stem |
| `detected` | yes | detection score |
| `dx, dy, dz` | no | translation + deviation-flagging scores |
| `rotation_deg` | no | rotation score |
| `d_thickness_mm` | no | dimension score |
| `points_file` | no | point-level IoU score |
| `confidence`, `n_points`, `runtime_s` | no | reported, not scored |

Six categories, each **0–100**, plus a weighted overall:

| category | measures |
|---|---|
| `detection` | F1 over elements the scan actually hit |
| `point_labelling` | mean IoU of assigned points against the simulated labels |
| `translation` | error against the true `dx,dy,dz` |
| `rotation` | error against the true tilt/spin |
| `dimension` | error against the true section change |
| `deviation_flagging` | did it flag the *right* elements as out of tolerance |

Each continuous category also reports **skill** against a null baseline that
predicts zero deviation everywhere: `+1` perfect, `0` no better than saying
nothing, negative worse. A category at or below zero skill is flagged `NO SKILL`,
because a tolerance-ramp score alone flatters noise — most elements are not
deviated, so "everything is where it should be" is a strong baseline.

Continuous quantities are scored on a tolerance ramp — full marks at or below
`--translation-pass`, zero at or above `--translation-fail`, linear between —
and both tolerances appear in the output, because a score of 82 means nothing
without them. A category with no data is reported `n/a` and dropped from the
overall, so a method that doesn't estimate rotation isn't penalised as though it
estimated it wrongly.

**Elements the scan never hit are excluded from the denominator.** They carry no
evidence, so counting them as missed detections measures the scan plan rather
than the method. Their number is reported separately, since a reader needs it to
interpret everything else.

Scores behave as you'd expect — a synthetic method with controlled error:

| method | detection | translation | rotation | dev. flagging | overall |
|---|---|---|---|---|---|
| perfect | 95.7 | 100.0 | 100.0 | 100.0 | 98.8 |
| 5 mm / 0.05° | 95.7 | 100.0 | 99.9 | 100.0 | 98.7 |
| 3 cm / 0.5° | 95.7 | 91.9 | 82.2 | 53.5 | 80.6 |
| 10 cm / 1° | 95.7 | 63.6 | 60.4 | 48.1 | 67.9 |
| misses half | 62.7 | 100.0 | 100.0 | 100.0 | 89.3 |
| 1 m / 10° | 95.7 | 0.8 | 4.7 | 48.1 | 42.0 |

(Even the perfect method scores 95.7 on detection: it claimed elements that
received no points, which is a false positive — there was nothing there to see.)

**See [BENCHMARKING.md](BENCHMARKING.md)** for the complete worked pipeline from
IFC to scorecard, the full schema reference, and how to add benchmark output to
any detection method.

### Wiring up a method

Either have the method emit the schema directly — a `--benchmark <file>` flag
that writes the table alongside whatever it already produces — or map its
existing columns onto the schema, which needs no changes to the method at all:

```bash
python -m asbuiltbench benchmark ground_truth.csv my_output.csv \
    --map element=MESH --map detected=STATUS --map dx=TX \
    --detected-true FOUND PARTIAL -o results/my_method
```

Common column spellings are recognised without any mapping.

## What you get: the ground truth

`ground_truth.csv` (written automatically with the scene) has one row per object:

```
object_id, master_id, file, global_id, ifc_class, name,
modified, dx, dy, dz, tilt_x_deg, tilt_y_deg, spin_z_deg,
scale_thickness, scale_width, scale_length,
translation_mm, tilt_deg, max_vertex_shift_mm, thickness_change_mm, rule
```

The last two columns are the ones that get you back to the geometry:

- `as_built_path` — the mesh that was actually scanned;
- `as_designed_path` — the same element in the original as-designed directory.

For an element that was not deviated these two files are identical in content.
For a deviated one, differencing them gives you the exact displacement,
independently of the recorded numbers.

`<job>_points_per_object.csv` repeats those paths alongside the point count, so
it stands on its own — from one row you can open both meshes without knowing
which sceneparts directory produced the scene or how its layers stack:

```
object_id, master_id, global_id, ifc_class, name, n_points,
modified, translation_mm, tilt_deg, as_built_path, as_designed_path
```

Collected point clouds are PLY with per-point `x y z intensity ... object_id
scan_position`, so the chain is: **point → `object_id` → GlobalId → the two mesh
files → exactly how far that element was moved from the design.**

`points_per_object()` scores a cloud against the table. Its most useful number is
**deviated objects with zero points** — those carry no evidence of a deviation
the truth asserts, so they belong outside your benchmark's denominator rather
than counted as misses.

---

## Files

| File | Purpose |
|---|---|
| `ifc_to_ply.py` | IFC → one PLY per element, polygons preserved |
| `deviations.py` | As-built deviations + the ground-truth table |
| `schedule.py` | Construction sequence, time-sliced epochs |
| `planning.py` | Viewpoint planning |
| `scanning.py` | Scene/survey generation, HELIOS++ run, labelled PLY output |
| `faro.py` | Scanner resolution/density presets and point-quality maths |
| `partset.py` | Layered sceneparts directories (overlays) |
| `postprocess.py` | Merge legs, add noise, simulate missing data |
| `merge_meshes.py` | Combine meshes (see the warning in its docstring) |
| `data/scanners_faro.xml` | FARO Focus S 350 profile, every figure sourced |
| `data/platforms_tls.xml` | Tripod platform |

`scene.py`, `spec.py`, `survey.py`, `pipeline.py` are the older single-shot path
kept for compatibility; the CLI above supersedes them.

## Tests

Unit tests (pytest; no HELIOS++ or IFC file needed, everything is built from small synthetic
meshes and tables):

    cd asbuiltbench && python -m pytest -q tests

They cover the scoring (detection counts with decoys, scope and ambiguous elements, pose
evaluated at the deviation pivot, null-baseline skill, deviation flagging, point IoU), the
loaders, the PLY readers, the ambiguity check, decoy placement and the `series` epochs.

## Requirements

See `requirements.txt`, plus HELIOS++ itself
(`conda install -c conda-forge helios`).

## History and credits

The first version of this work — **AutoHelios**, scripts for driving HELIOS++
from IFC-derived geometry — was created by **Vaibhav Seth around 2022**. The
scene/survey generation, the scanner-spec format and the per-element
ground-truth idea all originate there, and the current `scene.py`, `spec.py`,
`survey.py` and `pipeline.py` are direct descendants of that code.

The package was renamed from `autohelios` to **`asbuiltbench`** to reflect what
it became. "AutoHelios" named the tool it automated, but HELIOS++ is now one
replaceable component of a longer pipeline — extraction, deviation modelling,
scheduling, scan planning and scoring — and the name said nothing about the
benchmarking that is now the point of it.

Subsequent development — polygonal IFC extraction, viewpoint planning, as-built
deviations, construction scheduling, layered scenepart directories and the
benchmarking framework — was **accelerated using Claude AI** under time and
budget constraints. Design decisions, measurements and the choice of what to
verify were driven by the project; the AI was used to implement and to test
them quickly. Where a decision rests on a measurement, the measurement is quoted
in the code or the docs so it can be re-checked rather than taken on trust.

## Reference

Noichl, Lichti & Borrmann (2024), *Automating adaptive scan planning for static
laser scanning in complex 3D environments*, Automation in Construction 165,
105511 — and Noichl, Stuecke, Thielen & Borrmann (2024), *Assessing and Improving
Automated Viewpoint Planning for Static Laser Scanning Using Optimization
Methods*, ISPRS Ann. X-1-2024, 177–182.
