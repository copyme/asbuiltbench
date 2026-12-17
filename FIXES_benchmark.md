# asbuiltbench: what to fix and how (for Claude Code)

Written 17 Dec 2026. Repository: `~/Projets/asbuiltbench` (conda env `helios`; tests: `python -m pytest -q tests`, currently 22 passing). Ground rules:
- No git commits by Claude Code; the user commits, so give a commit text per fix.
- Keep `benchmark.py` loadable as a standalone file: PolygonMSAC's `tools/regress.py` loads it with `spec_from_file_location`, so no relative imports in it.
- Every scoring change must be re-checked against saved results (procedure in section 5).

Priorities: **B1** first (wrong data), then B2–B3 (scoring honesty), then B4–B6 (features).

---

## B1. Scanner stations inside solid geometry / inconsistent indoor–outdoor labels (BUG, high)

**Symptom** (ConSLAM synthetic, `scan` step):

```
  outdoor_045  indoor   azimuth [    0.0,   360.0] 1/16  ~0.7 min
              ! position falls inside solid geometry (a wall or slab); HELIOS++ will scan from inside the element
```

**Root cause: two different classifiers that disagree.**
- **`plan`** (`planning.py`, `generate_candidates`) works in **3-D**.
  - It builds a 0.25 m voxel occupancy of all surfaces (`build_occupancy`).
  - It keeps candidates ≥ `min_clearance` (0.8 m) from any occupied voxel.
  - It labels them with a 3-D flood fill (`Occupancy.interior_mask` / `classify`).
  - It names them after that label: `outdoor_045`.
- **`scan`** (`scanning.py`, `ScanCampaign.plan`) re-classifies every position with a **2-D** footprint (`build_footprint`).
  - That footprint is occupancy sliced at 0.3–2.8 m above the scene's **lowest point**, and it ignores the station's z.
  - So a station on an upper floor, on a roof or terrace, or above a ground-floor wall line gets `"occupied"` if its XY lies over a ground-floor wall.
  - In that case it is forced to `"indoor"`, given the indoor scan preset (full dome, 1/4 resolution instead of the outdoor 1/2 aimed sector), and only warned about.

**Consequences:**
- Most of these warnings are probably **false alarms**, but each one changes that station's scan settings, which changes the point density and the ground truth.
- The rest are **real**: `plan`'s occupancy only voxelises **surfaces**, so the inside of a solid thicker than 2 × 0.8 m (footings, thick slabs, large columns, pile caps) is "free", and a station can end up inside it.

**Fix:**
1. **One classifier: 3-D, at the station's actual z.**
   - Remove the XY-only `Footprint.classify` from `ScanCampaign.plan`.
   - Read the placement `plan` decided instead. Write it to `positions.txt` as a 5th column, `name x y z placement`, and keep reading old 4-column files.
   - When the placement is missing (hand-written positions), classify with `planning.Occupancy` at (x, y, z), built once per campaign: occupied / interior / exterior at the station point itself, not over the whole column.
2. **A real inside-solid test** in both `plan` (to reject candidates) and `scan` (to check given positions).
   - Use the winding-number test already in `ambiguity.py` (`_triangles`, `_winding`; |w| > 0.5 = inside), against the meshes whose bounding box contains the point.
   - A station inside a solid is an **error** in `scan` (exit non-zero with the list of stations). Add `--drop-invalid` to remove such stations instead, and report how many were dropped.
3. **Fill solids in the occupancy** (`build_occupancy`) so the clearance test sees the inside of thick elements.
   - Mark the voxels inside each closed mesh, not only those on its surface (per mesh, point-in-solid on voxel centres within its bounding box).
   - This keeps `plan` from proposing such positions at all.
4. **Labels must agree:** the name prefix (`indoor_` / `outdoor_`), the placement column and the scan preset come from the same decision.

**Tests** (add to `tests/`, synthetic meshes as in `tests/helpers.py`):
- **Two-storey box with a thick slab:**
  - a station above the upper floor whose XY lies over a ground-floor wall is free and indoor (today: "occupied");
  - a station inside a 2 m thick block is rejected by `plan` and refused by `scan`.
- **Round trip:** a 5-column `positions.txt` preserves the placement.
- **Backward compatibility:** a 4-column file still works.

**Check on real data:**
1. Re-run `plan` and `scan` for ConSLAM synthetic (`~/Projets/study_cases/ConSLAM/synthetic`). Count the inside-solid stations before and after (`grep -c "inside solid" <scan log>`).
2. If any stations changed, regenerate the HELIOS output, the decoys and the ambiguity list.
3. Re-run the PolygonMSAC stress default for `conslam_synthetic`.
4. Do the same check on the Mislata synthetic scan log (`mislata/synthetic/helios_ws`); it was generated with the same code.

Commit text example: `plan/scan: one 3-D station classifier, real inside-solid test, solids filled in the occupancy; stations inside elements are rejected`

---

## B2. Headline recall counts unobservable elements (scoring, medium)

**Symptom:** `benchmark --min-points` defaults to 1, so every element with at least one simulated point is in the recall denominator. Measured recall by simulated points (Mislata synthetic, quick stress tier): 0 below 200 points, 0.19 at 200–1,000, 0.65 at 1,000–5,000, 0.84 above. So much of the "miss" count is elements no method can observe.

**Fix (honest reporting, no silent change):**
1. Keep `--min-points 1` as the default.
2. Always report a second headline: recall and F1 at a **stated floor**. Add `--report-floor N`, default 200, so `_scores.csv` and the printed summary show both "all with points" and "≥ N points".
3. Put the floor in the CSV and in `meta` so a paper table can cite it.
4. Base the floor on area-normalised density (points / m² of visible design surface) as well as the raw count: a 200-point column and a 200-point slab are not equally observable. The `n_points` come from `points_per_object.csv`; the areas are computable from the design mesh. Report both, and keep the raw count as the default.

**Tests:** a GT with points 10 / 500 / 5000 and detections on the last two. Recall is 2/3 at floor 1 and 1.0 at floor 200, and both appear in the outputs.

---

## B3. `detectability_curve` and `class_breakdown` ignore the scope and ambiguity exclusions (scoring, small)

`detectability_curve` bins **every** element with points, including out-of-scope and ambiguous ones, while the detection category uses only `scored` elements. On Mislata, half the model is ambiguous (823 of 1,614, mostly embedded proxies and beams through slabs). The curve therefore mixes elements that are excluded from recall.

**Fix:**
- Bin only `r["scored"]` elements.
- Add a column with the excluded count per bin.
- `class_breakdown` already uses `scored`, so only its precision note needs care: within a class, "precision" is always 1 because false claims are not attributable to a class. Rename the column to `detected_share`, or drop it, so nobody reads it as precision.

**Check:** re-score the saved t2 / quick results (section 5). The detection category must be unchanged; the curve and the per-class table change, as expected.

---

## B4. Synthetic scenes contain only the detection model (feature, high value)

The HELIOS scene has only the elements being detected. There are no partitions, services, furniture or site clutter, so the simulation lacks occlusions and distractors and is easier than reality. On Mislata, the real scan claims 27 of the 85 elements the simulation detects.

**Fix:**
1. Add `scan --context-dir DIR` (repeatable): extra scene parts that occlude and return points but are **not** in the ground truth. They get labels in a separate id range (for example ≥ 1,000,000) with a `context.csv` that lists them.
2. `benchmark` ignores context ids for scoring; point IoU counts context points as "not this element".
3. Same option in `series`.
4. Sources:
   - the architecture and services IFCs (`ifc-to-ply` per discipline);
   - an optional generated clutter set: boxes or cylinders of site equipment, scaffolding, material stacks, placed by seed on floors away from stations.
5. `plan` uses the context for occlusion (`build_occupancy` over all dirs) but targets only the detection model for coverage.

**Tests:** a context box between a station and a wall reduces that wall's points, and the context points carry context ids not present in `ground_truth.csv`.

---

## B5. Partial construction and real schedules (feature, from the Postiaukio work)

Already done:
- `schedule --table` and `series --table/--every`;
- `--unscheduled never|always|inferred`;
- `ifc-to-ply --group-by assembly`.

Open:
1. **Unscheduled default with `--table`:** `never`. For Postiaukio, the 483 unscheduled assemblies are mostly substructure (piles, footings, plinths), which exist before erection. Add per-class rules, for example `--unscheduled-before IfcFooting,IfcPile` (present from day 0) next to the global policy, and print what each class got.
2. **Support-precedence report:** `check_precedence` flags 1,536 "violations" on real dates (tasks overlapping by hours). Add a tolerance (`--precedence-tol-days`, default 1) and report only violations beyond it.
3. **Epoch tags:** names like `day_17.8163` are hard to read. When the schedule has a calendar `day0`, name epochs by date (`2023-06-11`) and keep the day number in `series.csv`.

---

## B6. Input formats (feature)

**E57 point clouds** (real scans with station poses): read them with `pye57` (conda-forge). Then:
- write PLY plus a stations file in the same `name x y z` format, so they can be used as `--scanner_positions` by ODetect;
- support per-scan transforms (each E57 scan has its own pose);
- handle the 7–21 GB ConSLAM E57 files by streaming in chunks.

---

## 5. How to verify scoring changes

1. **Saved results:**
   - `~/Projets/PolygonMSAC_Object_Det/results_stress/quick/*/default/det_*.csv`;
   - the full-tier runs in `results_stress/full/`;
   - the GT, decoys and ambiguity paths in `tools/stress/stress.json`.
2. Re-score with the old and the new `benchmark.py` (load both by path, as `tools/regress.py` does) and diff the categories and the per-element records.
3. **Expected:**
   - B2 adds outputs only;
   - B3 changes only the curve and the class table;
   - nothing else may change.
4. B1 changes the synthetic data itself, so compare old and new data sets by station count, inside-solid count, points per element and default recall, and report them. Not a bit-for-bit comparison.
5. Run `python -m pytest -q tests` (22 tests today, plus the new ones).
