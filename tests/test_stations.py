"""B1: one 3-D station classifier, a real inside-solid test, solids filled in the occupancy."""
import numpy as np
import pytest

from asbuiltbench import decoys as D
from asbuiltbench import planning as P
from asbuiltbench import scanning as S
from asbuiltbench.solids import SolidIndex
from helpers import BOX_FACES, box_vertices

# Two storeys, 10 x 10 m, closed by a roof. The ground floor is split by an interior wall at
# x = 5; the left room holds a 3.4 x 3.4 x 3 m solid block (thicker than 2 x the 0.8 m
# clearance, so its unfilled inside used to pass the clearance test).
BOXES = {
    "IfcSlab_ground": ((-0.5, -0.5, 0.0), (10.5, 10.5, 0.3)),
    "IfcSlab_first": ((0.0, 0.0, 3.3), (10.0, 10.0, 3.6)),
    "IfcRoof_roof": ((0.0, 0.0, 6.6), (10.0, 10.0, 6.9)),
    "IfcWall_gf_inner": ((4.9, 0.25, 0.3), (5.1, 9.75, 3.3)),
    "IfcFooting_block": ((1.0, 1.0, 0.3), (4.4, 4.4, 3.3)),
}
for lvl, (z0, z1) in {"gf": (0.3, 3.3), "ff": (3.6, 6.6)}.items():
    BOXES[f"IfcWall_{lvl}_s"] = ((0.0, 0.0, z0), (10.0, 0.25, z1))
    BOXES[f"IfcWall_{lvl}_n"] = ((0.0, 9.75, z0), (10.0, 10.0, z1))
    BOXES[f"IfcWall_{lvl}_w"] = ((0.0, 0.25, z0), (0.25, 9.75, z1))
    BOXES[f"IfcWall_{lvl}_e"] = ((9.75, 0.25, z0), (10.0, 9.75, z1))

ABOVE_WALL = (5.0, 5.0, 5.1)      # upper floor, XY over the ground-floor interior wall
IN_BLOCK = (2.7, 2.7, 1.8)        # centre of the block


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    d = tmp_path_factory.mktemp("parts")
    for name, (lo, hi) in BOXES.items():
        D.write_ply(str(d / f"{name}.ply"), box_vertices(lo, hi), BOX_FACES)
    return str(d)


@pytest.fixture(scope="module")
def occ(scene):
    return P.build_occupancy(scene, progress=False)


def _campaign(scene, tmp_path, positions, **kw):
    return S.ScanCampaign(sceneparts_dir=scene, positions=positions,
                          workspace_dir=str(tmp_path / "ws"), progress=False, **kw)


def test_station_above_ground_floor_wall_is_free_and_indoor(scene, occ, tmp_path):
    assert not occ.occupied_at(np.array([ABOVE_WALL]))[0]
    assert occ.placement_at(np.array([ABOVE_WALL])) == ["indoor"]
    pos = S.ScanPosition("st", *ABOVE_WALL)              # no placement: scan decides in 3-D
    c = _campaign(scene, tmp_path, [pos])
    c.plan()
    assert pos.placement == "indoor" and c.n_reclassified == 1
    assert not any("solid" in w for w in pos.warnings)
    assert pos.settings.head_rotate_stop_deg - pos.settings.head_rotate_start_deg == 360


def test_solid_block_is_filled_in_the_occupancy(scene, occ):
    assert occ.n_filled > 0
    assert occ.occupied_at(np.array([IN_BLOCK]))[0]
    unfilled = P.build_occupancy(scene, progress=False, fill_solids=False)
    assert not unfilled.occupied_at(np.array([IN_BLOCK]))[0]


def test_plan_rejects_candidates_inside_the_block(scene, occ):
    solids = SolidIndex.from_parts(scene)
    lo, hi = np.array(BOXES["IfcFooting_block"])
    # The bug: without the fill, the block's unfilled inside is a standable, clear pocket.
    unfilled = P.build_occupancy(scene, progress=False, fill_solids=False)
    old, _ = P.generate_candidates(scene, unfilled, outdoor_ring=False)
    assert (np.all((old > lo) & (old < hi), axis=1)).any()
    stats = {}
    new, kinds = P.generate_candidates(scene, occ, outdoor_ring=False, solids=solids, stats=stats)
    assert len(new) and not solids.inside(new).any()
    assert not np.all((new > lo) & (new < hi), axis=1).any()
    # and filling alone already stops it being proposed
    filled_only, _ = P.generate_candidates(scene, occ, outdoor_ring=False)
    assert not np.all((filled_only > lo) & (filled_only < hi), axis=1).any()


def test_scan_refuses_or_drops_station_inside_block(scene, tmp_path):
    def stations():
        return [S.ScanPosition("indoor_000", *ABOVE_WALL, placement="indoor"),
                S.ScanPosition("indoor_001", *IN_BLOCK, placement="indoor")]

    with pytest.raises(S.StationInsideSolidError) as err:
        _campaign(scene, tmp_path, stations()).plan()
    assert [p.name for p, _ in err.value.bad] == ["indoor_001"]
    assert "IfcFooting_block" in str(err.value)

    c = _campaign(scene, tmp_path, stations(), drop_invalid=True)
    kept = c.plan()
    assert [p.name for p in kept] == ["indoor_000"]
    assert [p.name for p in c.dropped] == ["indoor_001"]


def test_positions_file_round_trip_keeps_placement(tmp_path):
    plan = P.ScanPlan(positions=[S.ScanPosition("indoor_000", 1, 2, 3, placement="indoor"),
                                 S.ScanPosition("outdoor_001", 4, 5, 6, placement="outdoor")],
                      coverage_fraction=1, covered_area=1, total_area=1, n_candidates=2,
                      n_targets=1, registered=True, min_overlap_m2=0)
    path = P.write_positions_file(plan, str(tmp_path / "positions.txt"))
    back = S._read_positions(path, 1.5)
    assert [(p.name, p.x, p.y, p.z, p.placement) for p in back] == [
        ("indoor_000", 1, 2, 3, "indoor"), ("outdoor_001", 4, 5, 6, "outdoor")]


def test_four_column_positions_file_still_works(scene, tmp_path):
    f = tmp_path / "old.txt"
    f.write_text("# name x y z\nst_a 5.0 5.0 5.1\nst_b -3.0 5.0 1.8\nst_c 1 1\n")
    pos = S._read_positions(str(f), 1.5)
    assert [p.placement for p in pos] == ["", "", ""] and pos[2].z == 1.5
    c = _campaign(scene, tmp_path, pos[:2])
    c.plan()
    assert [p.placement for p in pos[:2]] == ["indoor", "outdoor"]
    with pytest.raises(ValueError):
        (tmp_path / "bad.txt").write_text("st 1 2 3 attic\n")
        S._read_positions(str(tmp_path / "bad.txt"), 1.5)


def test_name_prefix_disagreeing_with_placement_is_reported(scene, tmp_path):
    pos = S.ScanPosition("outdoor_007", *ABOVE_WALL)
    _campaign(scene, tmp_path, [pos]).plan()
    assert pos.placement == "indoor"
    assert any("name says outdoor" in w for w in pos.warnings)
