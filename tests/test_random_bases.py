"""Focused random-cell-base checks; run in the user's training environment."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from swarmecho.core.config import EnvConfig, load_level
from swarmecho.env.buildings import make_cuboid_building, target_spawn_boxes
from swarmecho.env.random_bases import base_positions, prepare_random_base_record
from swarmecho.training.random_base_eligibility import RandomBaseEligibility


def two_storeys():
    building = make_cuboid_building((3, 2, 2))
    tiles = building.tiles.copy()
    tiles[:, :, 1] = True
    tiles[0, 0, 1] = False
    return replace(building, tiles=tiles, extra_geometry_json=json.dumps({"stairs": [[0, 0, 0, 0]]}),
        solid_min_m=np.array([[5., 0., 4.875], [0., 5., 4.875]], np.float32),
        solid_max_m=np.array([[15., 10., 5.125], [5., 10., 5.125]], np.float32))


def test_floor_centres_exclude_both_stair_cells_and_cleanup_obstructions():
    building = two_storeys()
    cfg = EnvConfig()
    cfg = replace(cfg, adapt_size=replace(cfg.adapt_size, enabled=True, decommission_radius_m=.75))
    positions = base_positions(building, cfg)
    cells = {tuple(c) for c in np.floor(positions / 5).astype(int)}
    assert cells == {(x, y, z) for x in range(3) for y in range(2) for z in range(2)} - {(0, 0, 0), (0, 0, 1)}
    np.testing.assert_array_equal(positions[:, :2] % 5, 2.5)
    np.testing.assert_allclose(positions[:, 2] % 5, .125)
    # This ceiling block leaves launch clearance, but intersects the cleanup sphere.
    blocked = replace(building,
        solid_min_m=np.vstack((building.solid_min_m, [7., 2., 1.5])).astype(np.float32),
        solid_max_m=np.vstack((building.solid_max_m, [8., 3., 2.5])).astype(np.float32))
    assert (1, 0, 0) not in {tuple(c) for c in np.floor(base_positions(blocked, cfg) / 5).astype(int)}


def test_random_override_restores_target_volume_without_mutating_static_map():
    building, cfg = two_storeys(), EnvConfig()
    static = target_spawn_boxes(building, cfg)
    full = target_spawn_boxes(building, cfg, include_excluded=True)
    record = {prefix + suffix: value for prefix, boxes in (("target_", static), ("base_", full))
              for suffix, value in zip(("lower", "upper", "volumes"), boxes)}
    original_exclusions = building.target_exclusion.copy()
    result = prepare_random_base_record(record, building, cfg)
    assert result["target_volumes"].sum() > record["target_volumes"].sum()
    for suffix in ("lower", "upper", "volumes"):
        np.testing.assert_array_equal(result["target_" + suffix], record["base_" + suffix])
    np.testing.assert_array_equal(building.target_exclusion, original_exclusions)
    np.testing.assert_array_equal(record["target_lower"], static[0])


def test_per_base_curriculum_support_and_ablation_cache_identity(tmp_path):
    level = load_level("G03_CLU_random_buildings", ["training.randomize_base=true"])
    arrays = dict(gc_bases=np.array([[[2.5, 2.5, .125], [7.5, 2.5, .125]]], np.float32),
        gc_base_valid=np.ones((1, 2), bool),
        target_lower=np.array([[[.5, .5, .5], [5.5, .5, .5]]], np.float32),
        target_upper=np.array([[[4.5, 4.5, 4.5], [9.5, 4.5, 4.5]]], np.float32),
        target_volumes=np.full((1, 2), 64., np.float32))
    bank = SimpleNamespace(arrays=arrays, envelope=SimpleNamespace(cell_size_m=5.))
    identities = [{"name": "fixture", "sha256": "fixture"}]
    support = RandomBaseEligibility(level, bank, map_identities=identities)
    # Base zero has class-two support in cell one; base one only class-three in cell zero.
    support.histograms[0][0, 1, 2] = 100
    support.histograms[0][1, 0, 3] = 100
    weights, _, _ = support.tables(1, 2)
    np.testing.assert_array_equal(weights[0], [[0., 64.], [0., 0.]])
    weights, _, _ = support.tables(2, 3)
    np.testing.assert_array_equal(weights[0], [[0., 64.], [64., 0.]])
    with pytest.raises(ValueError, match="No base/target support"):
        support.tables(1, 1)
    support.save(tmp_path)
    manifest = json.loads((Path(__file__).resolve().parents[1] /
        "cluster/manifests/random-base/g03_random_cell_base_2b.json").read_text())
    assert len(manifest["variations"]) == 4
    for variation in manifest["variations"].values():
        variant = load_level(manifest["level"], manifest["overrides"] + variation)
        restored = RandomBaseEligibility(variant, bank, map_identities=identities)
        assert restored.identity == support.identity
        restored.restore(tmp_path / "target_spawn_eligibility.json")
        np.testing.assert_array_equal(restored.tables(2, 3)[0], weights)
