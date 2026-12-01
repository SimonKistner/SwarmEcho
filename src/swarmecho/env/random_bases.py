"""Discrete, floor-supported base positions; derived data never edits saved maps."""
import json

import numpy as np


def base_positions(building, cfg):
    """Cell centres with legal launch/cleanup space, excluding both stair levels."""
    from swarmecho.env.relay_candidates import visible

    occupied = set()
    for x, y, z, _ in json.loads(building.extra_geometry_json).get("stairs", []):
        occupied.update(((x, y, z), (x, y, z + 1)))
    lo, hi = building.solid_min_m, building.solid_max_m
    radius = cfg.drone_radius
    lower = np.asarray([building.wall_thickness_m / 2 + radius] * 2
                       + [building.tile_thickness_m / 2 + radius])
    upper = np.asarray(building.world_size_m) - lower

    def clear_sphere(point, r):
        closest = np.clip(point, lo, hi)
        return not np.any(np.linalg.norm(point - closest, axis=-1) < r - 1e-5)

    positions = []
    for x, y, z in np.argwhere(building.interior_cells):
        if (x, y, z) in occupied or not building.tiles[x, y, z]:
            continue
        base = np.asarray([(x + .5) * building.cell_size_m,
                           (y + .5) * building.cell_size_m,
                           z * building.cell_size_m + building.tile_thickness_m / 2], np.float32)
        spawn = base + np.asarray([0., 0., radius], np.float32)
        if not (np.all(spawn >= lower - 1e-5) and np.all(spawn <= upper + 1e-5)
                and clear_sphere(spawn, radius)):
            continue
        if cfg.adapt_size.enabled:
            r = cfg.adapt_size.decommission_radius_m
            zone = spawn + np.asarray([0., 0., r + radius])
            if not (np.all(zone - r >= lower - 1e-5) and np.all(zone + r <= upper + 1e-5)
                    and clear_sphere(zone, r + radius)
                    and visible(spawn, zone[None], lo, hi, radius)[0]):
                continue
        positions.append(base)
    if not positions:
        raise ValueError("No non-stair floor cell has legal random-base launch and cleanup clearance.")
    return np.asarray(positions, np.float32)


def prepare_random_base_record(record, building, cfg):
    """Override base choices and target exclusions only in the derived record."""
    from swarmecho.env.buildings import target_spawn_boxes

    result = dict(record)
    if cfg.success_condition == "coverage":
        return result
    result["world_size"] = np.asarray(building.world_size_m, np.float32)
    result["gc_bases"] = base_positions(building, cfg)
    result["gc_base_valid"] = np.ones(len(result["gc_bases"]), bool)
    boxes = (tuple(record["base_" + suffix] for suffix in ("lower", "upper", "volumes"))
             if "base_lower" in record else target_spawn_boxes(building, cfg, include_excluded=True))
    for suffix, value in zip(("lower", "upper", "volumes"), boxes):
        result["target_" + suffix] = np.asarray(value, np.float32)
    return result
