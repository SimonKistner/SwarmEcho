"""Local random-base correctness/timing report; optionally train all four controls.

Run in the existing Linux/WSL training environment. Never submits cluster jobs.
Each invocation uses its own small pool and leaves a JSON report plus logs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _train_controls(args, output, report, save, log):
    from swarmecho.core.config import load_level
    import numpy as np
    import yaml
    pool = Path(report["pool"])
    common = [f"training.num_maps={args.maps}", f"training.num_envs={args.envs}",
              f"training.target_spawn_eligibility.samples_per_map={args.samples_per_map}",
              "validation.num_maps=2", "validation.num_episodes=12", "validation.parallel_envs=12", "inspection_evaluation.inspection_maps=1"]
    frozen_cases = None
    support_identity = None
    # A matrix of real training runs, each in a fresh process. Warmup/ramp
    # are shortened ONLY here; nonzero policy auxiliary gradients still require sightings.
    manifest_path = Path(__file__).resolve().parents[3] / "cluster/manifests/random-base/g03_random_cell_base_2b.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report["matrix"] = manifest["variations"]
    for name, variation in manifest["variations"].items():
        configured = load_level(manifest["level"], common + manifest["overrides"] + variation)
        assert configured.training.randomize_base
        assert configured.training.geo_probe_auxiliary.enabled
        if not args.train_updates:
            continue
        run_name = "local_random_base_" + name
        overrides = [*common, *manifest["overrides"], *variation,
            f"training.map_pool_path={pool.resolve().as_posix()}",
            f"training.total_timesteps={args.train_updates * args.envs * 50}",
            "training.seed=456789", "training.max_training_seconds=null",
            "training.geo_probe_auxiliary.schedule.warmup_updates=0",
            "training.geo_probe_auxiliary.schedule.ramp_updates=1",
            "training.oom_recovery.enabled=false", "training.checkpoint_path=null", "training.profile_timing=true",
            "logging.use_timestamp_postfix=false", "inspection_evaluation.checkpoint_dir=null",
            "validation.val_freq=2", "inspection_evaluation.checkpoint_freq=2",
            "inspection_evaluation.eval_parallel_envs=12", "inspection_evaluation.inspection_maps=1",
            "inspection_evaluation.eval_video=false", "inspection_evaluation.eval_freq=10000",
            "logging.wandb_mode=disabled", f"logging.log_dir={(output / 'training').as_posix()}",
            f"logging.run_name={run_name}"]
        command = [sys.executable, "-m", "swarmecho.training.launcher", f"level={manifest['level']}", *overrides]
        report["training"][name] = dict(command=command, status="running")
        save()
        log(f"Training local control {name}; see {output / (name + '.log')}")
        started = time.perf_counter()
        with (output / (name + ".log")).open("w", encoding="utf-8") as stream:
            completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
        report["training"][name].update(returncode=completed.returncode,
            wall_seconds=time.perf_counter() - started, status="passed" if completed.returncode == 0 else "failed")
        save()
        if completed.returncode:
            raise RuntimeError(f"Local training control {name} failed; inspect its log.")
        run = output / "training" / run_name
        saved = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        assert saved["training"]["randomize_base"]
        assert saved["network"]["memory_comm_enabled"] == configured.network.memory_comm_enabled
        assert saved["training"]["geo_probe_auxiliary"]["lambda_target"] == configured.training.geo_probe_auxiliary.lambda_target
        history = [json.loads(line) for line in (run / "training_history.jsonl").read_text().splitlines()]
        assert len(history) == args.train_updates, "Training ended before the requested update count"
        for row in history:
            assert all(np.isfinite(row[k]) for k in ("policy_loss", "value_loss", "entropy"))
        report["training"][name]["metrics"] = json.loads((run / "metrics.json").read_text())
        report["training"][name]["timings"] = [json.loads(line) for line in (run / "timings.jsonl").read_text().splitlines()]
        report["training"][name]["auxiliary_history"] = [
            {"update": row["update"], **{k: v for k, v in row.items() if k.startswith("geo_probe_auxiliary/")}}
            for row in history]
        current_support = json.loads((run / "target_spawn_eligibility.json").read_text())["identity"]
        if support_identity is not None:
            assert current_support == support_identity, "Ablations must share spawn support"
        support_identity = current_support
        with np.load(run / "validation/cases.npz", allow_pickle=False) as archive:
            cases = {key: archive[key].copy() for key in ("identity", "map_ids", "keys", "targets", "bases")}
        if frozen_cases is not None:
            for key, value in cases.items():
                np.testing.assert_array_equal(value, frozen_cases[key], err_msg="Validation cases differ across ablations")
        frozen_cases = cases
        checkpoints = list((run / "checkpoints").glob("ckpt_*/validation_cases.npz"))
        assert checkpoints, "Checkpoint is missing frozen validation cases"
        for path in checkpoints:
            with np.load(path, allow_pickle=False) as archive:
                for key, value in cases.items():
                    np.testing.assert_array_equal(archive[key], value)
        report["training"][name].update(spawn_support_identity=current_support,
            frozen_case_count=len(cases["bases"]), frozen_checkpoint_count=len(checkpoints))
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=int, default=8)
    parser.add_argument("--envs", type=int, default=96)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--samples-per-map", type=int, default=800)
    parser.add_argument("--train-updates", type=int, default=0,
                        help="Also execute all four short training runs (recommend 4); zero runs sampling checks only")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.maps, args.envs, args.rounds, args.samples_per_map) < 1 or args.envs % 6:
        parser.error("Positive counts required; --envs must be divisible by 6.")
    if args.train_updates < 0:
        parser.error("--train-updates must be nonnegative.")
    output = (args.output or Path("outputs") / ("random_base_check_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", started_utc=datetime.now(timezone.utc).isoformat(),
                  arguments={**vars(args), "output": str(output)}, python=platform.python_version(),
                  modes={}, training={})

    def save():
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def log(message):
        print(message, flush=True)
        with (output / "checks.log").open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")

    try:
        if args.train_updates:
            # Keep the supervisor CPU-only. The sampling process exits before
            # training starts, releasing all JAX allocations and compilations.
            command = [sys.executable, "-m", "swarmecho.analysis.check_random_bases",
                "--maps", str(args.maps), "--envs", str(args.envs), "--rounds", str(args.rounds),
                "--samples-per-map", str(args.samples_per_map), "--output", str(output / "sampling")]
            completed = subprocess.run(command, check=False)
            if completed.returncode:
                raise RuntimeError(f"Sampling checks failed; inspect {output / 'sampling/report.json'}")
            sampling = json.loads((output / "sampling/report.json").read_text(encoding="utf-8"))
            report.update({k: v for k, v in sampling.items() if k not in {"arguments", "status", "training", "started_utc"}})
            _train_controls(args, output, report, save, log)
            report["status"] = "passed"
            log(f"Checks passed. Report: {output / 'report.json'}")
            return
        import jax
        import jax.numpy as jnp
        import numpy as np
        from swarmecho.core.config import load_level
        from swarmecho.curriculum_config.maps.random_building_bank import generate_bank as pools
        from swarmecho.env import building_bank as banks
        from swarmecho.env import relay_candidates
        from swarmecho.env.buildings import load_building
        from swarmecho.env.environment import make_autoreset_fns, chain_distance_matrix
        from swarmecho.env.random_bases import base_positions
        from swarmecho.training.target_spawn_eligibility import make_target_eligibility
        from swarmecho.analysis.path_targets import ReferencePlanner, NoReferenceRoute

        report.update(jax=jax.__version__, devices=[str(d) for d in jax.devices()],
                      relay_source=relay_candidates.source_identity())
        common = [f"training.num_maps={args.maps}", f"training.num_envs={args.envs}",
                  f"training.target_spawn_eligibility.samples_per_map={args.samples_per_map}",
                  "validation.num_maps=2", "validation.num_episodes=12", "validation.parallel_envs=12", "inspection_evaluation.inspection_maps=1",
                  "logging.wandb_mode=disabled"]
        static_level = load_level("G03_CLU_random_buildings", common + ["training.randomize_base=false"])
        pools.POOL_ROOT = output / "pools"
        started = time.perf_counter()
        pool, metadata = pools.build_pool(static_level, count=args.maps + 2, seed=456789, workers=1, log=log)
        report.update(pool=str(pool), pool_build_seconds=time.perf_counter() - started)
        choices, held_out = pools.select_maps(pool, metadata, static_level.training.bank_selection_seed, args.maps, 2)
        paths = [pool / "maps" / (m["id"] + ".yaml") for m in choices]
        buildings = [load_building(p) for p in paths]
        identities = [{"name": m["id"], "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                      for m, p in zip(choices, paths)]
        report["selected_maps"] = choices
        report["held_out_maps"] = held_out
        save()

        def timed(fn):
            started = time.perf_counter()
            value = fn()
            jax.block_until_ready(value)
            return value, time.perf_counter() - started

        for randomize in (False, True):
            name = "random_cells" if randomize else "static"
            log(f"Checking {name}...")
            level = load_level("G03_CLU_random_buildings", common + [f"training.randomize_base={str(randomize).lower()}"])
            records = pools.load_records(pool, choices, random_base_cfg=level.env if randomize else None)
            kwargs = dict(dynamic_max_geo_distance=True, relay_options=level.training.dynamic_max_geo_distance,
                          randomize_base=randomize, relay_cache_dir=output / name / "relay_cache", log=log)
            started = time.perf_counter()
            bank = banks.prepare_bank_from_records(records, buildings[0], level.env, **kwargs)
            jax.block_until_ready(bank.arrays)
            row = dict(cold_bank_seconds=time.perf_counter() - started,
                       device_bank_bytes=sum(a.size * a.dtype.itemsize for a in bank.arrays.values()))
            report["modes"][name] = row
            # Clear process caches to measure a genuine persisted-cache load.
            banks._RELAY_BANK_CACHE.clear()
            relay_candidates._CACHE.clear()
            started = time.perf_counter()
            warm_bank = banks.prepare_bank_from_records(records, buildings[0], level.env, **kwargs)
            jax.block_until_ready(warm_bank.arrays)
            row["disk_cached_bank_seconds"] = time.perf_counter() - started
            for key in bank.arrays:
                np.testing.assert_array_equal(np.asarray(bank.arrays[key]), np.asarray(warm_bank.arrays[key]))
            del warm_bank
            reset, step, _, _ = make_autoreset_fns(buildings[0], level.env, level.reward,
                randomize_base=randomize, dynamic_max_geo_distance=True,
                relay_options=level.training.dynamic_max_geo_distance, building_bank=bank, resample_maps=True)
            support = make_target_eligibility(level, bank, map_identities=identities)
            started = time.perf_counter()
            support.prepare(reset, output / name / "eligibility", log=log)
            row["cold_eligibility_seconds"] = time.perf_counter() - started
            support.save(output / name)
            restored = make_target_eligibility(level, bank, map_identities=identities)
            started = time.perf_counter()
            restored.prepare(reset, output / name / "eligibility", log=log)
            row["cached_eligibility_seconds"] = time.perf_counter() - started
            restored.restore(output / name / "target_spawn_eligibility.json")
            row["eligibility_identity"] = support.identity
            row["budgets"] = {}
            if randomize:
                assert "gc_radio" not in bank.arrays, "Quadratic per-base radio graphs must not be stored on device"
                row["legal_bases_per_map"] = np.asarray(bank.arrays["gc_base_valid"]).sum(axis=1).tolist()
                for i, building in enumerate(buildings):
                    np.testing.assert_array_equal(np.asarray(bank.arrays["gc_bases"])[i, :row["legal_bases_per_map"][i]],
                                                  base_positions(building, level.env))

            @jax.jit
            def sample(keys, weights, cdf, budget):
                def one(key):
                    mk, rk = jax.random.split(key)
                    map_id = jnp.minimum(jnp.searchsorted(cdf, jax.random.uniform(mk, ()), side="right"), len(records) - 1)
                    return reset(rk, map_id=map_id, target_spawn_weights=weights,
                                 target_agent_budget=budget, target_min_agents=jnp.int32(2 if randomize else 1))
                padded = ((args.envs + 31) // 32) * 32
                grouped = keys[jnp.minimum(jnp.arange(padded), args.envs - 1)].reshape((-1, 32, 2))
                states = jax.lax.map(jax.vmap(one), grouped)
                return jax.tree.map(lambda a: a.reshape((padded,) + a.shape[2:])[:args.envs], states)

            for budget in (2, level.env.geometric_agent_budget):
                weights, cdf, supported = support.tables(2 if randomize else 1, budget)
                for a, b in zip((weights, cdf, supported), restored.tables(2 if randomize else 1, budget)):
                    np.testing.assert_array_equal(a, b)
                weights, cdf = jnp.asarray(weights), jnp.asarray(cdf)
                keys = jax.random.split(jax.random.PRNGKey(456789), args.envs)
                states, first_seconds = timed(lambda: sample(keys, weights, cdf, jnp.int32(budget)))
                durations, attempts, targets, base_ids = [], [], [], []
                requirement_counts = np.zeros(level.env.num_agents + 1, int)
                formerly_excluded_targets = 0
                for round_index in range(args.rounds):
                    keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(456789), round_index + 1), args.envs)
                    states, seconds = timed(lambda: sample(keys, weights, cdf, jnp.int32(budget)))
                    durations.append(seconds)
                    host = jax.device_get(states)
                    assert np.all(host.spawn_pair_attempts > 0), "Exhausted target retries"
                    assert np.all((host.target_required_agents >= (2 if randomize else 1)) & (host.target_required_agents <= budget))
                    assert np.all(host.adaptive.zone_valid), "Invalid cleanup zone"
                    requirement_counts += np.bincount(host.target_required_agents, minlength=len(requirement_counts))
                    for lane in range(args.envs):
                        index = int(host.map_id[lane])
                        assert supported[index]
                        if randomize:
                            candidates = np.asarray(bank.arrays["gc_bases"])[index]
                            matches = np.flatnonzero(np.all(np.isclose(candidates, host.base_pos[lane], atol=1e-6), axis=1)
                                                     & np.asarray(bank.arrays["gc_base_valid"])[index])
                            assert len(matches) == 1, "Base is not a legal cell centre"
                            base_ids.append((index, int(matches[0])))
                            cell = tuple(np.floor(host.target_pos[lane] / buildings[index].cell_size_m).astype(int))
                            formerly_excluded_targets += int(buildings[index].target_exclusion[cell])
                        else:
                            np.testing.assert_array_equal(host.base_pos[lane], buildings[index].base_position_m)
                            cell = tuple(np.floor(host.target_pos[lane] / buildings[index].cell_size_m).astype(int))
                            assert not buildings[index].target_exclusion[cell]
                    attempts.extend(host.spawn_pair_attempts.tolist())
                    targets.extend(host.target_pos.tolist())
                assert len(np.unique(np.asarray(targets), axis=0)) > .95 * len(targets), "Targets are not continuously varied"
                stats = dict(first_call_seconds=first_seconds, warm_reset_seconds=durations,
                             resets_per_second=args.envs / float(np.median(durations)),
                             attempts_median=float(np.median(attempts)), attempts_p95=float(np.percentile(attempts, 95)),
                             attempts_max=int(max(attempts)), supported_maps=int(supported.sum()),
                             observed_base_cells=len(set(base_ids)))
                stats.update(required_agent_counts=requirement_counts.tolist(),
                             target_weight_bytes=int(weights.size * weights.dtype.itemsize),
                             formerly_excluded_targets=formerly_excluded_targets)
                if randomize:
                    stats["supported_bases_per_map"] = np.any(np.asarray(weights) > 0, axis=-1).sum(axis=-1).tolist()
                    stats["observed_base_storeys"] = sorted({int(np.asarray(bank.arrays["gc_bases"])[m, b, 2] //
                        buildings[m].cell_size_m) for m, b in base_ids})
                row["budgets"][str(budget)] = stats
                if randomize:
                    # Frozen pair replay must not depend on the next reset's key.
                    lane = jax.tree.map(lambda a: a[0], states)
                    replay = jax.jit(lambda: reset(jax.random.PRNGKey(999), map_id=lane.map_id,
                        base_position=lane.base_pos, target_pos=lane.target_pos, target_spawn_weights=weights,
                        target_agent_budget=jnp.int32(budget)))()
                    np.testing.assert_array_equal(np.asarray(replay.base_pos), np.asarray(lane.base_pos))
                    np.testing.assert_array_equal(np.asarray(replay.target_pos), np.asarray(lane.target_pos))
                    assert int(replay.spawn_pair_attempts) > 0
                    # Check reward/planner consistency, including upper-storey bases.
                    planners = [ReferencePlanner(b, level.env, graph=type("Graph", (), {
                        "vertices": r["vertices"], "distances": r["distances"],
                        "clearance": level.env.drone_radius + level.env.obstacle_planning_clearance_m})(),
                        randomize_base=True) for b, r in zip(buildings, records)]
                    missing = 0
                    distances = np.asarray(jax.jit(jax.vmap(chain_distance_matrix))(states))
                    for n in range(args.envs):
                        try:
                            route = planners[int(host.map_id[n])].route(host.base_pos[n], host.target_pos[n])
                            np.testing.assert_allclose(route["length"], distances[n, 0, 1], rtol=2e-5, atol=2e-4)
                        except NoReferenceRoute:
                            missing += 1
                    stats["missing_reference_routes"] = missing
                    assert missing < args.envs, "No sampled random-base mission has a usable auxiliary path reference"
                actions = jnp.zeros((args.envs, level.env.num_agents, 3), jnp.float32)
                run_step = jax.jit(lambda st: step.batched(st, actions, target_spawn_weights=weights,
                    map_sampling_cdf=cdf, target_agent_budget=jnp.int32(budget)))
                ended = states._replace(step=jnp.full_like(states.step, level.env.max_steps - 1))
                result, stats["autoreset_first_seconds"] = timed(lambda: run_step(ended))
                result, stats["autoreset_warm_seconds"] = timed(lambda: run_step(ended))
                assert np.all(np.asarray(result[0].spawn_pair_attempts) > 0)
                assert np.all(np.asarray(result[0].step) == 0)
                assert np.all(np.asarray(result[0].adaptive.zone_valid))
                log(f"{name} budget={budget}: {json.dumps(stats)}")
                save()

        _train_controls(args, output, report, save, log)
        report["status"] = "passed"
        log(f"Checks passed. Report: {output / 'report.json'}")
    except Exception as error:
        import traceback
        report.update(status="failed", error=str(error), traceback=traceback.format_exc())
        save()
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
