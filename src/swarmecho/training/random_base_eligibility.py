"""Frozen target-cell support per discrete base; targets remain continuous."""
from dataclasses import asdict
from functools import wraps
import hashlib
import json
from pathlib import Path

import numpy as np

from swarmecho.training.adaptive_spawn import atomic_json
from swarmecho.training.target_spawn_eligibility import cache_lock


def sampling_source_digest():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for name in ("env/random_bases.py", "env/environment.py", "env/building_bank.py",
                 "env/relay_candidates.py", "env/relay_global.py", "env/obstacles.py",
                 "training/random_base_eligibility.py"):
        digest.update((root / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


class RandomBaseEligibility:
    format = "swarmecho-cell-base-eligibility/v1"

    def __init__(self, level, bank=None, *, map_identities=None):
        if bank is None:
            from swarmecho.env.building_bank import prepare_bank
            bank = prepare_bank([level.building], level.env, plan=True, dynamic_max_geo_distance=True,
                                relay_options=level.training.dynamic_max_geo_distance, randomize_base=True)
        if map_identities is None:
            from swarmecho.training.map_selection import building_identity
            map_identities = [building_identity(level.building, level.building_name)]
        self.map_identities = map_identities
        self.config = level.training.target_spawn_eligibility
        self.maximum = level.env.num_agents
        self.seed = level.training.bank_selection_seed
        self.max_attempts = level.training.spawn_pair_max_attempts
        self.cell_size = bank.envelope.cell_size_m
        self.bases = np.asarray(bank.arrays["gc_bases"])
        self.base_valid = np.asarray(bank.arrays["gc_base_valid"])
        self.lower, self.upper, self.volumes = (
            np.asarray(bank.arrays["target_" + suffix]) for suffix in ("lower", "upper", "volumes"))
        self.cells, self.box_cells, self.histograms, self.quotas = [], [], [], []
        for index, (lower, upper, volumes) in enumerate(zip(self.lower, self.upper, self.volumes)):
            cells, inverse = np.unique(np.floor(((lower + upper) * .5)[volumes > 0] / self.cell_size).astype(int),
                                       axis=0, return_inverse=True)
            lookup = np.zeros(len(volumes), int)
            lookup[volumes > 0] = inverse
            self.cells.append(cells)
            self.box_cells.append(lookup)
            count = int(self.base_valid[index].sum())
            if count == 0:
                raise ValueError(f"Map {index} has no legal floor-cell bases.")
            if self.config.samples_per_map < count:
                raise ValueError("samples_per_map must cover every legal base cell at least once.")
            quotas = np.zeros(self.bases.shape[1], int)
            ids = np.flatnonzero(self.base_valid[index])
            quotas[ids] = self.config.samples_per_map // count
            quotas[ids[:self.config.samples_per_map % count]] += 1
            self.quotas.append(quotas)
            self.histograms.append(np.zeros((len(quotas), len(cells), self.maximum + 1), np.int64))
        # Policy/auxiliary/communication ablations deliberately share preparation.
        identity = dict(format=self.format, config=asdict(self.config), maps=map_identities,
                        env=asdict(level.env), relay=asdict(level.training.dynamic_max_geo_distance),
                        seed=self.seed, attempts=level.training.spawn_pair_max_attempts,
                        sampling_source=sampling_source_digest())
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
        for a in (self.bases, self.base_valid, self.lower, self.upper, self.volumes):
            digest.update(a.tobytes())
        self.identity = digest.hexdigest()
        self._tables = {}

    def _row(self, index):
        return dict(identity=self.identity, cells=self.cells[index].tolist(),
                    bases=self.bases[index].tolist(), quotas=self.quotas[index].tolist(),
                    histogram=self.histograms[index].tolist())

    def _load_map(self, index, row):
        histogram = np.asarray(row.get("histogram"), np.int64)
        if (row.get("identity") != self.identity or row.get("cells") != self.cells[index].tolist()
                or row.get("bases") != self.bases[index].tolist()
                or row.get("quotas") != self.quotas[index].tolist()
                or histogram.shape != self.histograms[index].shape or np.any(histogram < 0)
                or np.any(histogram[:, :, :2])
                or np.any(histogram.sum(axis=(1, 2)) > self.quotas[index])):
            raise ValueError("Random-base eligibility cache differs from map/base/sampling settings.")
        self.histograms[index] = histogram

    def prepare(self, reset, directory, *, checkpoint=None, log=lambda message: None):
        import jax
        import jax.numpy as jnp
        if checkpoint is not None:
            frozen = Path(checkpoint) / "target_spawn_eligibility.json"
            if not frozen.is_file():
                raise ValueError(f"Resume requires frozen per-base target-cell support at {frozen}.")
            self.restore(frozen)
            log("Restored frozen per-base target-cell support.")
            return
        directory = Path(directory) / self.identity

        @jax.jit
        def probe(index, base, keys):
            def point(key):
                state = reset(key, map_id=index, base_index=base)
                return state.target_pos, state.target_required_agents, state.spawn_pair_attempts
            return jax.vmap(point)(keys)

        log(f"Preparing random-base support: {self.config.samples_per_map} probes/map total, shared across legal bases; {directory}")
        with cache_lock(directory):
            for index in range(len(self.cells)):
                path = directory / f"map_{index:05d}.json"
                if path.is_file():
                    self._load_map(index, json.loads(path.read_text(encoding="utf-8")))
                    continue
                lookup = {tuple(c): i for i, c in enumerate(self.cells[index])}
                for base in np.flatnonzero(self.base_valid[index]):
                    quota = int(self.quotas[index][base])
                    key = jax.random.fold_in(jax.random.PRNGKey(self.seed), index)
                    key = jax.random.fold_in(key, int(base) + 90001)
                    keys = jax.random.split(key, quota)
                    # Check one bounded reset first: avoid repeating an impossible
                    # base's entire quota. No fallback to class one is permitted.
                    for start in [0, *range(1, quota, 32)]:
                        width = 1 if start == 0 else 32
                        size = min(width, quota - start)
                        block = keys[np.minimum(np.arange(start, start + width), quota - 1)]
                        targets, required, attempts = jax.device_get(probe(
                            jnp.int32(index), jnp.int32(base), block))
                        targets, required, attempts = targets[:size], required[:size], attempts[:size]
                        valid = np.asarray(attempts) > 0
                        if not valid.any():
                            break
                        coordinates = np.floor(targets[valid] / self.cell_size).astype(int)
                        cell_ids = np.asarray([lookup[tuple(c)] for c in coordinates])
                        np.add.at(self.histograms[index][base], (cell_ids, required[valid].astype(int)), 1)
                atomic_json(path, self._row(index))
                if index == 0 or (index + 1) % 100 == 0 or index + 1 == len(self.cells):
                    log(f"Random-base support: {index + 1}/{len(self.cells)} maps; "
                        f"{np.count_nonzero(self.histograms[index].sum(axis=(1, 2)))}/{self.base_valid[index].sum()} bases supported")
        self.tables()

    def tables(self, minimum=2, maximum=None, *, adaptive_weights=None, map_cdf=None):
        if adaptive_weights is not None:
            raise ValueError("Adaptive cell weighting is not supported with random cell bases.")
        minimum, maximum = max(2, int(minimum)), self.maximum if maximum is None else int(maximum)
        key = minimum, maximum
        if key not in self._tables:
            weights = np.zeros((*self.bases.shape[:2], self.volumes.shape[1]), np.float32)
            for index, histogram in enumerate(self.histograms):
                accepted = histogram.sum(axis=(1, 2))
                cutoff = np.maximum(1, np.ceil(accepted * self.config.minimum_cell_fraction))
                eligible = (histogram.sum(axis=2) >= cutoff[:, None])
                eligible &= histogram[:, :, minimum:maximum + 1].sum(axis=2) > 0
                eligible &= self.base_valid[index, :, None]
                weights[index] = self.volumes[index][None] * eligible[:, self.box_cells[index]]
            self._tables[key] = weights
        weights = self._tables[key].copy()
        supported = np.any(weights > 0, axis=(1, 2))
        if not supported.any():
            raise ValueError(f"No base/target support for agent classes {minimum}..{maximum}; increase samples_per_map or inspect geometry.")
        probabilities = np.ones(len(supported)) if map_cdf is None else np.diff(np.r_[0., map_cdf])
        probabilities = np.where(supported, probabilities, 0.)
        if probabilities.sum() <= 0:
            raise ValueError("Map probabilities have no random-base target support.")
        # Unsupported maps get safe placeholder rows but zero selection probability.
        weights[~supported] = self.volumes[~supported, None, :] * self.base_valid[~supported, :, None]
        cdf = np.cumsum(probabilities / probabilities.sum()).astype(np.float32)
        cdf[-1] = 1.
        return weights, cdf, supported

    def full_task_reset(self, reset):
        """Draw from supported bases on each evaluation map at the full budget."""
        import jax
        import jax.numpy as jnp

        table, _, supported = self.tables()
        if not np.all(supported):
            raise ValueError("An evaluation map has no sampled class-2+ base/target support.")
        weights = jnp.asarray(table)
        base_count = table.shape[1]
        attempts = min(base_count, self.max_attempts)

        @wraps(reset)
        def supported_reset(key, **kwargs):
            kwargs.setdefault("target_spawn_weights", weights)
            if (kwargs.get("target_pos") is None or kwargs.get("base_position") is not None
                    or kwargs.get("base_index") is not None):
                return reset(key, **kwargs)

            # A user-specified target without a recorded base may only be
            # feasible from some cells. Try distinct bases in seeded order.
            order = jax.random.permutation(jax.random.fold_in(key, 0xBA5E), base_count)
            first = reset(key, base_index=order[0], **kwargs)

            def retry(carry):
                index, _ = carry
                return index + 1, reset(key, base_index=order[index], **kwargs)

            _, state = jax.lax.while_loop(
                lambda carry: (carry[0] < attempts) & (carry[1].spawn_pair_attempts == 0),
                retry, (jnp.int32(1), first))
            return state

        supported_reset.target_spawn_weights = weights
        return supported_reset

    def save(self, directory):
        atomic_json(Path(directory) / "target_spawn_eligibility.json", dict(
            format=self.format, identity=self.identity, config=asdict(self.config),
            map_identities=self.map_identities, maps=[self._row(i) for i in range(len(self.cells))]))

    def restore(self, path):
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        if (saved.get("format") != self.format or saved.get("identity") != self.identity
                or len(saved.get("maps", [])) != len(self.cells)):
            raise ValueError("Frozen random-base support changed; use a new run or branch.")
        for index, row in enumerate(saved["maps"]):
            self._load_map(index, row)
        self._tables.clear()
