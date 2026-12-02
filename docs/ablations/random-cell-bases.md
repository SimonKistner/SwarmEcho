# Random cell bases: local verification before cluster runs

Enable the existing `training.randomize_base=true` switch on G03. No new level
settings are added. The level's default remains static-base mode.

| | Static base | Random cell base |
|---|---|---|
| Base | Saved map position | Uniform supported floor-cell centre on any storey |
| Stair cells | Existing saved base | Both lower and upper stair cells excluded |
| Target volume | Saved exclusion cells respected | Saved exclusions overridden; physical geometry still respected |
| Initialization | One base's cached relay labels and target-cell support | Shared map graph, cached labels and target-cell support per legal base |
| Episode reset | Fresh continuous target, existing feasibility check | Pick supported base, then fresh continuous target, existing estimator using that base's cached labels |
| Accepted difficulty | Existing curriculum | Estimated class 2 through current curriculum budget |
| Validation cases | Frozen map, key and target | Frozen map, key, base and target |

Base launch and cleanup clearance are checked during preparation. Upper-storey
floor stations use a clearance-safe launch anchor for reward geodesics and path
labels. Physical radio links still originate at the station. The saved map files
and their exclusions are never rewritten.

The existing 800 probes per map are divided across legal bases, **not multiplied
by the number of bases**. Histograms identify usable target cells for each base
and curriculum budget; they do not supply a finite list of training targets.
`minimum_cell_fraction` applies to the accepted probes for the selected base.
Unsupported bases/maps are omitted for that budget. This is sampled support,
so small or rare feasible regions can be missed. Reset retries are bounded and
never fall back to estimated class one. Occasional actual one-drone solutions
can still occur through estimator error, as agreed.

Fresh targets still require target-to-candidate LOS/range checks. Base-to-candidate
reachability and relay hop counts are cached; there is no per-reset graph BFS.
Preparation and storage increase with the number of legal bases. Actual savings
or slowdowns must be measured, including retry tails and missing path labels.
New source identities invalidate old derived caches once; the saved map pool
remains usable.

## Four experiments

`cluster/manifests/random-base/g03_random_cell_base_2b.json` contains the matrix:

| Variant | TarMAC | Auxiliary policy-loss weight |
|---|---:|---:|
| `TM_A0` | On | 0 |
| `TM_A03` | On | 0.3 |
| `noTM_A0` | Off | 0 |
| `noTM_A03` | Off | 0.3 |

The existing detached path head remains enabled for weight-zero controls. The
manifest preserves the G03 forward curriculum, uses a common map-selection seed,
and specifies three policy seeds and 2B steps per run: four variants, 12 runs.
Auxiliary and TarMAC settings do not enter the spawn-support cache identity.
No jobs are submitted by the checks below.

## Run locally

From the repository root in the existing Linux/WSL training environment:

```bash
python -m pytest -q tests/test_random_bases.py tests/test_validation.py
python -m swarmecho.analysis.check_random_bases --maps 8 --envs 96 --rounds 5 --train-updates 4
```

The second command builds an isolated ten-map pool, measures both sampling modes,
then runs the four controls sequentially in fresh processes. Sampling exits
before training begins, so its GPU allocations are released. Training uses the
same eight training maps and two held-out maps, 96 lanes, 50 rollout steps, and
12 validation episodes. Only for these smoke runs, auxiliary warmup/ramp are
shortened to 0/1 so supervision can become active within a few updates. A short
untrained run may still have no sightings; inspect supervision counts rather
than assuming a nonzero auxiliary gradient was exercised.

Results are written under the printed `outputs/random_base_check_<time>` folder:

- `report.json`: cold and cached preparation, device-bank bytes, reset throughput,
  retry percentiles, map/base coverage, path-label availability, all four training
  timings and auxiliary metrics.
- `sampling/checks.log`: sampling checks and timings.
- One log per variant, plus complete training artifacts under `training/`.

The checker asserts legal base placement, cleanup clearance, estimated target
classes at budgets 2 and 7, continuous target diversity, replay of an explicit
base/target pair, reward/reference-path agreement where a reference route exists,
and batched episode-end resampling. Training checks verify finite PPO metrics,
the requested ablation switches, identical spawn-support identities, and identical
frozen validation pairs across runs and their checkpoints. Missing reference
routes are counted rather than silently replaced; their frequency needs review.

For sampling-only checks, omit `--train-updates`. Use a new `--output` directory
for each invocation. A larger sampling-only pass, for example `--maps 32 --envs
192 --rounds 10`, gives better retry-tail coverage after the first pass succeeds.

## Review before submission

Provide the output folder (or its `report.json` and logs) for review. Check:

1. Both sampling modes pass, all four runs complete, and frozen cases agree.
2. Base coverage includes upper storeys and excludes both parts of stair shafts.
3. Warm reset/autoreset times and retry tails are acceptable compared with static
   bases; missing reference-route rates are low enough for useful supervision.
4. Training timings distinguish compilation/startup from subsequent updates;
   auxiliary supervision was actually observed in the relevant runs, or needs a
   longer smoke run.
5. Cache/storage sizes and preparation cost are acceptable when scaled to the
   3,600 training maps plus 400 validation maps. Small local runs alone do not
   establish full-bank GPU memory fit or cluster throughput.

The final cluster runs remain pending until these results have been reviewed.

## Local report reviewed on 1 December 2026

Source: `outputs/random_base_check_20261201T141745Z/sampling/report.json`.
Sampling passed on eight maps, 96 lanes and five rounds per budget, using CUDA.

| Measurement | Static base | Random cell base |
|---|---:|---:|
| Cold bank + support preparation, eight maps | 10.26 s | 19.44 s |
| Disk-cached bank + support load | 0.262 s | 0.271 s |
| Median time for 96 resets, budget 2 | 13.42 ms | 17.30 ms |
| Median time for 96 resets, budget 7 | 8.59 ms | 11.67 ms |
| Warm batched autoreset, budget 2 | 32.81 ms | 31.78 ms |
| Warm batched autoreset, budget 7 | 16.74 ms | 22.55 ms |

All 23 legal bases on each map had sampled support at both budgets. Each budget
observed 162 distinct map/base combinations across all three storeys. All 480
budget-two targets were classified as two agents; full-budget targets spanned
classes 2–7. Random-mode retry counts were median 1, p95 2/1, maximum 8/3 for
budgets 2/7. There were no missing reference routes among the 96 checked pairs
per budget. Targets occupied formerly excluded cells in 62/480 and 86/480 draws.

The parent report also finished with `status: passed`. All four controls completed
four PPO updates (19,200 environment steps), retained the same spawn-support
identity and identical 12-case validation pairs, and preserved those pairs in two
checkpoints per run. Both weight-zero controls had zero auxiliary gradient into
the policy; both weight-0.3 variants had nonzero auxiliary policy gradients.

| Local control | Warm update times (updates 3 / 4) | Final aux/PPO gradient ratio | Total process time |
|---|---:|---:|---:|
| TarMAC, aux 0 | 1.518 / 1.334 s | 0 | 220.4 s |
| TarMAC, aux 0.3 | 1.477 / 1.320 s | 0.164 | 174.3 s |
| No TarMAC, aux 0 | 1.353 / 1.168 s | 0 | 161.5 s |
| No TarMAC, aux 0.3 | 1.411 / 1.206 s | 0.444 | 161.9 s |

Each update used 96 environments and 50 rollout steps. Process totals include
startup, compilation, validation and artifacts; the first run also prepared
shared caches. Compare warmed update times, not these process totals, for
execution cost. These short runs establish functionality, not learning quality
or full-bank throughput/memory fit. No training episode completed within 200
steps per lane (the limit is 700); episode-end resampling was exercised separately
by the sampling check. The local report uses the earlier variant names; those
files are unchanged. The concise cluster names below select the same four controls.

## Prepared cluster submissions

Names follow `CLU_G03_RB_fwd_H50C_2B_<variant>_seed<seed>`:
`RB` = random cell base, `fwd` = forward curriculum, `H50C` = hold 50 steps plus
cleanup, `2B` = step budget, `TM`/`noTM` = TarMAC on/off, `A0`/`A03` = auxiliary
policy-loss weight 0/0.3. Three seeds produce 12 independent runs.

| Seed | TM, aux 0 | TM, aux 0.3 | No TM, aux 0 | No TM, aux 0.3 |
|---|---:|---:|---:|---:|
| 456801 | 1 | 2 | 3 | 4 |
| 456802 | 5 | 6 | 7 | 8 |
| 456803 | 9 | 10 | 11 | 12 |

From the repository root in PowerShell, submit all 12 when ready:

```powershell
.\cluster\submit.ps1 -Config .\cluster\manifests\random-base\g03_random_cell_base_2b.json
```

To warm shared derived caches with the first run before starting the others:

```powershell
.\cluster\submit.ps1 -Config .\cluster\manifests\random-base\g03_random_cell_base_2b.json -Trials 1
# After its startup/cache preparation finishes:
.\cluster\submit.ps1 -Config .\cluster\manifests\random-base\g03_random_cell_base_2b.json -Trials (2..12)
```

Choose either the full batch or the staged commands; do not submit both.

The manifest pins `training.map_pool_path` to the fetched G03 run's existing pool:

```text
/pfss/mlde/workspaces/mlde_wsp_RAI_WS/ar44ruca/swarm_echo/map_pools/pool_20261125T215935Z_5a2b40b6bd12_seed3625254612_d3041f
```

Its recorded generation, roadmap and spawn settings match the local test, and
the current geometry-source SHA256 is identical (`269b84f612bf206d784cc4cf2f22225aed3a29788086665d2fe4c4eab349af0e`).
The fetched run selected 3,600 training and 400 validation maps from this pool.
No new building pool is required: random mode overrides saved base/exclusion
data in derived records. Keep `random_buildings.advanced_exclustion_base_LOS=true`
as in the saved pool; disabling it would change the pool compatibility key.

Random-base relay labels and per-base target support are new derived caches in
that pool. They are shared across the four variants and three seeds. The pin
causes a clear error if the pool is missing or incompatible, instead of creating
a replacement. Remote availability was taken from the fetched run record, not
checked through a live cluster session. The actual submission planner and manifest
validator accepted all 12 unique run names; no matching local run/receipt folders
were found. No submissions were executed.

## Additional TarMAC seeds (2 December 2026)

`cluster/manifests/random-base/g03_rb_tm_extra_seeds.json` adds only seeds
456804 and 456805 to `TM_A0` and `TM_A03`: four new runs, bringing each of
those two groups to five seeds. The no-TarMAC groups remain at three seeds.
The names, W&B groups, forward curriculum, 2B budget and pinned building pool
match the existing runs. The current G03 level matches their submission snapshots.

| Trial | Variant | Seed |
|---|---|---:|
| 1 | TM_A0 | 456804 |
| 2 | TM_A03 | 456804 |
| 3 | TM_A0 | 456805 |
| 4 | TM_A03 | 456805 |

Submit the additional four runs from the repository root in PowerShell:

```powershell
.\cluster\submit.ps1 -Config .\cluster\manifests\random-base\g03_rb_tm_extra_seeds.json
```

The original twelve-run manifest is unchanged. No submissions were executed.
