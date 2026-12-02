# Removed geometry and feasibility variants

The maintained building compiler, roadmap and global relay estimator are explained in [environment](../02_environment_and_physics.md#collision-geometry-and-geodesics) and [training](../03_marl_and_training.md#relay-difficulty-and-target-eligibility).

| Removed alternative | Historical role |
| --- | --- |
| Simplifier relay estimator | Constructed and shortened a candidate relay route as an alternative feasibility estimate |
| Minimal roadmap | Used a smaller set of cell, portal and stair features instead of the full geometry-feature roadmap |
| Disabled feasibility gate/fallback | Allowed alternate reset behaviour when geometric relay-budget filtering was bypassed |
| Training relay-budget override | Used a target-feasibility drone budget different from the configured training fleet |
| Minimum geodesic separation | Rejected base–target pairs with routes shorter than a chosen distance |
| Roadmap corner allowance | Adjusted the historical separation rule to account for route corners |
| Inserted AABB obstacles | Added configured or randomized box obstacles through alternate runtime layout paths |

These alternatives affected target distributions and cached preparation. Historical results need their original geometry, clearance and feasibility settings. A common map filename alone cannot establish equal target difficulty.

G03 samples a legal floor-cell base and a continuous target whose estimated relay requirement is two to seven drones. The legacy fixed-base mode reads the base and any target exclusions from the map for older experiments. [Current placement rules](../02_environment_and_physics.md#target-placement-and-base-positions)
