"""LEGACY ADAPTER: restore historical checkpoints with a constant-zero vote input.

TODO(full-release): remove this module and its model/optimizer loading hooks when
historical voting-format checkpoints are no longer supported. This is temporary
compatibility code, not part of the current observation or checkpoint format.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LegacyZeroVoteInput:
    old_obs_dim: int
    # Historical observations began with velocity (3) and connectivity/knowledge (3).
    index: int = 6


def legacy_zero_vote_input(actual, expected):
    """Require evidence that the retired per-agent vote was always zero."""
    if not actual["vote_observation_slot"] or expected["vote_observation_slot"]:
        return None
    if (actual["decommissioning_enabled"] is not True
            or actual["recruitment_enabled"] is not False
            or actual["vote_mode"] is not None
            or actual["observe_base_vote_ratio"] is not False):
        raise ValueError(
            "Checkpoint has a retired vote observation input whose value cannot be proven zero. "
            "Automatic migration requires disabled recruitment, no vote action, and no base vote input; "
            "use the original revision for active or undocumented voting checkpoints."
        )
    old_width, new_width = actual.get("obs_dim"), expected.get("obs_dim")
    if (type(old_width) is not int or type(new_width) is not int
            or new_width <= 6 or old_width != new_width + 1):
        raise ValueError(
            "Legacy zero-vote migration requires exactly one removed observation input; "
            f"checkpoint obs_dim={old_width!r}, model obs_dim={new_width!r}."
        )
    return LegacyZeroVoteInput(old_width)


def _path_parts(key_path):
    # NNX states combine dictionary keys, sequence indices and VariableState.value.
    return tuple(str(getattr(key, "key", getattr(key, "idx", getattr(key, "name", key))))
                 for key in key_path)


def _input_slot(parts, optimizer):
    if (len(parts) < 6 or parts[-6] not in {"actor", "critic"}
            or parts[-5:] != ("encoder", "layers", "0", "kernel", "value")):
        return None
    if not optimizer:
        return parts[-6] if len(parts) == 6 else None
    prefix = parts[:-6]
    if len(prefix) >= 3 and prefix[:2] == ("policy", "opt_state") and prefix[-1] in {"mu", "nu"}:
        return prefix[-1], parts[-6]
    return None


def restore_checkpoint_state(path, state, migration=None, *, optimizer=False):
    """Restore with the original shapes, then remove only the known zero-input rows.

    Orbax's strict shape checks remain enabled. The source checkpoint and metadata
    are never changed, and all unrelated tensors retain their normal restore path.
    """
    import jax
    import jax.numpy as jnp
    import orbax.checkpoint as ocp

    target = state
    selected = {}
    if migration is not None:
        slots = set()

        def original_shape(key_path, value):
            parts = _path_parts(key_path)
            slot = _input_slot(parts, optimizer)
            if slot is None:
                return value
            if slot in slots:
                raise ValueError(f"Ambiguous legacy vote input tensor: {parts}.")
            slots.add(slot)
            if len(value.shape) != 2 or value.shape[0] != migration.old_obs_dim - 1:
                raise ValueError(f"Unexpected legacy vote migration target shape at {parts}: {value.shape}.")
            selected[parts] = tuple(value.shape)
            return jax.ShapeDtypeStruct(
                (migration.old_obs_dim, value.shape[1]), value.dtype,
                sharding=getattr(value, "sharding", None),
            )

        target = jax.tree_util.tree_map_with_path(original_shape, state)
        required = ({(moment, role) for moment in ("mu", "nu") for role in ("actor", "critic")}
                    if optimizer else {"actor", "critic"})
        if slots != required:
            raise ValueError(
                "Cannot locate all legacy vote input tensors for "
                f"{'Adam optimizer' if optimizer else 'model'} migration: found {sorted(slots)}."
            )

    with ocp.Checkpointer(ocp.StandardCheckpointHandler()) as checkpointer:
        restored = checkpointer.restore(str(path), args=ocp.args.StandardRestore(target))
    if migration is None:
        return restored

    def remove_zero_input(key_path, value):
        parts = _path_parts(key_path)
        shape = selected.get(parts)
        if shape is None:
            return value
        if tuple(value.shape) != (migration.old_obs_dim, shape[1]):
            raise ValueError(f"Unexpected restored legacy input shape at {parts}: {value.shape}.")
        return jnp.concatenate((value[:migration.index], value[migration.index + 1:]), axis=0)

    return jax.tree_util.tree_map_with_path(remove_zero_input, restored)
