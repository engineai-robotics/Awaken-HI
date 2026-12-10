"""Read run configs written before some config keys were renamed.

Older ``config.yaml`` files use a previous name for the action-head stability
flag. The flag changes numerics, so it is renamed on load instead of being
silently dropped.
"""

from __future__ import annotations

RENAMED_ACTION_MODEL_KEYS = {"use_pre2_spike_stability": "use_action_head_stability"}


def upgrade_legacy_keys(cfg):
    """Rename legacy ``framework.action_model`` keys in place and return ``cfg``.

    Works on plain dicts and OmegaConf ``DictConfig`` objects.
    """
    framework = cfg.get("framework") if cfg is not None else None
    action_model = framework.get("action_model") if framework is not None else None
    if action_model is None:
        return cfg
    for old, new in RENAMED_ACTION_MODEL_KEYS.items():
        if old not in action_model:
            continue
        value = action_model.pop(old)
        if new in action_model and action_model[new] != value:
            raise ValueError(
                f"framework.action_model.{old}={value!r} conflicts with {new}={action_model[new]!r}"
            )
        action_model[new] = value
    return cfg
