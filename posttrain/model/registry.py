"""Named constructors for the policy, the VLM backbone and the action head.

Each piece is selected by name from the run config, so adapting to a new
upstream VLM or trying a second action head is a registration rather than an
edit inside :mod:`posttrain.model.policy`. The selector keys are optional:

    framework.policy_type        (default ``flow_matching_policy``)
    framework.backbone_type      (default ``qwen3_vl``)
    framework.action_head_type   (default ``flow_matching_dit``)

The defaults are the combination every existing checkpoint was trained with,
so a config that predates these keys builds exactly the same modules.

Factories are resolved lazily: importing this module, or registering a new
name, never pulls in another backbone's dependencies.
"""

from __future__ import annotations

from typing import Any, Callable

DEFAULT_POLICY = "flow_matching_policy"
DEFAULT_BACKBONE = "qwen3_vl"
DEFAULT_ACTION_HEAD = "flow_matching_dit"

POLICY_TYPE_KEY = "policy_type"
BACKBONE_TYPE_KEY = "backbone_type"
ACTION_HEAD_TYPE_KEY = "action_head_type"

# A table entry is either the class itself or a zero-arg callable returning
# it, which is how the built-ins below defer their imports. Either way the
# class is constructed from the whole run config, so a backbone and a head
# read the same object the trainer and the inference server already pass
# around.
ClassFactory = Callable[[], type]
RegistryEntry = type | ClassFactory


def _flow_matching_policy() -> type:
    from posttrain.model.policy import FlowMatchingPolicy

    return FlowMatchingPolicy


def _qwen3_vl_backbone() -> type:
    from posttrain.model.qwen3_vl import Qwen3VLInterface

    return Qwen3VLInterface


def _flow_matching_dit_head() -> type:
    from posttrain.model.flow_matching_dit import FlowmatchingActionHead

    return FlowmatchingActionHead


POLICIES: dict[str, RegistryEntry] = {DEFAULT_POLICY: _flow_matching_policy}
BACKBONES: dict[str, RegistryEntry] = {DEFAULT_BACKBONE: _qwen3_vl_backbone}
ACTION_HEADS: dict[str, RegistryEntry] = {DEFAULT_ACTION_HEAD: _flow_matching_dit_head}


def _register(
    table: dict[str, RegistryEntry],
    kind: str,
    name: str,
    entry: RegistryEntry,
    override: bool,
) -> None:
    if not name:
        raise ValueError(f"{kind} name must be a non-empty string")
    if name in table and not override:
        raise ValueError(
            f"{kind} `{name}` is already registered; pass override=True to replace it"
        )
    table[name] = entry


def register_policy(name: str, entry: RegistryEntry, *, override: bool = False) -> None:
    """Register a policy class (or a callable returning one) under ``name``."""
    _register(POLICIES, "policy", name, entry, override)


def register_backbone(name: str, entry: RegistryEntry, *, override: bool = False) -> None:
    """Register a VLM backbone class (or a callable returning one) under ``name``."""
    _register(BACKBONES, "backbone", name, entry, override)


def register_action_head(name: str, entry: RegistryEntry, *, override: bool = False) -> None:
    """Register an action head class (or a callable returning one) under ``name``."""
    _register(ACTION_HEADS, "action head", name, entry, override)


def _resolve(table: dict[str, RegistryEntry], kind: str, name: str) -> type:
    try:
        entry = table[name]
    except KeyError:
        raise KeyError(
            f"unknown {kind} `{name}`; registered: {sorted(table)}"
        ) from None
    return entry if isinstance(entry, type) else entry()


def get_policy_class(name: str) -> type:
    return _resolve(POLICIES, "policy", name)


def get_backbone_class(name: str) -> type:
    return _resolve(BACKBONES, "backbone", name)


def get_action_head_class(name: str) -> type:
    return _resolve(ACTION_HEADS, "action head", name)


def _selected(cfg: Any, key: str, default: str) -> str:
    """Read ``framework.<key>``, falling back to the pre-registry default."""
    framework = getattr(cfg, "framework", None)
    if framework is None:
        return default
    name = framework.get(key, None)
    return default if name is None else str(name)


def policy_type(cfg: Any) -> str:
    return _selected(cfg, POLICY_TYPE_KEY, DEFAULT_POLICY)


def backbone_type(cfg: Any) -> str:
    return _selected(cfg, BACKBONE_TYPE_KEY, DEFAULT_BACKBONE)


def action_head_type(cfg: Any) -> str:
    return _selected(cfg, ACTION_HEAD_TYPE_KEY, DEFAULT_ACTION_HEAD)


def build_backbone(cfg: Any):
    """Construct the VLM backbone selected by ``framework.backbone_type``."""
    return get_backbone_class(backbone_type(cfg))(cfg)


def build_action_head(cfg: Any):
    """Construct the action head selected by ``framework.action_head_type``."""
    return get_action_head_class(action_head_type(cfg))(cfg)
