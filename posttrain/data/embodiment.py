"""Embodiment tag used by the humanoid loader."""

from enum import Enum


class EmbodimentTag(Enum):
    NEW_EMBODIMENT = "new_embodiment"


ROBOT_TYPE_TO_EMBODIMENT_TAG = {
    "humanoid_local_root": EmbodimentTag.NEW_EMBODIMENT,
}
