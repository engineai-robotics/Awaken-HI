"""Humanoid robot config with root motion in a yaw-aligned local frame.

Model action layout (40 dims), re-encoded from the 57-dim source:
  [0:3]   dp      root position delta in the current state's yaw-aligned frame
  [3:9]   rot6d   first two columns of (R_yaw^T R_t), column-major
  [9:38]  dof_pos 29 absolute joints
  [38:40] grippers

Model state is 37 dims: rot6d(6) + dof_pos(29) + gripper(2). The single-frame dp
channel is omitted because it is identically zero.
"""

from posttrain.data.dataset import ModalityConfig
from posttrain.data.transform import (
    ComposedModalityTransform,
    LocalRootTransform,
    StateActionToTensor,
    StateActionTransform,
)


class HumanoidRobotConfig:
    action_chunk_size: int = 50

    video_keys = ["video.head_left"]
    state_keys = [
        "state.gmr_root_pos",
        "state.gmr_root_rot",
        "state.dof_pos",
        "state.gripper",
    ]
    action_keys = [
        "action.gmr_root_pos",
        "action.gmr_root_rot",
        "action.dof_pos",
        "action.gripper",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]

    _rot_keys = ["state.gmr_root_rot", "action.gmr_root_rot"]
    _aux_keys = ["state.gmr_root_pos"]

    @property
    def action_indices(self):
        return list(range(int(self.action_chunk_size)))

    def modality_config(self):
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self, *, joint_no_clip: bool = False) -> ComposedModalityTransform:
        """Scale absolute joints with q01/q99. Preserve root and hand clipping in both modes."""
        if type(joint_no_clip) is not bool:
            raise ValueError("datasets.vla_data.joint_no_clip must be a boolean")
        q99_modes = {
            key: "q99"
            for key in self.state_keys + self.action_keys
            if key not in self._rot_keys + self._aux_keys
        }
        if joint_no_clip:
            for key in ("state.dof_pos", "action.dof_pos"):
                q99_modes[key] = "q99_unclipped"
        return ComposedModalityTransform(
            transforms=[
                LocalRootTransform(
                    apply_to=self._rot_keys + ["state.gmr_root_pos", "action.gmr_root_pos"]
                ),
                StateActionToTensor(apply_to=self.state_keys + self.action_keys),
                StateActionTransform(
                    apply_to=self.state_keys + self.action_keys,
                    normalization_modes=q99_modes,
                ),
            ]
        )


ROBOT_TYPE_CONFIG_MAP = {
    "humanoid_local_root": HumanoidRobotConfig(),
}
