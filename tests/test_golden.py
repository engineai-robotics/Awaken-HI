"""Frozen numbers for the humanoid post-training path.

These constants were checked against the reference implementation. This file
imports only this repository.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from posttrain.data.api import get_vla_dataset  # noqa: E402
from posttrain.data.dataset import LE_ROBOT_STATS_FILENAME, LeRobotSingleDataset, safe_hash  # noqa: E402
from posttrain.data.robot import HumanoidRobotConfig  # noqa: E402
from posttrain.data.sampling import build_sampling_steps  # noqa: E402
from posttrain.data.stats_contract import (  # noqa: E402
    ALLOWED_LOCAL_ROOT_STATS_METHODS,
    validate_local_root_provenance,
)
from posttrain.data.transform.root_frame import LocalRootTransform  # noqa: E402
from posttrain.data.transform.state_action import Normalizer  # noqa: E402
from posttrain.model.flow_matching_dit import FlowmatchingActionHead  # noqa: E402
from posttrain.train.trainer_tools import TrainerUtils  # noqa: E402
from resolve_split_settings import resolve_split_settings  # noqa: E402


class _FakeComponent:
    dataset_name = "real_foo_site_v6"
    trajectory_ids = [0, 1]
    all_steps = [(0, i) for i in range(4)] + [(1, i) for i in range(6)]


def _root_frame_sample():
    rng = np.random.default_rng(0)
    state_pos = rng.normal(size=(1, 3))
    state_quat = rng.normal(size=(1, 4))
    state_quat /= np.linalg.norm(state_quat, axis=-1, keepdims=True)
    action_pos = rng.normal(size=(50, 3))
    action_quat = rng.normal(size=(50, 4))
    action_quat /= np.linalg.norm(action_quat, axis=-1, keepdims=True)
    return {
        "state.gmr_root_pos": state_pos,
        "state.gmr_root_rot": state_quat,
        "action.gmr_root_pos": action_pos,
        "action.gmr_root_rot": action_quat,
        "state.dof_pos": rng.normal(size=(1, 29)),
        "action.dof_pos": rng.normal(size=(50, 29)),
    }


def _tiny_action_config():
    return OmegaConf.create(
        {
            "framework": {
                "action_model": {
                    "action_model_type": "DiT-M",
                    "hidden_size": 64,
                    "add_pos_embed": True,
                    "max_seq_len": 128,
                    "action_dim": 40,
                    "state_dim": 37,
                    "state_dropout_prob": 0.0,
                    "future_action_window_size": 4,
                    "action_horizon": 5,
                    "past_action_window_size": 0,
                    "noise_beta_alpha": 1.5,
                    "noise_beta_beta": 1.0,
                    "noise_s": 0.999,
                    "num_timestep_buckets": 1000,
                    "num_inference_timesteps": 4,
                    "num_target_vision_tokens": 4,
                    "use_action_head_stability": True,
                    "diffusion_model_cfg": {
                        "cross_attention_dim": 32,
                        "dropout": 0.0,
                        "final_dropout": True,
                        "interleave_self_attention": True,
                        "norm_type": "ada_norm",
                        "num_layers": 2,
                        "output_dim": 64,
                        "positional_embeddings": None,
                        "adaln_scale_tanh_max": 1.0,
                        "adaln_shift_tanh_max": 1.0,
                    },
                }
            }
        }
    )


class GoldenTests(unittest.TestCase):
    def test_stats_filename_contract(self):
        self.assertEqual(LE_ROBOT_STATS_FILENAME, "meta/stats_local_root.json")
        self.assertEqual(
            ALLOWED_LOCAL_ROOT_STATS_METHODS,
            frozenset({"exact_full", "native_exact_full_valid_ranges"}),
        )

    def test_stats_provenance_allowlist(self):
        base = {"method": "exact_full", "state_ref": True, "chunk_size": 50}
        self.assertEqual(
            validate_local_root_provenance(base, chunk_size=50, require_exact=True),
            [],
        )
        self.assertEqual(
            validate_local_root_provenance(
                {**base, "method": "native_exact_full_valid_ranges"},
                chunk_size=50,
                require_exact=True,
            ),
            [],
        )
        with self.assertRaises(AssertionError):
            validate_local_root_provenance(
                {**base, "method": "approx_sample"},
                chunk_size=50,
                require_exact=True,
            )
        warnings = validate_local_root_provenance(
            {**base, "method": "approx_sample"},
            chunk_size=50,
            require_exact=False,
        )
        self.assertTrue(any("unsupported" in item for item in warnings))
        with self.assertRaises(AssertionError):
            validate_local_root_provenance(None, chunk_size=50, require_exact=True)
        self.assertTrue(
            validate_local_root_provenance(None, chunk_size=50, require_exact=False)
        )

    def test_dataset_path_is_required(self):
        with self.assertRaises(ValueError):
            get_vla_dataset({"dataset_py": "lerobot_datasets"})

    def test_root_frame_and_q99(self):
        out = LocalRootTransform().apply(_root_frame_sample())
        self.assertNotIn("state.gmr_root_pos", out)
        self.assertEqual(out["action.gmr_root_rot"].shape, (50, 6))
        self.assertEqual(out["state.gmr_root_rot"].shape, (1, 6))
        np.testing.assert_allclose(
            out["action.gmr_root_pos"][0],
            [-0.7767813863358206, 0.6308636953157691, -1.9058441214893347],
        )
        np.testing.assert_allclose(
            out["action.gmr_root_rot"][0],
            [
                0.5613612037627772,
                -0.794337666076511,
                -0.23216647295018067,
                -0.8185279006029538,
                -0.4915712309754234,
                -0.2972705851775918,
            ],
        )
        np.testing.assert_allclose(
            out["state.gmr_root_rot"][0],
            [
                0.722103447035351,
                0.0,
                -0.6917850907468768,
                0.37376145270865024,
                0.8414817763653718,
                0.3901420209540345,
            ],
        )

        normalized = Normalizer("q99", {"q01": [0.1, -0.2, 0.0], "q99": [0.9, 0.4, 0.0]}).forward(
            torch.tensor([[0.1, 0.0, 3.0], [0.9, 0.4, -1.0], [0.5, 0.1, 0.0]])
        )
        torch.testing.assert_close(
            normalized,
            torch.tensor(
                [
                    [-1.0, -0.3333333730697632, 1.0],
                    [1.0, 1.0, -1.0],
                    [1.1920928955078125e-07, 0.0, 0.0],
                ]
            ),
        )

    def test_repeat_indices_and_step_cache_key(self):
        self.assertEqual(safe_hash(("epoch", 3, 42)), 166577408993002508326105373835514818192)
        rules = [{"name": "site_x3", "dataset_pattern": "real_*_site_v6", "repeat": 3}]
        steps = build_sampling_steps(_FakeComponent(), "train", rules)
        self.assertEqual(len(steps), 30)
        self.assertEqual(steps[0], (0, 0))
        self.assertEqual(steps[10], (0, 0))
        self.assertEqual(steps[29], (1, 5))

        dataset = LeRobotSingleDataset.__new__(LeRobotSingleDataset)
        dataset.delete_pause_frame = False
        dataset._dataset_name = "real_foo_site_v6"
        dataset.data_cfg = {
            "episode_split_policy": "stride",
            "episode_split": "train",
            "val_stride": 1000,
        }
        dataset._exclude_episodes = {1, 2, 3}
        dataset._resolve_exclude_episodes_path = lambda: None
        self.assertEqual(dataset._get_steps_config_key(), "c52daee991cf")

    def test_robot_layout_and_split_defaults(self):
        cfg = HumanoidRobotConfig()
        self.assertEqual(cfg.modality_config()["action"].modality_keys[0], "action.gmr_root_pos")
        self.assertEqual(list(cfg.modality_config()["action"].delta_indices), list(range(50)))
        modes = cfg.transform().transforms[-1].normalization_modes
        self.assertEqual(
            set(modes),
            {
                "state.dof_pos",
                "state.gripper",
                "action.gmr_root_pos",
                "action.dof_pos",
                "action.gripper",
            },
        )
        self.assertNotIn("state.gmr_root_pos", modes)
        self.assertNotIn("action.gmr_root_rot", modes)
        settings = resolve_split_settings(REPO / "configs" / "train_humanoid.yaml", [])
        self.assertEqual(settings, {"episode_split_policy": "stride", "val_stride": 1000})

    def test_flow_matching_forward(self):
        torch.manual_seed(0)
        head = FlowmatchingActionHead(_tiny_action_config()).eval()
        torch.manual_seed(1)
        vl = torch.randn(2, 6, 32)
        actions = torch.randn(2, 5, 40)
        state = torch.randn(2, 1, 37)
        mask = torch.ones(2, 6)
        action_mask = torch.ones(2, 5)
        action_mask[:, -1] = 0
        torch.manual_seed(2)
        loss = head(vl, actions, state, encoder_attention_mask=mask, action_mask=action_mask)
        torch.manual_seed(3)
        pred = head.predict_action(vl, state, encoder_attention_mask=mask)
        self.assertAlmostEqual(float(loss.detach()), 2.0619735717773438, places=5)
        torch.testing.assert_close(
            pred.reshape(-1)[:4],
            torch.tensor(
                [
                    -0.07805085182189941,
                    0.4191989600658417,
                    -0.6257035732269287,
                    -0.03161242604255676,
                ]
            ),
        )

    def test_full_load_is_exact(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(2, 2, bias=False)

        model = Tiny()
        weight = model.layer.weight.detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save({"layer.weight": weight}, path)
            loaded = TrainerUtils.load_checkpoint_weights(Tiny(), str(path), reload_modules="")
            torch.testing.assert_close(loaded.layer.weight, weight)

            for extra in ("other.weight", "unused_head.weight"):
                torch.save({"layer.weight": weight, extra: torch.zeros(1)}, path)
                with self.assertRaises(RuntimeError):
                    TrainerUtils.load_checkpoint_weights(Tiny(), str(path), reload_modules=None)

            torch.save({"unused_head.weight": torch.zeros(3)}, path)
            with self.assertRaises(RuntimeError):
                TrainerUtils.load_checkpoint_weights(Tiny(), str(path), reload_modules=None)


if __name__ == "__main__":
    unittest.main()
