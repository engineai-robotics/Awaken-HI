"""Contract tests for the policy/backbone/head registry and the algorithm split.

These pin the two properties the refactor had to preserve: a config written
before the selector keys existed still builds the original modules under the
original checkpoint key prefixes, and the extracted algorithm reports exactly
the metrics the trainer used to assemble inline.
"""

import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from posttrain.model import registry  # noqa: E402
from posttrain.model.flow_matching_dit import FlowmatchingActionHead  # noqa: E402
from posttrain.model.policy import FlowMatchingPolicy, build_policy  # noqa: E402
from posttrain.model.qwen3_vl import Qwen3VLInterface  # noqa: E402
from posttrain.train import algorithms  # noqa: E402
from posttrain.train.algorithms import (  # noqa: E402
    FlowMatchingSFT,
    LossOutputs,
    PostTrainAlgorithm,
    build_algorithm,
)
from posttrain.train.config_tracker import wrap_config  # noqa: E402
from posttrain.train.trainer_tools import load_full_state_dict  # noqa: E402

HIDDEN_SIZE = 32


def _action_model_config():
    """The action-head geometry used by the golden flow-matching test."""
    return {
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
        "use_action_conditioning_layernorm": True,
        "diffusion_model_cfg": {
            "cross_attention_dim": HIDDEN_SIZE,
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


def _policy_config(**framework_extras):
    """A full-policy config shaped like a run config, minus the real weights."""
    framework = {"action_model": _action_model_config(), "qwenvl": {"base_vlm": ""}}
    framework.update(framework_extras)
    return OmegaConf.create({"framework": framework})


class _StubBackbone(nn.Module):
    """Stands in for a VLM: only the hidden size and some parameters matter."""

    def __init__(self, config=None):
        super().__init__()
        self.projection = nn.Linear(4, 4)
        self.model = SimpleNamespace(config=SimpleNamespace(hidden_size=HIDDEN_SIZE))


class _StubActionHead(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.decoder = nn.Linear(4, 4)


@contextmanager
def _registered(table, name, factory):
    """Temporarily add a registry entry, restoring the table afterwards."""
    previous = dict(table)
    table[name] = factory
    try:
        yield
    finally:
        table.clear()
        table.update(previous)


class RegistryDefaultsTests(unittest.TestCase):
    def test_config_without_selector_keys_resolves_to_original_classes(self):
        legacy = OmegaConf.load(REPO / "configs" / "train_humanoid.yaml")
        self.assertNotIn("policy_type", legacy.framework)
        self.assertNotIn("backbone_type", legacy.framework)
        self.assertNotIn("action_head_type", legacy.framework)

        self.assertEqual(registry.policy_type(legacy), "flow_matching_policy")
        self.assertEqual(registry.backbone_type(legacy), "qwen3_vl")
        self.assertEqual(registry.action_head_type(legacy), "flow_matching_dit")

        self.assertIs(registry.get_policy_class(registry.policy_type(legacy)), FlowMatchingPolicy)
        self.assertIs(registry.get_backbone_class(registry.backbone_type(legacy)), Qwen3VLInterface)
        self.assertIs(
            registry.get_action_head_class(registry.action_head_type(legacy)),
            FlowmatchingActionHead,
        )

    def test_missing_framework_section_still_resolves(self):
        empty = OmegaConf.create({})
        self.assertEqual(registry.policy_type(empty), registry.DEFAULT_POLICY)
        self.assertEqual(registry.backbone_type(empty), registry.DEFAULT_BACKBONE)
        self.assertEqual(registry.action_head_type(empty), registry.DEFAULT_ACTION_HEAD)

    def test_explicit_selectors_match_the_defaults(self):
        explicit = OmegaConf.create(
            {
                "framework": {
                    "policy_type": "flow_matching_policy",
                    "backbone_type": "qwen3_vl",
                    "action_head_type": "flow_matching_dit",
                }
            }
        )
        default = OmegaConf.create({"framework": {}})
        self.assertEqual(registry.policy_type(explicit), registry.policy_type(default))
        self.assertEqual(registry.backbone_type(explicit), registry.backbone_type(default))
        self.assertEqual(registry.action_head_type(explicit), registry.action_head_type(default))

    def test_unknown_name_lists_the_registered_ones(self):
        for resolve, kind in (
            (registry.get_policy_class, "policy"),
            (registry.get_backbone_class, "backbone"),
            (registry.get_action_head_class, "action head"),
        ):
            with self.assertRaises(KeyError) as caught:
                resolve("does_not_exist")
            self.assertIn(kind, str(caught.exception))

    def test_registration_refuses_to_clobber_without_override(self):
        with _registered(registry.BACKBONES, "stub", _StubBackbone):
            with self.assertRaises(ValueError):
                registry.register_backbone("stub", _StubBackbone)
            registry.register_backbone("stub", _StubActionHead, override=True)
            self.assertIs(registry.get_backbone_class("stub"), _StubActionHead)
        self.assertNotIn("stub", registry.BACKBONES)


class ActionHeadConstructionTests(unittest.TestCase):
    def test_registry_builds_the_same_head_as_direct_construction(self):
        cfg = _policy_config()

        torch.manual_seed(0)
        direct = FlowmatchingActionHead(cfg)
        torch.manual_seed(0)
        via_registry = registry.build_action_head(cfg)

        self.assertIsInstance(via_registry, FlowmatchingActionHead)
        direct_state = direct.state_dict()
        registry_state = via_registry.state_dict()
        self.assertEqual(list(direct_state), list(registry_state))
        for key, value in direct_state.items():
            torch.testing.assert_close(registry_state[key], value)


class CheckpointContractTests(unittest.TestCase):
    """The state-dict prefixes a released checkpoint is loaded against."""

    def _stub_policy(self, cfg):
        with _registered(registry.BACKBONES, registry.DEFAULT_BACKBONE, _StubBackbone):
            with _registered(registry.ACTION_HEADS, registry.DEFAULT_ACTION_HEAD, _StubActionHead):
                return build_policy(cfg)

    def test_module_prefixes_are_unchanged(self):
        policy = self._stub_policy(_policy_config())

        self.assertIsInstance(policy, FlowMatchingPolicy)
        self.assertIsInstance(policy.qwen_vl_interface, _StubBackbone)
        self.assertIsInstance(policy.action_model, _StubActionHead)
        self.assertIsInstance(policy.action_conditioning_layernorm, nn.LayerNorm)

        prefixes = {key.split(".")[0] for key in policy.state_dict()}
        self.assertEqual(
            prefixes,
            {"qwen_vl_interface", "action_model", "action_conditioning_layernorm"},
        )

    def test_cross_attention_dim_follows_the_built_backbone(self):
        cfg = _policy_config()
        cfg.framework.action_model.diffusion_model_cfg.cross_attention_dim = 1
        self._stub_policy(cfg)
        self.assertEqual(
            cfg.framework.action_model.diffusion_model_cfg.cross_attention_dim, HIDDEN_SIZE
        )

    def test_state_dict_round_trips_through_the_strict_loader(self):
        """What training saves is what the inference server strictly loads."""
        saved = self._stub_policy(_policy_config()).state_dict()
        reloaded = self._stub_policy(_policy_config())
        # Raises on any missing or unexpected key.
        load_full_state_dict(reloaded, dict(saved))
        for key, value in reloaded.state_dict().items():
            torch.testing.assert_close(value, saved[key])

    def test_build_policy_honours_the_selector(self):
        class _OtherPolicy(nn.Module):
            def __init__(self, config=None):
                super().__init__()
                self.config = config

        with _registered(registry.POLICIES, "other", _OtherPolicy):
            cfg = _policy_config(policy_type="other")
            self.assertIsInstance(build_policy(cfg), _OtherPolicy)


def _legacy_loss_metrics(output_dict, action_loss):
    """The metric block exactly as ``_train_step`` assembled it before the split."""
    extra_metrics = {
        k: v
        for k, v in output_dict.items()
        if k.startswith("debug/") and isinstance(v, (int, float))
    }
    metrics = {}
    metrics.update(extra_metrics)
    if "bridge_loss" in output_dict:
        metrics["bridge_loss"] = output_dict["bridge_loss"].item()
    if "loss" in output_dict and output_dict.get("loss") is not action_loss:
        metrics["total_loss"] = output_dict["loss"].item()
    for key in output_dict:
        if key.startswith("ce_loss_layer"):
            metrics[key] = output_dict[key].item()
    return metrics


class AlgorithmSelectionTests(unittest.TestCase):
    def test_config_without_the_key_selects_flow_matching_sft(self):
        legacy = OmegaConf.load(REPO / "configs" / "train_humanoid.yaml")
        self.assertNotIn("algorithm", legacy.trainer)
        self.assertEqual(algorithms.algorithm_type(legacy), "flow_matching_sft")
        self.assertIsInstance(build_algorithm(legacy), FlowMatchingSFT)

    def test_missing_trainer_section_still_resolves(self):
        self.assertEqual(
            algorithms.algorithm_type(OmegaConf.create({})), algorithms.DEFAULT_ALGORITHM
        )

    def test_explicit_name_matches_the_default(self):
        explicit = OmegaConf.create({"trainer": {"algorithm": "flow_matching_sft"}})
        self.assertIs(type(build_algorithm(explicit)), FlowMatchingSFT)

    def test_unknown_algorithm_lists_the_registered_ones(self):
        with self.assertRaises(KeyError) as caught:
            algorithms.get_algorithm_class("ppo")
        self.assertIn("flow_matching_sft", str(caught.exception))

    def test_registration_refuses_to_clobber_without_override(self):
        class _Stub(PostTrainAlgorithm):
            name = "stub_algorithm"

            def compute_loss(self, model, batch):
                raise NotImplementedError

        with _registered(algorithms.ALGORITHMS, "stub_algorithm", _Stub):
            with self.assertRaises(ValueError):
                algorithms.register_algorithm(_Stub)
            algorithms.register_algorithm(_Stub, override=True)
        self.assertNotIn("stub_algorithm", algorithms.ALGORITHMS)


class AlgorithmMetricsParityTests(unittest.TestCase):
    """``loss_metrics`` must reproduce the inline block key-for-key and in order."""

    def setUp(self):
        self.algorithm = FlowMatchingSFT(OmegaConf.create({}))

    def _assert_matches_legacy(self, outputs, action_loss):
        expected = _legacy_loss_metrics(outputs, action_loss)
        actual = self.algorithm.loss_metrics(
            LossOutputs(
                total_loss=outputs.get("loss", action_loss),
                action_loss=action_loss,
                outputs=outputs,
            )
        )
        self.assertEqual(actual, expected)
        self.assertEqual(list(actual), list(expected))

    def test_action_loss_only(self):
        action_loss = torch.tensor(1.25)
        self._assert_matches_legacy({"action_loss": action_loss}, action_loss)

    def test_all_auxiliary_scalars(self):
        action_loss = torch.tensor(1.25)
        outputs = {
            "action_loss": action_loss,
            "loss": torch.tensor(2.5),
            "bridge_loss": torch.tensor(0.5),
            "debug/pred_actions_finite": 1.0,
            "debug/velocity_max_abs": 3.5,
            "debug/not_a_scalar": torch.tensor(1.0),
            "ce_loss_layer0": torch.tensor(0.25),
            "ce_loss_layer1": torch.tensor(0.75),
        }
        self._assert_matches_legacy(outputs, action_loss)

        metrics = self.algorithm.loss_metrics(
            LossOutputs(total_loss=outputs["loss"], action_loss=action_loss, outputs=outputs)
        )
        self.assertNotIn("debug/not_a_scalar", metrics)
        self.assertEqual(metrics["total_loss"], 2.5)
        self.assertEqual(metrics["bridge_loss"], 0.5)

    def test_loss_aliased_to_action_loss_reports_no_total(self):
        action_loss = torch.tensor(1.25)
        outputs = {"action_loss": action_loss, "loss": action_loss}
        self._assert_matches_legacy(outputs, action_loss)
        self.assertNotIn(
            "total_loss",
            self.algorithm.loss_metrics(
                LossOutputs(total_loss=action_loss, action_loss=action_loss, outputs=outputs)
            ),
        )

    def test_diagnostic_metrics_are_the_skipped_microbatch_subset(self):
        action_loss = torch.tensor(float("nan"))
        outputs = {
            "action_loss": action_loss,
            "bridge_loss": torch.tensor(0.5),
            "debug/pred_actions_finite": 0.0,
        }
        losses = LossOutputs(total_loss=action_loss, action_loss=action_loss, outputs=outputs)
        self.assertEqual(
            self.algorithm.diagnostic_metrics(losses), {"debug/pred_actions_finite": 0.0}
        )


class AlgorithmForwardTests(unittest.TestCase):
    class _Model:
        def __init__(self, outputs):
            self.outputs = outputs
            self.batches = []

        def forward(self, batch):
            self.batches.append(batch)
            return self.outputs

    def test_total_loss_falls_back_to_action_loss(self):
        action_loss = torch.tensor(1.5)
        model = self._Model({"action_loss": action_loss})
        losses = FlowMatchingSFT(OmegaConf.create({})).compute_loss(model, ["sample"])
        self.assertIs(losses.action_loss, action_loss)
        self.assertIs(losses.total_loss, action_loss)
        self.assertEqual(model.batches, [["sample"]])

    def test_total_loss_prefers_an_explicit_loss(self):
        action_loss = torch.tensor(1.5)
        total = torch.tensor(4.0)
        model = self._Model({"action_loss": action_loss, "loss": total})
        losses = FlowMatchingSFT(OmegaConf.create({})).compute_loss(model, ["sample"])
        self.assertIs(losses.action_loss, action_loss)
        self.assertIs(losses.total_loss, total)


class TrainStepMetricsTests(unittest.TestCase):
    """``_train_step`` must emit the same metrics, in the same order, as before.

    The distributed step machinery is replaced with no-ops so only the
    algorithm/trainer boundary is under test.
    """

    @staticmethod
    @contextmanager
    def _stubbed_loop(train_module, calls):
        from posttrain.train.optimizer_step import StepResult

        @contextmanager
        def _accumulation_context(accelerator, model):
            yield

        def _optimizer_update(
            accelerator, model, optimizer, scheduler, gradient_clipping=None, before_step=None
        ):
            if before_step is not None:
                before_step(None)
            return StepResult(boundary=True, updated=True, skipped=False, grad_norm=None)

        originals = {
            name: getattr(train_module, name)
            for name in ("accumulation_context", "backward_loss", "optimizer_update",
                         "is_deepspeed_engine", "skip_microbatch")
        }
        train_module.accumulation_context = _accumulation_context
        train_module.backward_loss = lambda *a: calls.append("backward")
        train_module.optimizer_update = _optimizer_update
        train_module.is_deepspeed_engine = lambda model: False
        train_module.skip_microbatch = lambda *a: calls.append("skip")
        try:
            yield
        finally:
            for name, value in originals.items():
                setattr(train_module, name, value)

    def _run(self, outputs, *, skip_nonfinite_loss=True):
        import posttrain.train.train as train_module

        config = OmegaConf.create(
            {
                "trainer": {
                    "skip_nonfinite_loss": skip_nonfinite_loss,
                    "gradient_clipping": 1.0,
                    "monitor_grad_norm": False,
                }
            }
        )
        trainer = train_module.VLATrainer.__new__(train_module.VLATrainer)
        trainer.config = config
        trainer.algorithm = build_algorithm(config)
        trainer.model = AlgorithmForwardTests._Model(outputs)
        trainer.accelerator = SimpleNamespace(is_main_process=False)
        trainer.optimizer = None
        trainer.lr_scheduler = None
        trainer.completed_steps = 0

        calls = []
        with self._stubbed_loop(train_module, calls):
            return trainer._train_step(["sample"]), calls

    @staticmethod
    def _finite_outputs():
        return {
            "action_loss": torch.tensor(1.25),
            "loss": torch.tensor(2.5),
            "bridge_loss": torch.tensor(0.5),
            "debug/velocity_max_abs": 2.0,
            "ce_loss_layer0": torch.tensor(0.25),
        }

    def _assert_metrics(self, metrics, expected):
        self.assertEqual(list(metrics), list(expected))
        self.assertEqual(metrics, expected)

    def test_finite_microbatch_with_nonfinite_guard_on(self):
        metrics, calls = self._run(self._finite_outputs())
        self.assertEqual(calls, ["backward"])
        self._assert_metrics(
            metrics,
            {
                "action_dit_loss": 1.25,
                "train/optimizer_step_completed": 1.0,
                "train/skipped_step": 0.0,
                "loss/raw_action_dit_loss": 1.25,
                "train/nonfinite_loss": 0.0,
                "debug/velocity_max_abs": 2.0,
                "bridge_loss": 0.5,
                "total_loss": 2.5,
                "ce_loss_layer0": 0.25,
            },
        )

    def test_finite_microbatch_with_nonfinite_guard_off(self):
        metrics, calls = self._run(self._finite_outputs(), skip_nonfinite_loss=False)
        self.assertEqual(calls, ["backward"])
        self._assert_metrics(
            metrics,
            {
                "action_dit_loss": 1.25,
                "train/optimizer_step_completed": 1.0,
                "train/skipped_step": 0.0,
                "debug/velocity_max_abs": 2.0,
                "bridge_loss": 0.5,
                "total_loss": 2.5,
                "ce_loss_layer0": 0.25,
            },
        )

    def test_nonfinite_microbatch_is_skipped_before_backward(self):
        outputs = {
            "action_loss": torch.tensor(float("nan")),
            "bridge_loss": torch.tensor(0.5),
            "debug/pred_actions_finite": 0.0,
        }
        metrics, calls = self._run(outputs)

        # The window is preserved rather than consumed: no backward ran.
        self.assertEqual(calls, ["skip"])
        self.assertEqual(
            list(metrics),
            [
                "action_dit_loss",
                "loss/raw_action_dit_loss",
                "train/nonfinite_loss",
                "train/skipped_step",
                "train/optimizer_step_completed",
                "debug/pred_actions_finite",
            ],
        )
        self.assertTrue(torch.isnan(torch.tensor(metrics["action_dit_loss"])))
        self.assertTrue(torch.isnan(torch.tensor(metrics["loss/raw_action_dit_loss"])))
        self.assertEqual(metrics["train/nonfinite_loss"], 1.0)
        self.assertEqual(metrics["train/skipped_step"], 1.0)
        self.assertEqual(metrics["train/optimizer_step_completed"], 0.0)
        self.assertEqual(metrics["debug/pred_actions_finite"], 0.0)
        # Auxiliary losses are not reported for a microbatch that never stepped.
        self.assertNotIn("bridge_loss", metrics)


class AccessTrackedConfigTests(unittest.TestCase):
    """The trainer wraps the run config, and the server reads what it saved."""

    @staticmethod
    def _legacy_config():
        return OmegaConf.load(REPO / "configs" / "train_humanoid.yaml")

    def test_selectors_resolve_through_the_tracking_wrapper(self):
        cfg = wrap_config(self._legacy_config())
        self.assertEqual(registry.policy_type(cfg), registry.DEFAULT_POLICY)
        self.assertEqual(registry.backbone_type(cfg), registry.DEFAULT_BACKBONE)
        self.assertEqual(registry.action_head_type(cfg), registry.DEFAULT_ACTION_HEAD)
        self.assertIsInstance(build_algorithm(cfg), FlowMatchingSFT)

    def test_reading_an_absent_selector_adds_nothing_to_the_saved_config(self):
        cfg = wrap_config(self._legacy_config())
        registry.policy_type(cfg)
        registry.backbone_type(cfg)
        registry.action_head_type(cfg)
        build_algorithm(cfg)

        saved = self._save_accessed(cfg)
        self.assertIsNone(OmegaConf.select(saved, "framework.policy_type"))
        self.assertIsNone(OmegaConf.select(saved, "framework.backbone_type"))
        self.assertIsNone(OmegaConf.select(saved, "framework.action_head_type"))
        self.assertIsNone(OmegaConf.select(saved, "trainer.algorithm"))

    def test_a_declared_selector_is_carried_into_the_saved_config(self):
        source = self._legacy_config()
        OmegaConf.update(source, "framework.backbone_type", "qwen3_vl", force_add=True)
        OmegaConf.update(source, "trainer.algorithm", "flow_matching_sft", force_add=True)
        cfg = wrap_config(source)
        registry.backbone_type(cfg)
        build_algorithm(cfg)

        saved = self._save_accessed(cfg)
        self.assertEqual(OmegaConf.select(saved, "framework.backbone_type"), "qwen3_vl")
        self.assertEqual(OmegaConf.select(saved, "trainer.algorithm"), "flow_matching_sft")

    @staticmethod
    def _save_accessed(cfg):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            cfg.save_accessed_config(path, use_original_values=False)
            return OmegaConf.load(path)


if __name__ == "__main__":
    unittest.main()
