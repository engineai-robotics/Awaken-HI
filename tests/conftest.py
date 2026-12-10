"""Small on-disk ordinary checkpoint for public API and transport tests."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def checkpoint(tmp_path):
    run = tmp_path / "ordinary"
    (run / "checkpoints").mkdir(parents=True)
    (run / "config.yaml").write_text("framework: {}\n")
    stats = {"q01": [-1.0] * 38, "q99": [1.0] * 38}
    (run / "dataset_statistics.json").write_text(json.dumps({"robot": {"action": stats, "state": stats}}))
    path = run / "checkpoints" / "policy.pt"
    torch.save({"dummy": torch.ones(1)}, path)
    return path


@pytest.fixture
def model_loader():
    class Model(torch.nn.Module):
        action_model = SimpleNamespace(action_horizon=4, supports_rtc=True)

        def predict_action(self, examples, **kwargs):
            self.last_kwargs = kwargs
            actions = np.zeros((1, 4, 40), np.float32)
            actions[:, :, 3:9] = [1, 0, 0, 0, 1, 0]
            return {"normalized_actions": actions}

    def load(path, *, state_dict, bundle):
        return Model()

    return load


@pytest.fixture
def observation():
    state = np.zeros(38, np.float32)
    state[3] = 1
    return {"image": np.zeros((8, 8, 3), np.uint8), "state": state, "prompt": "pick up the cup"}
