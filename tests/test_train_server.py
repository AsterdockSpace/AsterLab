"""The LeRobot policy server answers exactly what LeRobot's own ``select_action`` would, for every kind of model it serves.

``select_action`` is how LeRobot itself runs a policy, one observation each step. The server is asked once a chunk, so it
has to put together for the model what ``select_action`` would have had by then: which frames, in which form, and which of
the actions it gives back are for now. Small models are built on the spot in the training environment (the multi-task DiT's
CLIP encoders replaced by tiny stand-ins, ACT's backbone left untrained), so nothing is downloaded. Kinds that need weights
from elsewhere to be built at all (the VLAs) are checked when a new model is first smoke-trained, by serving it and running
a couple of attempts.
"""
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / ".venv-train" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

PROBE = r'''
import json, sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

sys.path.insert(0, sys.argv[1])
from lerobot.utils import import_utils
import_utils._require_package_cache["transformers"] = True
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.multi_task_dit import modeling_multi_task_dit as dit
from lerobot.policies.multi_task_dit.configuration_multi_task_dit import MultiTaskDiTConfig

from wormlab import exporting
from wormlab.cli import _train_server


class Vision(nn.Module):
    config = SimpleNamespace(hidden_size=8)
    def __init__(self):
        super().__init__(); self.lin = nn.Linear(3, 8)
    def forward(self, pixel_values, output_hidden_states=False):
        return SimpleNamespace(last_hidden_state=self.lin(pixel_values.mean((2, 3)))[:, None])


class Text(nn.Module):
    config = SimpleNamespace(hidden_size=8)
    def __init__(self):
        super().__init__(); self.emb = nn.Embedding(10, 8)
    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(pooler_output=self.emb(input_ids).mean(1))


dit.CLIPVisionModel = SimpleNamespace(from_pretrained=lambda name: Vision())
dit.CLIPTextModel = SimpleNamespace(from_pretrained=lambda name: Text())
S, A, ROI = len(exporting.STATE_NAMES), len(exporting.ACTION_NAMES), exporting.ROI_SIZE
# Each instant is told apart by a mark: its state is the mark throughout, its picture ten times the mark in every pixel.
exporting.state = lambda seen, history=None: np.arange(S, dtype=np.float32) * .01 + seen["mark"]
_train_server.unpack = lambda sent: np.full((ROI, ROI, 3), int(sent) * 10, np.uint8)
torch.manual_seed(0)

takes = {"observation.state": PolicyFeature(FeatureType.STATE, (S,)), exporting.IMAGE: PolicyFeature(FeatureType.VISUAL, (3, ROI, ROI))}
gives = {"action": PolicyFeature(FeatureType.ACTION, (A,))}
models = {
    "act": ACTPolicy(ACTConfig(
        input_features=takes, output_features=gives, chunk_size=8, n_action_steps=8, dim_model=16, n_heads=2,
        dim_feedforward=32, n_encoder_layers=1, n_decoder_layers=1, use_vae=False, pretrained_backbone_weights=None, device="cpu")),
    "diffusion": DiffusionPolicy(DiffusionConfig(
        input_features=takes, output_features=gives, down_dims=(8, 16), crop_shape=None, num_inference_steps=3,
        n_action_steps=8, device="cpu")),
    "multi_task_dit": dit.MultiTaskDiTPolicy(MultiTaskDiTConfig(
        input_features=takes, output_features=gives, objective="flow_matching", num_integration_steps=3,
        hidden_dim=16, num_layers=1, num_heads=2, image_crop_shape=(32, 32), device="cpu")),
}
# Freshly built, the DiT's conditioning layers are all zeros (AdaLN-Zero) and it would answer the same whatever it is shown; stirred, every
# input counts and the comparison means something.
with torch.no_grad():
    for model in models.values():
        for weight in model.parameters():
            weight.add_(torch.randn_like(weight) * .05)
TOKENS = {"observation.language.tokens": torch.zeros(1, 4, dtype=torch.long), "observation.language.attention_mask": torch.ones(1, 4, dtype=torch.bool)}


def before(given):
    """What LeRobot's preprocessing hands on: a batch of one, the task tokenised, and an empty action."""
    return {**{key: value[None] for key, value in given.items() if key != "task"}, "action": None, **TOKENS}


def batch(mark):
    """The same instant as LeRobot itself would be given it, built here without the server's code."""
    return {"observation.state": torch.arange(S, dtype=torch.float32)[None] * .01 + mark,
            exporting.IMAGE: torch.full((1, 3, ROI, ROI), mark * 10 / 255.), "action": None, **TOKENS}


def reference(model, marks):
    """The chunk LeRobot's select_action works out at the last of these instants, one action apart."""
    model.reset()
    for mark in marks[:-1]:
        model.select_action(batch(mark))
    held = model._action_queue if hasattr(model, "_action_queue") else model._queues["action"]
    held.clear()
    torch.manual_seed(1)
    first = model.select_action(batch(marks[-1]))
    return torch.stack([first, *held], dim=1)[0].numpy()


def view(mark):
    return {"observation": {"free_end": "B", "mark": mark}, "images": {"active_end": str(mark)}, "history": []}


found = {}
for kind, model in models.items():
    model.eval()
    served = _train_server.Trained.__new__(_train_server.Trained)
    served._torch, served.model, served.before, served.after = torch, model, before, lambda chunk: chunk
    served.contract, served.depth, served.device, served.fp16, served.lock_above = exporting.CONTRACTS[0], False, "cpu", False, .5
    served.n_obs = model.config.n_obs_steps
    served._queued = served._observation_queues(model)
    served.earlier = served.n_obs > 1
    served.steps = model.config.n_action_steps
    task = {"instruction": "dock"}

    def ask(*marks):
        served.reset(task)
        shown = {**view(marks[-1]), "task": task, **({"earlier": view(marks[0])} if len(marks) > 1 else {})}
        torch.manual_seed(1)
        return served.chunk(shown)

    # A question carrying the instant before, and the first question, which has none.
    pair, alone = ask(3, 4), ask(4)
    found[kind] = {
        "earlier": served.earlier,
        "shape": list(pair.shape),
        "pair": float(np.abs(pair - reference(model, [3, 4])).max()),
        "alone": float(np.abs(alone - reference(model, [4])).max()),
        # Shown the wrong earlier instant, a model that looks at two answers otherwise: the comparison can tell.
        "wrong": float(np.abs(ask(1, 4) - reference(model, [3, 4])).max()),
        "actions": len(served.act({**view(4), "task": task})),
    }
print(json.dumps(found))
'''


@pytest.mark.skipif(not TRAINING.is_file(), reason="训练环境 .venv-train 不存在")
def test_the_server_answers_what_lerobots_own_select_action_would():
    done = subprocess.run([str(TRAINING), "-c", PROBE, str(ROOT)], capture_output=True, text=True, timeout=300,
                          env={"HF_HUB_OFFLINE": "1", "PATH": "/usr/bin:/bin", "OPENBLAS_NUM_THREADS": "1"})
    assert done.returncode == 0, done.stderr[-3000:]
    found = json.loads(done.stdout.strip().splitlines()[-1])
    assert set(found) == {"act", "diffusion", "multi_task_dit"}
    assert found["act"]["shape"] == [8, 8] and found["diffusion"]["shape"] == [8, 8] and found["multi_task_dit"]["shape"] == [24, 8]
    for kind, seen in found.items():
        assert seen["pair"] < 1e-5 and seen["alone"] < 1e-5, (kind, seen)
        assert seen["actions"] >= 1, kind
    # The models that look at two instants say so, and are told which: the wrong one changes their answer.
    assert not found["act"]["earlier"] and found["diffusion"]["earlier"] and found["multi_task_dit"]["earlier"]
    assert found["diffusion"]["wrong"] > 1e-4 and found["multi_task_dit"]["wrong"] > 1e-4, found
