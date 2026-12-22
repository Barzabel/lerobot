#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from lerobot.envs.configs import MetaworldEnvConfig
from tests.utils import import_without_simulator

CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "src" / "lerobot" / "sim" / "integrations" / "metaworld_config.json"
)


def test_metaworld_task_descriptions_are_complete_and_unique() -> None:
    config = json.loads(CONFIG_PATH.read_text())
    descriptions = config["TASK_DESCRIPTIONS"]
    task_ids = config["TASK_NAME_TO_ID"]

    assert descriptions.keys() == task_ids.keys()
    assert len(descriptions) == 50
    assert set(task_ids.values()) == set(range(50))
    assert len(set(descriptions.values())) == len(descriptions)
    assert task_ids["push-back-v3"] == 37
    assert task_ids["push-v3"] == 38
    assert descriptions["push-back-v3"] != descriptions["push-v3"]


def test_metaworld_config_forwards_observation_size() -> None:
    defaults = MetaworldEnvConfig().gym_kwargs
    assert (defaults["observation_width"], defaults["observation_height"]) == (480, 480)

    config = MetaworldEnvConfig(observation_width=160, observation_height=96)
    kwargs = config.sim_settings()["kwargs"]["gym_kwargs"]
    assert (kwargs["observation_width"], kwargs["observation_height"]) == (160, 96)


@pytest.mark.parametrize("obs_type", ["pixels", "pixels_agent_pos"])
def test_metaworld_render_matches_observation_space(monkeypatch: pytest.MonkeyPatch, obs_type: str) -> None:
    integration = import_without_simulator("metaworld", monkeypatch)

    def make_task(*, width: int = 480, height: int = 480, **kwargs: object) -> MagicMock:
        task = MagicMock()
        task.reset.return_value = (np.zeros(4), {})
        task.render.return_value = np.zeros((height, width, 3), dtype=np.uint8)
        return task

    mt1 = MagicMock(train_classes={"push-v3": make_task}, train_tasks=[object()])
    monkeypatch.setattr(integration.metaworld, "MT1", lambda *args, **kwargs: mt1)
    env = integration.MetaworldEnv("push-v3", obs_type=obs_type, observation_width=160, observation_height=96)
    try:
        obs, _ = env.reset()
        assert env.observation_space.contains(obs)
        assert obs["pixels"].shape == env.render().shape == (96, 160, 3)
    finally:
        env.close()
