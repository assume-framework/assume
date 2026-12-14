# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import warnings
from copy import deepcopy
from dataclasses import asdict, fields
from pathlib import Path

import pytest
import yaml

from assume.common import base
from assume.common.base import (
    LEGACY_ALGORITHM_KEYS,
    LearningConfig,
    MADDPGConfig,
    MAPPOConfig,
    MATD3Config,
)


@pytest.fixture(autouse=True)
def show_every_deprecation():
    # Each deprecation message is shown once per process, but every test expects its own
    base._shown_deprecations.clear()


@pytest.mark.parametrize("std", [0.0, -0.1, float("nan"), float("inf")])
def test_on_policy_rejects_invalid_initial_action_std(std):
    with pytest.raises(ValueError, match="action_std_init"):
        LearningConfig(algorithm={"name": "mappo", "action_std_init": std})


def test_on_policy_initial_action_std_survives_config_roundtrip():
    learning_dict = {"algorithm": {"name": "mappo", "action_std_init": 0.2}}
    restored = LearningConfig(**yaml.safe_load(yaml.safe_dump(learning_dict)))
    assert restored.algorithm_config.action_std_init == 0.2
    assert MAPPOConfig().action_std_init == 1.0


@pytest.fixture
def all_off_policy_values():
    return {
        "episodes_collecting_initial_experience": 3,
        "gradient_steps": 7,
        "noise_dt": 2,
        "noise_scale": 3,
        "noise_sigma": 0.4,
        "action_noise_schedule": "linear",
        "policy_delay": 4,
        "tau": 0.02,
        "target_policy_noise": 0.3,
        "target_noise_clip": 0.6,
        "replay_buffer_size": 1234,
        "exploration_noise_std": 0.3,
        "batch_size": 64,
    }


@pytest.mark.parametrize(
    ("algorithm", "config_class"),
    [
        ("matd3", MATD3Config),
        ("maddpg", MADDPGConfig),
        ("mappo", MAPPOConfig),
    ],
)
def test_accepts_nested_algorithm_config(algorithm, config_class):
    expected_values = asdict(config_class())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = LearningConfig(algorithm={"name": algorithm, **expected_values})
    nested_config = config.algorithm_config

    assert config.algorithm == algorithm
    assert isinstance(nested_config, config_class)
    assert asdict(nested_config) == expected_values


def test_migrates_all_legacy_off_policy_fields(all_off_policy_values):
    learning_dict = {"algorithm": "matd3", **all_off_policy_values}

    with pytest.warns(
        FutureWarning,
        match="must now be placed under 'algorithm'",
    ):
        config = LearningConfig(**learning_dict)

    assert isinstance(config.algorithm_config, MATD3Config)
    assert asdict(config.algorithm_config) == all_off_policy_values


def test_legacy_fields_are_the_matd3_settings():
    assert set(LEGACY_ALGORITHM_KEYS) == {f.name for f in fields(MATD3Config)}


def test_migrates_legacy_fields_into_chosen_algorithm():
    with pytest.warns(FutureWarning):
        config = LearningConfig(algorithm="mappo", batch_size=32)
    assert config.algorithm_config == MAPPOConfig(batch_size=32)


def test_does_not_modify_input():
    # The loader creates a new LearningConfig from the same dict in every episode
    learning_dict = {"algorithm": {"name": "matd3", "gradient_steps": 11}}
    original_dict = deepcopy(learning_dict)

    LearningConfig(**learning_dict)
    LearningConfig(**learning_dict)

    assert learning_dict == original_dict


@pytest.mark.parametrize("key", LEGACY_ALGORITHM_KEYS)
def test_rejects_legacy_value_next_to_algorithm_block(key):
    with pytest.raises(ValueError, match=f"Move \\['{key}'\\]"):
        LearningConfig(**{key: 1, "algorithm": {"name": "matd3"}})


@pytest.mark.parametrize(
    "unknown_key",
    [
        "unknown_parameter",
        "gradients_steps",
        "noise",
    ],
)
def test_rejects_unknown_keys(unknown_key):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        LearningConfig(
            **{
                "algorithm": "matd3",
                unknown_key: 123,
            }
        )


@pytest.mark.parametrize("algorithm", ["matd3", "maddpg", "mappo"])
def test_rejects_unknown_nested_keys(algorithm):
    with pytest.raises(ValueError, match="not used by"):
        LearningConfig(algorithm={"name": algorithm, "unknown_parameter": 123})


@pytest.mark.parametrize(
    ("algorithm", "key"),
    [
        ("maddpg", "policy_delay"),
        ("maddpg", "target_noise_clip"),
        ("mappo", "gradient_steps"),
        ("mappo", "exploration_noise_std"),
        ("matd3", "n_epochs"),
    ],
)
def test_rejects_settings_of_other_algorithms(algorithm, key):
    with pytest.raises(ValueError, match=f"'{key}'.*not used by '{algorithm}'"):
        LearningConfig(algorithm={"name": algorithm, key: 1})


def test_rejects_legacy_fields_not_used_by_algorithm():
    with pytest.warns(FutureWarning):
        with pytest.raises(ValueError, match="not used by 'mappo'"):
            LearningConfig(algorithm="mappo", gradient_steps=7)


def test_rejects_unknown_algorithm():
    with pytest.raises(ValueError, match="'mattd3' is not available"):
        LearningConfig(algorithm="mattd3")


def test_rejects_algorithm_block_without_name():
    with pytest.raises(ValueError, match="needs a 'name'"):
        LearningConfig(algorithm={"gradient_steps": 7})


def test_accepts_existing_nested_configs():
    for algorithm_config in (MATD3Config(gradient_steps=7), MAPPOConfig(n_epochs=3)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            config = LearningConfig(algorithm=algorithm_config)
        assert config.algorithm == algorithm_config.name
        assert config.algorithm_config is algorithm_config


def test_existing_algorithm_config_rejects_legacy_values(all_off_policy_values):
    algorithm_config = MATD3Config()
    original_values = asdict(algorithm_config)
    with pytest.raises(ValueError, match="Move"):
        LearningConfig(algorithm=algorithm_config, **all_off_policy_values)
    assert asdict(algorithm_config) == original_values


def test_explicit_none_is_a_legacy_value():
    with pytest.warns(FutureWarning, match="action_noise_schedule"):
        config = LearningConfig(action_noise_schedule=None)
    assert config.algorithm_config.action_noise_schedule is None


def test_migrated_values_are_validated():
    with pytest.warns(FutureWarning):
        with pytest.raises(ValueError, match="gradient_steps need to be positive"):
            LearningConfig(gradient_steps=0)


def test_legacy_values_are_not_stored_twice(all_off_policy_values):
    with pytest.warns(FutureWarning):
        config = LearningConfig(**all_off_policy_values)
    assert not set(all_off_policy_values).intersection(vars(config))
    assert not set(all_off_policy_values).intersection(asdict(config))


@pytest.mark.parametrize("key", LEGACY_ALGORITHM_KEYS)
def test_moved_attributes_are_forwarded(key):
    config = LearningConfig()
    with pytest.warns(FutureWarning, match=f"algorithm_config.{key}"):
        assert getattr(config, key) == getattr(config.algorithm_config, key)
    setattr(config, key, 1)
    assert getattr(config.algorithm_config, key) == 1
    assert key not in vars(config)


def test_moved_attributes_of_other_algorithms_raise():
    config = LearningConfig(algorithm="mappo")
    with pytest.raises(AttributeError, match="'mappo' has no setting 'gradient_steps'"):
        config.gradient_steps
    with pytest.raises(AttributeError, match="'mappo' has no setting 'gradient_steps'"):
        config.gradient_steps = 1


def test_legacy_warning_is_shown_once():
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        LearningConfig(gradient_steps=7)
        LearningConfig(gradient_steps=7)
    assert len(recorded) == 1


def test_legacy_warning_shows_algorithm_block(all_off_policy_values):
    with pytest.warns(FutureWarning) as recorded:
        legacy = LearningConfig(algorithm="matd3", **all_off_policy_values)
    # Using the block of the warning as it would be pasted into the config
    block = str(recorded[0].message).split("with:", 1)[1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        structured = LearningConfig(**yaml.safe_load(block))
    assert asdict(structured) == asdict(legacy)


def test_default_configs_are_independent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = LearningConfig()
        second = LearningConfig()
    assert isinstance(first.algorithm_config, MATD3Config)
    assert asdict(first.algorithm_config) == asdict(MATD3Config())
    assert first.algorithm_config is not second.algorithm_config


@pytest.mark.parametrize("algorithm", ["matd3", "maddpg"])
def test_complete_legacy_yaml_config(algorithm, all_off_policy_values):
    legacy_config = yaml.safe_load(
        """
learning_mode: true
evaluation_mode: false
continue_learning: true
trained_policies_save_path: saved_policies
trained_policies_load_path: previous_policies
min_bid_price: -50
max_bid_price: 200
device: cpu
training_episodes: 40
validation_episodes_interval: 4
train_freq: 12h
learning_rate: 0.0005
learning_rate_schedule: linear
early_stopping_steps: 8
early_stopping_threshold: 0.02
gamma: 0.95
actor_architecture: lstm
"""
    )
    # MADDPG has no TD3 settings
    config_class = MATD3Config if algorithm == "matd3" else MADDPGConfig
    algorithm_values = {
        key: value
        for key, value in all_off_policy_values.items()
        if key in {f.name for f in fields(config_class)}
    }
    legacy_config.update(algorithm=algorithm, **algorithm_values)
    # Passing the full flat configuration through YAML as a legacy file would
    legacy_config = yaml.safe_load(yaml.safe_dump(legacy_config))
    original_config = deepcopy(legacy_config)

    with pytest.warns(FutureWarning) as recorded:
        config = LearningConfig(**legacy_config)

    assert len(recorded) == 1
    for key, expected in original_config.items():
        if key in algorithm_values:
            assert getattr(config.algorithm_config, key) == expected
            assert key in str(recorded[0].message)
        else:
            assert getattr(config, key) == expected
    assert legacy_config == original_config

    nested_config = {
        key: value
        for key, value in original_config.items()
        if key not in algorithm_values
    }
    nested_config["algorithm"] = {"name": algorithm, **algorithm_values}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        structured = LearningConfig(**nested_config)
    assert asdict(config) == asdict(structured)


@pytest.mark.parametrize("study_case", ["base", "base_lstm"])
def test_example_02b_legacy_config_matches_nested_config(study_case):
    config_path = (
        Path(__file__).resolve().parents[1] / "examples/inputs/example_02b/config.yaml"
    )
    with config_path.open() as config_file:
        nested_config = yaml.safe_load(config_file)[study_case]["learning_config"]

    # Recreating the flat format of version 0.7.1
    legacy_config = deepcopy(nested_config)
    algorithm_values = legacy_config.pop("algorithm")
    legacy_config["algorithm"] = algorithm_values.pop("name")
    legacy_config.update(algorithm_values)
    original_config = deepcopy(legacy_config)

    with pytest.warns(FutureWarning):
        legacy = LearningConfig(**legacy_config)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        structured = LearningConfig(**nested_config)

    assert asdict(legacy) == asdict(structured)
    assert legacy_config == original_config


@pytest.mark.parametrize(
    "config_path",
    sorted(
        (Path(__file__).resolve().parents[1] / "examples/inputs").glob("*/config.yaml")
    ),
    ids=lambda path: path.parent.name,
)
def test_example_learning_configs_are_valid(config_path):
    with config_path.open() as config_file:
        study_cases = yaml.safe_load(config_file)
    for config in study_cases.values():
        if config.get("learning_config"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                LearningConfig(**config["learning_config"])
