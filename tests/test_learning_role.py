# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

from datetime import datetime
from unittest.mock import MagicMock

import pytest

try:
    from assume.common.base import DEFAULT_LEARNING_LEVEL, LearningConfig
    from assume.reinforcement_learning.learning_role import (
        LearningRole,
        LearningStrategy,
    )
    from assume.reinforcement_learning.neural_network_architecture import (
        Actor,
        CriticTD3,
    )
except ImportError:
    DEFAULT_LEARNING_LEVEL = "units"

start = datetime(2023, 7, 1)
end = datetime(2023, 7, 2)


@pytest.mark.require_learning
def test_learning_init():
    config = {
        "foresight": 1,
        "act_dim": 2,
        "unique_obs_dim": 0,
        "learning_config": LearningConfig(
            train_freq="1h",
            algorithm="matd3",
            actor_architecture="mlp",
            learning_mode=True,
            evaluation_mode=False,
            training_episodes=3,
            episodes_collecting_initial_experience=1,
            continue_learning=False,
            trained_policies_save_path=None,
            early_stopping_steps=10,
            early_stopping_threshold=0.05,
        ),
    }

    # test init
    learn = LearningRole(
        config["learning_config"], start=start, end=end
    ).get_level_view(DEFAULT_LEARNING_LEVEL)
    assert len(learn.rl_strats) == 0

    # we need to add learning strategies first
    learn.rl_strats["test_id"] = LearningStrategy(**config, learning_role=learn)

    # test creating actors
    learn.initialize_policy()
    # now we have an actor for every strategy
    for strategy in learn.rl_strats.values():
        assert isinstance(strategy.actor, Actor)
        assert isinstance(strategy.actor_target, Actor)

    # now we have a critic for every strategy
    for strategy in learn.rl_strats.values():
        assert isinstance(strategy.critics, CriticTD3)
        assert isinstance(strategy.target_critics, CriticTD3)

    ac = learn.rl_algorithm.extract_policy()

    assert ac["target_critics"]["test_id"] == learn.rl_strats["test_id"].target_critics
    assert ac["critics"]["test_id"] == learn.rl_strats["test_id"].critics


@pytest.fixture
async def learning_role():
    """Fixture that provides a learning role configuration for atomic swap tests."""
    try:
        import torch as th
    except ImportError:
        pytest.skip("torch not available")

    config = {
        "foresight": 1,
        "act_dim": 2,
        "unique_obs_dim": 0,
        "learning_config": LearningConfig(
            train_freq="1h",
            algorithm="matd3",
            actor_architecture="mlp",
            learning_mode=True,
            evaluation_mode=True,  # evaluation mode to skip buffer/policy update
            training_episodes=3,
            episodes_collecting_initial_experience=1,
            continue_learning=False,
            trained_policies_save_path=None,
            early_stopping_steps=10,
            early_stopping_threshold=0.05,
        ),
    }

    learning_role = LearningRole(config["learning_config"], start=start, end=end)
    learning_role.rl_strats[DEFAULT_LEARNING_LEVEL]["unit_1"] = LearningStrategy(
        **config, learning_role=learning_role.get_level_view(DEFAULT_LEARNING_LEVEL)
    )

    # mock function for subsequent processing in store_to_buffer_and_update
    learning_role.write_rl_params_to_output = MagicMock()

    yield learning_role, th


@pytest.mark.require_learning
async def test_atomic_swap_no_data_loss(learning_role):
    """
    Test that the atomic swap in store_to_buffer_and_update does not lose data
    when add_actions_to_cache / add_observation_to_cache / add_reward_to_cache
    are called during the async processing, because the last data point might be in transit.
    """

    learning_role, th = learning_role

    # Add initial data to cache (simulating timestep 1 and 2)
    ts1 = 1000
    ts2 = 2000  # last timestep that has not yet have a reward and hence should be carried over after swap
    ts3 = 3000  # new data that arrives during processing

    obs_ts1 = th.tensor([1.0, 2.0])
    obs_ts2 = th.tensor([3.0, 4.0])
    action_ts1 = th.tensor([0.5])
    action_ts2 = th.tensor([0.6])
    noise_ts1 = th.tensor([0.01])
    noise_ts2 = th.tensor([0.02])
    reward_ts1 = 10.0

    # Add data for ts1 and ts2
    learning_role.add_observation_to_cache("unit_1", ts1, obs_ts1)
    learning_role.add_actions_to_cache("unit_1", ts1, action_ts1, noise_ts1)
    learning_role.add_reward_to_cache(
        "unit_1", ts1, reward_ts1, regret=0.0, profit=10.0
    )

    learning_role.add_observation_to_cache("unit_1", ts2, obs_ts2)
    learning_role.add_actions_to_cache("unit_1", ts2, action_ts2, noise_ts2)
    # ts2 has no reward yet

    # Verify data is in cache before swap
    assert ts1 in learning_role.all_obs[DEFAULT_LEARNING_LEVEL]
    assert ts2 in learning_role.all_obs[DEFAULT_LEARNING_LEVEL]
    assert len(learning_role.all_obs[DEFAULT_LEARNING_LEVEL]) == 2

    # Now call store_to_buffer_and_update (atomic swap happens here)
    # Since we're in evaluation_mode, it won't try to update buffer/policy
    await learning_role.store_to_buffer_and_update()

    # Check that we do not lose the incomplete last timestep ts1
    reward_ts2 = 20  # no reward yet for ts2 to simulate the carry-over logic
    learning_role.add_reward_to_cache("unit_1", ts2, reward_ts2, regret=0, profit=20)

    # After swap: ts1 should be processed, ts2 (last timestamp) should be carried over
    # The cache should now only contain ts2's obs/actions/noises (carried over)
    assert ts2 in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "ts2 should be carried over after swap"
    )
    assert ts1 not in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "ts1 should have been processed and removed"
    )

    # Now simulate new data arriving AFTER the swap (this tests that new dict works)
    obs_ts3 = th.tensor([5.0, 6.0])
    action_ts3 = th.tensor([0.7])
    noise_ts3 = th.tensor([0.03])
    reward_ts3 = 30.0

    learning_role.add_observation_to_cache("unit_1", ts3, obs_ts3)
    learning_role.add_actions_to_cache("unit_1", ts3, action_ts3, noise_ts3)
    learning_role.add_reward_to_cache(
        "unit_1", ts3, reward_ts3, regret=0.0, profit=30.0
    )

    # Verify new data is in cache (not lost due to atomic swap)
    assert ts3 in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "ts3 should be in new cache after swap"
    )
    assert ts3 in learning_role.all_actions[DEFAULT_LEARNING_LEVEL], (
        "ts3 actions should be in new cache"
    )
    assert ts3 in learning_role.all_rewards[DEFAULT_LEARNING_LEVEL], (
        "ts3 rewards should be in new cache"
    )

    # Verify ts2 carried-over data is still there
    assert ts2 in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "ts2 should still be carried over"
    )
    assert ts2 in learning_role.all_actions[DEFAULT_LEARNING_LEVEL], (
        "ts2 actions should still be carried over"
    )
    assert ts2 in learning_role.all_rewards[DEFAULT_LEARNING_LEVEL], (
        "ts2 rewards should still be carried over"
    )

    # Verify the actual data content
    assert len(learning_role.all_obs[DEFAULT_LEARNING_LEVEL][ts3]["unit_1"]) == 1
    assert th.equal(
        learning_role.all_obs[DEFAULT_LEARNING_LEVEL][ts3]["unit_1"][0], obs_ts3
    )
    assert len(learning_role.all_actions[DEFAULT_LEARNING_LEVEL][ts3]["unit_1"]) == 1
    assert th.equal(
        learning_role.all_actions[DEFAULT_LEARNING_LEVEL][ts3]["unit_1"][0], action_ts3
    )

    # all timesteps are complete now, so no carry-over should happen in the next swap
    await learning_role.store_to_buffer_and_update()
    assert ts2 not in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "ts2 should have been processed in next swap"
    )
    assert ts3 not in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "ts3 should have been processed in next swap"
    )


@pytest.mark.require_learning
async def test_atomic_swap_carries_over_two_incomplete_timesteps(learning_role):
    """
    Ensure that when two latest timesteps are incomplete (no reward yet),
    both are carried over after store_to_buffer_and_update().
    """
    learning_role, th = learning_role

    ts1, ts2, ts3, ts4 = 1000, 2000, 3000, 4000

    # Complete timesteps
    learning_role.add_observation_to_cache("unit_1", ts1, th.tensor([1.0, 1.1]))
    learning_role.add_actions_to_cache(
        "unit_1", ts1, th.tensor([0.1]), th.tensor([0.01])
    )
    learning_role.add_reward_to_cache("unit_1", ts1, 10.0, regret=0.0, profit=10.0)

    learning_role.add_observation_to_cache("unit_1", ts2, th.tensor([2.0, 2.1]))
    learning_role.add_actions_to_cache(
        "unit_1", ts2, th.tensor([0.2]), th.tensor([0.02])
    )
    learning_role.add_reward_to_cache("unit_1", ts2, 20.0, regret=0.0, profit=20.0)

    # Incomplete timesteps (no reward yet)
    learning_role.add_observation_to_cache("unit_1", ts3, th.tensor([3.0, 3.1]))
    learning_role.add_actions_to_cache(
        "unit_1", ts3, th.tensor([0.3]), th.tensor([0.03])
    )

    learning_role.add_observation_to_cache("unit_1", ts4, th.tensor([4.0, 4.1]))
    learning_role.add_actions_to_cache(
        "unit_1", ts4, th.tensor([0.4]), th.tensor([0.04])
    )

    await learning_role.store_to_buffer_and_update()

    # Both incomplete timesteps should remain in cache
    assert ts3 in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "ts3 should be carried over"
    )
    assert ts4 in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "ts4 should be carried over"
    )
    assert ts3 in learning_role.all_actions[DEFAULT_LEARNING_LEVEL], (
        "ts3 actions should be carried over"
    )
    assert ts4 in learning_role.all_actions[DEFAULT_LEARNING_LEVEL], (
        "ts4 actions should be carried over"
    )

    # Already complete timesteps should be processed and removed from cache
    assert ts1 not in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "ts1 should have been processed"
    )
    assert ts2 not in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "ts2 should have been processed"
    )

    # Add missing rewards after carry-over and ensure data consistency
    learning_role.add_reward_to_cache("unit_1", ts3, 30.0, regret=0.0, profit=30.0)
    learning_role.add_reward_to_cache("unit_1", ts4, 40.0, regret=0.0, profit=40.0)

    assert ts3 in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "ts3 reward should be accepted after carry-over"
    )
    assert ts4 in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "ts4 reward should be accepted after carry-over"
    )


@pytest.mark.require_learning
async def test_atomic_swap_concurrent_writes(learning_role):
    """
    Test that data written to cache during store_to_buffer_and_update execution
    is not lost. Simulates concurrent-like behavior.
    """
    import asyncio

    learning_role, th = learning_role

    # Add initial data
    ts1 = 1000
    ts2 = 2000
    learning_role.add_observation_to_cache("unit_1", ts1, th.tensor([1.0, 2.0]))
    learning_role.add_actions_to_cache(
        "unit_1", ts1, th.tensor([0.5]), th.tensor([0.01])
    )
    learning_role.add_reward_to_cache("unit_1", ts1, 10.0, regret=0.0, profit=10.0)

    learning_role.add_observation_to_cache("unit_1", ts2, th.tensor([3.0, 4.0]))
    learning_role.add_actions_to_cache(
        "unit_1", ts2, th.tensor([0.6]), th.tensor([0.02])
    )
    learning_role.add_reward_to_cache("unit_1", ts2, 20.0, regret=0.0, profit=20.0)

    # Track data added during "concurrent" operation
    concurrent_data_ts = 4000
    concurrent_obs = th.tensor([9.0, 10.0])

    async def add_data_during_swap():
        """Simulate data being added while swap is processing"""
        await asyncio.sleep(0)  # yield control
        learning_role.add_observation_to_cache(
            "unit_1", concurrent_data_ts, concurrent_obs
        )
        learning_role.add_actions_to_cache(
            "unit_1", concurrent_data_ts, th.tensor([0.9]), th.tensor([0.05])
        )
        learning_role.add_reward_to_cache(
            "unit_1", concurrent_data_ts, 50.0, regret=0.0, profit=50.0
        )

    # Run both concurrently
    await asyncio.gather(
        learning_role.store_to_buffer_and_update(), add_data_during_swap()
    )

    # Verify concurrent data was NOT lost
    assert concurrent_data_ts in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "Concurrent data should be in cache after swap"
    )
    assert concurrent_data_ts in learning_role.all_actions[DEFAULT_LEARNING_LEVEL], (
        "Concurrent actions should be in cache"
    )
    assert concurrent_data_ts in learning_role.all_rewards[DEFAULT_LEARNING_LEVEL], (
        "Concurrent rewards should be in cache"
    )

    # Verify that the original data added before swap is cleared (since it should have been processed)
    assert ts1 not in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "ts1 should have been processed and moved to buffer"
    )
    assert ts2 not in learning_role.all_obs[DEFAULT_LEARNING_LEVEL], (
        "ts2 should have been processed and moved to buffer"
    )

    # Verify data content
    assert (
        len(learning_role.all_obs[DEFAULT_LEARNING_LEVEL][concurrent_data_ts]["unit_1"])
        == 1
    )
    assert th.equal(
        learning_role.all_obs[DEFAULT_LEARNING_LEVEL][concurrent_data_ts]["unit_1"][0],
        concurrent_obs,
    )


def _make_learning_for_eval(early_stopping_steps=2, early_stopping_threshold=0.05):
    learn = LearningRole(
        LearningConfig(
            train_freq="1h",
            algorithm="matd3",
            actor_architecture="mlp",
            learning_mode=True,
            evaluation_mode=False,
            training_episodes=3,
            episodes_collecting_initial_experience=1,
            continue_learning=False,
            trained_policies_save_path="saved",
            early_stopping_steps=early_stopping_steps,
            early_stopping_threshold=early_stopping_threshold,
        ),
        start=start,
        end=end,
    )
    # avoid touching the disk: we only care about the bookkeeping
    learn.rl_algorithm[DEFAULT_LEARNING_LEVEL] = MagicMock()
    learn.rl_strats[DEFAULT_LEARNING_LEVEL]["test_id"] = MagicMock()
    return learn


@pytest.mark.require_learning
def test_compare_and_save_policies_empty_metrics():
    learn = _make_learning_for_eval()
    assert learn.compare_and_save_policies({}) is False
    learn.rl_algorithm[DEFAULT_LEARNING_LEVEL].save_params.assert_not_called()


@pytest.mark.require_learning
def test_compare_and_save_policies_records_all_metrics():
    learn = _make_learning_for_eval()

    assert learn.compare_and_save_policies({"avg_reward": 1.0, "profit": 5.0}) is False
    assert learn.compare_and_save_policies({"avg_reward": 2.0, "profit": 3.0}) is False

    # every metric must be recorded, not only the first one
    assert learn.rl_eval["avg_reward"] == [1.0, 2.0]
    assert learn.rl_eval["profit"] == [5.0, 3.0]
    assert learn.max_eval["avg_reward"] == 2.0
    assert learn.max_eval["profit"] == 5.0

    # only the default (first) metric triggers saving, and only on improvement
    saved_dirs = [
        c.kwargs["directory"]
        for c in learn.rl_algorithm[DEFAULT_LEARNING_LEVEL].save_params.call_args_list
    ]
    assert saved_dirs == ["saved/avg_reward_eval_policies"] * 2


@pytest.mark.require_learning
def test_compare_and_save_policies_early_stopping_still_records_other_metrics():
    learn = _make_learning_for_eval(early_stopping_steps=2)

    assert learn.compare_and_save_policies({"avg_reward": 10.0, "profit": 1.0}) is False
    # second identical evaluation: no improvement within the threshold -> stop
    assert learn.compare_and_save_policies({"avg_reward": 10.0, "profit": 2.0}) is False
    # avg_rewards needs early_stopping_steps entries before it can decide
    assert learn.compare_and_save_policies({"avg_reward": 10.0, "profit": 3.0}) is True

    # the later metric of the terminating call was still recorded
    assert learn.rl_eval["profit"] == [1.0, 2.0, 3.0]
    assert learn.rl_eval["avg_reward"] == [10.0, 10.0, 10.0]
    saved_dirs = [
        c.kwargs["directory"]
        for c in learn.rl_algorithm[DEFAULT_LEARNING_LEVEL].save_params.call_args_list
    ]
    assert saved_dirs[-1] == "saved/last_policies"


@pytest.mark.require_learning
def test_load_inter_episodic_data_applies_noise_decay():
    from assume.reinforcement_learning.learning_utils import NormalActionNoise

    learn = LearningRole(
        LearningConfig(
            train_freq="1h",
            algorithm="matd3",
            actor_architecture="mlp",
            learning_mode=True,
            training_episodes=5,
            episodes_collecting_initial_experience=1,
            action_noise_schedule="linear",
            noise_dt=1,
        ),
        start=start,
        end=end,
    )
    learn.rl_algorithm[DEFAULT_LEARNING_LEVEL] = MagicMock()
    # strategies of a new episode start with the initial noise_dt
    strategy = MagicMock()
    strategy.action_noise = NormalActionNoise(action_dimension=2, dt=1)
    learn.rl_strats[DEFAULT_LEARNING_LEVEL]["test_id"] = strategy

    learn.load_inter_episodic_data(
        {
            "episodes_done": 3,
            "eval_episodes_done": 0,
            "max_eval": {},
            "all_eval": {},
            "avg_all_eval": [],
            "buffer": None,
            "actors_and_critics": None,
        }
    )

    # 2 of 4 learning episodes done -> half of the noise_dt is left
    assert strategy.action_noise.dt == pytest.approx(0.5)


def _level_config(initial_experience_episodes=1, evaluation_mode=False):
    return LearningConfig(
        train_freq="1h",
        algorithm="matd3",
        actor_architecture="mlp",
        learning_mode=True,
        evaluation_mode=evaluation_mode,
        training_episodes=10,
        episodes_collecting_initial_experience=initial_experience_episodes,
    )


@pytest.mark.require_learning
def test_per_level_initial_experience():
    """Each level stops the initial exploration after its own number of episodes."""
    learn = LearningRole(
        {"units": _level_config(2), "markets": _level_config(5)},
        start=start,
        end=end,
        shared_config=LearningConfig(training_episodes=10),
    )
    strategies = {}
    for level in learn.levels:
        strategy = LearningStrategy(
            foresight=1,
            act_dim=2,
            unique_obs_dim=0,
            learning_role=learn.get_level_view(level),
        )
        strategy.collect_initial_experience_mode = True
        learn.rl_strats[level][f"{level}_1"] = strategy
        strategies[level] = strategy

    learn.episodes_done = 2
    learn.turn_off_initial_exploration()
    assert strategies["units"].collect_initial_experience_mode is False
    assert strategies["markets"].collect_initial_experience_mode is True

    learn.episodes_done = 5
    learn.turn_off_initial_exploration()
    assert strategies["markets"].collect_initial_experience_mode is False


@pytest.mark.require_learning
def test_determine_validation_interval_uses_max_initial_experience():
    level_configs = {"units": _level_config(2), "markets": _level_config(5)}

    learn = LearningRole(
        level_configs,
        start=start,
        end=end,
        shared_config=LearningConfig(
            training_episodes=10, validation_episodes_interval=5
        ),
    )
    # 10 >= 5 initial experience episodes of the markets + 5 validation interval
    assert learn.determine_validation_interval() == 5

    learn = LearningRole(
        level_configs,
        start=start,
        end=end,
        shared_config=LearningConfig(
            training_episodes=8, validation_episodes_interval=5
        ),
    )
    with pytest.raises(ValueError, match=r"initial experience episodes \(5\)"):
        learn.determine_validation_interval()


@pytest.mark.require_learning
async def test_store_to_buffer_and_update_keeps_other_levels():
    import torch as th

    config = _level_config(evaluation_mode=True)
    learn = LearningRole({"units": config, "markets": config}, start=start, end=end)
    learn.write_rl_params_to_output = MagicMock()

    for level, unit_id in [("units", "unit_1"), ("markets", "EOM")]:
        view = learn.get_level_view(level)
        view.add_observation_to_cache(unit_id, 1000, th.tensor([1.0, 2.0]))
        view.add_actions_to_cache(unit_id, 1000, th.tensor([0.5]), th.tensor([0.0]))
        view.add_reward_to_cache(unit_id, 1000, 1.0, regret=0.0, profit=1.0)

    await learn.store_to_buffer_and_update(level="units")

    assert 1000 not in learn.all_obs["units"]
    assert learn.all_obs["markets"][1000]["EOM"]
    learn.write_rl_params_to_output.assert_called_once()
    assert learn.write_rl_params_to_output.call_args.args[1] == "units"
