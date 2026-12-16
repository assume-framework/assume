# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import asyncio
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

try:
    from assume.common.base import ALGORITHM_CONFIGS, LearningConfig
    from assume.common.utils import datetime2timestamp
    from assume.reinforcement_learning.algorithms.matd3 import TD3
    from assume.reinforcement_learning.learning_role import (
        Learning,
        LearningStrategy,
        get_algorithm_class,
        rl_algorithms,
    )
    from assume.reinforcement_learning.neural_network_architecture import (
        Actor,
        CriticTD3,
        MLPActor,
    )
except ImportError:
    pass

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
            algorithm={"name": "matd3", "episodes_collecting_initial_experience": 1},
            actor_architecture="mlp",
            learning_mode=True,
            evaluation_mode=False,
            training_episodes=3,
            continue_learning=False,
            trained_policies_save_path=None,
            early_stopping_steps=10,
            early_stopping_threshold=0.05,
        ),
    }

    # test init
    learn = Learning(config["learning_config"], start=start, end=end)
    assert len(learn.rl_strats) == 0
    assert not hasattr(learn, "critics")
    assert not hasattr(learn, "target_critics")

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


@pytest.mark.require_learning
@pytest.mark.parametrize(
    ("algorithm", "expected_class"),
    [("matd3", "TD3"), ("maddpg", "DDPG"), ("mappo", "PPO")],
)
def test_learning_role_creates_configured_algorithm(algorithm, expected_class):
    learn = Learning(
        LearningConfig(algorithm=algorithm, learning_mode=True, training_episodes=3),
        start=start,
        end=end,
    )

    assert type(learn.rl_algorithm).__name__ == expected_class


@pytest.mark.require_learning
def test_every_algorithm_config_has_an_algorithm_class():
    """LearningConfig accepts the names of ALGORITHM_CONFIGS, the learning role
    creates the algorithm from rl_algorithms, so both need the same names."""
    assert list(rl_algorithms) == list(ALGORITHM_CONFIGS)


@pytest.mark.require_learning
def test_unknown_algorithm_lists_supported_algorithms():
    with pytest.raises(ValueError, match=r"'mapo' unknown.*'matd3', 'maddpg', 'mappo'"):
        get_algorithm_class("mapo")


@pytest.mark.require_learning
def test_actor_architecture_must_be_declared_by_the_algorithm():
    """An actor architecture that only another algorithm declares is rejected when
    the learning role is created, listing what the chosen algorithm supports."""

    class FancyTD3(TD3):
        actor_architectures = {**TD3.actor_architectures, "fancy": MLPActor}

    assert FancyTD3.get_actor_class("fancy") is MLPActor

    with pytest.raises(
        ValueError, match=r"'fancy' is not available for PPO.*\['mlp', 'lstm'\]"
    ):
        Learning(
            LearningConfig(
                algorithm="mappo",
                actor_architecture="fancy",
                learning_mode=True,
                training_episodes=3,
            ),
            start=start,
            end=end,
        )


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
            algorithm={"name": "matd3", "episodes_collecting_initial_experience": 1},
            actor_architecture="mlp",
            learning_mode=True,
            evaluation_mode=True,  # evaluation mode to skip buffer/policy update
            training_episodes=3,
            continue_learning=False,
            trained_policies_save_path=None,
            early_stopping_steps=10,
            early_stopping_threshold=0.05,
        ),
    }

    learning_role = Learning(config["learning_config"], start=start, end=end)
    learning_role.rl_strats["unit_1"] = LearningStrategy(
        **config, learning_role=learning_role
    )

    # mock function for subsequent processing in store_to_buffer_and_update
    learning_role.write_rl_params_to_output = MagicMock()

    yield learning_role, th


@pytest.mark.require_learning
def test_add_actions_accepts_zero_unit_id(learning_role):
    learning_role, th = learning_role
    action = th.tensor([0.1])
    noise = th.tensor([0.0])

    learning_role.add_actions_to_cache(0, start, action, noise)

    assert learning_role.cache["actions"][start][0] == [action]
    assert learning_role.cache["noises"][start][0] == [noise]

    learning_role.add_actions_to_cache(None, start, action, noise)
    learning_role.add_actions_to_cache("", start, action, noise)

    assert None not in learning_role.cache["actions"][start]
    assert "" not in learning_role.cache["actions"][start]


@pytest.mark.require_learning
def test_progress_uses_algorithm_initial_experience(learning_role):
    learning_role, _ = learning_role
    learning_role.initialize_policy()
    learning_role.rl_algorithm.episodes_collecting_initial_experience = 0
    learning_role.episodes_done = 0
    learning_role._context = SimpleNamespace(
        current_timestamp=learning_role.start
        + (learning_role.end - learning_role.start) / 2
    )

    progress = learning_role.rl_algorithm.get_progress_remaining()

    assert progress < 1


@pytest.mark.require_learning
def test_off_policy_buffer_is_retained_between_episodes(learning_role):
    learning_role, _ = learning_role
    buffer = MagicMock()
    learning_role.rl_algorithm.buffer = buffer
    learning_role.rl_algorithm.extract_policy = MagicMock(return_value={})

    inter_episodic_data = learning_role.get_inter_episodic_data()

    assert inter_episodic_data["buffer"] is buffer
    buffer.reset.assert_not_called()


def _new_training_episode_role():
    """Create a fresh learning role, as ``setup_world`` does for every training episode."""
    config = {
        "foresight": 1,
        "act_dim": 2,
        "unique_obs_dim": 0,
        "learning_config": LearningConfig(
            train_freq="1h",
            algorithm={
                "name": "matd3",
                "episodes_collecting_initial_experience": 1,
                "replay_buffer_size": 10,
            },
            actor_architecture="mlp",
            learning_mode=True,
            evaluation_mode=False,
            training_episodes=3,
            continue_learning=False,
            trained_policies_save_path=None,
        ),
    }
    role = Learning(config["learning_config"], start=start, end=end)
    # register like a unit strategy does, so the algorithm sets up its noise
    strategy = LearningStrategy(**config, learning_role=role)
    strategy.unit_id = "unit_1"
    role.register_strategy(strategy)
    return role


def _random_transitions(algorithm, n_steps, rng):
    n_units = len(algorithm.learning_role.rl_strats)
    return (
        rng.random((n_steps, n_units, algorithm.obs_dim)),
        rng.random((n_steps, n_units, algorithm.act_dim)),
        rng.random((n_steps, n_units, 1)),
    )


@pytest.mark.require_learning
def test_last_update_timestamp_is_last_scheduled_update():
    """If train_freq does not divide the episode, its last update lies before the end."""
    role = Learning(
        LearningConfig(
            train_freq="20h",
            algorithm="matd3",
            learning_mode=True,
            training_episodes=3,
        ),
        start=datetime(2019, 1, 1),
        end=datetime(2019, 1, 5, 5),
    )
    role._context = MagicMock()

    role.on_ready()

    assert role.last_update_timestamp == datetime2timestamp(datetime(2019, 1, 5, 4))


@pytest.mark.require_learning
@pytest.mark.parametrize(
    ("hours_before_last_update", "evaluation_mode", "expected_calls"),
    [(1, False, 0), (0, False, 1), (0, True, 0)],
)
def test_episode_end_runs_in_last_scheduled_update(
    hours_before_last_update, evaluation_mode, expected_calls
):
    """on_episode_end runs once, in the last scheduled update of a training episode."""
    role = _new_training_episode_role()
    role.learning_config.evaluation_mode = evaluation_mode
    role.rl_algorithm.on_episode_end = MagicMock()
    role.last_update_timestamp = role.end
    role._context = SimpleNamespace(
        current_timestamp=role.end - hours_before_last_update * 3600
    )

    asyncio.run(role.store_to_buffer_and_update())

    assert role.rl_algorithm.on_episode_end.call_count == expected_calls


@pytest.mark.require_learning
def test_off_policy_replay_buffer_is_carried_into_next_episode():
    """Follow ``run_learning``: the replay buffer is created once and every new
    episode, with its new learning role and algorithm, keeps filling it."""
    rng = np.random.default_rng(0)

    # episode 1: run_learning creates the buffer once, before the first episode
    role_1 = _new_training_episode_role()
    role_1.initialize_policy()
    buffer = role_1.rl_algorithm.create_buffer(time_step="1h")
    role_1.load_inter_episodic_data(
        {
            "buffer": buffer,
            "actors_and_critics": None,
            "max_eval": {},
            "all_eval": {},
            "avg_all_eval": [],
            "episodes_done": 0,
            "eval_episodes_done": 0,
        }
    )
    obs_1, actions_1, rewards_1 = _random_transitions(role_1.rl_algorithm, 4, rng)
    role_1.rl_algorithm.buffer.add(obs_1, actions_1, rewards_1)

    inter_episodic_data = role_1.get_inter_episodic_data()
    inter_episodic_data["episodes_done"] = 1

    # episode 2: a new learning role and algorithm get the stored data
    role_2 = _new_training_episode_role()
    role_2.load_inter_episodic_data(inter_episodic_data)

    carried = role_2.rl_algorithm.buffer
    assert role_2.rl_algorithm is not role_1.rl_algorithm
    assert carried is buffer
    assert carried.size() == 4
    np.testing.assert_allclose(carried.observations[:4], obs_1, rtol=1e-6)
    np.testing.assert_allclose(carried.actions[:4], actions_1, rtol=1e-6)
    np.testing.assert_allclose(carried.rewards[:4], rewards_1[..., 0], rtol=1e-6)

    # new experience is appended after the carried one instead of overwriting it
    obs_2, actions_2, rewards_2 = _random_transitions(role_2.rl_algorithm, 2, rng)
    carried.add(obs_2, actions_2, rewards_2)

    assert carried.size() == 6
    np.testing.assert_allclose(carried.observations[:4], obs_1, rtol=1e-6)
    np.testing.assert_allclose(carried.observations[4:6], obs_2, rtol=1e-6)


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
    assert ts1 in learning_role.cache["obs"]
    assert ts2 in learning_role.cache["obs"]
    assert len(learning_role.cache["obs"]) == 2

    # Now call store_to_buffer_and_update (atomic swap happens here)
    # Since we're in evaluation_mode, it won't try to update buffer/policy
    await learning_role.store_to_buffer_and_update()

    # Check that we do not lose the incomplete last timestep ts1
    reward_ts2 = 20  # no reward yet for ts2 to simulate the carry-over logic
    learning_role.add_reward_to_cache("unit_1", ts2, reward_ts2, regret=0, profit=20)

    # After swap: ts1 should be processed, ts2 (last timestamp) should be carried over
    # The cache should now only contain ts2's obs/actions/noises (carried over)
    assert ts2 in learning_role.cache["obs"], "ts2 should be carried over after swap"
    assert ts1 not in learning_role.cache["obs"], (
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
    assert ts3 in learning_role.cache["obs"], "ts3 should be in new cache after swap"
    assert ts3 in learning_role.cache["actions"], "ts3 actions should be in new cache"
    assert ts3 in learning_role.cache["rewards"], "ts3 rewards should be in new cache"

    # Verify ts2 carried-over data is still there
    assert ts2 in learning_role.cache["obs"], "ts2 should still be carried over"
    assert ts2 in learning_role.cache["actions"], (
        "ts2 actions should still be carried over"
    )
    assert ts2 in learning_role.cache["rewards"], (
        "ts2 rewards should still be carried over"
    )

    # Verify the actual data content
    assert len(learning_role.cache["obs"][ts3]["unit_1"]) == 1
    assert th.equal(learning_role.cache["obs"][ts3]["unit_1"][0], obs_ts3)
    assert len(learning_role.cache["actions"][ts3]["unit_1"]) == 1
    assert th.equal(learning_role.cache["actions"][ts3]["unit_1"][0], action_ts3)

    # all timesteps are complete now, so no carry-over should happen in the next swap
    await learning_role.store_to_buffer_and_update()
    assert ts2 not in learning_role.cache["obs"], (
        "ts2 should have been processed in next swap"
    )
    assert ts3 not in learning_role.cache["obs"], (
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
    assert ts3 in learning_role.cache["obs"], "ts3 should be carried over"
    assert ts4 in learning_role.cache["obs"], "ts4 should be carried over"
    assert ts3 in learning_role.cache["actions"], "ts3 actions should be carried over"
    assert ts4 in learning_role.cache["actions"], "ts4 actions should be carried over"

    # Already complete timesteps should be processed and removed from cache
    assert ts1 not in learning_role.cache["obs"], "ts1 should have been processed"
    assert ts2 not in learning_role.cache["obs"], "ts2 should have been processed"

    # Add missing rewards after carry-over and ensure data consistency
    learning_role.add_reward_to_cache("unit_1", ts3, 30.0, regret=0.0, profit=30.0)
    learning_role.add_reward_to_cache("unit_1", ts4, 40.0, regret=0.0, profit=40.0)

    assert ts3 in learning_role.cache["obs"], (
        "ts3 reward should be accepted after carry-over"
    )
    assert ts4 in learning_role.cache["obs"], (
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
    assert concurrent_data_ts in learning_role.cache["obs"], (
        "Concurrent data should be in cache after swap"
    )
    assert concurrent_data_ts in learning_role.cache["actions"], (
        "Concurrent actions should be in cache"
    )
    assert concurrent_data_ts in learning_role.cache["rewards"], (
        "Concurrent rewards should be in cache"
    )

    # Verify that the original data added before swap is cleared (since it should have been processed)
    assert ts1 not in learning_role.cache["obs"], (
        "ts1 should have been processed and moved to buffer"
    )
    assert ts2 not in learning_role.cache["obs"], (
        "ts2 should have been processed and moved to buffer"
    )

    # Verify data content
    assert len(learning_role.cache["obs"][concurrent_data_ts]["unit_1"]) == 1
    assert th.equal(
        learning_role.cache["obs"][concurrent_data_ts]["unit_1"][0], concurrent_obs
    )


def _make_learning_for_eval(early_stopping_steps=2, early_stopping_threshold=0.05):
    learn = Learning(
        LearningConfig(
            train_freq="1h",
            algorithm={"name": "matd3", "episodes_collecting_initial_experience": 1},
            actor_architecture="mlp",
            learning_mode=True,
            evaluation_mode=False,
            training_episodes=3,
            continue_learning=False,
            trained_policies_save_path="saved",
            early_stopping_steps=early_stopping_steps,
            early_stopping_threshold=early_stopping_threshold,
        ),
        start=start,
        end=end,
    )
    # avoid touching the disk: we only care about the bookkeeping
    learn.rl_algorithm = MagicMock()
    return learn


@pytest.mark.require_learning
def test_compare_and_save_policies_empty_metrics():
    learn = _make_learning_for_eval()
    assert learn.compare_and_save_policies({}) is False
    learn.rl_algorithm.save_params.assert_not_called()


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
        c.kwargs["directory"] for c in learn.rl_algorithm.save_params.call_args_list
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
        c.kwargs["directory"] for c in learn.rl_algorithm.save_params.call_args_list
    ]
    assert saved_dirs[-1] == "saved/last_policies"


@pytest.mark.require_learning
def test_load_inter_episodic_data_applies_noise_decay():
    from assume.reinforcement_learning.learning_utils import NormalActionNoise

    learn = Learning(
        LearningConfig(
            train_freq="1h",
            algorithm={
                "name": "matd3",
                "episodes_collecting_initial_experience": 1,
                "action_noise_schedule": "linear",
                "noise_dt": 1,
            },
            actor_architecture="mlp",
            learning_mode=True,
            training_episodes=5,
        ),
        start=start,
        end=end,
    )
    # keep the real algorithm, it owns the noise schedule and the progress calculation
    learn.initialize_policy = MagicMock()
    # strategies of a new episode start with the initial noise_dt
    strategy = MagicMock()
    strategy.action_noise = NormalActionNoise(action_dimension=2, dt=1)
    learn.rl_strats["test_id"] = strategy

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


@pytest.mark.require_learning
@pytest.mark.parametrize(
    ("episodes_done", "continue_learning", "actor_loaded", "expected_mode"),
    [
        (0, False, False, True),  # still collecting initial experience
        (1, False, False, False),  # initial experience collected
        (0, True, True, False),  # continued learning with a trained actor
        (0, True, False, True),  # continued learning, but this actor is new
    ],
)
def test_episode_start_ends_initial_exploration(
    episodes_done, continue_learning, actor_loaded, expected_mode
):
    from assume.reinforcement_learning.learning_utils import NormalActionNoise

    learn = Learning(
        LearningConfig(
            train_freq="1h",
            algorithm={"name": "matd3", "episodes_collecting_initial_experience": 1},
            learning_mode=True,
            continue_learning=continue_learning,
            trained_policies_load_path="unused",
            training_episodes=5,
        ),
        start=start,
        end=end,
    )
    learn.initialize_policy = MagicMock()
    # strategies of a new episode start in initial exploration mode
    strategy = MagicMock(collect_initial_experience_mode=True)
    strategy.action_noise = NormalActionNoise(action_dimension=2, dt=1)
    strategy.actor.loaded = actor_loaded
    learn.rl_strats["test_id"] = strategy

    learn.load_inter_episodic_data(
        {
            "episodes_done": episodes_done,
            "eval_episodes_done": 0,
            "max_eval": {},
            "all_eval": {},
            "avg_all_eval": [],
            "buffer": None,
            "actors_and_critics": None,
        }
    )

    assert strategy.collect_initial_experience_mode is expected_mode


@pytest.mark.require_learning
def test_cache_keeps_first_experience_per_unit_and_start(learning_role):
    """Repeated bids for one start time yield a single experience."""
    learning_role, th = learning_role

    for value in (1.0, 2.0):
        learning_role.add_observation_to_cache("unit_1", start, th.tensor([value]))
        learning_role.add_actions_to_cache(
            "unit_1", start, th.tensor([value]), th.tensor([value])
        )
        learning_role.add_reward_to_cache(
            "unit_1", start, value, regret=value, profit=value
        )

    for field in ("obs", "actions", "noises", "rewards", "regret", "profit"):
        values = learning_role.cache[field][start]["unit_1"]
        assert len(values) == 1, field
        assert float(values[0]) == 1.0, field
