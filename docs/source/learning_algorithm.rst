.. SPDX-FileCopyrightText: ASSUME Developers
..
.. SPDX-License-Identifier: MIT

##################################
Reinforcement Learning Algorithms
##################################

In the chapter :doc:`learning` we got a general overview of how RL is implemented for a multi-agent setting in ASSUME.
If you want to apply these RL algorithms to a new problem, you do not necessarily need to understand how the RL algorithms work in detail.
All that is needed is to adapt the bidding strategies, which is covered in the tutorials.
However, for the interested reader, we will give a brief overview of the RL algorithms used in ASSUME.
We start with the learning role, which is the core of the learning implementation.

The Learning Role
=================

The learning role orchestrates the learning process. It initializes the training process and manages the experience gained in a buffer.
It also schedules policy updates, thus bringing critic and actor together during the learning process.
Specifically, this means that at the beginning of the simulation we schedule recurrent policy updates, where the output of the critic
is used as a loss for the actor, which then updates its weights using backward propagation.

With the learning role, we can also choose which RL algorithm should be used. The algorithm and the buffer have base classes and can be customized if needed.
But without touching the code there are easy adjustments to the algorithms that can and eventually need to be done in the config file.
The following table shows the options that can be adjusted and gives a short explanation. For more advanced users, the functionality of the algorithm is also documented below.



Settings that all algorithms use in the same way are set directly under ``learning_config``.
Settings that only some algorithms use are set under ``algorithm``, together with the ``name`` of the algorithm:

.. code-block:: yaml

   learning_config:
     train_freq: 24h
     batch_size: 256
     algorithm:
       name: matd3
       gradient_steps: 24

``algorithm: matd3`` uses the default settings of MATD3. A setting that the chosen algorithm does not use raises an error,
so to compare algorithms, use one study case per algorithm. Configs up to version 0.7.1, with the algorithm settings
directly under ``learning_config``, still run but raise a ``FutureWarning`` that shows the ``algorithm`` block to use instead.
Code that reads or sets these settings on ``learning_config`` is forwarded to ``learning_config.algorithm_config``, also with a ``FutureWarning``.

**Common parameters** (set directly under ``learning_config``)

 ================================= ==========================================================================================================
  learning config item              description
 ================================= ==========================================================================================================
  learning_mode                     Should we use learning mode at all? If False, the learning bidding strategy is loaded from trained_policies_load_path and no training occurs. Default is False.
  evaluation_mode                   This setting is modified internally. Whether to run in evaluation mode. If True, the agent uses the learned policy without exploration noise and no training updates occur. Default is False.
  continue_learning                 Whether to use pre-learned strategies and then continue learning. If True, loads existing policies from trained_policies_load_path and continues training. Note: Set True when you have a pretrained model and want incremental learning under new data or scenarios. Leave False for clean experiments. Default is False.
  trained_policies_save_path        The directory path - relative to the scenario's inputs_path - where newly trained RL policies (actor and critic networks) will be saved. Only needed when learning_mode is True. Value is set in setup_world(). Defaults otherwise to None.
  trained_policies_load_path        The directory path - relative to the scenario's inputs_path - from which pre-trained policies should be loaded. Needed when continue_learning is True or using pre-trained strategies. Default is None.
  min_bid_price                     The minimum bid price which limits the action of the actor to this price. Used to constrain the actor's output to a price range. Note: Best practice is to set this parameter as unconstraining as possible. When agent bid convergence is guaranteed to occur above zero, increasing the minimum bid value can reduce training times. Default is -100.0.
  max_bid_price                     The maximum bid price which limits the action of the actor to this price. Used to constrain the actor's output to a price range. Note: Align this with realistic market constraints. Too low = limited strategy space. Too high = noisy learning.  Default is 100.0.
  device                            The device to use for PyTorch computations. Options include "cpu", "cuda", or specific CUDA devices like "cuda:0". Default is "cpu".
  training_episodes                 The number of training episodes, where one episode is the entire simulation horizon specified in the general config. Default is 100.
  validation_episodes_interval      The interval (in episodes) at which validation episodes are run to evaluate the current policy's performance without training updates. Note: With long simulation horizons, choosing this higher will reduce training time. Default is 5.
  train_freq                        Defines the frequency in time steps at which the actor and critic networks are updated. For MAPPO, this is also the length of the rollout. Accepts time strings like "24h" for 24 hours or "1d" for 1 day. Note: Shorter intervals = frequent updates, faster but less stable learning. Longer intervals = slower but more reliable. Use intervals > "72h" for units that require time coupling such as storages. Default is "24h".
  batch_size                        The batch size of experiences sampled from the replay buffer for each training update (MATD3, MADDPG), or the size of the minibatches the rollout is split into (MAPPO). Larger batches provide more stable gradients but require more memory. In environments with many learning agents we advise small batch sizes. Default is 128.
  learning_rate                     The learning rate (step size) for the optimizer, which controls how much the policy and value networks are updated during training. Note: Start around 1e-3. Decrease (e.g. 3e-4, 1e-4) if training oscillates or diverges. Values outside of 1e-6 to 1e-2 are unusual. Default is 0.001.
  learning_rate_schedule            Which learning rate decay schedule to use. Currently only "linear" decay is available, which linearly decreases the learning rate over time. Default is None (constant learning rate).
  early_stopping_steps              The number of validation steps over which the moving average reward is calculated for early stopping. If the reward doesn't change by early_stopping_threshold over this many steps, training stops. Note: It prevents wasting compute on runs that have plateaued. Higher values are safer for noisy environments to avoid premature stopping; lower values react faster in stable settings. If None, early stopping is disabled. Default is None.
  early_stopping_threshold          The minimum improvement in moving average reward required to avoid early stopping. If the reward improvement is less than this threshold over early_stopping_steps, training is terminated early. Note: If training stops too early, reduce the threshold. In noisy environments, combine a lower threshold with higher early_stopping_steps. Default is 0.05. Only used if early_stopping_steps is set.
  algorithm                         The algorithm, either its name or its ``name`` with its settings (see below). Options: ``"matd3"`` (Multi-Agent Twin Delayed DDPG, off-policy), ``"maddpg"`` (Multi-Agent DDPG, off-policy), ``"mappo"`` (Multi-Agent PPO, on-policy). Default is ``"matd3"``.
  gamma                             The discount factor for future rewards, ranging from 0 to 1. Higher values give more weight to long-term rewards in decision-making, which should be chosen for units with time coupling like storages. Default is 0.99.
  actor_architecture                The architecture of the neural networks used for the actors. Options include ``"mlp"`` (Multi-Layer Perceptron) and ``"lstm"`` (Long Short-Term Memory). Default is ``"mlp"``.
 ================================= ==========================================================================================================

**MATD3 and MADDPG settings** (set under ``algorithm``)

 ========================================= ==========================================================================================================
  algorithm setting                        description
 ========================================= ==========================================================================================================
  exploration_noise_std                    The standard deviation of the Gaussian noise that is used as action during the first episodes_collecting_initial_experience episodes, in which the actor network is not used yet. Higher values cover a larger part of the action space. Afterwards, the exploration noise is defined by noise_sigma, noise_scale and noise_dt. Default is 0.2.
  episodes_collecting_initial_experience   The number of episodes at the start during which random actions are chosen instead of using the actor network. This helps populate the replay buffer with diverse experiences. Note: Increase (5–20) for larger environments. Too low causes early high variance and instability; too high wastes time.  Default is 5.
  gradient_steps                           The number of gradient descent steps performed during each training update. More steps can lead to better learning but increase computation time. Note: For environments with many agents one should use not many gradient steps, as policies of other agents are updated as well outdating the current best strategy. Default is 100.
  replay_buffer_size                       The maximum number of transitions stored in the replay buffer for experience replay. Larger buffers allow for more diverse training samples. Default is 50000.
  tau                                      The soft update coefficient for updating target networks. Controls how slowly target networks track the main networks. Smaller values mean slower updates. Must be between 0 and 1, default is 0.005.
  policy_delay                             (MATD3 only) The frequency (in gradient steps) at which the actor policy is updated. TD3 updates the critic more frequently than the actor to stabilize training. Must be at least 1. Default is 2.
  noise_sigma                              Standard deviation of the Gaussian exploration noise added to the actor's actions after the initial experience collection (see exploration_noise_std for the noise before). The effective noise std is noise_sigma * noise_scale * noise_dt. Note: In multi-agent environments high noises are necessary to encourage sufficient exploration. Default is 0.1.
  noise_scale                              Constant factor multiplied onto the sampled noise. Larger values increase exploration. Default is 1.
  noise_dt                                 Noise multiplier that is subject to the action noise schedule. With action_noise_schedule="linear" it decays linearly from noise_dt to 0 over the training episodes; with None it stays constant at noise_dt. Default is 1.
  action_noise_schedule                    Which action noise decay schedule to use. Currently only ``"linear"`` is available, which linearly decreases noise_dt (and with it the exploration noise) to 0 over training. Default is None (constant exploration noise).
  target_policy_noise                      (MATD3 only) The standard deviation of noise added to target policy actions during critic updates. This smoothing helps prevent overfitting to narrow policy peaks. Default is 0.2.
  target_noise_clip                        (MATD3 only) The maximum absolute value for clipping the target policy noise. Prevents the noise from being too large. Default is 0.5.
 ========================================= ==========================================================================================================

**MAPPO settings** (set under ``algorithm``)

 ====================== ==========================================================================================================
  algorithm setting      description
 ====================== ==========================================================================================================
  clip_ratio             The clipping ratio for the PPO surrogate objective. Controls how far the new policy can deviate from the old one in a single update. Default is 0.1.
  clip_range_vf          The clipping range of the value function update. Default is None (no clipping).
  entropy_coef           Coefficient for the entropy bonus term in the loss. Higher values encourage more exploration. Default is 0.01.
  gae_lambda             Lambda parameter for Generalized Advantage Estimation (GAE). Controls the bias-variance trade-off. Default is 0.95.
  max_grad_norm          Maximum gradient norm for gradient clipping. Default is 0.5.
  vf_coef                Coefficient for the value function loss term. Default is 0.5.
  n_epochs               Number of optimization epochs performed over each rollout batch. Default is 10.
  action_std_init        The initial standard deviation of the Gaussian policy, which is learned during training. Default is 1.0.
 ====================== ==========================================================================================================
Note: We advise to not use the setting of a seed in the general config (``seed=null``) when using learning, as it will decrease performance, see https://docs.pytorch.org/docs/stable/notes/randomness.html. Completely reproducible results are not guaranteed across different PyTorch versions, hardware, or CUDA configurations.

.. note::
   Except for ``episodes_collecting_initial_experience`` (set to at least 1), ``gradient_steps`` (must be positive)
   and ``action_std_init`` (must be positive), the values of the learning config are currently not validated. Check your values against the ranges given above, as unusual values
   do not raise an error but can make the training fail silently.

.. _combining_learning_strategies:

Combining learning strategies
-----------------------------

All units with a learning strategy are trained together by one learning role, using one algorithm, one buffer
and a per agent centralized critic, which gets the observations and actions of all agents as input (see :ref:`learning_implementation`).
Because of this shared structure, the current implementation requires that **all learning strategies in a simulation
have the same dimensions**:

- ``foresight``: the number of future time steps of the time series in the observation,
- ``act_dim``: the number of actions of the actor,
- ``unique_obs_dim``: the number of observations that are specific to the unit and placed at the end of the observation,
- ``num_timeseries_obs_dim``: the number of time series in the observation (e.g. residual load and price forecast),
- ``obs_dim``: the total size of the observation, which is ``num_timeseries_obs_dim * foresight + unique_obs_dim``.

If they differ, the simulation stops with a ``ValueError`` when the scenario is loaded, before the actor and critic networks are created. The error lists the dimensions
of all learning strategies. This is not a fundamental limitation of multi-agent learning, but of the current implementation,
which stores the observations and actions of all agents in shared tensors.

The default dimensions of the built-in learning strategies are:

.. list-table::
   :header-rows: 1

   * - bidding strategy
     - class
     - foresight
     - act_dim
     - unique_obs_dim
     - obs_dim
   * - ``powerplant_energy_learning``
     - :class:`~assume.strategies.learning_strategies.EnergyLearningStrategy`
     - 12
     - 2
     - 2
     - 38
   * - ``powerplant_energy_learning_single_bid``
     - :class:`~assume.strategies.learning_strategies.EnergyLearningSingleBidStrategy`
     - 24
     - 1
     - 2
     - 74
   * - ``storage_energy_learning``
     - :class:`~assume.strategies.learning_strategies.StorageEnergyLearningStrategy`
     - 24
     - 1
     - 3
     - 75
   * - ``renewable_energy_learning_single_bid``
     - :class:`~assume.strategies.learning_strategies.RenewableEnergyLearningSingleBidStrategy`
     - 24
     - 1
     - 3
     - 75
   * - ``portfolio_learning``
     - :class:`~assume.strategies.portfolio_learning_strategies.PortfolioLearningStrategy`
     - 12
     - 4
     - 10
     - 46

All of them use ``num_timeseries_obs_dim = 3``. With the default settings, only ``storage_energy_learning`` and
``renewable_energy_learning_single_bid`` can be combined. The dimensions of the ``portfolio_learning`` strategy depend on
its ``nbins`` and ``steps`` parameters (``act_dim = nbins * steps`` and ``unique_obs_dim = 2 * nbins + 2``).
If you write your own learning strategy that should be combined with others, make sure that it has the same dimensions,
e.g. by padding the observation.

**Unit operator of learning units.**
When the scenario is loaded, every unit that uses a learning strategy for any of its markets is assigned to the unit
operator ``Operator-RL``, regardless of the operator given in the input data. The original operator is only reported in
the debug log. As a consequence:

- a unit operator whose units all use learning strategies is not created at all,
- the units are no longer bid by the portfolio strategy of their original operator, also not on markets for which they do not
  use a learning strategy,
- combining the ``portfolio_learning`` strategy with unit-level learning strategies is currently not supported. It fails
  only at the end of the training, when the policies are loaded for the final evaluation run.

This behaviour is going to be changed, see `#900 <https://github.com/assume-framework/assume/issues/900>`_ and
`#901 <https://github.com/assume-framework/assume/issues/901>`_.


How to use continue learning
----------------------------

The continue learning function allows you to load pre-trained strategies (actor and critic networks) and continue the learning process with these networks.

To use this feature, you need to set the ``continue_learning`` config item to ``True`` and specify the path where the pre-trained strategies are stored in the ``trained_policies_load_path`` config item. The path you specify here is relative to the folder in which the rest of your input data is stored.

The learning process will then start from these pre-trained networks instead of initializing new ones. As described in :ref:`learning_implementation`, the critics are used to evaluate the actions of the actor based on global information. The dimensions of this global observation depend on the number of agents in the simulation.

In other words, the input layer of the critics will vary depending on the number of agents. To enable the use of continue learning between simulations with varying agent sizes, a mapping is implemented that ensures the loaded critics are adapted to match the new number of agents.

This process will fail, when the number of hidden layers differs between the loaded critic and the new critic. In this case, you will need to retrain the networks from scratch. Further, different chosen neural network architectures for the critic (or actor) between the loaded and new networks will also lead to a failure of the continue learning process.


The Algorithms
==============

.. _td3learning:

TD3 (Twin Delayed DDPG)
-----------------------

TD3 is a direct successor of DDPG and improves it using three major tricks: clipped double Q-Learning, delayed policy update and target policy smoothing.
We recommend reading the OpenAI Spinning guide or the original paper to understand the algorithm in detail.

Original paper: https://arxiv.org/pdf/1802.09477.pdf

OpenAI Spinning Guide for TD3: https://spinningup.openai.com/en/latest/algorithms/td3.html

Original Implementation: https://github.com/sfujim/TD3

In general, the TD3 works in the following way. It maintains a pair of critics and a single actor. For each step (after every time interval in our simulation), we update both critics towards the minimum
target value of actions selected by the current target policy:


.. math::
    & y=r+\gamma \min _{i=1,2} Q_{\theta_i^{\prime}}\left(s^{\prime}, \pi_{\phi^{\prime}}\left(s^{\prime}\right)+\epsilon\right), \\
    & \epsilon \sim \operatorname{clip}(\mathcal{N}(0, \sigma),-c, c)



Every :math:`d` iterations, which is implemented with the train_freq, the policy is updated with respect to :math:`Q_{\theta_1}` following the deterministic policy gradient algorithm (Silver et al., 2014).
TD3 is summarized in the following algorithm, as given by the authors of the original paper (Fujimoto, van Hoof and Meger, 2018) [#td3]_.


.. math::

    \begin{array}{l}
    \hline
    \textbf{Algorithm 1} \text{ TD3} \\
    \hline
    \text{Initialize critic networks } Q_{\theta_1}, Q_{\theta_2} \text{, and actor network } \pi_\phi \\
    \text{with random parameters } \theta_1, \theta_2, \phi \\
    \text{Initialize target networks } \theta'_1 \leftarrow \theta_1, \theta'_2 \leftarrow \theta_2, \phi' \leftarrow \phi \\
    \text{Initialize replay buffer } \mathcal{B} \\
    \textbf{for } t = 1 \textbf{ to } T \textbf{ do} \\
    \quad \text{Select action with exploration noise } a \sim \pi_\phi(s) + \epsilon, \\
    \quad \epsilon \sim \mathcal{N}(0, \sigma) \text{ and observe reward } r \text{ and new state } s' \\
    \quad \text{Store transition tuple } (s, a, r, s') \text{ in } \mathcal{B} \\
    \\
    \quad \text{Sample mini-batch of } N \text{ transitions } (s, a, r, s') \text{ from } \mathcal{B} \\
    \quad \tilde{a} \leftarrow \pi_{\phi'}(s') + \epsilon, \quad \epsilon \sim \operatorname{clip}(\mathcal{N}(0, \tilde{\sigma}), -c, c) \\
    \quad y \leftarrow r + \gamma \min_{i=1,2} Q_{\theta'_i}(s', \tilde{a}) \\
    \quad \text{Update critics } \theta_i \leftarrow \operatorname{argmin}_{\theta_i} N^{-1} \sum (y - Q_{\theta_i}(s, a))^2 \\
    \quad \textbf{if } t \bmod d \textbf{ then} \\
    \qquad \text{Update } \phi \text{ by the deterministic policy gradient:} \\
    \qquad \nabla_\phi J(\phi) = N^{-1} \sum \nabla_a Q_{\theta_1}(s, a)|_{a=\pi_\phi(s)} \nabla_\phi \pi_\phi(s) \\
    \qquad \text{Update target networks:} \\
    \qquad \theta'_i \leftarrow \tau \theta_i + (1 - \tau) \theta'_i \\
    \qquad \phi' \leftarrow \tau \phi + (1 - \tau) \phi' \\
    \quad \textbf{end if} \\
    \textbf{end for} \\
    \hline
    \end{array}

.. [#td3] Fujimoto, S.; van Hoof, H.; Meger, D. *Addressing Function Approximation Error in Actor-Critic Methods*.
   Proceedings of the 35th International Conference on Machine Learning (ICML), PMLR 80:1587–1596, **2018**. https://arxiv.org/abs/1802.09477


The steps in the algorithm are translated to implementations in ASSUME in the following way.
The initialization of the actors and critics is done by the :func:`assume.reinforcement_learning.algorithms.matd3.TD3.initialize_policy` function, which is called
in the learning role. The replay buffer needs to be stable across different episodes, which corresponds to runs of the entire simulation, hence it needs to be detached from the
entities of the simulation that are killed after each episode, like the learning role. Therefore, it is initialized independently and given to the learning role
at the beginning of each episode. For more information regarding the buffer see :ref:`replay-buffer`.

The core of the algorithm is embodied by the :func:`assume.reinforcement_learning.algorithms.matd3.TD3.update_policy` in the learning algorithms. Here, the critic and the actor are updated according to the algorithm.

The network architecture for the actor in the RL algorithm can be customized with the ``actor_architecture`` config item.
In Stable Baselines3 they are also referred to as "policies". For example, setting ``actor_architecture`` to ``"mlp"`` creates a
multi-layer perceptron (MLP), a neural network with multiple fully connected layers.

The other available option is ``"lstm"``, a Long-Short-Term Memory (LSTM) network. The architecture for the observation handling is implemented from [2].
Each algorithm declares the actor networks it supports in ``actor_architectures``, as MAPPO needs stochastic actors and MATD3 and MADDPG
deterministic ones: MATD3 and MADDPG use ``MLPActor`` and ``LSTMActor``, MAPPO uses ``ActorPPO`` and ``LSTMActorPPO``.
An architecture that the chosen algorithm does not declare raises an error when the learning role is created.
Note, that the specific implementation of each network architecture is defined in the corresponding classes in the codebase. You can refer to the implementation of each architecture for more details on how they are implemented.

[2] Y. Ye, D. Qiu, J. Li and G. Strbac, "Multi-Period and Multi-Spatial Equilibrium Analysis in Imperfect Electricity Markets: A Novel Multi-Agent Deep Reinforcement Learning Approach," in IEEE Access, vol. 7, pp. 130515-130529, 2019, doi: 10.1109/ACCESS.2019.2940005.

DDPG (Deep Deterministic Policy Gradient)
------------------------------------------

DDPG is a single-agent off-policy algorithm that serves as the foundation for TD3. While TD3 improves upon DDPG with twin critics and delayed updates,
DDPG itself remains a powerful baseline for continuous control tasks.

Original paper: https://arxiv.org/abs/1509.02971

OpenAI Spinning Guide for DDPG: https://spinningup.openai.com/en/latest/algorithms/ddpg.html

DDPG extends the deterministic policy gradient to off-policy settings using a single critic network and an actor network.
The algorithm updates the critic towards the Bellman target:

.. math::
    y = r + \gamma Q_{\theta'}(s', \pi_{\phi'}(s'))

And updates the actor using the deterministic policy gradient:

.. math::
    \nabla_\phi J(\phi) = \mathbb{E}[(\nabla_a Q(s, a) |_{a=\pi(s)} \nabla_\phi \pi(s))]

In ASSUME, DDPG is implemented in a multi-agent setting (MADDPG) with centralized training and decentralized execution.
The main differences from TD3 are: only one critic network, actor updates every step (no policy delay), and no target action smoothing.
The implementation follows the same structure as TD3, with actors and critics initialized via :func:`assume.reinforcement_learning.algorithms.maddpg.DDPG.initialize_policy`
and policy updates performed in :func:`assume.reinforcement_learning.algorithms.maddpg.DDPG.update_policy`.

PPO (Proximal Policy Optimization)
-----------------------------------

PPO is a state-of-the-art on-policy algorithm that uses a clipped surrogate objective to ensure stable policy updates.
Unlike off-policy methods like TD3 and DDPG, PPO requires fresh data collected under the current policy.

Original paper: https://arxiv.org/abs/1707.06347

OpenAI Spinning Guide for PPO: https://spinningup.openai.com/en/latest/algorithms/ppo.html

PPO improves upon policy gradient methods by limiting policy updates with a clipping mechanism:

.. math::
    L^{CLIP}(\theta) = \hat{\mathbb{E}}_t[\min(r_t(\theta) \hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t)]

where :math:`r_t(\theta)` is the importance sampling ratio and :math:`\hat{A}_t` is the advantage estimate using Generalized Advantage Estimation (GAE).

In ASSUME, PPO uses a rollout buffer instead of a replay buffer, collecting on-policy experiences and training over multiple epochs.
The algorithm maintains both an actor and a centralized critic, similar to other methods, but updates them using the clipped surrogate objective.
Network initialization is handled by :func:`assume.reinforcement_learning.algorithms.mappo.PPO.initialize_policy`
and policy updates occur in :func:`assume.reinforcement_learning.algorithms.mappo.PPO.update_policy`.
The rollout buffer enables efficient multi-pass training over the same batch of experiences, improving sample efficiency.
For more details on how the rollout buffer works, see :ref:`rollout-buffer`.

##############
Buffer
##############

This chapter gives you an insight into the general usage of buffers in reinforcement learning and how they are implemented in ASSUME.


Why do we need buffers?
=======================

In reinforcement learning, a buffer is a crucial component for storing
the agent's past experiences as tuples of observations, actions, rewards,
and subsequent observations.

Overall, the buffer is instrumental in stabilizing the learning process in reinforcement learning algorithms,
enhancing their robustness and performance by providing a diverse and non-correlated set of training samples.


How are buffers implemented in ASSUME?
======================================
In principal ASSUME allows for different buffers to be implemented. They just need to adhere to the structure presented in the base buffer. Two buffers are implemented:
the replay buffer of the off-policy algorithms MATD3 and MADDPG and the rollout buffer of the on-policy algorithm MAPPO. Each algorithm creates its own buffer.

For both buffers, the learning role first collects the observations, actions and rewards of every time step in a cache. At every update, scheduled with ``train_freq``,
it hands all complete time steps to the algorithm, which writes them into its buffer and then updates the policy.
Rewards are only known after the market is cleared, which can be later than the update. A time step whose reward has not arrived yet stays in the cache
and is written into the buffer at the next update. Time steps whose reward only arrives after the last update of an episode are not used for training.



.. _replay-buffer:

The simple replay buffer
------------------------

The replay buffer is currently implemented as a simple circular buffer, where the oldest experiences are discarded when the buffer is full. This ensures that the agent is always learning from the most recent experiences.
Yet, the buffer is quite large to store all observations also from multiple agents. It is initialised with zeros and then gradually filled with the time steps the learning role hands over at every update.
The replay buffer is created once before the first episode and handed from episode to episode, so the agents also learn from the experiences of earlier episodes.

After a certain round of training runs which is defined in the config file the RL strategy is updated by calling the update function of the respective algorithms which calls the sample function of the replay buffer.
The sample function returns a batch of experiences which is then used to update the RL strategy.
For more information on the learning capabilities of ASSUME, see :doc:`learning`.

Instead of immediately using each new experience for training, the experiences are stored in the buffer. During the training process,
a batch of experiences is randomly sampled from the buffer. This random sampling breaks the temporal correlation in the data, contributing to a more stable learning process.

The buffer improves sample efficiency by allowing the agent to reuse and learn from past experiences multiple times.
This reduces the reliance on new experiences and makes better use of the available data. It also helps mitigate the effects of non-stationarity in the environment,
as the agent is exposed to a diverse set of experiences.


.. _rollout-buffer:

The rollout buffer
------------------

A rollout buffer is a specialized type of experience storage designed for on-policy reinforcement learning algorithms like PPO (Proximal Policy Optimization).
Unlike replay buffers that store and reuse experiences from multiple past policies, rollout buffers only store experiences collected by the current policy.

The key characteristics of a rollout buffer are:

* **On-policy storage**: Only stores trajectories from the current policy version
* **Single-use data**: Experiences are used once for training, then discarded
* **Temporal structure**: Maintains the sequential order of experiences for advantage computation
* **Additional metadata**: Stores policy-specific information like old log probabilities and value estimates

This design makes rollout buffers particularly suitable for policy gradient methods that require fresh, on-policy data for stable learning.

The rollout buffer for MAPPO stores one ``train_freq`` window of experiences, i.e. the time steps between two updates.
It does not overwrite old transitions and grows if a window holds more time steps than expected.

The buffer stores the following information for each timestep:

* **Observations**: The state observed by each agent
* **Actions**: The actions taken by each agent
* **Latent actions**: The actions before they are squashed into the action space, needed to evaluate their log probability under the updated policy
* **Rewards**: The rewards received by each agent
* **Old log probabilities**: The log probability of the action under the policy that collected it
* **Old values**: The value estimate of the centralized critic for the joint observation of that time step

At every update (determined by the ``train_freq`` parameter in the config), the buffer computes:

* **Returns**: Discounted sum of future rewards for each timestep
* **Advantages**: GAE-based advantage estimates that guide policy improvement

During an update, ``batch_size`` determines the size of the mini-batches processed over multiple training epochs (specified by ``n_epochs``).
After the update, the buffer is cleared, and the cycle begins again with the updated policy.
This ensures that PPO always learns from fresh, on-policy experiences, which is critical for the algorithm's stability and performance.

For more information on how PPO uses the rollout buffer, see the PPO algorithm documentation above.
