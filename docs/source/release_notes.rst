.. SPDX-FileCopyrightText: ASSUME Developers
..
.. SPDX-License-Identifier: MIT

#############
Release Notes
#############

Upcoming Release
================
.. warning::
  The features in this section are not released yet, but will be part of the next release! To use the features already you have to install the main branch,
  e.g. ``pip install git+https://github.com/assume-framework/assume``

**New Features:**
  - **MADDPG and MAPPO** (`#721 <https://github.com/assume-framework/assume/pull/721>`_): Besides MATD3, the learning config now accepts ``algorithm: maddpg`` (Multi-Agent DDPG, off-policy with a single critic and without policy delay) and ``algorithm: mappo`` (Multi-Agent PPO, on-policy with a rollout buffer and a centralized value function). The learning examples ``example_02a`` to ``example_02e`` have the study cases ``base_maddpg`` and ``base_mappo``. The new setting ``seed`` in the learning config seeds the sampling of the MAPPO rollout and is copied from the seed of the study case if it is not given.
  - **Algorithm settings under** ``algorithm`` (`#721 <https://github.com/assume-framework/assume/pull/721>`_): Settings that only some algorithms use, e.g. ``gradient_steps`` or ``clip_ratio``, are now set in an ``algorithm`` block together with the ``name`` of the algorithm. Settings that the chosen algorithm does not use raise an error. In the code, ``learning_config.algorithm`` holds the name and ``learning_config.algorithm_config`` the settings (``MATD3Config``, ``MADDPGConfig`` or ``MAPPOConfig``). See :doc:`learning_algorithm` for the settings of each algorithm.

**Improvements:**
  - **Deprecation of algorithm settings directly in the learning config** (`#721 <https://github.com/assume-framework/assume/pull/721>`_): Configs up to version 0.7.1 with the algorithm settings directly under ``learning_config`` still run, but raise a ``FutureWarning`` that shows the ``algorithm`` block to use instead. Code that reads or sets these settings on ``learning_config`` is forwarded to ``learning_config.algorithm_config``, also with a ``FutureWarning``.
  - **Breaking:** ``get_actions`` **returns three values** (`#721 <https://github.com/assume-framework/assume/pull/721>`_): ``get_actions`` of the learning strategies now returns ``actions, noise, extra_data``. ``extra_data`` holds the data the algorithm needs per action in addition, for MAPPO the log probability, the action before squashing and the policy version, and is ``None`` for MATD3 and MADDPG. Custom learning strategies have to unpack three values and pass ``extra_data`` on with ``learning_role.add_actions_to_cache(unit_id, start, actions, noise, extra_data)``, otherwise MAPPO cannot train them.
  - **Breaking: actor networks per algorithm** (`#721 <https://github.com/assume-framework/assume/pull/721>`_): Each algorithm declares the actor networks it supports in ``actor_architectures``, as MAPPO needs stochastic actors and MATD3 and MADDPG deterministic ones. ``actor_architecture_aliases`` was removed from ``assume.reinforcement_learning.algorithms``, use ``get_algorithm_class(name).get_actor_class(actor_architecture)`` from ``assume.reinforcement_learning.learning_role`` instead. The algorithms are registered by name in ``rl_algorithms``.

0.7.1 - (7th December 2026)
============================

**New Features:**
  - **Planned schedule per technology for DSM units** (`#947 <https://github.com/assume-framework/assume/pull/947>`_): The output agent writes a new table ``dsm_schedule`` (``dsm_schedule.csv`` for CSV exports) with the planned baseline and flexible operating schedule of every technology of each demand-side unit, e.g. the electrolyser, DRI plant and EAF of a steel plant, plus the unit-level series (total power input, variable cost, load shift, solve-time electricity price). Each variable is classified by energy/material carrier, direction and unit of measure. A second table ``dsm_component_meta`` holds the static technical specification of each technology.

**Improvements:**
  - **Shared array-based merit-order kernel** (`#952 <https://github.com/assume-framework/assume/pull/952>`_): The merit-order matching of ``PayAsClearRole`` and ``PayAsBidRole`` was moved into the standalone function ``clear_merit_order`` in ``assume.markets.clearing_algorithms.simple``, which works on numpy arrays of bid prices and volumes and returns the clearing price and the accepted volumes. Both roles only do the orderbook bookkeeping and pricing around it. The naive price forecast uses the same kernel, so forecast and market clearing follow the same rules. Both the market clearing and the naive price forecast are considerably faster and need less memory.
  - **Single naive price forecast** (`#952 <https://github.com/assume-framework/assume/pull/952>`_): ``price_naive_forecast`` (``calculate_naive_price``) no longer distinguishes between elastic and inelastic demand. ``calculate_naive_price_elastic`` and ``calculate_naive_price_inelastic`` were removed. All units bid their own prices: power plants offer at marginal cost, each inelastic demand bids its own price (instead of the highest price of all demand units), elastic demands bid their bidding strategy's bids, and exchanges offer imports at ``price_import`` and bid exports at ``price_export`` (instead of being netted with the demand). For ``pay_as_bid`` markets the forecast is the volume-weighted average price of the accepted supply, otherwise the clearing price. All other market mechanisms (e.g. ``complex_clearing``, ``nodal_clearing``) are forecasted with the same merit order, so block orders, linked orders and grid constraints are not considered, which is logged as info.
  - **Price without trade** (`#952 <https://github.com/assume-framework/assume/pull/952>`_): If nothing is traded, ``PayAsClearRole``, ``PayAsBidRole`` and the naive price forecast now use the price of the next MWh instead of 0: the cheapest supply bid if all supply is more expensive than the demand or if there is no demand, and the highest demand bid if there is no supply at all (scarcity). This matches ``complex_clearing``. The market results (``price``, ``min_price``, ``max_price``) and the ``accepted_price`` of the rejected orders change in these hours, so the rewards and observations of learning strategies can change in setups where no trade happens (not in the provided learning examples).
  - **Faster** ``FastSeries`` **and** ``FastIndex`` (`#958 <https://github.com/assume-framework/assume/pull/958>`_): Date lookups and datetime slices are cached on the index, and single datetimes are checked first in ``[]``, ``.loc`` and ``.at``, which makes these accesses about 5x faster. A two-week run of ``example_03`` takes about a quarter less time.
  - **Breaking:** ``FastSeries[]`` **slices only take datetimes** (`#958 <https://github.com/assume-framework/assume/pull/958>`_): Integer slices like ``s[2:4]`` now raise a ``TypeError``, use ``s.iloc[2:4]`` for positional slicing instead. ``.loc`` and ``.at`` now return the series itself and ``.iat`` returns ``.iloc``, so ``FastSeriesLocIndexer``, ``FastSeriesAtIndexer`` and ``FastSeriesIatIndexer`` are no longer exported from ``assume.common.fast_pandas``.
  - **Faster cost calculation** (`#955 <https://github.com/assume-framework/assume/pull/955>`_): ``calculate_costs`` reads and writes the dispatched interval at once instead of per time step. This speeds up simulations where each dispatch covers several time steps, e.g. by about 4 % for example_01f with daily clearing.

**Documentation:**
  - **Conventions page** (`#956 <https://github.com/assume-framework/assume/pull/956>`_): New page that collects the conventions used in ASSUME, i.e. that naive datetimes are UTC (and which helpers to use instead of ``datetime.timestamp()``, ``datetime.fromtimestamp()`` and ``rrule``), that timestamps label the start of a time step, the definition of the state of charge and the sign conventions of trades, storages, redispatch and ramps.
  - **Combining learning strategies** (`#900 <https://github.com/assume-framework/assume/issues/900>`_, `#901 <https://github.com/assume-framework/assume/issues/901>`_): Documented that all learning strategies of a simulation need the same foresight, action and observation dimensions, listed the dimensions of the built-in learning strategies, and documented that all learning units are assigned to ``Operator-RL``, so ``portfolio_learning`` cannot be combined with unit-level learning strategies yet.
  - **Learning config** (`#972 <https://github.com/assume-framework/assume/issues/972>`_): Fixed the documented default of ``replay_buffer_size`` (50000), explained the difference between ``exploration_noise_std`` and ``noise_sigma``, and added typical ranges for ``learning_rate``, ``gamma`` and ``tau``.
  - **Runtime and memory of learning** (`#886 <https://github.com/assume-framework/assume/issues/886>`_): Added rough runtime and memory figures for trainings with different numbers of learning agents on CPU and GPU.
  - **ENTSO-E loader allows bidding zone keys** (`#961 <https://github.com/assume-framework/assume/pull/961>`_): ``load_entsoe`` takes ``areas`` instead of ``countries``, so scenarios can be loaded per country or per bidding zone (e.g. ``DE_LU``, ``DK_1``) from the ENTSO-E Transparency Platform. Bidding zones get approximate centroid locations from ``BIDDING_ZONE_LOCATIONS``. The ``EntsoeInterface`` methods ``get_country_demand`` and ``get_country_generation`` are now ``get_area_demand`` and ``get_area_generation``.

**Bug Fixes:**
  - **Compare Scenarios dashboard: bid difference panels** (`#954 <https://github.com/assume-framework/assume/pull/954>`_): "Accepted Bid Prices Difference" and "Accepted Bid Volume Difference" compared the selected simulation with itself and always showed 0. They now compare ``simulation`` with ``simulation_comp``.
  - **Consistent clearing price in** ``PayAsClearRole`` (`#952 <https://github.com/assume-framework/assume/pull/952>`_): The last accepted supply bid sets the clearing price. Only if the first demand bid that is not fully served would pay more, e.g. during supply scarcity, this demand bid sets the price. Price ties are traded, maximising the accepted volume, and are broken randomly using ``np.random`` (seeded by the simulation seed). This can slightly change clearing prices compared to previous versions.
  - **Consistent clearing in** ``PayAsBidRole`` (`#952 <https://github.com/assume-framework/assume/pull/952>`_): The accepted volumes are the same as for ``PayAsClearRole``, including the handling of price ties. Accepted supply orders receive their own price, accepted demand orders pay the prices of the supply orders they are matched with (volume-weighted average). This can slightly change the accepted volumes compared to previous versions.
  - **Naive price forecast with elastic demand** (`#952 <https://github.com/assume-framework/assume/pull/952>`_): The forecast no longer fails for markets with grid data (non-existing default node ``node0``), and exchanges are no longer ignored if all demand units are elastic.
  - **Consistent handling and to timestep conversion of ramp rates** (`#957 <https://github.com/assume-framework/assume/pull/957>`_): The documentation now clarifies that ASSUME expects ramp rates for PowerPlant, Storage and all DSM units in MW/min. The loaders (loader_pypsa.py, loader_oeds.py) convert accordingly.
  - **Positional indexing in** ``FastSeries`` (`#958 <https://github.com/assume-framework/assume/pull/958>`_): ``.iloc`` now follows numpy and pandas semantics. ``s.iloc[:0] = x`` overwrote the whole series and now changes nothing, ``s.iloc[::-1]`` and ``s[::-1]`` returned an empty array and now return the series reversed, ``s.iloc[-1]`` raised an ``IndexError`` and now returns the last value, and numpy integers such as ``np.int64(2)`` are accepted as positions. Datetime slices with a negative step, which returned wrong values, now raise a ``ValueError``.
  - **Fix nodal clearing for units with several bids per product** (`#973 <https://github.com/assume-framework/assume/pull/873>`_): The clearing pivoted the orderbook on unit and start time, so a unit sending more than one bid for the same product raised Index contains duplicate entries, cannot reshape. The market role logged clearing failed, the simulation ran on, and that clearing gave no results. Each bid now gets its own generator in the PyPSA clearing network and its own accepted volume and price.
  - **Complete dispatch outputs** (`#965 <https://github.com/assume-framework/assume/pull/965>`_): The ``unit_dispatch`` and ``market_dispatch`` outputs had duplicated, missing and outdated time steps, e.g. the steps after the last clearing, the first cashflow of each unit, or the volume of an ended order. Each time step is now written once and with its final values. In setups with several markets clearing at the same time, the dispatch output files change.


0.7.0 - (11th November 2026)
============================

**License:**
  - **ASSUME is now licensed under the MIT License** instead of the GNU Affero General Public License v3.0 (AGPL-3.0-or-later). The SPDX headers, the package metadata and the documentation have been updated accordingly. The code of conduct, which is adapted from the Contributor Covenant, is licensed under CC-BY-4.0.


**New Features:**
  - **Cement Plant DSM unit**: Added a ``CementPlant`` unit modelling a fuel-switchable kiln line, each stage independently switchable between electricity, a natural-gas/coal mix, or hydrogen. Optional components include an electrolyser supplying the burners with on-site hydrogen, an electric-heater thermal storage (E-TES) that buffers calciner heat, and a raw material mill / cement mill. Either mill can also run standalone with no kiln line at all, in which case the declared demand targets that mill's own ground tonnage directly. Supports both full-horizon and rolling-horizon optimisation, and all of the existing ``DSMFlex`` flexibility measures. See the Demand Side Agent documentation for details.
  - **New demand-side technology components in** ``dst_components.py``: Added ``ThermalProcessStage``, a shared base class for fuel-switchable thermal stages, with ``Preheater``, ``Calciner``, and ``Kiln`` subclasses used by the new cement plant. ``Calciner`` tracks process (calcination) CO2 emissions separately from energy emissions; ``Preheater`` accepts recovered waste heat from the kiln. Also added ``GrindingMill``, a generic electric grinding component used for both raw material milling and cement grinding, and a new ``short-term_with_generator`` mode for ``ThermalStorage`` where an electric heater charges the storage from grid power.
  - **Electric vehicle model for buildings**: Added an updated ``ElectricVehicle`` DSM component with explicit mobility-related energy use, availability-dependent operation, external range input, bidirectional or unidirectional power flow, and binary non-simultaneity for charging and discharging.
  - **Charging station model for buildings**: Added a dedicated ``ChargingStation`` DSM component with optional availability profiles, ramp constraints, and support for unidirectional or bidirectional operation.
  - **Integrated EV and charging-station building topology**: Buildings now support two connection modes:

    - If no charging station is included, EVs connect directly to the building/grid balance.
    - If charging stations are included, charging stations connect to the building/grid and EVs connect to the charging stations through assignment variables.

  - **Building-specific flexible electricity-price support**: Added support for ``electricity_price_flex`` in ``BuildingForecaster`` for use with the ``electricity_price_signal`` flexibility measure.
  - **Generic Forecasting Interface**: This interface enables to specify different forecast algorithms for preprocess, initialization and update during runtime. They can be specified in the config.yaml or unit csv files. For more information about currently implemented algorithms and how to specify them please read the documentation on Unit forecasts.
  - **Directional transfer capacities in complex clearing**: ``complex_clearing`` can now use asymmetric line limits from ``s_nom_forward`` and ``s_nom_reverse`` instead of assuming the same transfer capacity in both directions. ``s_max_pu`` (defaulting to 1) is still applied to scale the directional limits.
  - **Operator-level forecaster**: Unit operators can now own a ``UnitsOperatorForecaster`` providing their own market price and residual load forecasts (accessible via ``units_operator.forecaster``), instead of reading them from a managed unit. Forecast algorithms can be set per operator via ``forecast_*`` columns in ``unit_operators.csv``, and the portfolio learning strategy now reads its price/residual-load observations from this operator forecaster.
  - **Market timing visualization**: Added ``assume.common.market_timing`` to show when markets open, when bids can be submitted, when they are cleared and which periods they deliver, as a mermaid gantt diagram (``market_timing_to_mermaid``) or rendered in the terminal (``render_market_timing``). The timing is also checked for common mistakes: a market cleared after its delivery starts, a market opening at the same time another market is cleared for an overlapping delivery period (so those results are not available to its bidders yet) and overlapping openings of the same market. See ``examples/market_timing.py`` for an example. Adds the dependency ``termaid``.
  - **Market timing CLI and validation**: The new command ``assume-market <config.yaml> --case-study <case>`` shows the market timing of a study case and its timing issues before running a simulation. The same checks are part of the setup validation of the ``World``: a market cleared after its delivery starts raises a ``ValueError``, the other timing issues raise warnings. The ``dam_with_complex_clearing`` cases of example_01a and example_01i were cleared after their delivery started and now use an ``opening_duration`` of 1h.
  - **Time-varying exchange prices**: Exchange units can now use import and export price timeseries, given as ``<unit_id>_price_import`` and ``<unit_id>_price_export`` columns in ``exchanges_df.csv``. They are passed through the ``ExchangeForecaster`` and override the scalar ``price_import``/``price_export`` from ``exchange_units.csv``. If no timeseries is given, the scalar prices are used as before and a warning is logged.
  - **ENTSO-E loader**: Allows to initialize a country-level scenario from the ENTSO-E Transparency Platform.

**Improvements:**
  - **Rolling-horizon optimisation for DSM units**: Rolling-horizon operation is available for ``Building``, ``SteelPlant``, ``CementPlant``, ``HydrogenPlant``, and ``SteamPlant``. Hydrogen and steam plants use per-timestep hydrogen and thermal-demand forecasts; Steam-plant thermal-demand and boiler fuel-price profiles are aligned to each optimisation window. See :doc:`demand_side_agent` for configuration and demand-profile details.
  - **Extend building units to support multiple sub-assets**: Building units can now include multiple components of the same technology type using prefix-based component handling. This enables configurations with multiple electric vehicles and multiple charging stations within the same building unit.
  - **Improve building forecast handling**: The building forecasting workflow has been extended to support aggregate building profiles as well as component-specific profiles such as EV availability, EV range, charging-station availability, and flexible electricity-price signals.
  - **Clarify building forecast naming conventions**: Aggregate building forecast columns now use explicit names such as ``<building_id>_load_profile`` instead of ambiguous bare building identifiers.
  - **Extend DSM component initialization**: DSM component initialization now supports prefixed component names such as ``electric_vehicle_1`` and ``charging_station_2`` and forwards EV-specific external range data during model construction.
  - **Expand building test coverage**: Building tests were extended to cover both core building assets and the new EV and charging-station integration logic, including direct-grid fallback when no charging station is present.
  - **In complex clearing, the solver instance is now created once during initialization of the clearing role and reused for each market clearing**. This improves performance for e.g. year-long simulations.
  - **Added a check for available solvers in redispatch & nodal_clearing**, similar to the check in complex clearing.
  - **Consistently distinguish 'solver' and 'solver_name'**: Users should now use 'solver_name' to specify the solver in the market configs param_dict, as 'solver' now refers to the actual solver instance.
  - **Added tests for network related functionalities**: grid_utils.py and redispatch.py
  - **Extended ``min_max_scale`` to support arbitrary output ranges**: Added optional ``out_min`` and ``out_max`` parameters, enabling both forward scaling and inverse rescaling with a single function instead of two separate ones.
  - **Add test for portfolio learning strategy and ``min_max_scale`` function**: Added a test for the portfolio learning strategy and ``min_max_rescale`` function to ensure its functionality and stability.
  - **Readme naming of examples/tutorials**: Slight changing of tutorial and example in the read me to make difference clearer and more consistent with the naming of the notebooks and to align with readthedocs.
  - **Align redispatch mechanism to latest PyPSA version release**: Updated the redispatch formulation to model cleared EOM generator dispatch for ``network.lpf()`` via ``generators_t.p_set`` and consistent generator bounds ``p_min_pu/p_max_pu``, replacing the previous load-based workaround.
  - **Grafana dashboard improvements**: Added button to automatically update the time range filter to the full simulation horizon.
  - **Replace GPL-licensed ``pyyaml-include`` dependency**: AMIRIS scenario loading no longer depends on the GPLv3-licensed ``pyyaml-include`` package, which was incompatible with distributing ASSUME under a permissive license. The subset of ``!include`` YAML-tag behavior AMIRIS scenario files rely on is now implemented in-house in ``assume.scenario.yaml_include``.
  - **Improve the DSM and redispatch tutorial**: Tutorial 10 now uses time varying wind and solar availability. The flexible DSM case submits its flexible profile to the day-ahead market, making the comparison with the baseline visible. The redispatch example includes the steel plant's cleared demand as a fixed network load, demonstrates northern wind curtailment and southern upward generation, shows the adjustments by plant, and exports dispatch through the last delivery hour.
  - **OEDS loader uses the open-mastr schema**: The OEDS infrastructure queries were migrated to the open-mastr MaStR export. ``area=None`` selects all units without a postcode filter, and missing coordinates fall back to the postcode centroid.
  - **More realistic PV and wind series from MaStR**: PV is modelled from the installed DC capacity (``Bruttoleistung``) with inverter losses (0.9) and module aging (0.5 %/year), and each unit is clipped at its feed-in limit and its AC capacity (``Nettonennleistung``). Tilt classes map to their midpoints, and east-west systems are split into an east- and a west-facing row. Units only produce between their commissioning and decommissioning date, so a fleet growing during the simulated year is no longer applied to the whole year. Simulated PV energy changes by about -15 % (2023, Aachen region), wind by about -4 %.
  - **Remove unused OUNoise**: The ``OUNoise`` class in ``learning_utils.py`` was not used anywhere and could not be instantiated, as ``__init__`` referenced the undefined attribute ``initial_noise``. It was removed instead of fixed. ``NormalActionNoise`` is the action noise used by the framework.
  - **Shared fuel prices in the CSV loader**: ``loader_csv`` now converts ``fuel_prices_df`` once and passes the same ``FastSeries`` objects to all forecasters that take fuel prices, instead of every forecaster holding its own copy of all fuel price columns. This greatly reduces memory use for scenarios with many units or long time horizons (e.g. ~11 GB to ~3 GB of arrays for ~1,200 power plants over 8 years). As the series are shared, they must not be modified in place.
  - **Early stopping is disabled by default**: ``early_stopping_steps`` no longer falls back to ``training_episodes / validation_episodes_interval + 1`` when it is ``None``. Previously, early stopping was therefore always active unless a value was set. Now ``None`` disables it, and ``early_stopping_threshold`` only has an effect if ``early_stopping_steps`` is set. Configs that relied on the implicit default must set ``early_stopping_steps`` explicitly to keep the previous behavior. ``Learning.compare_and_save_policies`` was also refactored for readability, with the early stopping check moved to ``Learning._early_stopping_triggered``.
  - **Demand may set the market clearing price**: In the pay-as-clear mechanism of ``SimpleClearing``, demand can now set the market clearing price, if the supply is scarce. Otherwise, the price in ``SimpleClearing`` remains to be set to the highest accepted supply bid.
  - **Stricter date access in** ``FastIndex`` **and** ``FastSeries``: Date access now behaves like label-based indexing in pandas.
    - Single-date and list access (reading and writing) raises ``KeyError`` for dates outside the index range or between two index steps. Previously, single dates between two steps used a neighbouring step, and list access raised ``ValueError``. ``date in index`` returns ``False`` for dates between two steps.
    - Datetime slices include both ends, move bounds between two steps inward to the next step on the grid, and are clipped to the index range.
    - Frequencies without a fixed length, such as ``"MS"`` or ``"W"``, raise ``ValueError``. Use fixed frequencies such as ``"15min"``, ``"h"`` or ``"D"``.
    - Creating a ``FastSeries`` with values whose length does not match the index raises ``ValueError``.
  - **Removed unused TensorFastSeries class** which has become deprecated after a learning refactoring (#648).
  - **Export start-up costs in the unit dispatch** (#695): The new ``starting_costs`` column holds the start-up costs of the executed dispatch. ``total_costs`` is now the sum of generation and start-up costs for all units and is no longer written by the strategies. Storages book no start-up costs yet and warn if start costs are configured. The Grafana dashboard shows the start-up costs and calculates the profit from ``total_costs``.
  - **Improved ramping of Storage**: The new ``simultaneous_charge_discharge_ramping`` flag (default ``False``) sets whether a storage can ramp down one direction and ramp up the other within one time step. Without it, a direction change is limited to the mean of both ramps. See :doc:`storages`.

**Bug Fixes:**
  - **Fix critic loading skipping only the inner key loop**: In ``TD3.load_critic_params`` the ``continue`` for a checkpoint with missing keys only skipped the inner key loop, so the incomplete critic was still loaded and failed with a ``KeyError``. The agent is now skipped as a whole, with one warning listing all missing keys.
  - **Fix compare_and_save_policies only processing the first metric**: A ``return`` inside the metric loop ended the evaluation after the first metric. All metrics are now recorded and best-tracked, while saving policies and early stopping remain tied to the default (first) metric. The method now also returns ``False`` instead of ``None`` when no metrics are passed.
  - **Fix replay buffer insertion**: Prevent premature wraparound and correctly split batches crossing the buffer capacity, avoiding unwritten entries being sampled and insertion errors.
  - **Fix ramp constraint at the first time step**: For every ramp-limited DSM component, the first time step was incorrectly capped by ``min(ramp_up, ramp_down)`` instead of just ``ramp_up``, since the ramp-down constraint also applied an absolute cap on the first step even though there is no previous value to decrease from. This could artificially choke off a legitimately high first-step value whenever ``ramp_down`` was tighter than ``ramp_up``. Fixed across all affected components (``GenericStorage``, ``ChargingStation``, ``Boiler``, and the shared ``add_ramping_constraints`` helper used by most other DSM components).
  - **Fix storage ramp constraints** (#898): The check whether a storage can ramp back to 0 before changing direction never took effect, so a direction change could use both ramps in full. ``calculate_ramp_charge/discharge`` now also apply the SoC limit net of ``current_power``. And a ``requested_power_*`` with the wrong sign raises a ``ValidationError``.
  - **Fix SoC estimate in the storage specific revenue**: ``get_specific_revenue`` of ``StorageCapacityHeuristicBalancingPosStrategy`` subtracted the power in MW from the SoC fraction. It now subtracts the energy relative to the capacity, which changes its capacity bid prices.
  - **Fix rolling-horizon min-demand strategy for non-steel-plant units**: The rolling-horizon function's per-timestep demand-strategy detection hard-coded the steel plant's own ``steel_demand_per_timestep`` attribute name, so any other DSM unit using the ``min_demand`` strategy in rolling-horizon mode silently read the wrong (already window-sliced) series. Generalized to use each unit's own demand attribute.
  - **Fix building flexibility initialization under electricity price signals**: Fixed building flexibility initialization so that the ``electricity_price_signal`` flexibility measure works with building-specific flexible electricity-price inputs.
  - **Fix model switching for flexibility modes**: Fixed the optimization mode switching logic in ``DSMFlex.switch_to_opt()`` so that it no longer assumes the presence of flexibility constraints that are not created for all flexibility measures.
  - **Fix variable-cost evaluation under flexible electricity-price signals**: Fixed variable-cost calculation when flexible electricity-price signals are activated by rebuilding the relevant cost linkage after replacing the active price parameter.
  - **Fix malformed example input handling during testing**: Corrected issues caused by malformed or incomplete example forecast and fuel-price input files used for testing and validation.
  - **Dependencies**: pin xarray and setuptools dependencies until upstream fixes are available
  - **Fix bug in forecasts**, that occurred when using complex clearing
  - **Fix infeasible power output in PowerPlant**: ``calculate_min_max_power`` now correctly accounts for base load, positive/negative capacity reserves, and heat demand when computing additional power. If reduced availability makes the unit infeasible to run, both min and max power are set to 0. A warning is issued if previous dispatch exceeded available power.
  - **Fix upward redispatch potential**, so that availabilities are now correctly considered instead of the nominal power output of the unit
  - **Fix errors in portfolio learning strategies**: The ``min_max_rescale`` function was missing from ``utils.py``, causing an ``ImportError`` in ``portfolio_learning_strategies.py``. Resolved by extending ``min_max_scale`` to cover the rescaling use case. And fix minor construction bug for observation space.
  - **Skip torch seeding when torch is installed but not used**: Irrelevant seeding was performed and a warning was thrown about deterministic PyTorch behavior, even though simulation does not use RL. This is fixed by only setting the PyTorch seeds when learning is active.
  - **Fix bug in redispatch mechanism**: Fixed the bug in redispatch evaluation due to PyPSA's version upgrade. In ``PyPSA >= 0.35.2`` (released in February 2025) the sign of load was not taken into account correctly & since the fixed EOM dispatch was modelled as a load with positive sign which was resulting in incorrect redispatch amounts.
  - **Fix bug in flexable balancing market strategies**: Flexables balancing market strategies queried ``get_specific_revenue`` with forecasted market prices from their own markets instead of from the "EOM" market.
  - **Fix loss of the last ``train_freq`` window during learning**: Tasks scheduled at exactly the simulation end were started by the run loop but never awaited, because tasks registered with ``src="no_wait"`` are excluded from mango's termination detection. The run loop now drains all remaining tasks before shutting the container down.
  - **Fix nodal clearing for units without a bid**: Generators, loads and storage units present in the grid data but without a bid in a snapshot kept the default availability they were added to the network with, and a unit bidding in only some snapshots passed NaN availability to the optimization. Such units now have zero availability in the snapshots without a bid.
  - **Fix OEDS queries after the open-mastr migration**: Postcodes with a leading zero (eastern Germany) were excluded, PV units without EEG payments were dropped, appended date filters produced invalid SQL, tracked PV units got a tilt of 180°, the battery of east-west PV+battery units was counted twice, and planned units were counted as built capacity.
  - **Fix non-deterministic results with equal-price bids**: The orderbook order no longer depends on ``PYTHONHASHSEED`` or on process timing in ``--parallel`` mode, so ties between equal-price bids are resolved reproducibly. (#861)
  - **Fix bugs in** ``FastIndex`` **and** ``FastSeries``: Dates before the index start wrapped around to the end of the series, which broke the start-up cost in ``EnergyLearningStrategy.calculate_reward``. ``s[2:4] = 7`` overwrote the whole series, ``fillna(x)`` always filled 0 and modified the original series, ``"MS"`` was read as milliseconds, and arithmetic rejected numpy scalars.
  - **Fix redispatch validation for openings at the dispatch clearing**: A redispatch market opening at the same time the first dispatch market is cleared passed the setup validation, although agents bid directly on opening and the dispatch results are not available yet. Such setups now raise a ``ValueError``.
  - **Fix storage SoC limit ignoring committed power**: ``calculate_min_max_charge/discharge`` of ``Storage`` applied the SoC limit to the additional power only, so a storage could offer more than its SoC backs on top of power already sold or capacity reserved on other markets. The SoC limit now covers both.
  - **Fix storage min discharge dropped if equal to the max**: ``calculate_min_max_discharge`` of ``Storage`` set the min discharge to 0 if it equalled the max discharge, e.g. if the reserves leave exactly one feasible power. A storage could then discharge below the power needed for its negative reserve. A min equal to the max is now kept, as it already was for charging.
  - **Fix stale storage SoC after time steps without orders** (#562, #884): Time steps without orders - e.g. after ``remove_empty_bids`` - no longer keep the initial SoC. Storages propagate their SoC on demand from what they can actually run at, so read it through ``get_soc``. ``outputs['energy']`` keeps the committed plan until delivery.
  - **Fix recurrent tasks shifted by the local timezone**: Since ``mango-agents`` 2.3.0, recurrence rules with naive datetimes are interpreted in the local time of the machine, while ASSUME treats naive datetimes as UTC. On machines not running in UTC, the periodic output storage, the learning buffer updates and the contract executions therefore ran shifted by the UTC offset, e.g. the last hour of each learning episode never reached the replay buffer. These rules are now created UTC-aware with the new ``utc_rrule`` helper and ``mango-agents >=2.3.0`` is required.
  - **Fix swapped storage efficiencies in the unit export**: ``efficiency_charge`` and ``efficiency_discharge`` were written to ``storage_meta`` under each other's names.
  - **Fix action noise decay at the start of each episode**: Learning strategies are recreated every episode with the initial ``noise_dt``, which was only decayed at the first policy update. The first ``train_freq`` window of every episode therefore used the full noise. The decayed noise is now set when the episode is loaded.
  - **Fix generation costs of demand units**: ``energy_generation_costs`` of demand units held the bid price times the volume, which is some kind of willingness to pay instead of generation costs. It is now 0, their procurement is already part of the cashflow.
  - **Fix inconsistent power plant behavior at the start of the simulation**: Established a consistent default: first dispatch of a power plant is always treated as a genuine cold start accounting for starting costs and ramping.
  - **Unify storage initial SoC default**: ``Storage.initial_soc`` defaults to ``0.5`` instead of ``0.0``, matching the existing fallback used when ``None`` is passed explicitly (e.g. by the ENTSO-E loader). The CSV scenario loader is unaffected, since it fills an empty ``initial_soc`` column with ``0.0`` before it reaches the unit.
  - **Fix start-up cost tiers and time units of power plants** (#695): The operation time only looked back as far as the longest minimum time, so a longer downtime was charged as a hot or warm start instead of a cold start. It now looks back one step beyond the warm start threshold. ``min_operating_time`` and ``min_down_time`` are now converted from hours to time steps like the start thresholds, so they also hold below hourly resolution. Fractions of an hour are allowed: minimum times are rounded up and downtime thresholds down to whole time steps.

0.6.0 - (18th March 2026)
=========================

**Improvements:**
- **Deterministic behavior with seed setting**: Simulations are now deterministic by default for improved reproducibility. This can be controlled via a seed setting in `config.yaml` files, therefore it only applies for scenarios loaded via `load_scenario_folder`. Note that complete determinism is not guaranteed for all hardware and software configurations, especially with PyTorch-based learning strategies. It may also decrease performance of reinforcement learning due to disabled non-deterministic optimizations.

  - ``seed`` not set in top-level of config: Sets the seed to a fixed default value (42) for deterministic behavior.
  - ``seed: <int>``: Sets the seed for all random number generators to provided <int>.
  - ``seed: null``: Disables seed setting, allowing for non-deterministic behavior as before. May improve performance of reinforcement learning.

- **Delete environment.yaml**: The environment.yaml file has been removed from the repository to simplify maintenance and was completely redundant with the `pyproject.toml`. Users can as before create their own environment using the provided pip installation instructions, which allows for more flexibility and easier updates.
- **Add validation for simulation setup**: Added checks to validate the simulation setup for common issues, such as missing bidding strategies or inconsistent market configurations. Warnings are issued to inform users of potential problems that could affect simulation results.
- **Added reward calculation for unit operators**: Unit operators have now the opportunity to calculate rewards based on the returned orderbooks for their own purposes. This enables learning strategies on unit operator level / portfolio learning strategies.
- **Structured Validation Error**: Introduces the new ValidationError to represent a failing validation. Since it derives from the base ValidationError, all existing error handling remains compatible, but users can now also catch this specific error type to handle validation errors separately if desired.
- **Add support for Pandas 3**
- **Add support for Python 3.14**

**Bug Fixes:**
  - **Fix buffer and update order**: Fixed the order of buffer writing and policy updating in the learning role to ensure that both have the exact same order, which is necessary so that during updates the correct data is used. This bug will have compromised learning with very heterogeneous units after the last release.
  - **Fix data loss in RL learning role**: Fixed data loss in RL learning role by implementing atomic swap with carry-over for incomplete timesteps in cache
  - **Update notebooks to always install latest repo version from Google Colab**: This ensures that the latest version is always used

0.5.6 - (23th December 2025)
============================

**Bug Fixes:**

- **Changed action clamping**: The action clamping was changed to extreme values defined by dicts. Instead of using the min and max of a forward pass in the NN, the clamping is now based on the activation function of the actor network. Previously, the output range was incorrectly assumed based only on the input, which failed when weights were negative due to Xavier initialization.
- **Adjusted reward scaling**: Reward scaling now considers current available power instead of the unit's max_power, reducing reward distortion when availability limits capacity. Available power is now derived from offered_order_volume instead of unit.calculate_min_max_power. Because dispatch is set before reward calculation, the previous method left available power at 0 whenever the unit was dispatched.
- **Update pytest dependency**: Tests now run with Pytest 9
- **Add new docs feature**: dependencies to build docs can now be installed with `pip install -e .[docs]`
- **Fix tests on Windows**: One test was always failing on Windows, which is fixed so that all tests succeed on all archs

**Improvements:**

- **Application of new naming convention for bidding strategies**: [unit]_[market]_[method]_[comment] for bidding strategy keys (in snake_case) and [Unit][Market][Method][Comment]Strategy for bidding strategy classes (in PascalCase for classes)
- **Changed SoC Definition**: The state of charge (SoC) for storage units is now defined to take values between 0 and 1, instead of absolute energy content (MWh). This change ensures consistency with other models and standard definition. The absolute energy content can still be calculated by multiplying SoC with the unit's capacity. The previous 'max_soc' is renamed to 'capacity'. 'max_soc' and 'min_soc' can still be used to model allowed SoC ranges, but are now defined between 0 and 1 as well.
- **Restructured learning_role tasks**: Major learning changes that make learning application more generalizable across the framework.
  - **Simplified learning data flow:** Removed the special ``learning_unit_operator`` that previously aggregated unit data and forwarded it to the learning role. Eliminates the single-sender dependency and avoids double bookkeeping across units and operators.
  - **Direct write access:** All learning-capable entities (units, unit operators, market agents) now write learning data directly to the learning role.
  - **Centralized logic:** Learning-related functionality is now almost always contained within the learning role, improving maintainability.
  - **Automatic calculation of obs_dim:** The observation dimension is now automatically calculated based on the definition of the foresight, num_timeseries_obs_dim and unique_obs_dim in the learning configuration. This avoids inconsistencies between the defined observation space and the actual observation dimension used in the actor network. However, if assumes the rational that 'self.obs_dim = num_timeseries_obs_dim * foresight + unique_obs_dim', if this is not the case the calculation of obs_dim needs to be adjusted in the learning strategy.
  - **Note:** Distributed learning across multiple machines is no longer supported, but this feature was not in active use.
- **Restructured learning configuration**: All learning-related configuration parameters are now contained within a single `learning_config` dictionary in the `config.yaml` file. This change simplifies configuration management and avoids ambiguous setting of defaults.

  .. note::
    ``learning_mode`` is moved from the top-level config to `learning_config`. Existing config files need to be updated accordingly.

- **Learning_role in all cases involving DRL**: The `learning_role` is now available in all simulations involving DRL, also if pre-trained strategies are loaded and no policy updates are performed. This change ensures consistent handling of learning configurations and simplifies the codebase by removing special cases.
- **Final DRL simulation with last policies**: After training, the final simulation now uses the last trained policies instead of the best policies. This change provides a more accurate representation of the learned behavior, as the last policies reflect the most recent training state. Additionally, multi-agent simulations do not always converge to the maximum reward. E.g. competing agents may underbid each other to gain market share, leading to lower overall rewards while reaching a stable state nevertheless.


**New Features:**

- **Unit Operator Portfolio Strategy**: A new bidding strategy type that enables portfolio optimization, where the default is called `UnitsOperatorEnergyNaiveDirectStrategy`. This strategy simply passes through bidding decisions of individual units within a portfolio, which was the default behavior beforehand as well. Further we added 'UnitsOperatorEnergyHeuristicCournotStrategy' which allows to model bidding behavior of a portfolio of units in a day-ahead market. The strategy calculates the optimal bid price and quantity for each unit in the portfolio, taking into account markup and the production costs of the units. This enables users to simulate and analyze the impact of strategic portfolio bidding on market outcomes and unit profitability.
- **Nodal Market Clearing Algorithm**: A new market clearing algorithm that performs electricity market clearing using an optimal power flow (OPF) approach, considering grid constraints and nodal pricing. This algorithm utilizes PyPSA to solve the OPF problem, allowing for a physics based representation of network constraints.

0.5.5 - (13th August 2025)
==========================

**New Features:**

- **Realtime simulation**: A simulation which runs in real-time instead of simulation time can be created and used for hardware-in-the-loop with real assets. Manual configuration of the agents is required for this.

**Improvements:**

- **Changed Logging for DRL metrics**: TensorBoard logging was restructured to separate metrics collected per gradient step and per simulation time step. This avoids unnecessary padding, ensures consistency, and prevents data loss across different logging frequencies.
- **Improve checking for available solvers**: Defines the list of available solvers only once
- **More notebooks in CI**: add notebook 10 to CI for functional validation of Demand-Side-Units (DSU).
- **Correctly suppress highs output for linopy**: this fixes an error when running the redispatch market clearing on Google collab
- **Add JOSS paper**
- **Pin pip-tools to fix the docker build**
- **Additional learning strategy for renewables**: Introduced a new learning strategy specifically designed for renewable energy sources. Most of the functionalities can just be inherited, we chose to add the availability of the unit into the individual observations and calculate the opportunity costs based on the available generation as well.
- **Actor Output Clamping:** The action outputs of the actor neural network + noise are now always clamped to the valid output range, which is dynamically determined based on the actor architecture and its activation function. This prevents exploration noise from pushing actions outside the achievable output space of the actor, ensuring that bids remain within the intended limits.

0.5.4 - (9th July 2025)
=======================

**New Features:**

- **ThermalStorage with Scheduling:** Introduced a `ThermalStorage` class that extends `GenericStorage` to support both short-term (freely cycling) and long-term (schedule-driven) storage operation. Long-term mode allows users to define a binary schedule to restrict charging and discharging to specific periods, enabling realistic modeling of industrial or seasonal thermal storage behavior. To use this feature, set `storage_type` to `"long-term"` and provide a `storage_schedule_profile` (0: charging allowed, 1: discharging allowed). Hydrogen fuel type included for the Boiler
- **Hydrogen_plant:** The HydrogenPlant master class has been refactored for modularity. Technologies such as the electrolyser and (optionally) the SeasonalHydrogenStorage are now connected in a flexible manner, supporting both per-timestep and cumulative hydrogen demand balancing. The plant model now robustly accommodates both storage and non-storage configurations, ensuring correct mass balances across all scenarios.
- **Steam Generation Plant:** Introduced a 'SteamGenerationPlant' class to model steam generation processes. This class supports both electric and thermal inputs, allowing for flexible operation based on available resources. The plant can be configured with various components, such as heat pumps and boilers, to optimize steam production.
- **New Demand Side Flexibility Measure** Implemented 'symmetric_flexible_block' flexibility measure for demand side units. This measure allows users to define a symmetric block of flexibility, enabling to construct a load profile based on which the block bids for CRM amrket can be formulated.
- **Positive and Negative Flexibility for DSM Units** Introduced the bidding strategies 'CapacityHeuristicBalancingPosStrategy' and 'CapacityHeuristicBalancingPosStrategy' to define positive and negative flexibility for demand side management (DSM) units. This feature allows users to participate DSM units in a Control Reserve Market (CRM).
- **Electricity price signal based Flexibility Signal for DSM**: Implemented'electricity_price_signal' flexibility measure for demand side units, Thus measure allows to shift the load based on the electricity price signal, enabling users to perform this operation based on a reference load profile.
- **Documentation**: Fullscale DSM Tutorial and adjusted learning tutorials to include new bidding strategy and one particularly for storages.
- **New Redispatch Tutorial**: Provide a new tutorial referencing ongoing dveelopment on an extra branch.

**Improvements:**

- **Initial State of Charge (SOC) Enforcement:** The initial SOC is now explicitly enforced as a model constraint for all storage units. This guarantees that simulations always start from the intended state, ensuring scientific reproducibility and correctness.
- **Enhanced Test Suite for Storage Units:** Comprehensive unit tests have been added for both `GenericStorage` and `ThermalStorage`, including short-term and long-term scheduling, efficiency losses, ramping, power limits, schedule adherence, and initial SOC.
  - Tests verify economic cycling (charging at low price, discharging at high price), round-trip efficiency, and no simultaneous charge/discharge.
- **SeasonalHydrogenStorage:** The framework of SeasonalHydrogenStorage is now consistent with the framework of Thermal storage.
- **Refactored Learning Strategies:** Much of the code for generating observations and actions was redundant across different unit types. This redundancy has been removed by introducing the function in the common base class, making it easier to extend the learning strategies in the future. As a result, new functions such as `get_individual_observations`, which are specific to each unit type, have been added.
- **Change 'energy_cost' Observation in Storage Learning:** The cost of stored energy for the learning storage is now tracked solely based on acquisition cost while charging, independent of discharging revenues. This change prevents negative cost values, ensures a consistent economic interpretation of stored energy, and improves the guiding properties of the observations of reinforcement learning according to shap value experiments. Marginal costs are now included as well. Storage marginal costs currently only consist of additional charge or discharge costs, e.g. to include fixed volumetric grid fees. Revising and comparing the mc logic to the Powerplant implementation resulted in removing the efficiency correction factor of the additional costs for consistency.
- **Component connection in hydrogen plant:** Fixed a bug regarding the connection of the components in the hydrogen plant.


**Bug Fixes:**

- **Correct Schedule Enforcement in ThermalStorage:** Fixed an error in the schedule constraint logic for long-term storage. The model now strictly enforces that charging and discharging can only occur during their respective scheduled periods.
- **Initial SOC Bug:** Fixed a bug where the initial SOC could be ignored or set to an unintended value by the solver. The initial SOC is now always fixed at model initialization.
- **Boiler Upper Bound:** Added a missing upper bound constraint to `natural_gas_in` in the `Boiler` component to ensure that the fuel input never exceeds the specified maximum power. This change prevents the solver from assigning unphysical input values and brings consistency with the handling of other fuel types.
- **Missing init:** Steam generation plant and CRM bidding strategies for dsm was missing in 'init'.

0.5.3 - (4th June 2025)
=======================

**New Features:**

- **Add single bid RL strategy:** Added a new reinforcement learning strategy that allows agents to submit bids based on one action value only that determines the price at which the full capacity is offered.
- **Bidding Strategy for Elastic Demand**: The new `EnergyHeuristicElasticStrategy` enables demand units to submit multiple bids that approximate a marginal utility curve, using
  either linear or isoelastic price elasticity models. Unlike other strategies, it does **not** rely on predefined volumes—bids are dynamically generated based on the
  unit's elasticity configuration. To use this strategy, set `bidding_strategy` to `"demand_energy_heuristic_elastic"` in the `demand_units.csv` file and specify the following
  parameters: `elasticity` (must be negative), `elasticity_model` (`"linear"` or `"isoelastic"`), `num_bids`, and `price` (which acts as `max_price`). The `elasticity_model`
  defines the shape of the demand curve, with `"linear"` producing a straight-line decrease and `"isoelastic"` generating a hyperbolic curve. `num_bids` determines how many
  bid steps are submitted, allowing control over the granularity of demand flexibility.


**Improvements:**

- **Flexible Agent Count in `continue_learning` Mode:** You can now change the number of learning agents between training runs while reusing previously trained critics.
  This enables flexible workflows like training power plants first and adding storage units later. When the core architectures match, critic weights are partially transferred when possible, ensuring smoother transitions.

**Bug Fixes:**

- **Last policy loading**: Fixed a bug where the last policy loaded after a training run was not the best policy, but rather the last policy.
- **Negative accepted volume in block bids**: Fixed a bug where accepted volume from block bids was converted to negative.
- **Grafana Dashboard adjustments**: Fixed a bug where the Grafana dashboard was wrongly summing values due to time bucketing. The dashboard now consistently displays the average per time bucket which does underestimate
  variance in the data, but a note was added to explain this.
- **Changed market price in rejected orders**: Fixed a bug where the wrong market price was written in the rejected orders, namely any auction with more than 1 product had the price of the last product written as the
  market price instead of the price of the respective hour. This was, however, only a mistake for the rejected orders.

0.5.2 - (21st March 2025)
=========================

**New Features:**

- **TensorBoard Integration:** To enable better monitoring of the learning progress and comparison between different runs, we have added the possibility to use TensorBoard for logging
  the learning progress. To use this feature, please follow the instructions in the README.
- **Building Class:** Introduced a new ``Building`` class to represent residential and tertiary buildings. This enhancement allows users to define a building type along with
  associated technology components, facilitating a more detailed investigation of energy consumption and flexibility potential. The building can also be defined as a prosumer or consumer.
  When a building is defined as prosumer, it actively participates in electricity trading, allowing the operator/resident to sell excess energy to the grid. In contrast,
  a consumer represents a traditional energy consumer focusing solely on energy consumption without trading capabilities.

**Improvements:**

- **Changed SoC Definition**: The state of charge (SoC) for storage units is now defined as the SoC at the beginning of the respective timestep, reflecting the entire available capacity before having submitted any bids.
  This change ensures that the SoC is consistently interpretable. Discharging and charging action in the respective hour are then reflected by the next SoC.
- **Multi-market participation configuration**: Respect the `eligible_obligations_lambda` set in the `MarketConfig` to only bid on markets where the UnitsOperator fulfills the requirements.
  Changes the behavior to not participate on markets when no unit has a matching bidding strategy for this market.
- **Learning Performance:** The learning performance for large multi-agent learning setups has been significantly improved by introducing several learning stabilization techniques.
  This leads to a more stable learning process and faster convergence. It also allows for running simulations with a larger number of agents that achieve comparable results to historical data.
  For example, running example_03a for the year 2019, one can achieve an RMSE of 10.22 EUR/MWh and MAE of 6.52 EUR/MWh for hourly market prices, and an RMSE of 6.8 EUR/MWh and MAE of 4.6 EUR/MWh when
  using daily average prices. This is a significant improvement compared to the previous version of the framework.

**Bug Fixes:**

- **Storage Learning Strategy:** Fixed a bug in the storage learning strategy that caused the learning process to fail or perform poorly. The bug was related to the way the storage was updating the state of charge.
  This has been fixed, and the learning process for storage units is now stable and performs well. It also improved the performance of non-learning bidding strategies for storage units. Further reduced the actions number to one which reflects discharge and charge actions.
- **Wrong train_freq Handling:** Fixed a bug where, if the simulation length was not a multiple of the train_freq, the remaining simulation steps were not used for training, causing the training to fail.
  This has been fixed, and now the train_freq is adjusted dynamically to fit the simulation length. The user is also informed about the adjusted train_freq in the logs.
- **Logging of Learning Parameters:** Fixed the way learning parameters were logged, which previously used a different simulation_id for each episode, leading to very slow performance of the learning Grafana dashboard.
  Now, the learning parameters are logged using the same simulation_id for each episode, which significantly improves the performance of the learning Grafana dashboard.
- **Learning Reward Writing:** Fixed a bug where the reward was wrongly transformed with a reshape instead of a transpose when writing the reward to the database. This caused the reward to be written in the wrong format when working with multiple units.
  The bug did affect learning process with heterogeneous agents mainly. This has been fixed, and now the reward is written in the correct format.

**Code Refactoring**

- Moved common functions to DSMFlex.
- Added tests for the ``Building`` class.
- Refactored variable names for better readability and consistency.
- Restructured the process sequence for improved efficiency.

v0.5.1 - (3rd February 2025)
===========================================
**New Features:**

- **Exchange Unit**: A new unit type for modeling **energy trading** between market participants. It supports **buying (importing) and selling (exporting) energy**, with user-defined prices.
  Check **example_01a**, **example_03**, and the files **"exchange_units.csv"** and **"exchanges_df.csv"** for usage examples.
- **Market Contracts and Support Policies**: it is now possible to simulate the auctioning of support policies, like feed-in tariff, PPA, CfD or a market premium.
  The contracts are auctioned and then have a regular contract execution, to compensate according to the contracts dynamic, based on the historic market price and unit dispatch (#542).
- **Merit Order Plot** on the default Grafana Dashboard - showing a deeper view into the bidding behavior of the market actors.
  Additionally, a graph showing the market result per generation technology has been added (#531).

**Improvements:**

- **Multi-agent DRL fix**: Addressed a critical bug affecting action sampling, ensuring correct multi-agent learning.
- **Performance boost**: Optimized training efficiency, achieving **2x overall speedup** and up to **5x on CUDA devices**.
- **Learning Observation Space Scaling:** Instead of the formerly used max scaling of the observation space, we added a min-max scaling to the observation space.
  This allows for a more robust scaling of the observation space for future analysis (#508).
- **Allow Multi-Market Bidding Strategies**: Added the possibility to define a bidding strategy for multiple markets. Now when the same bidding strategy is used for two or more markets,
  the strategy is only created once and the same instance is used for all of these markets.
- **Improve Storage Behavior**: Storages were using the current unmodified SoC instead of the final SoC of last hour, leading to always using the initial value to calculate discharge possibility.(#524)
- **OEDS Loader**: when using the OEDS as a database, the queries have been adjusted to the latest update of the MarktStammDatenRegister. Time-sensitive fuel costs for gas, coal and oil are available from the OEDS as well.
  This also includes various fixes to the behavior of the DMAS market and complex powerplant strategies (#532).

**Bug Fixes:**

- **Update PyPSA Version:** Fixes example "small_with_redispatch"; adjustments to tutorials 10 and 11 to remove DeprecationWarnings.
- **Fixes to the documentation** documentation and example notebooks were updated to be compatible with the latest changes to the framework (#530, #537, #543)
- **postgresql17** - using the docker container in the default compose.yml requires to backup or delete the existing assume-db folder. Afterwards, no permission changes should be required anymore when setting up the DB (#541)

v0.5.0 - (10th December 2024)
===========================================

**New Features:**

- **Learning Rate and Noise Scheduling**: Added the possibility to schedule the learning rate and action noise in the learning process. This feature
  enables streamlining the learning progress. Currently, only "linear" decay available by setting the `learning_rate_schedule` and
  `action_noise_schedule` in the learning config to "linear". Defaults to no decay if not provided. It decays `learning_rate`/ `noise_dt`
  linearly from starting value to 0 over given `training_episodes` which can be adjusted by the user. The schedule parameters (e.g. end value
  and end fraction) are not adjustable in the config file, but can be set in the code.
- **Hydrogen Plant:** A new demand side unit representing a hydrogen plant has been added. The hydrogen plant consists of an
  electrolyzer and a seasonal hydrogen storage unit. The electrolyzer converts electricity into hydrogen, which can be
  stored in the hydrogen storage unit and later used.
- **Seasonal Hydrogen Storage:** A new storage unit representing a seasonal hydrogen storage has been added. The seasonal hydrogen
  storage unit can store hydrogen over long periods and release it when needed. It has specific constraints to avoid charging or
  discharging during off-season or on-season time as well as a target level to be reached at the end of the season.

**Improvements:**

- **Timeseries Performance Optimization:** Switched to a custom `FastIndex` and `FastSeries` class, which is based on the pandas Series
  but utilizes NumPy arrays for internal data storage and indexing. This change significantly improves the
  performance of read and write operations, achieving an average speedup of **2x to 3x** compared to standard
  pandas Series. The `FastSeries` class retains a close resemblance to the pandas Series, including core
  functionalities like indexing, slicing, and arithmetic operations. This ensures seamless integration,
  allowing users to work with the new class without requiring significant code adaptation.
- **Outputs Role Performance Optimization:** Output role handles dict data directly and only converts to DataFrame on Database write.
- **Overall Performance Optimization:** The overall performance of the framework has been improved by a factor of 5x to 12x
  depending on the size of the simulation (number of units, markets, and time steps).

**Bugfixes:**

- **Tutorials**: General fixes of the tutorials, to align with updated functionalitites of Assume
- **Tutorial 07**: Aligned Amiris loader with changes in format in Amiris compare (https://gitlab.com/fame-framework/fame-io/-/issues/203 and https://gitlab.com/fame-framework/fame-io/-/issues/208)
- **Powerplant**: Remove duplicate `Powerplant.set_dispatch_plan()` which broke multi-market bidding
- **CSV scenario loader**: Fixed issue when one extra day was being added to the index, which lead to an error in the simulation when additional data was not available in the input data.
- **Market opening schedule**: Fixed issue where the market opening was scheduled even though the simulation was ending before the required products. Now the market opening is only scheduled
  if the total duration of the market products plus first delivery time fits before the simulation end.
- **Loader fixes**: Fixes for PyPSA, OEDS and AMIRIS loaders

**Full Changelog**: `v0.4.3...v0.5.0 <https://github.com/assume-framework/assume/compare/v0.4.2...v0.5.0>`_

v0.4.3 - (11th November 2024)
===========================================

**Improvements:**

- **Documentation**: added codespell hook to pre-commit which checks for spelling errors in documentation and code

**Bugfixes:**

- **Simulation**: Delete simulation results for same simulation prior to run (as before v0.4.2)

**Full Changelog**: `v0.4.2...v0.4.3 <https://github.com/assume-framework/assume/compare/v0.4.2...v0.4.3>`_

v0.4.2 - (5th November 2024)
===========================================

**New Features:**

- **Residential Components**: Added new residential DST components including PV, EV, Heat Pump, and Boiler, now with enhanced docstrings for better usability.
- **Modular DST Components**: DST components have been converted from functions to classes, improving modularity and reusability.
- **Generic Storage Class**: Introduced a `GenericStorage` class for storage components. Specific classes, such as EV and Hydrogen Storage, now inherit from it.
- **Storage Learning Strategy**: Added a new DRL-based learning strategy for storage units. To use it, set `storage_energy_learning` in the `bidding_EOM` column of `storage_units.csv`. Refer to the `StorageEnergyLearningStrategy` documentation for more details.
- **Mango 2.x Update**: Upgraded to mango 2.x, enabling synchronous world creation. To upgrade an existing environment, run:
  ```
  pip uninstall -y mango-agents mango-agents-assume && pip install assume-framework --upgrade
  ```
- **Distributed Simulation Enhancements**: Improved distributed simulation for TCP and MQTT, allowing containers to wait for each other during simulations.
- **Integrated Optimization with Pyomo and HIGHS Solver**: The Pyomo library and HIGHS solver are now installed by default, removing the need to install `assume-framework[optimization]` separately. The HIGHS solver is used as the default, replacing the older GLPK solver for improved optimization performance and efficiency.

**Improvements:**

- **Documentation**: Refined tutorial notebooks and added bug fixes.
- **Saving Frequency Logic**: Refactored the saving frequency in the `WriteOutput` class for improved efficiency.

**Bug Fixes:**

- **Solver Compatibility**: Addressed undefined `solver_options` when using solvers other than Gurobi or HIGHS.
- **Cashflow Calculation**: Corrected cashflow calculations for single-digit orders.
- **Simulation Execution**: Enabled simulations to synchronize and wait for each other.
- **Edge Case Handling**: Fixed edge cases in `pay_as_clear` and `pay_as_bid`.

**New Contributor:**

- @HafnerMichael made their first contribution with improvements to cashflow calculations and development of residential DST components.

**Full Changelog**: `v0.4.1...v0.4.2 <https://github.com/assume-framework/assume/compare/v0.4.1...v0.4.2>`_


v0.4.1 (8th October 2024)
===========================================

**New Features:**

- improve LSTM learning strategy (#382)
- add python 3.12 compatibility (#334)
- manual strategy for interactive market simulation (#403)

**Improvements:**

- add the ability to define the solver for the optimization-based market clearing inside the param_dict of the config file (#432)
- shallow clone in Jupyter notebooks so that cloning is faster (#433)
- fixes in storage operation bidding (#417)
- update GitHub Actions versions (#402)

**Bug Fixes:**

- add compatibility with pyyaml-include (#421)
- make complex clearing compatible to RL (#430)
- pin PyPSA to remove DeprecationWarnings for now (#431)

**Full Changelog**: `v0.4.0...v0.4.1 <https://github.com/assume-framework/assume/compare/v0.4.0...v0.4.1>`_

v0.4.0 (8th August 2024)
=========================================

**New Features:**

- **Market Coupling:** Users can now perform market clearing for different market zones with given transmission capacities. This feature
  allows for more realistic simulation of market conditions across multiple interconnected regions, enhancing the accuracy of market
  analysis and decision-making processes. A tutorial on how to use this feature is coming soon.

- **Adjust the Framework to Schedule Storing to the Learning Role:** This enhancement enables Learning agents to participate in sequential
  markets, such as day-ahead and intraday markets. The rewards are now written after the last market, ensuring that the learning process
  accurately reflects the outcomes of all market interactions. This improvement supports more sophisticated and realistic agent training scenarios.
  A tutorial on how to use this feature is coming soon.

- **Multiprocessing:** Using a command line option, it is now possible to use run each simulation agent in its own process to speed up larger simulations.
  You can read more about it in :doc:`distributed_simulation`

- **Steel Plant Demand Side Management Unit**: A new unit type has been added to the framework, enabling users to model the demand side management
  of a steel plant. This feature allows for more detailed and accurate simulations of industrial energy consumption patterns and market interactions.
  This unit can be configured with different components, such as the electric arc furnace, electrolyzer, and hot storage, to reflect the specific
  characteristics of steel production processes. The process can be optimized to minimize costs or to maximize the available flexibility, depending
  on the user's requirements. A tutorial and detailed documentation on how to use this feature are coming soon.

- **LSTM Actor Architectures:** The framework now supports long short-term memory (LSTM) networks as actor architectures for reinforcement learning.
  This feature enables users to apply more advanced neural network architectures to their learning agents, enhancing the learning process and
  enabling more accurate and efficient decision-making especially with time series data.

**Improvements:**

- Significant speed up of the framework and especially of the learning process
- Separated scenario loader function to improve speed and reduce unrequired operations
- Refactored unit operator by adding a separate unit operator for learning units
- Enhanced learning output and path handling
- Updated dashboard for better storage view
- Improved clearing with shuffling of bids, to avoid bias in clearing of units early in order book
- Introduced a mechanism to clear the market according to defined market zones while maintaining information about
  individual nodes, enabling the establishment of specific market zones within the energy market and subsequent
  nodal-based markets such as redispatch.
- Added `zones_identifier` to the configuration file and `zone_id` to the `buses.csv`, and refactored the complex market
  clearing algorithm to incorporate zone information, ensuring that bids submitted with a specific node are
  matched to the corresponding market zone.
- If any values in the availability_df.csv file are larger than 1, the framework will now warn the user
  and run a method to normalize the values to [0, 1].
- Examples have been restructured to easier orientation and understanding: example_01.. cover all feature demonstration examples,
  example_02.. cover all learning examples, example_03.. cover all full year examples
- Added the option of integrating different actor network architectures to the reinforcement learning algorithm, currently a multilayer perceptron (mlp) and long short-term memory (lstm) are implemented
- Added storing of network flows for complex clearing

**Bug Fixes:**

- Fix learning when action dimension equals one
- Fixed Tutorial 5
- Correctly calculated timezone offsets
- Improved handling of rejected bids
- Fix the error that exploration mode is used during evaluation
- Fix double dispatch writing
- Fixed complex clearing with pyomo>=6.7
- Resolved various issues with learning and policy saving
- Fixed missing market dispatch values in day-ahead markets
- Added a check for availability_df.csv file to check for any values larger than 1
- Fixed compatibility issues between new pyomo and RL due to tensor handling

**Other Changes:**

- Added closing word and final dashboard link to interoperability tutorial


**Full Changelog**: `v0.3.7...v0.4.0 <https://github.com/assume-framework/assume/compare/v0.3.7...v0.4.0>`_

v0.3.7 (21st March 2024)
=========================

**New Features:**

- Added Contract Market with feed-in policy and market premium (#248)
- Introduced basic grid visualization (#305)
- Added PyPSA loader (#311)
- Implemented interoperability tutorial (#323)

**Improvements:**

- Updated how Pyomo markets are imported (#310)
- Added ARM docker platform support (#312)
- Updated Grafana docker version to latest (#316)
- Adjusted scenario loaders (#317)
- Prepared ASSUME for proper nodal pricing integration (#304)

**Bug Fixes:**

- Fixed bugs in tutorial 6 (#324)
- Set correct compose.yml mount for docker (#320)

**Other Changes:**

- Added Code of Conduct (#313)
- Added fixed Pyomo version to avoid warnings (#325)
- Increased version to 0.3.7 for latest release (#327)


v0.3.6 (22nd February 2024)
===========================

**Improvements:**

- Updated GitHub actions (#296, #297)
- Silenced output of Gurobi by specifying a non-logging environment (#300)
- Fixed writing of market_dispatch and dispatch for other product types (#301)
- Fixed datetime warning (#302)

**Bug Fixes:**

- Fixed Tutorial 2 (#299)
- Fixed string conversion of paths (#307)

**Documentation:**

- Added a tutorial for advanced order types and documentation for complex clearing (#303)

**Other Changes:**

- Moved DMAS bidding strategies into try-except block since Pyomo is not a required dependency (#308)


v0.3.5 (14th February 2024)
===========================

**New Features:**

- Introduced the redispatch module for congestion management
- Implemented cost-based and market-based redispatch strategies
- Added support for "pay as bid" and "pay as clear" market methods in redispatch

**Improvements:**

- Changed strategy allocation to use market names instead of product types (#289)
- Implemented overall scenario loading improvements

**Bug Fixes:**

- Fixed issues with storage operations (#291)
- Removed empty bid as a method of bidding strategy (#293)
- Cleaned up hard-coded EOM references (#294)


v0.3 (6th February 2024)
=========================

**New Features:**

- Added Data Request mechanism (#247)
- Implemented block order and linked order with respective market clearing mechanism (#269)
- Added MASTR based OEDS loader
- Introduced AMIRIS Scenario loader

**Improvements:**

- Added "Open in Colab" to notebooks (#258)
- Improved data_dict usage (#274)

**Bug Fixes:**

- Fixed calculation of marginal cost and output_before (#250)
- Adjusted query of reward during training (#256)
- Fixed calculation of flexible storage bids (#260)
- Fixed RL evaluations (#280)

**Documentation:**

- Added basic tutorials 01 and 02 (#257)
- Created Custom Unit and Custom Strategy tutorial (#262)
- Added tutorial for EOM and LTM comparison (#265)
- Updated dependencies and installation instructions (#282)
- Added additional clearing and strategy docs (#283)

**Other Changes:**

- Added reuse compliance
- Moved scenario loaders to separate folder (#264)
- Added automatic assignment of RL units to one RL unit operator (#276)


v0.2.1 (3rd November 2023)
===========================

**Improvements:**

- Improved distribution of current time to agents running in shadow container in different processes (#199)

**Bug Fixes:**

- Fixed loading of learned strategies (#219)

**Documentation:**

- Added RL Documentation (#221)

**Other Changes:**

- Added AMIRIS scenario loader (#224)
- Added shields badges to README (#223)
- Fixed issues for running distributed scenario with MQTT (#222)


v0.2.0 (30th September 2023)
=============================

**New Features:**

- Added support for CUDA-enabled devices for learning
- Implemented tracking of evaluation periods for better learning performance evaluation
- Added capability to start several simulations in parallel

**Improvements:**

- Enhanced learning performance
- Addressed storage units behavior bugs

**Other Changes:**

- Added new Grafana dashboard definitions for easier analysis
- Updated Docker compose file to include Renderer for saving plots directly from Grafana dashboards


v0.1.0 - Initial Release (12th September 2023)
==============================================

This is the initial release of the ASSUME Framework, published to PyPi.

**Key Features:**

- Ability to define different energy market designs
- Includes reinforcement learning capabilities

The ASSUME Framework allows users to model and simulate various energy market designs while incorporating reinforcement learning techniques for advanced analysis and optimization.
