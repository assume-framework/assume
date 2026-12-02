.. SPDX-FileCopyrightText: ASSUME Developers
..
.. SPDX-License-Identifier: MIT

Scenario Loader
===============

For compatibility with other simulation tools, ASSUME provides a variety of scenario loaders. These are:

- :ref:`csv` - File based scenarios (most flexible)
- :ref:`amiris` - used to create comparative studies
- :ref:`oeds` - create scenarios with the Open Energy Data Server
- :ref:`entsoe` - create country-level scenarios from the ENTSO-E API
- :ref:`pypsa_loader_doc` - create scenarios from imported PyPSA networks


The possibilities and a short usage guide of the different scenario loaders are explained below:


.. _csv:

CSV
---

The CSV loader is the default scenario loader for ASSUME. Everything is configured through a ``config.yaml`` file, which describes a market design and references the input series of the agents, as well as the bidding strategies used.

It is introduced in :doc:`this example </examples/02_automated_run_example>`, where a small simulation is created from scratch.

If you already have an existing csv scenario, you can load it using the ASSUME CLI like:

``assume -c tiny -s example_01a --db-uri postgresql://assume:assume@localhost:5432/assume``

.. _amiris:

AMIRIS
------

The AMIRIS loader can be used to run examples configured for usage with the energy market simulation tool `AMIRIS by the DLR <https://gitlab.com/dlr-ve/esy/amiris/amiris>`_.

.. code-block:: python

    from assume import World
    from assume.scenario import load_amiris

    # To download some amiris examples run:
    # git clone https://gitlab.com/dlr-ve/esy/amiris/examples.git amiris-examples
    # next to the assume folder
    base_path = f"../amiris-examples/Germany2019"

    # Read the scenario from this base path
    amiris_scenario = read_amiris_yaml(base_path)

    # Configure where to write the output
    db_uri = "postgresql://assume:assume@localhost:5432/assume"

    # Create a simulation world
    world = World(database_uri=db_uri)

    default_strategy = {mc.market_id: "powerplant_energy_naive" for mc in marketdesign}
    default_demand_strategy = {mc.market_id: "demand_energy_naive" for mc in marketdesign}

    bidding_strategies = {
        "hard coal": default_strategy,
        "lignite": default_strategy,
        "oil": default_strategy,
        "gas": default_strategy,
        "biomass": default_strategy,
        "nuclear": default_strategy,
        "wind": default_strategy,
        "solar": default_strategy,
        "demand": default_demand_strategy,
    }

    # Let the loader add everything to the world
    world.loop.run_until_complete(
        load_amiris(
            world,
            "amiris",
            scenario,
            base_path,
        )
    )

    # Run the scenario
    world.run()

This makes it possible to compare or validate results from AMIRIS.
If you want to adjust the scenario or change bidding strategies, you currently have to adjust the amiris loader accordingly,
as it currently does not use reinforcement learning or different bidding strategies at all.
It tries to resemble the behavior of AMIRIS in the best way possible.
As AMIRIS currently only supports a single market design (with different support mechanisms), the market design can not be adjusted.
For more information consult the methods documentation :py:meth:`assume.scenario.loader_amiris.load_amiris`.

.. _oeds:

OEDS
----

`The Open-Energy-Data-Server <https://github.com/NOWUM/open-energy-data-server/>`_ is a tool that facilitates the aggregation of open research data in a way that allows for easy reuse and structured work. It includes data from the `Marktstammdatenregister of Germany <https://www.marktstammdatenregister.de/MaStR/Datendownload>`_, `ENTSO-E <https://transparency.entsoe.eu/>`_, and weather datasets, making it versatile for modeling different localized scenarios.

Once you have an Open-Energy-Data-Server running, you can query data for various scenarios and interactively compare your simulation results with the actual data recorded by ENTSO-E using Grafana.

The main configuration required for the Open-Energy-Data-Server involves specifying the `NUTS areas <https://en.wikipedia.org/wiki/Nomenclature_of_Territorial_Units_for_Statistics>`_ that should be simulated, as well as a marketdesign.
An example configuration of how this can be used is shown here:

.. code-block:: python

    # where to write the simulation output to - can also be the oeds
    db_uri = "postgresql://assume:assume@localhost:5432/assume"
    world = World(database_uri=db_uri)
    # adjust to your institute's database server
    infra_uri = "postgresql://readonly:readonly@myoeds-server:5432"

    # you can also just use ["DE"] for a simulation of germany with single agents per generation technology
    nuts_config = ["DE1", "DEA", "DEB", "DEC", "DED", "DEE", "DEF"]

    # define a marketdesign which can be used for the simulation
    marketdesign = [
        MarketConfig(
            "EOM",
            rr.rrule(rr.HOURLY, interval=24, dtstart=start, until=end),
            timedelta(hours=1),
            "pay_as_clear",
            [MarketProduct(timedelta(hours=1), 24, timedelta(hours=1))],
            additional_fields=["block_id", "link", "exclusive_id"],
            maximum_bid_volume=1e6,
            maximum_bid_price=3000,
        )
    ]

    default_strategy = {mc.market_id: "powerplant_energy_naive" for mc in marketdesign}
    default_demand_strategy = {mc.market_id: "demand_energy_naive" for mc in marketdesign}

    bidding_strategies = {
        "hard coal": default_strategy,
        "lignite": default_strategy,
        "oil": default_strategy,
        "gas": default_strategy,
        "biomass": default_strategy,
        "nuclear": default_strategy,
        "wind": default_strategy,
        "solar": default_strategy,
        "demand": default_demand_strategy,
    }

    # load the dataset from the database
    load_oeds(world, "oeds_mastr_simulation", "my_studycase", infra_uri, marketdesign, nuts_config)

    # Run the scenario
    world.run()

This creates operators each per NUTS areas and creates a single EOM market, just as the `DMAS simulation <https://github.com/NOWUM/dmas/>`_ from FH Aachen.
For more information consult the methods documentation :py:meth:`assume.scenario.loader_oeds.load_oeds`.

.. _entsoe:

ENTSO-E
-------

The ENTSO-E loader queries the `ENTSO-E Transparency Platform <https://transparency.entsoe.eu/>`_ directly.
It creates country-level scenarios from actual load, actual generation per production type
and installed generation capacity without requiring a local Open-Energy-Data-Server.

Install the optional dependency with ``pip install 'assume-framework[entsoe]'``
and register for an API key at the ENTSO-E transparency platform.
Set the environment variable ``ENTSOE_API_KEY`` before running a scenario.

Coal, gas and EU ETS prices are fetched from `energy.instrat.pl` by default.
The loader creates one node per country without network constraints.

.. code-block:: python

    from datetime import datetime, timedelta
    from dateutil import rrule as rr

    from assume import World
    from assume.common.market_objects import MarketConfig, MarketProduct
    from assume.scenario.loader_entsoe import load_entsoe

    db_uri = "postgresql://assume:assume@localhost:5432/assume"
    world = World(database_uri=db_uri)

    start = datetime(2024, 1, 1)
    end = datetime(2024, 12, 31) - timedelta(hours=1)
    marketdesign = [
        MarketConfig(
            "EOM",
            rr.rrule(rr.HOURLY, interval=24, dtstart=start, until=end),
            timedelta(hours=1),
            "pay_as_clear",
            [MarketProduct(timedelta(hours=1), 24, timedelta(hours=1))],
            additional_fields=["block_id", "link", "exclusive_id"],
            maximum_bid_volume=1e6,
            maximum_bid_price=3000,
        )
    ]

    default_strategy = {mc.market_id: "powerplant_energy_naive" for mc in marketdesign}
    default_demand_strategy = {mc.market_id: "demand_energy_naive" for mc in marketdesign}
    default_storage_strategy = {
        mc.market_id: "storage_energy_heuristic_flexable" for mc in marketdesign
    }

    bidding_strategies = {
        "hard coal": default_strategy,
        "lignite": default_strategy,
        "oil": default_strategy,
        "gas": default_strategy,
        "biomass": default_strategy,
        "hydro": default_strategy,
        "nuclear": default_strategy,
        "wind": default_strategy,
        "solar": default_strategy,
        "storage": default_storage_strategy,
        "demand": default_demand_strategy,
    }

    load_entsoe(
        world,
        "entsoe",
        "DE_2024",
        start,
        end,
        ["DE"],
        marketdesign,
        bidding_strategies,
        fuel_price_ranges={
            "gas": (32.0, 22.0),
            "hard coal": (13.0, 10.0),
        },
        block_sizes_mw={
            "gas": 400,
            "hard coal": 500,
            "nuclear": 1000,
        },
    )

    world.run()

Thermal units are created with a power-to-electricity efficiency (MWh
electrical per MWh of fuel) so that fuel prices in €/MWh-thermal are converted
into €/MWh-electrical correctly. Both the per-technology efficiencies and the
default parameters of hydro storage units (duration, charge/discharge
efficiency and round-trip cost) can be tuned with the ``efficiencies`` and
``storage_defaults`` arguments of :py:meth:`assume.scenario.loader_entsoe.load_entsoe`.

The ``areas`` argument takes ISO country codes (``["DE"]``) or ENTSO-E bidding
zone names as used by ``entsoe-py`` (``["DE_LU", "DK_1", "DK_2"]``). Each area
becomes one demand unit operator and one generation unit operator. Units are
placed at approximate area centroids; unknown areas are placed at ``(0, 0)``.
ENTSO-E does not publish installed capacity for every bidding zone (for example
the ``IT_*`` and ``SE_*`` zones). For these, the peak realised generation per
technology is used as capacity, which underestimates capacity that was not fully
used in the simulated period.

By default the demand to be served is the actual load. Because generation
follows the realised profiles, imports and exports are not part of the market
in an island setup. With ``demand_proxy="generation"`` the total realised
generation of the area is served instead, which includes net exports and
excludes net imports. Note that realised generation already reflects the actual
dispatch, so a comparison against historic prices is then partly circular.

API responses are cached under ``~/.assume/entsoe`` to avoid repeated downloads.
For more information consult the methods documentation :py:meth:`assume.scenario.loader_entsoe.load_entsoe`.

.. _pypsa_loader_doc:

PyPSA
-----

The `PyPSA <https://github.com/PyPSA/pypsa/>`_ loader can be used to load a scenario from a configured PyPSA network.

The components for `generators`, `loads`, `buses`, `lines`, `storage_operators` and so on have to be configured.
Operation values have to be given through the `generators_t` and `loads_t` param of the pypsa network.

It makes it possible to load for example from PyPSA CSV files using :py:meth:`pypsa.Network.import_from_csv_folder`

An example can be seen from the pypsa scigrid case:

.. code-block:: python

    from assume.scenario.loader_pypsa import load_pypsa
    from assume import World
    import pypsa

    db_uri = "postgresql://assume:assume@localhost:5432/assume"
    world = World(database_uri=db_uri)
    network = pypsa.examples.scigrid_de(from_master=True)
    start = network.snapshots[0]
    end = network.snapshots[-1]
    marketdesign = [
        MarketConfig(
            "EOM",
            rr.rrule(rr.HOURLY, interval=1, dtstart=start, until=end),
            timedelta(hours=1),
            "redispatch",
            [MarketProduct(timedelta(hours=1), 1, timedelta(hours=1))],
            additional_fields=["node"],
            maximum_bid_volume=1e6,
            maximum_bid_price=3000,
        )
    ]

    bidding_strategies = {
        "hard coal": "powerplant_energy_naive_redispatch",
        "lignite": "powerplant_energy_naive_redispatch",
        "oil": "powerplant_energy_naive_redispatch",
        "gas": "powerplant_energy_naive_redispatch",
        "biomass": "powerplant_energy_naive_redispatch",
        "nuclear": "powerplant_energy_naive_redispatch",
        "wind": "powerplant_energy_naive_redispatch",
        "solar": "powerplant_energy_naive_redispatch",
        "demand": "demand_energy_naive_redispatch",
    }
    load_pypsa(world, scenario, study_case, network, marketdesign, bidding_strategies)
    load_pypsa(world, "world_pypsa", "scigrid_de", network, marketdesign)

    world.run()

You can also create and use your own existing scenarios in pypsa format to convert these into a market simulation too.

For more information consult the methods documentation :py:meth:`assume.scenario.loader_pypsa.load_pypsa`.
