.. SPDX-FileCopyrightText: ASSUME Developers
..
.. SPDX-License-Identifier: MIT

##################
Market Mechanisms
##################

A Market Mechanism is used to execute the clearing, scheduled by the MarketRole in base_market.py

The method signature for the market_mechanism is given as::

  def clearing_mechanism_name(
    market_agent: MarketRole,
    market_products: list[MarketProduct],
  ):
    accepted_orders: Orderbook = []
    rejected_orders: Orderbook = []
    meta: list[Meta] = []
    return accepted_orders, rejected_orders, meta

The :code:`market_mechanism` is called by the MarketRole, which is the agent that is responsible for the market.
It is called with the :code:`market_agent` and the :code:`market_products`, which are the products that are traded in the current opening of the market.
This gives maximum flexibility as it allows to access properties from the MarketRole directly.
The :code:`market_mechanism` returns a list of accepted orders, a list of rejected orders and a list of meta information (for each tradable market product or trading zone, if needed).
The meta information is used to store information about the clearing, e.g. the min and max price, the cleared demand volume and supply volume, as well as the information about the cleared product.

In the Market Mechanism, the MarketRole is available to access the market configuration with :code:`market_agent.marketconfig` and the available Orders from previous clearings through :code:`market_agent.all_orders`.
In the future, the MarketMechanism will be a class which contains the additional information like grid information without changing the MarketRole.

The available market mechanisms are the following:

1. :py:class:`assume.markets.clearing_algorithms.simple.PayAsClearRole`
2. :py:class:`assume.markets.clearing_algorithms.simple.PayAsBidRole`
3. :py:class:`assume.markets.clearing_algorithms.complex_clearing.ComplexClearingRole`
4. :py:class:`assume.markets.clearing_algorithms.complex_clearing_dmas.ComplexDmasClearingRole`
5. :py:class:`assume.markets.clearing_algorithms.redispatch.RedispatchMarketRole`
6. :py:class:`assume.markets.clearing_algorithms.nodal_clearing.NodalClearingRole`
7. :py:class:`assume.markets.clearing_algorithms.contracts.PayAsBidContractRole`


The :code:`PayAsClearRole` performs an electricity market clearing using a pay-as-clear mechanism.
This means that the clearing price is the highest supply bid price that is still accepted.
Only if the first demand bid which is not fully served would pay more than that, e.g. during supply scarcity, this demand bid sets the clearing price.
This price is then valid for all accepted orders.
For this, the demand and supply are separated, before the demand is sorted from highest to lowest order price
and the supply lowest to highest order price.
Where those two curves in a price over power plot meet, the market is cleared for the price at the intersection.
All supply orders with a price below and all demand orders above are accepted.
Where the price is equal, only partial volume is accepted.

The :code:`PayAsBidRole` accepts the same volumes as the pay-as-clear mechanism, but there is no uniform price.
Each accepted supply order receives its own bid price.
Each accepted demand order pays the prices of the supply orders it is matched with in the merit order,
i.e. its accepted price is the volume-weighted average of these supply prices.
For example, a demand of 100 MW matched with 50 MW at 10 €/MWh and 50 MW at 20 €/MWh pays 1500 €, i.e. 15 €/MWh.

Complex clearing
=================

The :code:`ComplexClearingRole` performs an electricity market clearing using an optimization to clear the market.
Here, also profile block and linked orders are supported.
They are meant for auctions with several products (``count`` of the market products), e.g. all hours of a day.
In auctions with only one product, a block with a minimum acceptance ratio of 1 is an all-or-nothing order, e.g. for the minimum power of a power plant.
Linked orders can be useful as well, so that flexible power is only sold together with the minimum power.

The market needs these fields as ``additional_fields``: ``bid_type``, ``node`` if there are several zones, ``min_acceptance_ratio`` for blocks which are not divisible, and ``parent_bid_id`` or ``exclusive_group_id`` for linked orders and exclusive groups.
The objective function is a social welfare maximization, which is equivalent to a cost minimization:

.. math:: \min \sum_{b \in \mathcal{B}} \sum_{t \in \mathcal{T}} u_b \: C_{b} \: P_{b, t} \: \Delta_t,

where :math:`\mathcal{B}` is the set of all submitted bids, :math:`C_{b}` is the bid price,
:math:`P_{b, t}` is the volume offered (demand is negative)
and :math:`\Delta_t` is the length of the product :math:`t` in hours.
Decision variables are the acceptance ratio :math:`u_b` with :math:`u_b \in [0, 1] \quad \forall \: b \in \mathcal{B}`,
and the clearing status :math:`x_b` with :math:`x_b \in \{0, 1\} \: \forall \: b \in \mathcal{B}`.

The optimization problem is subject to the following constraints:

The energy balance constraint: :math:`\quad \sum_{b \in \mathcal{B}} P_{b, t} \: u_b = 0 \quad \forall \: t \in \mathcal{T}`,

The minimum acceptance ratio constraint: :math:`\quad u_{b} \geq U_{b} \: x_{b} \quad \mathrm{and} \quad u_{b} \leq x_{b} \quad \forall \: b \in \mathcal{B}`,

with the minimum acceptance ratio :math:`U_{b}` defined for each bid b.

The linked bid constraint, ensuring that the acceptance of child bids c is below the acceptance of their parent bids p
is given by: :math:`\mathbf{a}_{c, p} \: u_c \leq u_{p} \quad \forall \: c, p \in \mathcal{B}`,

with the incidence matrix :math:`\mathbf{a}_{c, p}` defining the links between bids as 1, if c is linked as child to p, 0 else.

The exclusive group constraint for each group :math:`G` of blocks: :math:`\quad \sum_{b \in G} u_b \leq 1`.

The flow :math:`F` over a border between two zones is limited by the **available transfer capacity (ATC)** of each direction:

.. math::

  -ATC_{z_2 \rightarrow z_1, t} \leq F_{z_1 \rightarrow z_2, t} \leq ATC_{z_1 \rightarrow z_2, t} \quad \forall \: t \in \mathcal{T}

In a **flow-based region**, critical network elements :math:`c` limit the net positions of the zones instead:

.. math::

  \sum_{z} PTDF_{c, z} \: NP_{z, t} \leq RAM_{c, t} \quad \forall \: c, t, \quad \quad \sum_{z} NP_{z, t} = 0 \quad \forall \: t

The net position :math:`NP` contains the exchange within the region, not the one over borders with transfer capacities. The prices of the zones then differ by the use of the congested elements with their shadow prices :math:`\mu`: :math:`p_{z, t} = p_{t} - \sum_{c} PTDF_{c, z} \: \mu_{c, t}`.

.. _network_setups:

Transfer capacities and flow-based regions
""""""""""""""""""""""""""""""""""""""""""

The exchange between zones is defined by files in the scenario folder. Their names are part of the ``param_dict`` of the market:

.. list-table::
   :header-rows: 1

   * - Setup
     - Input
   * - Only transfer capacities (ATC)
     - ``atc_path``
   * - Only flow-based
     - ``flow_based_regions``, all zones have a PTDF
   * - Flow-based region and other zones, standard hybrid coupling
     - both, with the borders to the other zones in the file with the transfer capacities. The margins have to contain the expected flows over these borders already
   * - ... advanced hybrid coupling
     - in addition, ``virtual_hubs`` for the ends of borders within the region, with a PTDF in the file of the region. This can differ for each border
   * - Direct current line within a region (e.g. ALEGrO)
     - transfer capacities with a virtual hub at both ends
   * - Two regions, e.g. Core and Nordic
     - two entries in ``flow_based_regions``. The borders between them have a hub of one region at one end and of the other region at the other end
   * - Region with several synchronous areas, e.g. DK1 in the Nordic region
     - ``synchronous_areas`` of the region. The net positions add up to zero in each of them, so they only exchange power over direct current lines

The physical lines of a grid (``lines.csv``) are only used by ``nodal_clearing`` and ``redispatch``.

As an example, Belgium, France, Germany and the Netherlands are in the Core region, Denmark in the Nordic one, and Spain is connected to France with transfer capacities:

.. code-block:: yaml

  param_dict:
    log_flows: true
    atc_path: atcs.csv             # relative to the scenario folder
    flow_based_regions:
      core:
        file_path: core.csv
        virtual_hubs:              # <zone of this end>-><zone of the other end>: <hub>
          DE_LU->BE: ALDE          # ALEGrO, both ends are in the region
          BE->DE_LU: ALBE
          DE_LU->DK1: DE_DK1_VH
          NL->DK1: NL_DK1_COBRA
      nordic:
        file_path: nordic.csv
        virtual_hubs:
          DK1->DE_LU: DK1_DE
          DK1->NL: DK1_CO
          DK1->DK2: DK1_SB
          DK2->DK1: DK2_SB
        synchronous_areas:         # all other zones of the region are in one common area
          DK1: continental

.. code-block:: text

  atcs.csv
  datetime,DE_LU->BE,BE->DE_LU,DE_LU->DK1,DK1->DE_LU,NL->DK1,DK1->NL,DK1->DK2,DK2->DK1,FR->ES,ES->FR
  2027-01-01 00:00,1000,1000,3500,3500,700,700,590,600,2960,1800
  2027-01-01 01:00,1000,1000,3500,3500,700,700,590,600,2700,2100

  core.csv
  datetime,cnec,ram,BE,DE_LU,FR,NL,ALBE,ALDE,DE_DK1_VH,NL_DK1_COBRA
  2027-01-01 00:00,line 1 | outage of line 2,850,0.05,0.21,0.02,-0.12,0.04,0.18,0.25,-0.1
  2027-01-01 01:00,line 1 | outage of line 2,900,0.05,0.21,0.02,-0.12,0.04,0.18,0.25,-0.1

  nordic.csv
  datetime,cnec,ram,DK1,DK2,DK1_DE,DK1_CO,DK1_SB,DK2_SB
  2027-01-01 00:00,line 3,600,0.3,0.1,0.4,0.2,0.1,-0.1
  2027-01-01 01:00,line 3,600,0.3,0.1,0.4,0.2,0.1,-0.1

The files need this format:

.. list-table::
   :header-rows: 1

   * - Column
     - Content
   * - ``datetime`` (optional)
     - start of the time step for which the row is valid. The time step can be longer than a product, e.g. one hour for products of 15 minutes. Times without a time zone are UTC. Without this column, the values are constant
   * - ``A->B`` (transfer capacities)
     - capacity in MW for the flow from zone A to zone B. A direction without a column has no capacity
   * - ``cnec`` (region)
     - name of the critical element, unique for each time
   * - ``ram`` (region)
     - remaining available margin in MW
   * - one for each zone and virtual hub (region)
     - PTDF as share, not percent. The name of the column is the one of the zone or hub. Zones and hubs which are not part of the market have to be removed, their net position is zero

- Borders within a region do not get transfer capacities, except direct current lines with hubs. Their effect is part of the critical elements, so they would add capacity. A warning is logged.
- The net position of a hub is positive if power flows over the border into the grid of the region.
- Published conditions on the sum of the net positions (e.g. ``Equality Constraint``) can stay in the file. ASSUME ignores them, as the clearing contains them already.
- Before the simulation starts, names, values and the coverage of all auctions are checked. The log shows how each end of a border is connected, e.g. ``Border DE_LU->DK1: DE_DK1_VH (virtual hub, core) - DK1_DE (virtual hub, nordic)``.
- Long-term allocations (extended LTA inclusion) are not considered.
- With several regions, the names of the critical elements in the output (``grid_flows``) start with the name of the region, e.g. ``core: line 1``.
- Units contain their zone in the column ``node``. Only if they are at the buses of a grid, e.g. for a redispatch after the market, ``network_path`` and ``zones_identifier`` are needed, the column of ``buses.csv`` with the zone (see ``example_01d``). Orders of an unknown zone are moved to the first zone with a warning.
- The example ``eu_day_ahead`` contains a complete day with these files, see :doc:`example_simulations` and :doc:`the tutorial <examples/12_european_day_ahead>`.

The parameters are supplied by the user, e.g. from published data or from a grid model. ASSUME does not calculate them. To convert the final domain of the `JAO publication tool <https://publicationtool.jao.eu/core>`_ to the file of a region:

1. Keep the rows with ``presolved`` = True. The other elements can not limit the exchange.
2. Rename ``dateTimeUtc`` to ``datetime``, and the columns ``ptdf_<name>`` to the names of your zones and hubs. The signs of PTDFs and margins are the same.
3. Combine ``cneName``, ``contName``, ``direction`` and ``tso`` to a unique name ``cnec``.
4. Remove all other columns, also the PTDFs of zones and hubs which are not part of the market.

Blocks with a minimum acceptance ratio can lead to a selection for which no uniform prices exist, so that some of the accepted blocks would make a loss (paradoxically accepted). This is not allowed. The clearing works in these steps:

1. The optimization problem is solved with the objective function and all constraints. Its bound limits how good a result can be.
2. The binary variables :math:`x_b` are fixed. The shadow prices of the energy balance are the first candidates for the market clearing prices.
3. If an accepted block makes a loss at these prices, a second problem looks for other prices without losses.
4. If there are none, losing blocks are rejected or exchanged for similar ones until such prices exist. Rejected blocks which are in the money are accepted again if the result stays valid and improves.
5. If the result is too far from the bound, the selection of step 1 is excluded and the algorithm starts again. In large auctions, one of the losing blocks has to be rejected instead, so that better results can be missed.

Blocks can be rejected although they are in the money (paradoxically rejected), also divisible ones without a minimum acceptance ratio. A parent can be accepted at a loss if the surplus of its accepted children covers it, also if they are only partially accepted. Losses of children do not count for the parent.

**Prices which are not unique** are as close as possible to the middle of their range in each zone. The range ends at the next single orders which would be accepted or rejected, or at the price limits of the market. Zones with only supply or only demand and virtual hubs have no influence on the prices of the others.

**Price-taking orders** are single orders at the price limits of the market. They are curtailed as little as possible:

- If the single orders of the other side in the same zone are sufficient, they are accepted completely.
- Each curtailed MWh of price-taking demand has a penalty in the optimization, so blocks are selected to avoid it.
- In a flow-based region, supplying one zone can need much less margin than another one. The largest curtailed share of the region therefore has an additional penalty. This leads to equal shares unless the PTDFs of the zones differ by more than a factor of about 30.
- Price-taking supply has no such penalty.
- In a flow-based region with price-taking orders, the critical elements can need prices outside of the limits of the market. The price is then cut off at the maximum or minimum price, if possible only in the zones and products without another price. A shortage therefore does not change the prices of other hours or regions. This is an own rule, as EUPHEMIA does not describe this case.
- Zones without congestion between them share the curtailment equally.

If there are no prices within the price limits for any selection, e.g. because the critical elements of a flow-based region without price-taking orders would need prices outside of them, the shadow prices are cut off at the limits and a warning is logged. Blocks which would make a loss at these prices are rejected, unless the network limits can not be kept without them (negative margins). The price differences between the zones do not fit to the flows then.

If you want a hands-on use-case of the complex clearing check out the prepared tutorial in Colab: https://colab.research.google.com/github/assume-framework/assume

Nodal clearing
=================

The :code:`NodalClearingRole` performs an electricity market clearing of the bids submitted by market participants using an optimal power flow (OPF) approach.
Profile, block and linked orders are not supported.
The algorithm utilizes PyPSA to solve the OPF problem, allowing for a physics based representation of network constraints.

.. include:: redispatch_modeling.rst
