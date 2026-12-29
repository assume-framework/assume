.. SPDX-FileCopyrightText: ASSUME Developers
..
.. SPDX-License-Identifier: MIT

Market Clearing Algorithms
==========================

Overview
--------

This document provides an overview of various market clearing algorithms used in the ASSUME framework.

Simple Market Clearing Algorithms
---------------------------------

Merit-Order Kernel
^^^^^^^^^^^^^^^^^^
Both simple clearing algorithms and the naive price forecast use this function, which clears a single product on numpy arrays of bid prices and volumes. It can also be used directly.

If nothing is traded, the price of the next MWh sets the price: the cheapest supply bid, or the highest demand bid if there is no supply at all (scarcity). ``complex_clearing`` does the same with orders of only one side, but uses the middle between the best orders of both sides otherwise. Rejected orders receive this price as well, which learning strategies use for their opportunity cost.

.. autofunction:: assume.markets.clearing_algorithms.simple.clear_merit_order

Pay-as-Bid
^^^^^^^^^^
This class implements the pay-as-bid mechanism. The accepted volumes are determined with :func:`~assume.markets.clearing_algorithms.simple.clear_merit_order`, just like for pay-as-clear. Accepted supply orders receive their own bid price, accepted demand orders pay the prices of the supply orders they are matched with in the merit order, i.e. the volume-weighted average of these supply prices.

.. autoclass:: assume.markets.clearing_algorithms.simple.PayAsBidRole
   :members:
   :undoc-members:

Pay-as-Clear
^^^^^^^^^^^^
This class implements the pay-as-clear mechanism with :func:`~assume.markets.clearing_algorithms.simple.clear_merit_order`, which sorts the supply bids ascending and the demand bids descending by price and then matches them one by one until the market is cleared. In general, the last accepted supply bid sets the market clearing price. Only if the first demand bid which is not fully served would pay more than that, e.g. during supply scarcity, this demand bid sets the price.

.. autoclass:: assume.markets.clearing_algorithms.simple.PayAsClearRole
   :members:
   :undoc-members:

Complex Clearing Algorithm
--------------------------
This class clears auctions with single, block and linked orders in one or several zones. The optimization problems are built with `linopy <https://linopy.readthedocs.io>`_ and can be solved with HiGHS (default), Gurobi, SCIP and other solvers.

The method follows the public description of EUPHEMIA, the algorithm of the European day-ahead market:

1. The *master problem* selects the blocks with the highest economic surplus. Its bound tells how much better a result could be at most.
2. For this selection, the *price problem* checks whether uniform prices exist so that no accepted block makes a loss.
3. If not, losing blocks are rejected or exchanged for similar ones, always continuing with the selection which has the highest surplus. Rejected blocks which are in the money are reinserted if possible.
4. Prices and volumes which are not unique are selected with fixed rules, so that they depend on the solver as little as possible.

With up to 100 blocks, the blocks are selected again until no better valid result is left, the accepted distance to the bound (``optimality_gap``) is reached or the limit of the computing effort is reached (``max_rounds``). In larger auctions, a local search looks for a good selection. A result which is further away from the bound than accepted is written to the log (level ``INFO``).

.. list-table:: Differences to EUPHEMIA
   :header-rows: 1

   * - Topic
     - Here
   * - Single orders
     - steps only, no linear curves
   * - Block orders
     - minimum acceptance ratio, profiles, links and exclusive groups; no flexible orders. Identical blocks which are not divisible are selected by the solver, not by time stamp
   * - Prices
     - as close as possible to the middle of the range as in EUPHEMIA, while the other clearings of ASSUME use the lower end. The range ends at the next orders or at the price limits of the market. Without any trade and with orders of only one side, the best price of these orders is used. If no prices within the limits of the market fit to any selection, they are cut off at the limits and a warning is logged
   * - Curtailment
     - as in EUPHEMIA, price-taking orders (single orders at the price limits of the market) are not curtailed if the single orders of the own zone are sufficient, a penalty in the master problem avoids the curtailment of price-taking demand, and the rest is shared equally as far as the network allows. The size of the penalty is not published. Here, each curtailed MWh costs at least three times the price range of the market in all zones, and the largest curtailed share of each flow-based region has an additional penalty. EUPHEMIA does not describe which price a flow-based zone gets if curtailment leads to a price outside of the limits. Here, it is the limit, see :doc:`market_mechanism`
   * - Network
     - available transfer capacities and one or several flow-based regions with standard, advanced or evolved flow-based coupling, see :ref:`network_setups`; no losses, tariffs, ramps and long-term allocations
   * - Not available
     - complex orders, PUN orders, products of different length in one auction

.. automodule:: assume.markets.clearing_algorithms.complex_clearing
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: assume.markets.clearing_algorithms.market_coupling.algorithm
   :members:
   :show-inheritance:

.. automodule:: assume.markets.clearing_algorithms.market_coupling.data
   :members:

.. automodule:: assume.markets.clearing_algorithms.market_coupling.network
   :members:

.. automodule:: assume.markets.clearing_algorithms.market_coupling.prices
   :members:

Complex Clearing from DMAS model
--------------------------------

.. automodule:: assume.markets.clearing_algorithms.complex_clearing_dmas
   :members:
   :undoc-members:
   :show-inheritance:

Redispatch Clearing Algorithm
------------------------------

.. automodule:: assume.markets.clearing_algorithms.redispatch
   :members:
   :undoc-members:
   :show-inheritance:

Nodal Clearing Algorithm
------------------------
.. automodule:: assume.markets.clearing_algorithms.nodal_clearing
   :members:
   :undoc-members:
   :show-inheritance:

Additional Details
------------------

For more details on the market clearing algorithms, refer to the module contents.

Module Contents
---------------

.. automodule:: assume.markets.clearing_algorithms
   :members:
   :undoc-members:
   :show-inheritance:
