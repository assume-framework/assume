# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
pytest.importorskip("pypsa")
import pypsa
from pyomo.environ import SolverFactory

from assume.markets.clearing_algorithms.euphemia_like import ComplexClearingRole


def make_role():
    solver = SolverFactory("highs")
    if not solver.available(exception_flag=False):
        pytest.skip("Install highspy to run this test.")

    # Bypass agent setup; clear() receives the fields it needs directly.
    role = ComplexClearingRole.__new__(ComplexClearingRole)
    role.marketconfig = SimpleNamespace(param_dict={})
    role.solver = solver
    role.solver_options = {}
    role.network = None
    role.flowbased_region = []
    role.ntc_connections = None
    role.market_zone_ids = []
    role.log_performance = False
    role.log_flows = False
    role.pricing_mechanism = "pay_as_clear"
    role.price_cut_delta_eur_per_mwh = 25.0
    return role


@pytest.mark.parametrize(
    ("duration", "expected_energy"),
    [
        (timedelta(minutes=15), 2.5),
        (timedelta(hours=1), 10.0),
    ],
)
@pytest.mark.require_network
def test_clearing_end_to_end(duration, expected_energy):
    start = datetime(2026, 1, 1, 12, 0)
    end = start + duration
    products = [(start, end, None)]

    orders = [
        {
            "bid_id": "supply",
            "bid_type": "SB",
            "node": "Z",
            "start_time": start,
            "end_time": end,
            "price": 20.0,
            "volume": 10.0,
        },
        {
            "bid_id": "demand",
            "bid_type": "SB",
            "node": "Z",
            "start_time": start,
            "end_time": end,
            "price": 100.0,
            "volume": -10.0,
        },
    ]

    accepted, rejected, meta, flows = make_role().clear(orders, products)

    assert {order["bid_id"] for order in accepted} == {"supply", "demand"}
    assert rejected == []
    assert len(meta) == 1

    result = meta[0]
    assert result["supply_volume"] == pytest.approx(10.0)
    assert result["demand_volume"] == pytest.approx(10.0)
    assert result["supply_volume_energy"] == pytest.approx(expected_energy)
    assert result["demand_volume_energy"] == pytest.approx(expected_energy)
    assert 20.0 - 1e-6 <= result["price"] <= 100.0 + 1e-6
    assert flows["maxbex"] == []

@pytest.mark.require_network
def test_mixed_resolution_is_rejected():
    start = datetime(2026, 1, 1, 12, 0)
    products = [
        (start, start + timedelta(minutes=15), None),
        (
            start + timedelta(hours=1),
            start + timedelta(hours=2),
            None,
        ),
    ]
    orders = [
        {
            "bid_id": "supply",
            "bid_type": "SB",
            "node": "Z",
            "start_time": start,
            "end_time": start + timedelta(minutes=15),
            "price": 20.0,
            "volume": 10.0,
        }
    ]

    with pytest.raises(ValueError, match="Mixed-resolution"):
        make_role().clear(orders, products)
