# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import asyncio
import calendar
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from dateutil import rrule as rr
from mango import ExternalClock
from mango.util.scheduling import RecurrentScheduledTask

from assume.common.market_objects import MarketConfig, MarketProduct
from assume.common.utils import (
    aggregate_step_amount,
    convert_ramp_to_timestep,
    convert_to_rrule_freq,
    create_incidence_matrix,
    datetime2timestamp,
    get_available_products,
    get_node_to_zone,
    get_products_index,
    get_supported_solver_pyomo,
    initializer,
    load_index_file,
    min_max_scale,
    parse_duration,
    plot_orderbook,
    separate_orders,
    set_random_seed,
    sum_line_capacities,
    timestamp2datetime,
    utc_rrule,
    visualize_orderbook,
)
from assume.scenario.loader_csv import make_market_config

from .utils import create_orderbook


@pytest.mark.parametrize(
    ("ramp", "simulation_timestep", "expected"),
    [
        (10, timedelta(minutes=1), 10),
        (10, timedelta(minutes=15), 150),
        (10, timedelta(hours=1), 600),
        (-2, timedelta(minutes=15), -30),
        (10, pd.date_range("2020", periods=2, freq="15min").freq, 150),
        (10, pd.date_range("2020", periods=2, freq="h").freq, 600),
    ],
)
def test_convert_ramp_to_timestep(ramp, simulation_timestep, expected):
    assert convert_ramp_to_timestep(ramp, simulation_timestep) == expected


def test_convert_ramp_to_timestep_requires_duration():
    with pytest.raises(ValueError, match="simulation_timestep is required"):
        convert_ramp_to_timestep(1, None)


@pytest.mark.parametrize("simulation_timestep", [timedelta(minutes=15), None])
def test_convert_ramp_to_timestep_none_means_no_ramp(simulation_timestep):
    assert convert_ramp_to_timestep(None, simulation_timestep) is None


def test_convert_rrule():
    freq, interval = convert_to_rrule_freq("1h")
    assert freq == rr.HOURLY
    assert interval == 1

    with pytest.raises(ValueError):
        freq, interval = convert_to_rrule_freq("h")

    freq, interval = convert_to_rrule_freq("99d")
    assert freq == rr.DAILY
    assert interval == 99


@pytest.fixture
def non_utc_timezone(monkeypatch):
    # time.tzset is not available on Windows, the machine timezone is used there
    if not hasattr(time, "tzset"):
        yield
        return
    monkeypatch.setenv("TZ", "CET-1")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


async def test_utc_rrule_recurrent_task_timing(non_utc_timezone):
    # mango interprets naive recurrence rules in local time, which shifts
    # recurrent tasks on machines not running in UTC
    start = datetime(2019, 1, 1)
    end = datetime(2019, 1, 2)
    clock = ExternalClock(datetime2timestamp(start) - 1)
    fired = []

    async def task():
        fired.append(timestamp2datetime(clock.time))

    recurrency_rule = utc_rrule(freq=rr.HOURLY, interval=24, dtstart=start, until=end)
    assert recurrency_rule[0] == start.replace(tzinfo=UTC)

    scheduled_task = RecurrentScheduledTask(task, recurrency_rule, clock=clock)
    runner = asyncio.create_task(scheduled_task.run())
    await asyncio.sleep(0)  # let the task read the clock before it advances
    for hour in range(25):
        clock.set_time(datetime2timestamp(start + timedelta(hours=hour)))
        for _ in range(5):
            await asyncio.sleep(0)
    runner.cancel()

    assert fired == [start, end]


def test_reproducability_with_seed():
    set_random_seed(42)
    rand_nums_1_1 = np.random.rand(5)
    rand_nums_1_2 = np.random.rand(5)

    set_random_seed(42)
    rand_nums_2_1 = np.random.rand(5)
    rand_nums_2_2 = np.random.rand(5)

    assert np.array_equal(
        [rand_nums_1_1, rand_nums_1_2], [rand_nums_2_1, rand_nums_2_2]
    ), "Random numbers should be the same for the same seed"

    set_random_seed(None)
    rand_nums_3 = np.random.rand(5)
    assert not np.array_equal(rand_nums_1_1, rand_nums_3), (
        "Random numbers should differ for different seeds"
    )


def test_make_market_config():
    market_id = "Test"
    start = datetime(2020, 1, 1)
    end = datetime(2020, 12, 2)
    mc = MarketConfig(
        market_id=market_id,
        opening_hours=rr.rrule(rr.HOURLY, dtstart=start, until=end),
        opening_duration=pd.Timedelta(hours=1),
        market_mechanism="pay_as_clear",
        market_products=[
            MarketProduct(pd.Timedelta(hours=1), 1, pd.Timedelta(hours=1))
        ],
    )
    market_params = {
        "market_id": "EOM",
        "operator": "EOM_operator",
        "product_type": "energy",
        "products": [{"duration": "1h", "count": 1, "first_delivery": "1h"}],
        "opening_frequency": "1h",
        "opening_duration": "1h",
        "volume_unit": "MW",
        "maximum_bid_volume": 2000,
        "maximum_bid_price": 3000,
        "minimum_bid_price": -500,
        "price_unit": "€/MWh",
        "market_mechanism": "pay_as_clear",
    }
    mconfig = make_market_config(market_id, market_params, start, end)
    assert str(mc.opening_hours) == str(mconfig.opening_hours)
    mc.opening_hours = mconfig.opening_hours
    assert mc == mconfig


def test_available_products():
    start = datetime(2020, 1, 1)
    market_products = [
        MarketProduct(timedelta(hours=1), 1, timedelta(hours=1)),
        MarketProduct(timedelta(hours=2), 1, timedelta(hours=1)),
    ]

    products = get_available_products(market_products, start)
    assert len(products) == 2

    assert products[0] == (start + timedelta(hours=1), start + timedelta(hours=2), None)
    assert products[1] == (start + timedelta(hours=1), start + timedelta(hours=3), None)

    market_products = [
        MarketProduct(timedelta(hours=1), 24, timedelta(hours=1)),
    ]

    products = get_available_products(market_products, start)

    i = 0
    for prod in products:
        assert prod[0] == start + timedelta(hours=(1 + i)), "start {i}"
        assert prod[1] == start + timedelta(hours=(2 + i)), "end {i}"
        assert prod[2] is None, "only_hour {i}"
        i += 1


def test_aggregate_step_amount():
    start = datetime(2020, 1, 1)
    end = datetime(2020, 12, 2)
    step_func = aggregate_step_amount(
        [],
        start,
        end,
    )
    assert step_func == []

    orderbook = [
        {
            "start_time": start,
            "end_time": end,
            "volume": 120,
            "price": 120,
            "agent_addr": "gen1",
            "only_hours": None,
            "accepted_volume": 0,
        },
        {
            "start_time": start,
            "end_time": end,
            "volume": 80,
            "price": 58,
            "agent_addr": "gen1",
            "only_hours": None,
            "accepted_volume": 0,
        },
        {
            "start_time": start,
            "end_time": end,
            "volume": 100,
            "price": 53,
            "agent_addr": "gen1",
            "only_hours": None,
            "accepted_volume": 0,
        },
        {
            "start_time": start,
            "end_time": end,
            "volume": -180,
            "price": 70,
            "agent_addr": "dem1",
            "only_hours": None,
            "accepted_volume": 0,
        },
    ]

    step_func = aggregate_step_amount(orderbook, start, end)
    assert step_func


def test_aggregate_step_amount_multi_hour():
    # when we have a single multi-hour bid
    orderbook = [
        {
            "start_time": datetime(2019, 1, 3, 9, 0),
            "end_time": datetime(2019, 1, 3, 13, 0),
            "only_hours": None,
            "price": 0,
            "volume": -2756.0,
            "agent_addr": ("world", "crm_de"),
            "bid_id": "demand_CRM_pos_1",
            "unit_id": "demand_CRM_pos",
            "accepted_volume": -992.0,
            "accepted_price": 0.0,
            "market_id": "CRM_pos",
        },
    ]
    # and we calculate the amount between this bid
    step_func = aggregate_step_amount(
        orderbook, datetime(2019, 1, 3, 12), datetime(2019, 1, 3, 13)
    )
    # it will be empty
    assert step_func == []

    # if we calculate the step function for the whole interval
    # we get a representation of this bid
    step_func = aggregate_step_amount(
        orderbook, datetime(2019, 1, 3, 7), datetime(2019, 1, 3, 17)
    )
    assert step_func == [
        [datetime(2019, 1, 3, 9), -992.0],
        [datetime(2019, 1, 3, 13), 0.0],
    ]

    # if we select the start only - the step function goes back to this value
    step_func = aggregate_step_amount(
        orderbook, datetime(2019, 1, 3, 9), datetime(2019, 1, 3, 10)
    )
    assert step_func == [[datetime(2019, 1, 3, 9), -992.0]]

    # if we select the end only - the step function goes back to zero
    step_func = aggregate_step_amount(
        orderbook, datetime(2019, 1, 3, 13), datetime(2019, 1, 3, 14)
    )
    assert step_func == [[datetime(2019, 1, 3, 13), 0.0]]


def test_aggregate_step_amount_long():
    # when we have two valid bids and additional empty bids, this should not change much:
    orderbook = [
        {
            "start_time": datetime(2019, 1, 3, 9, 0),
            "end_time": datetime(2019, 1, 3, 13, 0),
            "only_hours": None,
            "price": 0,
            "volume": -2756.0,
            "agent_addr": ("world", "crm_de"),
            "bid_id": "demand_CRM_pos_1",
            "unit_id": "demand_CRM_pos",
            "accepted_volume": -992.0,
            "accepted_price": 0.0,
            "market_id": "CRM_pos",
        },
        {
            "start_time": datetime(2019, 1, 3, 9, 0),
            "end_time": datetime(2019, 1, 3, 13, 0),
            "only_hours": None,
            "price": 0,
            "volume": -2756.0,
            "agent_addr": ("world", "crm_de"),
            "bid_id": "demand_CRM_pos_1",
            "unit_id": "demand_CRM_pos",
            "accepted_volume": 0.0,
            "accepted_price": 0.0,
            "market_id": "CRM_pos",
        },
        {
            "start_time": datetime(2019, 1, 3, 13, 0),
            "end_time": datetime(2019, 1, 3, 17, 0),
            "only_hours": None,
            "price": 0,
            "volume": -2756.0,
            "agent_addr": ("world", "crm_de"),
            "bid_id": "demand_CRM_pos_1",
            "unit_id": "demand_CRM_pos",
            "accepted_volume": -992.0,
            "accepted_price": 0.0,
            "market_id": "CRM_pos",
        },
        {
            "start_time": datetime(2019, 1, 3, 13, 0),
            "end_time": datetime(2019, 1, 3, 17, 0),
            "only_hours": None,
            "price": 0,
            "volume": -2756.0,
            "agent_addr": ("world", "crm_de"),
            "bid_id": "demand_CRM_pos_1",
            "unit_id": "demand_CRM_pos",
            "accepted_volume": 0.0,
            "accepted_price": 0.0,
            "market_id": "CRM_pos",
        },
    ]

    # calculating the step function for the whole series
    step_func = aggregate_step_amount(
        orderbook, datetime(2019, 1, 3, 7), datetime(2019, 1, 3, 18)
    )
    assert step_func == [
        [datetime(2019, 1, 3, 9, 0), -992.0],
        [datetime(2019, 1, 3, 13, 0), -992.0],
        [datetime(2019, 1, 3, 17, 0), 0.0],
    ]
    # this returns the bids in a minimal representation


def test_aggregate_step_amount_block_bid():
    # create a 3-hour block bid from 00:00 to 03:00 with accepted volumes 1, 2, 3
    index = pd.date_range(start=datetime(2020, 1, 1, 0), periods=3, freq="1h")
    accepted = {dt: i + 1 for i, dt in enumerate(index)}  # {00:00→1, 01:00→2, 02:00→3}
    orderbook = [
        {
            "start_time": index[0],
            "end_time": index[-1] + timedelta(hours=1),  # 00:00→03:00
            "only_hours": None,
            "accepted_volume": accepted,
        },
    ]

    # aggregate over the full interval
    result = aggregate_step_amount(
        orderbook,
        begin=datetime(2020, 1, 1, 0),
        end=datetime(2020, 1, 1, 4),
    )

    # we expect:
    # at 00:00 →  1
    # at 01:00 →  2 (1 removed, 2 added ⇒ 2)
    # at 02:00 →  3 (2 removed, 3 added ⇒ 3)
    # at 03:00 →  0 (3 removed ⇒ 0)
    expected = [
        [pd.Timestamp(2020, 1, 1, 0), 1.0],
        [pd.Timestamp(2020, 1, 1, 1), 2.0],
        [pd.Timestamp(2020, 1, 1, 2), 3.0],
        [pd.Timestamp(2020, 1, 1, 3), 0.0],
    ]

    assert result == expected


def test_mixed_block_and_simple_bid():
    # Block bid 00→02h, volumes 5, 5
    idx = pd.date_range("2020-01-01 00:00", periods=2, freq="1h")
    accepted = {ts: 5.0 for ts in idx}
    bb = {
        "start_time": idx[0],
        "end_time": idx[-1] + timedelta(hours=1),
        "only_hours": None,
        "accepted_volume": accepted,
    }
    # Simple bid 01→03h, volume 3
    sb = {
        "start_time": datetime(2020, 1, 1, 1),
        "end_time": datetime(2020, 1, 1, 3),
        "only_hours": None,
        "accepted_volume": 3.0,
    }

    result = aggregate_step_amount(
        [bb, sb], begin=datetime(2020, 1, 1, 0), end=datetime(2020, 1, 1, 4)
    )

    # Expected step-function:
    # 00:00 →  5.0
    # 01:00 →  5.0 + 3.0 = 8.0
    # 02:00 →  0.0 + 3.0 = 3.0  (block bid ends)
    # 03:00 →  0.0              (simple bid ends)
    expected = [
        [pd.Timestamp("2020-01-01 00:00"), 5.0],
        [pd.Timestamp("2020-01-01 01:00"), 8.0],
        [pd.Timestamp("2020-01-01 02:00"), 3.0],
        [pd.Timestamp("2020-01-01 03:00"), 0.0],
    ]

    assert result == expected


def test_initializer():
    class Test:
        @initializer
        def __init__(self, test: str, test2: str = "test2str"):
            pass

    t = Test("teststr")
    assert t.test == "teststr"
    assert t.test2 == "test2str"


def test_sep_block_orders():
    start = datetime(2020, 1, 1)
    end = datetime(2020, 1, 2)
    index = pd.date_range(start, end - pd.Timedelta("1h"), freq="1h")
    orderbook = [
        {
            "start_time": start,
            "end_time": end,
            "volume": {i: 50 for i in index},
            "price": 120,
            "agent_addr": "block1",
            "only_hours": None,
            "accepted_volume": {i: 0 for i in index},
            "accepted_price": {i: None for i in index},
            "bid_type": "BB",
            "bid_id": "block1_1",
        },
        {
            "start_time": start,
            "end_time": end,
            "volume": 60,
            "price": {i: 110 for i in index},
            "agent_addr": "block1",
            "only_hours": None,
            "accepted_volume": {i: 0 for i in index},
            "accepted_price": {i: None for i in index},
            "bid_type": "BB",
        },
        {
            "start_time": start,
            "end_time": end,
            "volume": 80,
            "price": 58,
            "agent_addr": "gen1",
            "only_hours": None,
            "accepted_volume": 0,
            "accepted_price": None,
            "bid_type": "SB",
            "bid_id": "gen1_1",
        },
    ]
    index = pd.date_range(start, end - pd.Timedelta("1h"), freq="4h")
    orderbook.append(
        {
            "start_time": start,
            "end_time": end,
            "volume": 50,
            "price": {i: 110 for i in index},
            "agent_addr": "mpb1",
            "only_hours": None,
            "accepted_volume": {i: 0 for i in index},
            "accepted_price": {i: None for i in index},
            "bid_type": "MPB",
            "bid_id": "mpb1_1",
        },
    )
    assert len(orderbook) == 4
    orderbook = separate_orders(orderbook)
    assert len(orderbook) == 55
    for order in orderbook:
        assert True not in [isinstance(order[key], dict) for key in order.keys()]


def test_get_products_index():
    index_1 = pd.date_range(
        start=datetime(2020, 1, 1, 0), end=datetime(2020, 1, 1, 5), freq="1h"
    )
    index_2 = pd.date_range(
        start=datetime(2020, 1, 1, 0), end=datetime(2020, 1, 1, 7), freq="1h"
    )
    orderbook = [
        {
            "start_time": datetime(2020, 1, 1, 0),
            "end_time": datetime(2020, 1, 1, 5),
            "volume": {i: 50 for i in index_1},
            "price": 120,
            "agent_addr": "block1",
            "only_hours": None,
            "accepted_volume": {i: 0 for i in index_1},
            "accepted_price": {i: None for i in index_1},
            "bid_type": "BB",
            "bid_id": "block1_1",
        },
        {
            "start_time": datetime(2020, 1, 1, 0),
            "end_time": datetime(2020, 1, 1, 7),
            "volume": 60,
            "price": {i: 110 for i in index_2},
            "agent_addr": "block1",
            "only_hours": None,
            "accepted_volume": {i: 0 for i in index_2},
            "accepted_price": {i: None for i in index_2},
            "bid_type": "BB",
        },
        {
            "start_time": datetime(2020, 1, 1, 23),
            "end_time": datetime(2020, 1, 2, 0),
            "volume": 80,
            "price": 58,
            "agent_addr": "gen1",
            "only_hours": None,
            "accepted_volume": 0,
            "accepted_price": None,
            "bid_type": "SB",
            "bid_id": "gen1_1",
        },
    ]
    assert len(orderbook) == 3
    products_index = get_products_index(orderbook)
    assert len(products_index) == 24


@patch("matplotlib.pyplot.show")
def test_plot_function(mock_pyplot):
    plot_orderbook([], [])


@patch("matplotlib.pyplot.show")
def test_visualize_function(mock_pyplot):
    orderbook = create_orderbook()
    i = -1
    for o in orderbook:
        o["link"] = i
        o["block_id"] = i + 1
        i += 1
    visualize_orderbook(orderbook)


def test_broken_timestamps():
    # timestamp is not in UTC, but is timezone-independent
    # in general, we expect timestamps to be unix-epoch timestamps
    unix_start = datetime(1970, 1, 1)

    unix_epoch_start = datetime.fromtimestamp(0)  # tz-ok: shows the local time pitfall
    true_unix_epoch_start = unix_start
    # the local UTC offset at the epoch itself - offsets change over time
    # (e.g. Pacific/Chatham was UTC+12:45 in 1970 but UTC+13:45 in January 2020)
    offset = datetime.fromtimestamp(0, tz=UTC).astimezone().utcoffset()
    # this should be 1970-01-01-00-00 but it isn't (when run in CET locale)
    # so we always have this offset
    assert true_unix_epoch_start + offset == unix_epoch_start
    # however, we want to have everything in UTC
    # so we need this approach to get a datetime
    assert unix_start == datetime.fromtimestamp(0, tz=UTC).replace(tzinfo=None)
    # and for the utc timestamp
    assert 0 == calendar.timegm(unix_start.utctimetuple())

    # pandas fromtimestamp has this problem too:
    assert offset + unix_start == pd.Timestamp.fromtimestamp(0)  # tz-ok

    # though this can work
    assert unix_start == pd.Timestamp(0)

    # the other way works with pandas
    assert pd.Timestamp(unix_start).timestamp() == 0  # tz-ok: pandas uses UTC


def test_timestamp2datetime():
    unix_start = datetime(1970, 1, 1)
    assert unix_start == timestamp2datetime(0)


def test_datetime2timestamp():
    unix_start = datetime(1970, 1, 1)
    assert 0 == datetime2timestamp(unix_start)


def test_parse_duration():
    assert parse_duration("24h") == timedelta(days=1)
    assert parse_duration("1d") == timedelta(days=1)
    assert parse_duration("12h") == timedelta(hours=12)
    assert parse_duration("0.25h") == timedelta(minutes=15)
    assert parse_duration("15m") == timedelta(minutes=15)
    assert parse_duration("1m") == timedelta(minutes=1)
    assert parse_duration("10s") == timedelta(seconds=10)
    with pytest.raises(ValueError):
        parse_duration("1")
    with pytest.raises(ValueError):
        parse_duration("100ms")


def test_solver_available():
    assert get_supported_solver_pyomo() == "appsi_highs"
    assert get_supported_solver_pyomo("unknown_solver") == "appsi_highs"


def test_solver_unavailable(monkeypatch):
    monkeypatch.setattr("assume.common.utils.check_available_solvers", lambda *args: [])
    with pytest.raises(RuntimeError):
        get_supported_solver_pyomo()


def test_min_max_scale():
    # Default out_min/out_max: scales to [0, 1]
    assert min_max_scale(5.0, in_min=0, in_max=10) == 0.5
    assert min_max_scale(0.0, in_min=0, in_max=10) == 0.0
    assert min_max_scale(10.0, in_min=0, in_max=10) == 1.0

    # Custom output range: scale [0, 10] → [1, 3], x=5 → 2.0
    assert min_max_scale(5.0, in_min=0, in_max=10, out_min=1, out_max=3) == 2.0

    # Edge case: in_min == in_max → returns midpoint of output range
    assert min_max_scale(5.0, in_min=5, in_max=5) == 0.5

    # Edge case: val is outside the input range → raises ValueError
    with pytest.raises(ValueError):
        min_max_scale(15.0, in_min=0, in_max=10)


def test_load_index_file():
    path = Path("./tests/fixtures/forecast_init/demand_df.csv")

    index = pd.date_range("2019-01-01 8:00", periods=3, freq="h")
    df = load_index_file(path, index)
    assert len(df) == 3

    index = pd.date_range("2019-01-01 8:00", periods=7, freq="h")
    df = load_index_file(path, index)
    assert len(df) == 7

    index = pd.date_range("2019-01-01 8:00", periods=12, freq="h")
    df = load_index_file(path, index)
    assert df is None

    invalid_path = Path("./tests/fixtures/forecast_init/invalid")

    index = pd.date_range("2019-01-01", periods=36, freq="h")
    df = load_index_file(invalid_path, index)
    assert df is None


def test_sum_line_capacities_with_s_max_pu():
    lines = pd.DataFrame(
        {
            "bus0": ["B1", "B2"],
            "bus1": ["B2", "B3"],
            "s_nom": [100.0, 200.0],
            "s_max_pu": [1.0, 0.8],
            "s_nom_forward": [None, 180.0],
            "s_nom_reverse": [None, 190.0],
        },
        index=["L1", "L2"],
    )

    incidence_matrix = pd.DataFrame(index=["B1", "B2", "B3"], columns=["L1", "L2"])

    result = sum_line_capacities(lines, incidence_matrix)

    assert "cap_forward" in result.columns
    assert "cap_reverse" in result.columns
    assert "s_max_pu" in result.columns
    assert list(result.index) == ["L1", "L2"]

    assert result.at["L1", "cap_forward"] == 100.0
    assert result.at["L1", "cap_reverse"] == 100.0
    assert result.at["L1", "s_max_pu"] == 1.0

    assert result.at["L2", "cap_forward"] == 180.0
    assert result.at["L2", "cap_reverse"] == 190.0
    assert result.at["L2", "s_max_pu"] == 0.8


def test_sum_line_capacities_zonal_aggregation():
    lines = pd.DataFrame(
        {
            "bus0": ["B1", "B2", "B3"],
            "bus1": ["B2", "B4", "B4"],
            "s_nom": [100.0, 50.0, 50.0],
        },
        index=["L1", "L2", "L3"],
    )

    node_mapping = {"B1": "Z1", "B2": "Z1", "B3": "Z2", "B4": "Z2"}

    incidence_matrix = pd.DataFrame(
        index=["Z1", "Z2"], columns=["Z1_Z1", "Z1_Z2", "Z2_Z2"]
    )

    result = sum_line_capacities(lines, incidence_matrix, node_mapping=node_mapping)

    assert list(result.index) == ["Z1_Z1", "Z1_Z2", "Z2_Z2"]
    assert result.at["Z1_Z1", "cap_forward"] == 100.0
    assert result.at["Z1_Z2", "cap_forward"] == 50.0
    assert result.at["Z2_Z2", "cap_forward"] == 50.0


def test_node_zone_mapping_is_shared_with_incidence_matrix():
    buses = pd.DataFrame({"zone_id": ["Z1", "Z1", "Z2"]}, index=["B1", "B2", "B3"])
    lines = pd.DataFrame(
        {"bus0": ["B1", "B2"], "bus1": ["B2", "B3"]}, index=["L1", "L2"]
    )

    assert get_node_to_zone(buses, "zone_id") == {
        "B1": "Z1",
        "B2": "Z1",
        "B3": "Z2",
    }
    assert get_node_to_zone(buses) == {"B1": "B1", "B2": "B2", "B3": "B3"}
    assert get_node_to_zone(None) is None

    incidence = create_incidence_matrix(lines, buses, zones_id="zone_id")
    assert list(incidence.index) == ["Z1", "Z2"]
    assert incidence.loc["Z1", "L1"] == 0
    assert incidence.loc["Z1", "L2"] == -1
    assert incidence.loc["Z2", "L2"] == 1


def test_sum_line_capacities_aggregates_s_max_pu_by_capacity_weight():
    lines = pd.DataFrame(
        {
            "bus0": ["B1", "B3"],
            "bus1": ["B2", "B4"],
            "s_nom": [100.0, 50.0],
            "s_max_pu": [1.0, 0.5],
        },
        index=["L1", "L2"],
    )

    node_mapping = {"B1": "Z1", "B2": "Z2", "B3": "Z1", "B4": "Z2"}
    incidence_matrix = pd.DataFrame(index=["Z1", "Z2"], columns=["Z1_Z2"])

    result = sum_line_capacities(lines, incidence_matrix, node_mapping=node_mapping)

    assert result.at["Z1_Z2", "cap_forward"] == 150.0
    assert result.at["Z1_Z2", "cap_reverse"] == 150.0
    assert result.at["Z1_Z2", "s_max_pu"] == (100.0 * 1.0 + 50.0 * 0.5) / 150.0


def test_sum_line_capacities_fallback_and_reverse():
    lines = pd.DataFrame(
        {
            "bus0": ["B1", "B2"],
            "bus1": ["B2", "B3"],
            "s_nom": [30.0, 40.0],
            "s_nom_forward": [30.0, 40.0],
            "s_nom_reverse": [10.0, 20.0],
        },
        index=["L1", "L2"],
    )

    incidence_matrix = pd.DataFrame(columns=["B2_B1", "Link_B2_B3_fallback"])

    result = sum_line_capacities(lines, incidence_matrix)

    # For edge B2_B1 (reversed relative to L1: B1->B2):
    # forward on B2_B1 is B2->B1 (which is reverse on L1 = 10.0)
    # reverse on B2_B1 is B1->B2 (which is forward on L1 = 30.0)
    assert result.at["B2_B1", "cap_forward"] == 10.0
    assert result.at["B2_B1", "cap_reverse"] == 30.0

    # For Link_B2_B3_fallback (B2 precedes B3, matching L2: B2->B3):
    # forward on Link_B2_B3 is B2->B3 (forward on L2 = 40.0)
    # reverse on Link_B2_B3 is B3->B2 (reverse on L2 = 20.0)
    assert result.at["Link_B2_B3_fallback", "cap_forward"] == 40.0
    assert result.at["Link_B2_B3_fallback", "cap_reverse"] == 20.0


if __name__ == "__main__":
    test_convert_rrule()
    test_available_products()
    test_plot_function()
    test_make_market_config()
    test_initializer()
    test_sep_block_orders()
    test_aggregate_step_amount()
    test_sum_line_capacities_with_s_max_pu()
    test_sum_line_capacities_zonal_aggregation()
    test_sum_line_capacities_fallback_and_reverse()
