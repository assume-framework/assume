# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

from datetime import datetime

import pandas as pd
import pytest

from assume.common.base import SupportsMinMax, SupportsMinMaxCharge
from assume.common.forecaster import UnitForecaster


def test_minmax():
    index = pd.date_range("2022-01-01", periods=24, freq="h")
    forecaster = UnitForecaster(index, availability=1, market_prices={"EOM": 50})

    mm = SupportsMinMax(
        id="Test",
        unit_operator="TestOperator",
        technology="TestTechnology",
        bidding_strategies={},
        forecaster=forecaster,
        node="empty",
    )

    mm.ramp_down = 200  # MW/timestep
    mm.ramp_up = 400  # MW/timestep
    mm.max_power = 1000
    mm.min_power = 200

    # stay turned off
    assert (
        mm.calculate_ramp(
            op_time=1, previous_power=0, requested_power=0, current_power=0
        )
        == 0
    )
    # ramp up only possible to min_power
    assert (
        mm.calculate_ramp(
            op_time=1, previous_power=0, requested_power=190, current_power=0
        )
        == 200
    )
    # ramp up 400
    assert (
        mm.calculate_ramp(
            op_time=1, previous_power=0, requested_power=1200, current_power=0
        )
        == 400
    )
    # should not ramp up, if max_power already sold
    assert (
        mm.calculate_ramp(
            op_time=1, previous_power=0, requested_power=800, current_power=400
        )
        == 0
    )
    # ramp up to 800
    assert (
        mm.calculate_ramp(
            op_time=1, previous_power=400, requested_power=1200, current_power=0
        )
        == 800
    )
    # ramp up to max_power
    assert (
        mm.calculate_ramp(
            op_time=1, previous_power=800, requested_power=1200, current_power=0
        )
        == mm.max_power
    )
    # can't sell more if already sold
    assert (
        mm.calculate_ramp(
            op_time=1, previous_power=800, requested_power=1200, current_power=1000
        )
        == 0
    )

    # reduce output
    assert (
        mm.calculate_ramp(
            op_time=1, previous_power=1000, requested_power=800, current_power=0
        )
        == 800
    )
    # use float
    assert (
        mm.calculate_ramp(
            op_time=1, previous_power=800, requested_power=753.2, current_power=0
        )
        == 753.2
    )
    # check ramp down constraint
    assert (
        mm.calculate_ramp(
            op_time=1, previous_power=800, requested_power=500, current_power=0
        )
        == 600
    )

    assert (
        mm.calculate_ramp(
            op_time=1, previous_power=800, requested_power=500, current_power=0
        )
        == 600
    )
    # check min_operating_time constraint
    mm.min_operating_time = 2
    mm.outputs["energy"][mm.index[0]] = 0
    mm.outputs["energy"][mm.index[1]] = 200
    op_time = mm.get_operation_time(mm.index[2])

    assert op_time == 1
    assert (
        mm.calculate_ramp(
            op_time=op_time, previous_power=200, requested_power=0, current_power=0
        )
        == 200
    )
    assert (
        mm.calculate_ramp(
            op_time=op_time, previous_power=200, requested_power=400, current_power=0
        )
        == 400
    )

    # check min_down_time constraint
    mm.min_down_time = 2
    mm.outputs["energy"][mm.index[2]] = 0
    op_time = mm.get_operation_time(mm.index[3])

    assert op_time == -1
    assert (
        mm.calculate_ramp(
            op_time=op_time, previous_power=0, requested_power=400, current_power=0
        )
        == 0
    )
    assert (
        mm.calculate_ramp(
            op_time=op_time, previous_power=0, requested_power=0, current_power=0
        )
        == 0
    )


@pytest.mark.parametrize(
    "op_time, previous, requested, sold, available, expected",
    [
        # running on a sold schedule: no additional minimum power
        (2, 600, 0, 600, 1000, 0),
        # nothing sold: stay on until the minimum operating time is reached, then shut down
        (2, 200, 0, 0, 1000, 200),
        (40, 200, 0, 0, 1000, 0),
        # the request is additional to the sold power, both together are limited by the ramp
        (2, 600, 400, 600, 1000, 100),
        # less than the minimum power overrides ramp and minimum operating time
        (2, 600, 0, 0, 150, 0),
        # derating to 300 MW
        (2, 1000, 100, 200, 300, 100),
    ],
)
def test_ramp_with_sold_and_available_power(
    op_time, previous, requested, sold, available, expected
):
    """A plant of 200 to 1000 MW with ramps of 100 MW per time step."""
    unit = SupportsMinMax(
        id="test_unit",
        unit_operator="test_operator",
        technology="base",
        bidding_strategies={},
        forecaster=UnitForecaster(pd.date_range("2022-01-01", periods=4, freq="h")),
        node="empty",
    )
    unit.min_power, unit.max_power = 200, 1000
    unit.ramp_up = unit.ramp_down = 100
    unit.min_operating_time = unit.min_down_time = 32
    power = unit.calculate_ramp(op_time, previous, requested, sold, available)
    assert power == expected


def test_minmaxcharge_no_simultaneous_charge_discharge_ramping():
    index = pd.date_range("2022-01-01", periods=24, freq="h")
    forecaster = UnitForecaster(index, market_prices={"EOM": 50})

    mmc = SupportsMinMaxCharge(
        id="Test",
        unit_operator="TestOperator",
        technology="TestTechnology",
        bidding_strategies={},
        forecaster=forecaster,
        node="empty",
    )

    mmc.ramp_down_charge = -100  # MW/timestep
    mmc.ramp_down_discharge = 100  # MW/timestep
    mmc.ramp_up_charge = -100  # MW/timestep
    mmc.ramp_up_discharge = 100  # MW/timestep
    mmc.max_power_charge = -1000
    mmc.max_power_discharge = 1000
    mmc.min_power_charge = 0
    mmc.min_power_discharge = 0
    mmc.simultaneous_charge_discharge_ramping = False

    # stay turned off
    assert (
        mmc.calculate_ramp_charge(
            previous_power=0, requested_power_charge=0, current_power=0
        )
        == 0
    )

    # stay turned off
    assert (
        mmc.calculate_ramp_discharge(
            previous_power=0, requested_power_discharge=0, current_power=0
        )
        == 0
    )

    # calculate ramping
    # should be previous_power + 100
    assert mmc.calculate_ramp_discharge(0, 992, 0) == 100
    assert mmc.calculate_ramp_discharge(-10, 992, 0) == 90

    assert mmc.calculate_ramp_charge(-10, -200, 0) == -110

    # check correct behavior of approximated net ramping speed when simultaneous charge and discharge ramping is not allowed
    mmc.ramp_up_discharge = 50  # MW/timestep
    assert mmc.calculate_ramp_discharge(-10, 992, 0) == 65


def test_minmaxcharge_simultaneous_charge_discharge_ramping():
    index = pd.date_range("2022-01-01", periods=24, freq="h")
    forecaster = UnitForecaster(index, market_prices={"EOM": 50})

    mmc = SupportsMinMaxCharge(
        id="Test",
        unit_operator="TestOperator",
        technology="TestTechnology",
        bidding_strategies={},
        forecaster=forecaster,
        node="empty",
    )

    mmc.ramp_down_charge = -100  # MW/timestep
    mmc.ramp_down_discharge = 100  # MW/timestep
    mmc.ramp_up_charge = -100  # MW/timestep
    mmc.ramp_up_discharge = 100  # MW/timestep
    mmc.max_power_charge = -1000
    mmc.max_power_discharge = 1000
    mmc.min_power_charge = 0
    mmc.min_power_discharge = 0
    mmc.simultaneous_charge_discharge_ramping = True

    # stay turned off
    assert (
        mmc.calculate_ramp_charge(
            previous_power=0, requested_power_charge=0, current_power=0
        )
        == 0
    )

    # stay turned off
    assert (
        mmc.calculate_ramp_discharge(
            previous_power=0, requested_power_discharge=0, current_power=0
        )
        == 0
    )

    # calculate ramping
    # should be previous_power + 100
    assert mmc.calculate_ramp_discharge(0, 992, 0) == 100
    # should be 0 + 100, as simultaneous charge and discharge ramping is allowed
    assert mmc.calculate_ramp_discharge(-10, 992, 0) == 100

    assert mmc.calculate_ramp_charge(-10, -200, 0) == -110


def test_current_power_commitment_charge_discharge_ramping():
    index = pd.date_range("2022-01-01", periods=24, freq="h")
    forecaster = UnitForecaster(index, market_prices={"EOM": 50})

    mmc = SupportsMinMaxCharge(
        id="Test",
        unit_operator="TestOperator",
        technology="TestTechnology",
        bidding_strategies={},
        forecaster=forecaster,
        node="empty",
    )

    mmc.ramp_down_charge = -100  # MW/timestep
    mmc.ramp_down_discharge = 100  # MW/timestep
    mmc.ramp_up_charge = -100  # MW/timestep
    mmc.ramp_up_discharge = 100  # MW/timestep
    mmc.max_power_charge = -1000
    mmc.max_power_discharge = 1000
    mmc.min_power_charge = 0
    mmc.min_power_discharge = 0
    mmc.simultaneous_charge_discharge_ramping = True

    # current_power already uses part of the available ramp
    assert mmc.calculate_ramp_discharge(0, 992, 40) == 60
    assert mmc.calculate_ramp_charge(0, -992, -40) == -60

    # with previous_power != 0
    assert mmc.calculate_ramp_discharge(60, 992, 40) == 120
    assert mmc.calculate_ramp_charge(-60, -992, -40) == -120
    assert mmc.calculate_ramp_discharge(-60, 992, 40) == 60
    assert mmc.calculate_ramp_charge(60, -992, -40) == -60

    # current power committed in different direction than requested power, should use full ramp
    assert mmc.calculate_ramp_discharge(0, 992, -40) == 140
    assert mmc.calculate_ramp_charge(0, -992, 40) == -140

    # with previous_power != 0
    assert mmc.calculate_ramp_discharge(60, 992, -40) == 200
    assert mmc.calculate_ramp_charge(60, -992, 40) == -140
    assert mmc.calculate_ramp_charge(-60, -992, 40) == -200
    assert mmc.calculate_ramp_discharge(-60, 992, -40) == 140

    mmc.simultaneous_charge_discharge_ramping = False

    # current_power already uses part of the available ramp
    assert mmc.calculate_ramp_discharge(0, 992, 40) == 60
    assert mmc.calculate_ramp_charge(0, -992, -40) == -60

    # with previous_power != 0
    assert mmc.calculate_ramp_discharge(60, 992, 40) == 120
    assert mmc.calculate_ramp_charge(-60, -992, -40) == -120
    assert (
        mmc.calculate_ramp_discharge(-60, 992, 40) == 0
    )  # bid of 40 already uses full net ramp
    assert (
        mmc.calculate_ramp_charge(60, -992, -40) == 0
    )  # bid of -40 already uses full net ramp

    # current power committed in different direction than requested power, should use full ramp
    assert mmc.calculate_ramp_discharge(0, 992, -40) == 140
    assert mmc.calculate_ramp_charge(0, -992, 40) == -140

    # with previous_power != 0
    assert (
        mmc.calculate_ramp_discharge(60, 992, -40) == 200
    )  # -40 is already infeasible, but anyway
    assert mmc.calculate_ramp_charge(60, -992, 40) == -80
    assert (
        mmc.calculate_ramp_charge(-60, -992, 40) == -200
    )  # 40 is already infeasible, but anyway
    assert mmc.calculate_ramp_discharge(-60, 992, -40) == 80

    # current power committed in different direction than requested power, should use full ramp
    assert mmc.calculate_ramp_discharge(0, 992, -60) == 160
    assert mmc.calculate_ramp_charge(0, -992, 60) == -160

    # with previous_power != 0
    assert (
        mmc.calculate_ramp_discharge(60, 992, -60) == 220
    )  # -60 is already infeasible, but anyway
    assert mmc.calculate_ramp_charge(60, -992, 60) == -100
    assert (
        mmc.calculate_ramp_charge(-60, -992, 60) == -220
    )  # 60 is already infeasible, but anyway
    assert mmc.calculate_ramp_discharge(-60, 992, -60) == 100


def test_switched_ramp_method_call_raises():
    index = pd.date_range("2022-01-01", periods=24, freq="h")
    forecaster = UnitForecaster(index, market_prices={"EOM": 50})
    mmc = SupportsMinMaxCharge(
        id="Test",
        unit_operator="TestOperator",
        technology="TestTechnology",
        bidding_strategies={},
        forecaster=forecaster,
        node="empty",
    )

    mmc.ramp_down_charge = -100 / 60
    mmc.ramp_down_discharge = 100 / 60
    mmc.ramp_up_charge = -100 / 60
    mmc.ramp_up_discharge = 100 / 60
    mmc.max_power_charge = -1000
    mmc.max_power_discharge = 1000
    mmc.simultaneous_charge_discharge_ramping = False

    with pytest.raises(
        ValueError,
        match="requested_power_discharge=-50 must be positive or zero for unit Test",
    ):
        mmc.calculate_ramp_discharge(0, -50, 0)
    with pytest.raises(
        ValueError,
        match="requested_power_charge=50 must be negative or zero for unit Test",
    ):
        mmc.calculate_ramp_charge(0, 50, 0)


def test_minmaxcharge_unconstrained():
    index = pd.date_range("2022-01-01", periods=24, freq="h")
    forecaster = UnitForecaster(index, market_prices={"EOM": 50})

    mmc = SupportsMinMaxCharge(
        id="Test",
        unit_operator="TestOperator",
        technology="TestTechnology",
        bidding_strategies={},
        forecaster=forecaster,
        node="empty",
    )

    # 1. when ramp is undefined, it should not create constraints
    # 2. charging ramps are negative, discharging ramps are positive

    mmc.max_power_charge = -1000  # MW
    mmc.max_power_discharge = 1000  # MW
    # ramp constraints
    mmc.ramp_up_charge = -2000  # MW/timestep
    mmc.ramp_down_charge = -2000  # MW/timestep
    mmc.ramp_up_discharge = 2000  # MW/timestep
    mmc.ramp_down_discharge = 2000  # MW/timestep
    # min power
    mmc.min_power_charge = -0
    mmc.min_power_discharge = 0
    mmc.simultaneous_charge_discharge_ramping = False

    # calculate ramping
    # should be previous_power + requested power, as ramping is not constraining
    assert mmc.calculate_ramp_discharge(0, 992, 0) == 992
    assert mmc.calculate_ramp_discharge(-10, 992, 0) == 992

    assert mmc.calculate_ramp_charge(0, -992, 0) == -992
    assert mmc.calculate_ramp_charge(-10, -992, 0) == -992


def test_minmax_operationtime():
    index = pd.date_range(
        start=datetime(2023, 7, 1), end=datetime(2023, 7, 2), freq="1h"
    )
    forecaster = UnitForecaster(index, market_prices={"EOM": 50})

    mm = SupportsMinMax(
        id="Test",
        unit_operator="TestOperator",
        technology="TestTechnology",
        bidding_strategies={},
        forecaster=forecaster,
        node="empty",
    )

    mm.outputs["energy"] += 500
    mm.min_down_time = 4
    mm.min_operating_time = 4
    runtime = mm.get_operation_time(datetime(2023, 7, 2))
    assert runtime > 0

    mm.outputs["energy"].iloc[-4:] = 0
    runtime = mm.get_operation_time(datetime(2023, 7, 2))
    assert runtime == -3

    mm.outputs["energy"].iloc[-2:] = 1000
    runtime = mm.get_operation_time(datetime(2023, 7, 2))
    assert runtime == 1

    mm.outputs["energy"].iloc[:] = 400
    mm.outputs["energy"].iloc[-1:] = 0
    runtime = mm.get_operation_time(datetime(2023, 7, 2))
    assert runtime == 4
