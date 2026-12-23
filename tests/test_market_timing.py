# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

from datetime import datetime, timedelta
from pathlib import Path

import dateutil.rrule as rr
import pytest
import yaml
from dateutil.relativedelta import relativedelta as rd

from assume.common.market_objects import MarketConfig, MarketProduct
from assume.common.market_timing import check_market_timing, render_market_timing
from assume.scenario.loader_csv import load_market_configs
from assume_cli.cli import market_cli

# the diagrams are printed in each test, pytest shows them if a test fails
start = datetime(2019, 1, 1)


def daily_market(market_id, first_opening, opening_hours, first_delivery_hours):
    """A market opening daily, trading 24 hourly products."""
    return MarketConfig(
        market_id=market_id,
        opening_hours=rr.rrule(
            rr.DAILY, dtstart=first_opening, until=start + timedelta(days=3)
        ),
        opening_duration=timedelta(hours=opening_hours),
        market_products=[
            MarketProduct(rd(hours=1), 24, rd(hours=first_delivery_hours))
        ],
    )


def test_valid_setup():
    """
    Setup as in example_01d: the day-ahead market is cleared at 20:00,
    redispatch opens afterwards at 21:00 with the day-ahead results available.
    Both markets are cleared before their delivery starts at 00:00.
    """
    configs = [
        daily_market("EOM", start, opening_hours=20, first_delivery_hours=24),
        daily_market(
            "redispatch",
            start + timedelta(hours=21),
            opening_hours=2,
            first_delivery_hours=3,
        ),
    ]
    text = render_market_timing(configs, use_ascii=True)
    print(text)

    assert check_market_timing(configs) == []
    assert "EOM" in text and "redispatch" in text
    assert "WARNING" not in text and "ERROR" not in text


def test_opening_while_other_market_is_cleared():
    """
    The day-ahead market is cleared at 12:00, redispatch opens at the same time.
    As agents bid directly on opening, the day-ahead results are not available yet,
    although redispatch trades the same delivery hours, so a warning is raised.
    """
    configs = [
        daily_market("EOM", start, opening_hours=12, first_delivery_hours=12),
        daily_market(
            "redispatch",
            start + timedelta(hours=12),
            opening_hours=1,
            first_delivery_hours=1,
        ),
    ]
    text = render_market_timing(configs, use_ascii=True)
    print(text)

    issues = check_market_timing(configs)
    assert [(i.level, i.market_id, i.opening) for i in issues] == [
        ("warning", "redispatch", datetime(2019, 1, 1, 12))
    ]
    # the clash is shown in the graph and the warning is printed below
    assert "timing clashes" in text
    assert "WARNING" in text


def test_opening_while_other_market_is_cleared_for_other_delivery():
    """
    Same as above, but redispatch trades the day after the cleared day-ahead hours.
    The day-ahead results are not needed, so the same time opening is fine.
    """
    configs = [
        daily_market("EOM", start, opening_hours=12, first_delivery_hours=12),
        daily_market(
            "redispatch",
            start + timedelta(hours=12),
            opening_hours=1,
            first_delivery_hours=48,
        ),
    ]
    print(render_market_timing(configs, use_ascii=True))

    assert check_market_timing(configs) == []


def test_bidding_after_delivery_started():
    """
    The market is cleared at 13:00, but its delivery already starts at 12:00.
    This is physically impossible and an error.
    """
    configs = [daily_market("EOM", start, opening_hours=13, first_delivery_hours=12)]
    print(render_market_timing(configs, use_ascii=True))

    issues = check_market_timing(configs)
    assert [(i.level, i.market_id, i.clash_start, i.clash_end) for i in issues] == [
        ("error", "EOM", datetime(2019, 1, 1, 12), datetime(2019, 1, 1, 13))
    ]


def test_opening_while_other_market_is_open():
    """
    Redispatch opens at 11:00, but the day-ahead market is only cleared at 12:00.
    Bids are sent on opening, so they cannot use the day-ahead results.
    """
    configs = [
        daily_market("EOM", start, opening_hours=12, first_delivery_hours=24),
        daily_market(
            "redispatch",
            start + timedelta(hours=11),
            opening_hours=2,
            first_delivery_hours=13,
        ),
    ]
    issues = check_market_timing(configs)
    assert [(i.level, i.market_id, i.clash_start, i.clash_end) for i in issues] == [
        ("warning", "redispatch", datetime(2019, 1, 1, 11), datetime(2019, 1, 1, 12))
    ]

    # opening after the clearing is fine
    configs[1].opening_hours = rr.rrule(
        rr.DAILY,
        dtstart=start + timedelta(hours=13),
        until=start + timedelta(days=3),
    )
    configs[1].market_products[0].first_delivery = rd(hours=11)
    assert check_market_timing(configs) == []


@pytest.mark.parametrize(
    "first_type, second_type, issue_count",
    [
        ("energy", "capacity_pos", 1),
        ("energy", "energy", 1),
        # positive and negative reserve do not use the same capacity
        ("capacity_pos", "capacity_neg", 0),
    ],
)
def test_markets_opening_at_the_same_time(first_type, second_type, issue_count):
    """Both markets are bid without the result of the other, reported once per opening."""
    configs = [
        daily_market("first", start, opening_hours=12, first_delivery_hours=24),
        daily_market("second", start, opening_hours=11, first_delivery_hours=24),
    ]
    configs[0].product_type = first_type
    configs[1].product_type = second_type

    issues = check_market_timing(configs)
    assert [i.market_id for i in issues] == ["second"] * issue_count


def intraday_and_day_ahead(lead_time):
    """
    Day-ahead cleared at 12:00 for the next day and an intraday market with one product
    per hour, which is cleared the given time before its delivery.
    """
    return [
        daily_market("EOM", start, opening_hours=12, first_delivery_hours=24),
        MarketConfig(
            market_id="ID",
            opening_hours=rr.rrule(
                rr.HOURLY,
                dtstart=start + timedelta(minutes=30) - lead_time,
                until=start + timedelta(days=3),
            ),
            opening_duration=timedelta(minutes=30),
            market_products=[
                MarketProduct(
                    rd(hours=1), 1, rd(minutes=30) + rd(seconds=lead_time.seconds)
                )
            ],
        ),
    ]


@pytest.mark.parametrize(
    "lead_time, product_type, warning",
    [
        # intraday is cleared at 12:00 for the delivery from 12:00 on, together with the
        # day-ahead market: the hour is already executed before the intraday volume is added
        (timedelta(0), "energy", True),
        # real markets are cleared before the delivery
        (timedelta(minutes=15), "energy", False),
        # reserve capacity does not change the energy output
        (timedelta(0), "capacity_pos", False),
    ],
)
def test_clearing_at_delivery_start_with_other_market(lead_time, product_type, warning):
    configs = intraday_and_day_ahead(lead_time)
    configs[1].product_type = product_type
    issues = check_market_timing(configs)
    assert [(i.level, i.market_id, i.clash_start) for i in issues] == [
        ("warning", "ID", datetime(2019, 1, 1, 12))
    ] * warning
    assert all("delivery starts" in issue.message for issue in issues)


def test_one_warning_for_several_markets_cleared_at_delivery_start():
    configs = [
        daily_market(name, start, opening_hours=12, first_delivery_hours=12)
        for name in ("A", "B", "C")
    ]
    issues = check_market_timing(configs, start, start + timedelta(days=1))
    labels = [i.label for i in issues if "clears at delivery" in i.label]
    assert labels == [
        "A clears at delivery with B, C",
        "B clears at delivery with A, C",
        "C clears at delivery with A, B",
    ]


def test_load_market_configs():
    """The market configs can be loaded from a config.yaml without loading the units."""
    configs = load_market_configs("examples/inputs/example_01c", "eom_and_crm")
    assert [config.market_id for config in configs] == ["EOM", "CRM_pos", "CRM_neg"]

    with pytest.raises(ValueError, match="not found"):
        load_market_configs("examples/inputs/example_01c", "unknown_case")


def test_examples_have_no_timing_issues():
    checked, issues = 0, {}
    for config_file in sorted(Path("examples/inputs").glob("*/config.yaml")):
        for study_case, config in yaml.safe_load(config_file.read_text()).items():
            if isinstance(config, dict) and config.get("markets_config"):
                configs = load_market_configs(config_file.parent, study_case)
                checked += 1
                if found := check_market_timing(configs):
                    issues[f"{config_file.parent.name} {study_case}"] = found
    assert checked > 0
    assert issues == {}


def test_market_cli(capsys, tmp_path):
    """The CLI renders the timing of a config and prints the timing issues."""
    config_path = "examples/inputs/example_01c/config.yaml"
    market_cli([config_path, "-c", "eom_and_crm"])
    out = capsys.readouterr().out
    assert "EOM" in out and "CRM_pos" in out
    assert "WARNING" not in out

    # reserve opens and is cleared together with the energy market
    config = yaml.safe_load(Path(config_path).read_text())
    config["eom_and_crm"]["markets_config"]["CRM_pos"]["opening_duration"] = "1h"
    config["eom_and_crm"]["markets_config"]["CRM_pos"]["products"][0][
        "first_delivery"
    ] = "1h"
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(config))
    market_cli([str(config_file), "-c", "eom_and_crm"])
    assert "WARNING" in capsys.readouterr().out

    market_cli(["examples/inputs/example_01a", "-c", "tiny", "--mermaid"])
    out = capsys.readouterr().out
    assert out.startswith("gantt")


def test_market_cli_exits_on_error(tmp_path):
    """The CLI exits with code 1 if the timing contains errors."""
    config = {
        "base": {
            "start_date": "2019-01-01 00:00",
            "end_date": "2019-01-03 00:00",
            "time_step": "1h",
            "markets_config": {
                "EOM": {
                    "operator": "EOM_operator",
                    "products": [
                        {"duration": "1h", "count": 24, "first_delivery": "1h"}
                    ],
                    "opening_frequency": "24h",
                    "opening_duration": "24h",
                    "market_mechanism": "pay_as_clear",
                }
            },
        }
    }
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(config))

    with pytest.raises(SystemExit) as exc_info:
        market_cli([str(config_file), "--ascii"])
    assert exc_info.value.code == 1
