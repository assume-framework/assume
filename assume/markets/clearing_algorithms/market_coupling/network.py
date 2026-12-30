# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

"""
Network of the market coupling from the input files: transfer capacities and flow-based regions.

Zones exchange power over borders with available transfer capacities (ATC), within a flow-based
region, or both. Each end of a border is connected in one of two ways:

- *zone*: The border ends at the zone. If the zone is part of a flow-based region, this is standard
  hybrid coupling with margins which already contain the expected flow over the border.
- *virtual hub*: The border ends at a zone without orders, which has its own PTDFs. This is
  advanced hybrid coupling for borders to other zones, and evolved flow-based coupling for direct
  current lines with both ends in the same region, e.g. ALEGrO between Germany and Belgium.
"""

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

from assume.common.market_objects import MarketProduct
from assume.markets.clearing_algorithms.market_coupling.data import (
    PTDF_TOLERANCE,
    Network,
)

logger = logging.getLogger(__name__)

# columns of a flow-based table which are not a zone or a virtual hub
FIXED_COLUMNS = ("datetime", "cnec", "ram")
# between the names of two zones in the direction of the exchange
ARROW = "->"


def find_rows(times: pd.DatetimeIndex, products: list[MarketProduct], name: str):
    """
    Returns the row which is valid for each product.

    Rows are valid for the time step of the table. A single row is valid for the product which
    starts at its time.

    Args:
        times (pd.DatetimeIndex): Start of each row, sorted.
        products (list[MarketProduct]): The products.
        name (str): Name of the table for the error message.

    Raises:
        ValueError: If there is no row for a product.
    """
    starts = pd.DatetimeIndex([product[0] for product in products])
    ends = pd.DatetimeIndex([product[1] for product in products])
    row = times.searchsorted(starts, side="right") - 1
    if len(times) > 1:
        covered = times[row] + np.diff(times).min() >= ends
    else:
        covered = times[row] == starts
    missing = starts[(row < 0) | ~covered]
    if len(missing):
        raise ValueError(
            f"{name}: no values for {len(missing)} products of the market, from "
            f"{missing.min()} to {missing.max()}. The time step can not be shorter than a product"
        )
    return row


def is_number(values: pd.Series) -> bool:
    """Returns whether all values are finite numbers."""
    return (
        pd.api.types.is_numeric_dtype(values)
        and not pd.api.types.is_bool_dtype(values)
        and np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all()
    )


class TransferCapacities:
    """
    Available transfer capacities between the zones.

    Args:
        table (pd.DataFrame): One row for each time, see ``ComplexClearingRole``.

    Raises:
        ValueError: If names or values are not possible.
    """

    def __init__(self, table: pd.DataFrame):
        self.times = None
        if "datetime" in table:
            table = table.sort_values("datetime")
            self.times = pd.DatetimeIndex(table["datetime"])
            table = table.drop(columns="datetime")
        elif len(table) > 1:
            raise ValueError(
                "Transfer capacities: several rows need the column datetime"
            )
        if table.empty or (self.times is not None and not self.times.is_unique):
            raise ValueError("Transfer capacities: no values or duplicates of times")
        wrong = [
            column
            for column, values in table.items()
            if not is_number(values) or (values < 0).any()
        ]
        if wrong:
            raise ValueError(f"Transfer capacities: missing or negative values {wrong}")
        table = table.set_axis(
            [ARROW.join(part.strip() for part in str(c).split(ARROW)) for c in table],
            axis=1,
        )
        if not table.columns.is_unique:
            names = list(table.columns[table.columns.duplicated()])
            raise ValueError(f"Transfer capacities: several columns for {names}")
        # zones at both ends of each border, in the direction of its first column
        self.borders: list[tuple[str, str]] = []
        for column in table:
            ends = tuple(column.split(ARROW))
            if len(ends) != 2 or not all(ends) or ends[0] == ends[1]:
                raise ValueError(
                    f"Transfer capacities: column {column} is not a direction like "
                    f"DE{ARROW}FR"
                )
            if ends[::-1] not in self.borders:
                self.borders.append(ends)
        # a direction without a column has no capacity
        self.forward, self.reverse = (
            table.reindex(columns=[ARROW.join(ends) for ends in names], fill_value=0.0)
            .to_numpy(dtype=float)
            .T
            for names in (self.borders, [ends[::-1] for ends in self.borders])
        )

    def get(self, products: list[MarketProduct]) -> tuple[np.ndarray, np.ndarray]:
        """Returns the capacity of each border and product in both directions."""
        rows = np.zeros(len(products), dtype=int)
        if self.times is not None:
            rows = find_rows(self.times, products, "Transfer capacities")
        return self.forward[:, rows], self.reverse[:, rows]


class FlowBasedRegion:
    """
    Critical elements of one flow-based region.

    Args:
        name (str): Name of the region.
        table (pd.DataFrame): The critical elements, see ``ComplexClearingRole``.
        virtual_hubs (dict | None): Name of the hub for each end of a border which is not at the
            zone. The key ``DE->BE`` is the end in DE of the border between DE and BE.
        synchronous_areas (dict | None): Synchronous area of the zones, if there are several ones.

    Raises:
        ValueError: If values are missing or not possible.
    """

    def __init__(
        self,
        name: str,
        table: pd.DataFrame,
        virtual_hubs: dict | None = None,
        synchronous_areas: dict | None = None,
    ):
        self.name = name
        missing = {"cnec", "ram"} - set(table)
        if missing:
            raise self._error(f"no columns {sorted(missing)}")
        if table.empty:
            raise self._error("no critical elements")
        if not table.columns.is_unique:
            names = list(table.columns[table.columns.duplicated()])
            raise self._error(f"several columns for {names}")
        if table.isna().any(axis=None):
            columns = list(table.columns[table.isna().any()])
            raise self._error(f"missing values in {columns}")
        self.members = [column for column in table if column not in FIXED_COLUMNS]
        if len(self.members) < 2:
            raise self._error("PTDFs for at least two zones are needed")
        wrong = [c for c in ("ram", *self.members) if not is_number(table[c])]
        if wrong:
            raise self._error(f"values which are not numbers {wrong}")
        columns = [column for column in ("datetime", "cnec") if column in table]
        duplicates = table.duplicated(columns)
        if duplicates.any():
            names = list(table.loc[duplicates, "cnec"].unique()[:5])
            raise self._error(f"duplicates of critical elements, e.g. {names}")
        self.hubs = dict(virtual_hubs or {})
        self.areas = dict(synchronous_areas or {})
        # a hub is always in the area of its zone
        unknown = set(self.areas) - (set(self.members) - set(self.hubs.values()))
        if unknown:
            raise self._error(f"synchronous_areas of unknown zones {sorted(unknown)}")
        self.times = None
        self.table = table.reset_index(drop=True)
        if "datetime" in table:
            rows, times = pd.factorize(table["datetime"], sort=True)
            self.times = pd.DatetimeIndex(times)
            self.table = self.table.drop(columns="datetime").assign(period=rows)

    def _error(self, text: str) -> ValueError:
        return ValueError(f"Flow-based region {self.name}: {text}")

    def elements(self, products: list[MarketProduct]) -> pd.DataFrame:
        """Returns the critical elements with the number of their product."""
        if self.times is None:
            parts = [self.table.assign(product=i) for i in range(len(products))]
            return pd.concat(parts, ignore_index=True)
        rows = find_rows(self.times, products, f"Flow-based region {self.name}")
        numbers = pd.DataFrame({"period": rows, "product": range(len(products))})
        # a period can contain several products
        return numbers.merge(self.table, on="period")

    def set_balances(self, balances: dict, pairs: list[tuple]) -> None:
        """
        Checks the PTDFs and removes elements which can not have an effect.

        Published tables contain the condition that the net positions add up to zero as critical
        elements. As the clearing contains it anyway, they would be at their limit all the time.

        Args:
            balances (dict): Name of the group for each zone and hub, whose net positions add up
                to zero.
            pairs (list[tuple]): Hubs with the same balance at both ends of a line. Their net
                positions add up to zero as well.
        """
        self.members = list(balances)
        ptdf = self.table[self.members].to_numpy(dtype=float)
        position = {member: i for i, member in enumerate(self.members)}
        # the same PTDF at both ends of a line has no effect
        compared = np.ones(ptdf.shape, dtype=bool)
        for pair in pairs:
            i, j = position[pair[0]], position[pair[1]]
            equal = np.abs(ptdf[:, i] - ptdf[:, j]) <= PTDF_TOLERANCE
            compared[np.ix_(equal, [i, j])] = False
        spread = np.zeros(len(ptdf))
        for balance in set(balances.values()):
            chosen = [balances[member] == balance for member in self.members]
            part, used = ptdf[:, chosen], compared[:, chosen]
            # an exchange of 1 MW can not change the flow on a line by more than 1 MW
            too_large = part.max(axis=1) - part.min(axis=1) > 1 + 1e-3
            if too_large.any():
                names = list(self.table.loc[too_large, "cnec"].unique()[:5])
                raise self._error(
                    "PTDFs which differ by more than 1 between two zones, e.g. for "
                    f"{names}. They have to be shares, not percent"
                )
            largest = np.where(used, part, -np.inf).max(axis=1)
            smallest = np.where(used, part, np.inf).min(axis=1)
            spread = np.maximum(spread, largest - smallest)
        no_effect = spread <= PTDF_TOLERANCE
        impossible = no_effect & (self.table["ram"] < -1e-3)
        if impossible.any():
            names = list(self.table.loc[impossible, "cnec"].unique()[:5])
            raise self._error(
                f"negative margins which no exchange can change, e.g. {names}"
            )
        self.table = self.table[~no_effect].reset_index(drop=True)
        self._check_connection(balances, ptdf[~no_effect])

    def _check_connection(self, balances: dict, ptdf: np.ndarray) -> None:
        """Warns if zones with a common balance do not have any critical element in common."""
        for balance in dict.fromkeys(balances.values()):
            chosen = [balances[member] == balance for member in self.members]
            used = np.abs(ptdf[:, chosen]) > PTDF_TOLERANCE
            names = np.array(self.members)[chosen]
            if not used.any():
                if len(names) > 1:
                    logger.warning(
                        f"Flow-based region {self.name}: no critical element limits the "
                        f"exchange between {names.tolist()}"
                    )
                continue
            names, used = names[used.any(axis=0)], used[:, used.any(axis=0)]
            is_common = used.T.astype(int) @ used > 0
            _, part = connected_components(is_common, directed=False)
            if part.any():
                logger.warning(
                    f"Flow-based region {self.name}: no critical element is used by both "
                    f"{names[part == 0].tolist()} and {names[part > 0].tolist()}, so they can "
                    "exchange power freely. If they belong to different synchronous areas, set "
                    "synchronous_areas for this region"
                )


class CouplingNetwork:
    """
    Borders and flow-based regions between the zones.

    Args:
        zones (list | None): The zones of the market. By default all zones with a transfer
            capacity or PTDF.
        capacities (TransferCapacities | None): The transfer capacities.
        regions (Sequence[FlowBasedRegion]): The flow-based regions.

    Raises:
        ValueError: If the zones, borders, hubs and regions do not fit together.
    """

    def __init__(
        self,
        zones: list | None,
        capacities: TransferCapacities | None = None,
        regions: Sequence[FlowBasedRegion] = (),
    ):
        self.capacities = capacities
        self.regions = list(regions)
        borders = capacities.borders if capacities else []
        hubs = {hub for region in self.regions for hub in region.hubs.values()}
        # region of each zone and hub
        self.region_of: dict = {}
        for region in self.regions:
            for member in region.members:
                if member in self.region_of:
                    raise ValueError(
                        f"{member} is part of two flow-based regions, "
                        f"{self.region_of[member].name} and {region.name}. Virtual hubs need "
                        "different names"
                    )
                self.region_of[member] = region
        named = [zone for border in borders for zone in border]
        named = [*named, *(name for name in self.region_of if name not in hubs)]
        self.zones = list(dict.fromkeys(named) if zones is None else zones)
        self.market_zones = set(self.zones)
        unknown = sorted(set(named) - self.market_zones)
        if unknown:
            raise ValueError(
                f"{unknown} in the transfer capacities or PTDFs are neither a zone "
                f"{sorted(self.market_zones)} nor one of the virtual_hubs {sorted(hubs)}"
            )

        # zone of each virtual hub
        self.zone_of: dict = {}
        balances: dict = {
            zone: self.region_of[zone].areas.get(zone, "")
            for zone in self.zones
            if zone in self.region_of
        }
        hub_at = self._read_hubs(borders)
        # the names of the borders, the zone or hub at both ends, and how they are connected
        self.border_ids = [ARROW.join(border) for border in borders]
        self.ends, self.coupling, pairs = [], [], []
        for border in borders:
            nodes, coupling = self._connect(border, hub_at, balances)
            if coupling == ["virtual hub", "virtual hub"]:
                same_region = self.region_of[nodes[0]] is self.region_of[nodes[1]]
                if same_region and balances[nodes[0]] == balances[nodes[1]]:
                    pairs.append(tuple(nodes))
            self.ends.append(nodes)
            self.coupling.append(coupling)
        self._finish_regions(balances, pairs)

    def _read_hubs(self, borders: list[tuple]) -> dict:
        """Returns the hub for each end of a border, given by the zone and the other zone."""
        known = {*borders, *(border[::-1] for border in borders)}
        hub_at = {}
        for region in self.regions:
            for name, hub in region.hubs.items():
                end = tuple(part.strip() for part in str(name).split(ARROW))
                if end not in known:
                    raise ValueError(
                        f"Virtual hub {hub}: there is no transfer capacity for {name}"
                    )
                if self.region_of.get(end[0]) is not region:
                    raise ValueError(
                        f"The virtual hub {hub} is at zone {end[0]}, which is not part of the "
                        f"flow-based region {region.name}"
                    )
                if hub in self.market_zones:
                    raise ValueError(f"The virtual hub {hub} has the name of a zone")
                if self.region_of.get(hub) is not region:
                    raise ValueError(
                        f"No PTDF for the virtual hub {hub} in the flow-based region "
                        f"{region.name}"
                    )
                if self.zone_of.setdefault(hub, end[0]) != end[0]:
                    raise ValueError(
                        f"The virtual hub {hub} is used for the zones {self.zone_of[hub]} and "
                        f"{end[0]}. Power could get from one to the other without the grid"
                    )
                hub_at[end] = hub
        return hub_at

    def _connect(
        self, border: tuple, hub_at: dict, balances: dict
    ) -> tuple[list, list]:
        """
        Finds out where a border ends.

        Returns:
            tuple[list, list]: The zone or hub at each end, and how it is connected.
        """
        hubs = [hub_at.get(border), hub_at.get(border[::-1])]
        regions = [self.region_of.get(zone) for zone in border]
        if regions[0] is not None and regions[0] is regions[1]:
            name = ARROW.join(border)
            if not any(hubs):
                logger.warning(
                    f"The transfer capacity {name} is within the flow-based region "
                    f"{regions[0].name}, in addition to its critical elements. A direct "
                    "current line needs virtual hubs, others have to be removed"
                )
            elif not all(hubs):
                raise ValueError(
                    f"{name} within the flow-based region {regions[0].name} needs a "
                    "virtual hub at both ends"
                )
        nodes, coupling = list(border), ["zone", "zone"]
        for side, hub in enumerate(hubs):
            if hub is None:
                continue
            nodes[side], coupling[side] = hub, "virtual hub"
            balances[hub] = balances[border[side]]
            if hub not in self.zones:
                self.zones.append(hub)
        return nodes, coupling

    def _finish_regions(self, balances: dict, pairs: list[tuple]) -> None:
        """Checks that all columns are used and finishes the critical elements."""
        connected = {node for nodes in self.ends for node in nodes}
        isolated = [z for z in self.zones if z not in balances and z not in connected]
        if self.regions and isolated:
            raise ValueError(
                f"Zones {isolated} have neither a PTDF nor a transfer capacity. Zones without any "
                "exchange can not be part of a market with flow-based regions"
            )
        self.balance_of: dict = {}
        for region in self.regions:
            members = {m: balances[m] for m in region.members if m in balances}
            inside = [pair for pair in pairs if pair[0] in members]
            # a hub with several borders does not have the opposite position of one other hub
            used = [node for nodes in self.ends for node in nodes]
            inside = [p for p in inside if used.count(p[0]) == used.count(p[1]) == 1]
            region.set_balances(members, inside)
            self.balance_of |= {
                member: (region.name, area) for member, area in members.items()
            }

    def check_products(self, products: list[MarketProduct]) -> None:
        """Raises a ValueError if a product has no transfer capacities or critical elements."""
        if not products:
            return
        if self.capacities:
            self.capacities.get(products)
        for region in self.regions:
            if region.times is not None:
                find_rows(region.times, products, f"Flow-based region {region.name}")

    def describe(self) -> str:
        """Returns a text on the regions and the coupling of each border."""
        text = []
        for region in self.regions:
            groups: dict = {}
            for member in region.members:
                groups.setdefault(self.balance_of[member][1], []).append(str(member))
            for area, members in groups.items():
                name = region.name if area == "" else f"{region.name}, {area}"
                text.append(f"Flow-based region {name}: {', '.join(members)}")
            text.append(f"  {region.table['cnec'].nunique()} critical elements")
        for border, nodes, coupling in zip(self.border_ids, self.ends, self.coupling):
            ends = []
            for node, kind in zip(nodes, coupling):
                other = self.region_of.get(node)
                where = f"{kind}, {other.name}" if other else kind
                ends.append(f"{node} ({where})")
            text.append(f"Border {border}: {' - '.join(ends)}")
        return "\n".join(text)

    def get(self, products: list[MarketProduct]) -> tuple[Network, list]:
        """
        Returns the network for the products of an auction.

        Args:
            products (list[MarketProduct]): The products.

        Returns:
            tuple[Network, list]: The network, and the product and name of each critical element.
        """
        n = len(products)
        network = Network.empty(n)
        position = {zone: i for i, zone in enumerate(self.zones)}
        if self.ends:
            start, end = zip(*self.ends)
            network.line_from = np.array([position[node] for node in start])
            network.line_to = np.array([position[node] for node in end])
            network.cap_forward, network.cap_reverse = self.capacities.get(products)
        if not self.regions:
            return network, []
        members = [member for region in self.regions for member in region.members]
        numbers = {b: i for i, b in enumerate(dict.fromkeys(self.balance_of.values()))}
        parts, element_ids = [], []
        for region in self.regions:
            elements = region.elements(products)
            names = elements["cnec"]
            if len(self.regions) > 1:
                names = region.name + ": " + names.astype(str)
            element_ids += list(zip(elements["product"], names))
            overloaded = names[elements["ram"] < 0].unique()
            if len(overloaded):
                logger.warning(
                    "Critical elements with a negative margin, the region has to reduce their "
                    f"load: {', '.join(map(str, overloaded))}"
                )
            # other regions do not use these elements
            parts.append(elements.reindex(columns=["product", "ram", *members]))
        elements = pd.concat(parts, ignore_index=True)
        network.fb_zones = np.array([position[member] for member in members])
        network.fb_balance = np.array([numbers[self.balance_of[m]] for m in members])
        network.fb_product = elements["product"].to_numpy(dtype=int)
        network.ptdf = elements[members].fillna(0.0).to_numpy(dtype=float)
        network.ram = elements["ram"].to_numpy(dtype=float)
        return network, element_ids
