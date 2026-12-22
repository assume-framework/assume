# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

"""
Lower-level problem of the tri-level dynamic-grid-fee formulation: the
wholesale electricity market. Solved once nodally (one price per bus, line
flow bounded by its transport capacity) and once zonally (one price for the
whole system, copper-plate assumption, no network constraints).

Formulation (matches the "Lower Level Problem" handwritten notes):

    min   sum_t sum_i (c_ch_i * q_ch_{i,t} + c_dis_i * q_dis_{i,t})      storage bid cost
        + sum_t sum_n c_n * q_{n,t}                                     generation cost

    s.t.  0 <= q_{n,t} <= P_n^max_t                                     for all n, t
          0 <= q_ch_{i,t} <= P_i^ch,max                                 for all i, t
          0 <= q_dis_{i,t} <= P_i^dis,max                               for all i, t
          SoC_{i,t} = SoC_{i,t-1} + eta_ch_i*q_ch_{i,t} - q_dis_{i,t}/eta_dis_i
          SoC_i^min <= SoC_{i,t} <= SoC_i^max
          sum_{n at k} q_{n,t} + sum_{i at k} (q_dis_{i,t}-q_ch_{i,t}) - d_{k,t} - flow_out_{k,t} = 0   for all k, t

The handwritten sketch lists the capacity constraints as "q >= P^max" /
"|q| >= P^max"; that is kept here as an upper bound (0 <= q <= P^max),
since an upper limit is the only reading that keeps the problem feasible.
The storage SoC dynamics are added explicitly (the sketch's own open
question "storage constraints necessary here?"): without them a battery
could discharge forever without ever recharging.

Storage bid prices (c_ch, c_dis) are read directly from the unit data
(additional_cost_charge/discharge). In the full tri-level model these
would instead come from the middle-level storage bidding problem; that
level is not part of this script.

nodal:  K = buses, network = buses.csv/lines.csv as a transport (NTC) model:
        each line's flow is only bounded by +-(s_nom*s_max_pu), one price per
        bus from the dual of its balance constraint.
zonal:  K = zones (buses.csv "zone_id" column), no network constraints at
        all (copper plate), one price per zone from the dual of its
        balance constraint. In this example all buses share one zone, so
        zonal clearing yields a single system-wide price.

redispatch (run after the zonal case): the zonal market ignores the line
limit, so its dispatch can imply a physical flow the grid cannot actually
carry. The redispatch step takes that zonal generator dispatch as given and
finds the cheapest up-/down-regulation of generators that restores a
feasible flow on the real (bus-level) network:

    min   sum_t sum_n c_n * (dq+_{n,t} - dq-_{n,t})

    s.t.  0 <= dq+_{n,t} <= P_n^max_t - q0_{n,t}
          0 <= dq-_{n,t} <= q0_{n,t} - P_n^min
          -F_l^max <= f_{l,t} <= F_l^max
          sum_{n at k} (q0_{n,t}+dq+_{n,t}-dq-_{n,t}) + sum_{i at k} s0_{i,t} - d_{k,t} - flow_out_{k,t} = 0

q0 is the zonal generator dispatch, s0 the zonal storage dispatch (storage is
held fixed here; only generators are redispatched). This mirrors the
"Delta q+/- * c+/-" redispatch-cost term of the upper-level problem.
"""

from pathlib import Path

import pandas as pd
import pyomo.environ as pyo

from assume.common.utils import get_supported_solver_pyomo

INPUT_DIR = Path(__file__).parent
RESULTS_DIR = INPUT_DIR / "results"


def load_data(input_dir: Path = INPUT_DIR, n_hours: int | None = None) -> dict:
    buses = pd.read_csv(input_dir / "buses.csv", index_col="name")
    lines = pd.read_csv(input_dir / "lines.csv", index_col="line")
    plants = pd.read_csv(input_dir / "powerplant_units.csv", index_col="name")
    storages = pd.read_csv(input_dir / "storage_units.csv", index_col="name")
    demand_units = pd.read_csv(input_dir / "demand_units.csv", index_col="name")
    demand_df = pd.read_csv(
        input_dir / "demand_df.csv", index_col="datetime", parse_dates=True
    )
    availability_df = pd.read_csv(
        input_dir / "availability_df.csv", index_col="datetime", parse_dates=True
    )
    fuel_prices = pd.read_csv(input_dir / "fuel_prices_df.csv", index_col="fuel").loc[
        "price"
    ]

    if n_hours is not None:
        demand_df = demand_df.iloc[:n_hours]
        availability_df = availability_df.reindex(demand_df.index)

    return {
        "buses": buses,
        "lines": lines,
        "plants": plants,
        "storages": storages,
        "demand_units": demand_units,
        "demand_df": demand_df,
        "availability_df": availability_df,
        "fuel_prices": fuel_prices,
    }


def demand_by_area(
    demand_units: pd.DataFrame, demand_df: pd.DataFrame, bus_to_area: dict
) -> dict:
    demand = {
        (k, t): 0.0 for k in sorted(set(bus_to_area.values())) for t in demand_df.index
    }
    for d, row in demand_units.iterrows():
        k = bus_to_area[row["node"]]
        for t in demand_df.index:
            demand[k, t] += demand_df.at[t, d]
    return demand


def generator_capacity(
    plants: pd.DataFrame, availability_df: pd.DataFrame, time_steps: list
) -> dict:
    cap = {}
    for n in plants.index:
        for t in time_steps:
            c = plants.at[n, "max_power"]
            if n in availability_df.columns:
                c = c * availability_df.at[t, n]
            cap[n, t] = c
    return cap


def generator_marginal_cost(plants: pd.DataFrame, fuel_prices: pd.Series) -> pd.Series:
    """Same formula as PowerPlant.calc_simple_marginal_cost in assume/units/powerplant.py."""
    co2_price = float(fuel_prices.get("co2", 0.0))
    costs = {}
    for n, row in plants.iterrows():
        fuel_price = float(fuel_prices.get(row["fuel_type"], 0.0))
        costs[n] = (
            fuel_price / row["efficiency"]
            + co2_price * row["emission_factor"] / row["efficiency"]
            + row["additional_cost"]
        )
    return pd.Series(costs)


def build_model(data: dict, representation: str) -> pyo.ConcreteModel:
    if representation not in ("nodal", "zonal"):
        raise ValueError("representation must be 'nodal' or 'zonal'")

    buses = data["buses"]
    lines = data["lines"]
    plants = data["plants"]
    storages = data["storages"]
    demand_units = data["demand_units"]
    demand_df = data["demand_df"]
    availability_df = data["availability_df"]
    fuel_prices = data["fuel_prices"]

    # pricing area of each bus: itself when nodal, its zone when zonal
    if representation == "nodal":
        bus_to_area = {b: b for b in buses.index}
    else:
        bus_to_area = buses["zone_id"].to_dict()

    gen_area = {n: bus_to_area[row["node"]] for n, row in plants.iterrows()}
    sto_area = {i: bus_to_area[row["node"]] for i, row in storages.iterrows()}

    m = pyo.ConcreteModel(name=f"lower_level_{representation}")

    m.T = pyo.Set(initialize=list(demand_df.index), ordered=True)
    m.K = pyo.Set(initialize=sorted(set(bus_to_area.values())), ordered=True)
    m.N = pyo.Set(initialize=list(plants.index))
    m.I = pyo.Set(initialize=list(storages.index))

    mc = generator_marginal_cost(plants, fuel_prices)
    m.c = pyo.Param(m.N, initialize=mc.to_dict())

    m.p_max = pyo.Param(
        m.N,
        m.T,
        initialize=generator_capacity(plants, availability_df, list(demand_df.index)),
    )
    m.p_min = pyo.Param(m.N, initialize=plants["min_power"].to_dict())

    m.d = pyo.Param(
        m.K, m.T, initialize=demand_by_area(demand_units, demand_df, bus_to_area)
    )

    m.P_ch_max = pyo.Param(m.I, initialize=storages["max_power_charge"].to_dict())
    m.P_dis_max = pyo.Param(m.I, initialize=storages["max_power_discharge"].to_dict())
    m.eta_ch = pyo.Param(m.I, initialize=storages["efficiency_charge"].to_dict())
    m.eta_dis = pyo.Param(m.I, initialize=storages["efficiency_discharge"].to_dict())
    m.soc_min = pyo.Param(
        m.I, initialize=(storages["min_soc"] * storages["capacity"]).to_dict()
    )
    m.soc_max = pyo.Param(
        m.I, initialize=(storages["max_soc"] * storages["capacity"]).to_dict()
    )
    m.soc_init = pyo.Param(
        m.I, initialize=(storages["initial_soc"] * storages["capacity"]).to_dict()
    )
    m.c_ch = pyo.Param(m.I, initialize=storages["additional_cost_charge"].to_dict())
    m.c_dis = pyo.Param(m.I, initialize=storages["additional_cost_discharge"].to_dict())

    m.q = pyo.Var(m.N, m.T, within=pyo.NonNegativeReals)
    m.q_ch = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)
    m.q_dis = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)
    m.soc = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)

    m.gen_max = pyo.Constraint(
        m.N, m.T, rule=lambda m, n, t: m.q[n, t] <= m.p_max[n, t]
    )
    m.gen_min = pyo.Constraint(m.N, m.T, rule=lambda m, n, t: m.q[n, t] >= m.p_min[n])
    m.storage_ch_max = pyo.Constraint(
        m.I, m.T, rule=lambda m, i, t: m.q_ch[i, t] <= m.P_ch_max[i]
    )
    m.storage_dis_max = pyo.Constraint(
        m.I, m.T, rule=lambda m, i, t: m.q_dis[i, t] <= m.P_dis_max[i]
    )

    time_steps = list(demand_df.index)

    def soc_rule(m, i, t):
        t_idx = time_steps.index(t)
        previous_soc = m.soc_init[i] if t_idx == 0 else m.soc[i, time_steps[t_idx - 1]]
        return (
            m.soc[i, t]
            == previous_soc + m.eta_ch[i] * m.q_ch[i, t] - m.q_dis[i, t] / m.eta_dis[i]
        )

    m.soc_dynamics = pyo.Constraint(m.I, m.T, rule=soc_rule)
    m.soc_lb = pyo.Constraint(
        m.I, m.T, rule=lambda m, i, t: m.soc[i, t] >= m.soc_min[i]
    )
    m.soc_ub = pyo.Constraint(
        m.I, m.T, rule=lambda m, i, t: m.soc[i, t] <= m.soc_max[i]
    )

    # closed-loop storage: force the storage back to its initial SoC by the
    # end of the horizon -- same guard as bilevel_grid_fee_kkt.py's
    # soc_terminal, and for the same reason: with c_ch == c_dis == 0, the
    # objective below is otherwise indifferent to leftover SoC.
    m.soc_terminal = pyo.Constraint(
        m.I, rule=lambda m, i: m.soc[i, time_steps[-1]] == m.soc_init[i]
    )

    if representation == "nodal":
        m.L = pyo.Set(initialize=list(lines.index))
        bus0 = lines["bus0"].to_dict()
        bus1 = lines["bus1"].to_dict()
        m.f_max = pyo.Param(
            m.L, initialize=(lines["s_nom"] * lines["s_max_pu"]).to_dict()
        )

        # transport (NTC) model: the flow is a free variable, only bounded by
        # the line's transport capacity (no voltage angle / reactance needed)
        m.flow = pyo.Var(m.L, m.T, within=pyo.Reals)
        m.flow_ub = pyo.Constraint(
            m.L, m.T, rule=lambda m, ln, t: m.flow[ln, t] <= m.f_max[ln]
        )
        m.flow_lb = pyo.Constraint(
            m.L, m.T, rule=lambda m, ln, t: m.flow[ln, t] >= -m.f_max[ln]
        )

        def balance_rule(m, k, t):
            gen = sum(m.q[n, t] for n in m.N if gen_area[n] == k)
            sto = sum(m.q_dis[i, t] - m.q_ch[i, t] for i in m.I if sto_area[i] == k)
            flow_out = sum(m.flow[ln, t] for ln in m.L if bus0[ln] == k) - sum(
                m.flow[ln, t] for ln in m.L if bus1[ln] == k
            )
            return gen + sto - m.d[k, t] - flow_out == 0

        m.balance = pyo.Constraint(m.K, m.T, rule=balance_rule)
    else:

        def balance_rule(m, k, t):
            gen = sum(m.q[n, t] for n in m.N if gen_area[n] == k)
            sto = sum(m.q_dis[i, t] - m.q_ch[i, t] for i in m.I if sto_area[i] == k)
            return gen + sto - m.d[k, t] == 0

        m.balance = pyo.Constraint(m.K, m.T, rule=balance_rule)

    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)

    def obj_rule(m):
        gen_cost = sum(m.c[n] * m.q[n, t] for n in m.N for t in m.T)
        sto_cost = sum(
            m.c_ch[i] * m.q_ch[i, t] + m.c_dis[i] * m.q_dis[i, t]
            for i in m.I
            for t in m.T
        )
        # tiny tie-breaking penalty on raw charge/discharge throughput: with
        # c_ch == c_dis == 0, the LP is otherwise indifferent to simultaneous
        # charging and discharging by the same amount (net zero effect on
        # the balance, zero cost either way) -- a genuine degenerate ray,
        # not just a solver quirk. 1e-6 EUR/MWh is ~9 orders of magnitude
        # below real marginal costs here, so it never changes which
        # solution is truly cheapest, only which of several equally-cheap
        # ones gets picked; it also keeps the model a pure LP (so m.dual
        # stays valid), unlike a Big-M/binary exclusivity constraint would.
        cycle_penalty = 1e-6 * sum(
            m.q_ch[i, t] + m.q_dis[i, t] for i in m.I for t in m.T
        )
        return gen_cost + sto_cost + cycle_penalty

    m.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize)

    return m


def build_redispatch_model(data: dict, zonal: dict) -> pyo.ConcreteModel:
    """Cheapest up-/down-regulation of generators that makes the zonal
    (copper-plate) dispatch feasible on the real, bus-level network.
    Storage is held fixed at its zonal dispatch.
    """
    buses = data["buses"]
    lines = data["lines"]
    plants = data["plants"]
    storages = data["storages"]
    demand_units = data["demand_units"]
    demand_df = data["demand_df"]
    availability_df = data["availability_df"]
    fuel_prices = data["fuel_prices"]

    bus_to_area = {b: b for b in buses.index}
    gen_area = {n: bus_to_area[row["node"]] for n, row in plants.iterrows()}
    sto_area = {i: bus_to_area[row["node"]] for i, row in storages.iterrows()}

    m = pyo.ConcreteModel(name="redispatch")

    m.T = pyo.Set(initialize=list(demand_df.index), ordered=True)
    m.K = pyo.Set(initialize=list(buses.index))
    m.N = pyo.Set(initialize=list(plants.index))
    m.I = pyo.Set(initialize=list(storages.index))
    m.L = pyo.Set(initialize=list(lines.index))

    mc = generator_marginal_cost(plants, fuel_prices)
    m.c = pyo.Param(m.N, initialize=mc.to_dict())
    m.p_max = pyo.Param(
        m.N,
        m.T,
        initialize=generator_capacity(plants, availability_df, list(demand_df.index)),
    )
    m.p_min = pyo.Param(m.N, initialize=plants["min_power"].to_dict())
    m.d = pyo.Param(
        m.K, m.T, initialize=demand_by_area(demand_units, demand_df, bus_to_area)
    )

    # zonal market outcome this redispatch starts from
    m.q0 = pyo.Param(
        m.N,
        m.T,
        initialize={(n, t): zonal["dispatch"].at[t, n] for n in m.N for t in m.T},
    )
    m.s0 = pyo.Param(
        m.I,
        m.T,
        initialize={(i, t): zonal["storage_net"].at[t, i] for i in m.I for t in m.T},
    )

    m.f_max = pyo.Param(m.L, initialize=(lines["s_nom"] * lines["s_max_pu"]).to_dict())
    bus0 = lines["bus0"].to_dict()
    bus1 = lines["bus1"].to_dict()

    m.dq_up = pyo.Var(m.N, m.T, within=pyo.NonNegativeReals)
    m.dq_down = pyo.Var(m.N, m.T, within=pyo.NonNegativeReals)
    m.flow = pyo.Var(m.L, m.T, within=pyo.Reals)

    m.dq_up_max = pyo.Constraint(
        m.N, m.T, rule=lambda m, n, t: m.dq_up[n, t] <= m.p_max[n, t] - m.q0[n, t]
    )
    m.dq_down_max = pyo.Constraint(
        m.N, m.T, rule=lambda m, n, t: m.dq_down[n, t] <= m.q0[n, t] - m.p_min[n]
    )
    m.flow_ub = pyo.Constraint(
        m.L, m.T, rule=lambda m, ln, t: m.flow[ln, t] <= m.f_max[ln]
    )
    m.flow_lb = pyo.Constraint(
        m.L, m.T, rule=lambda m, ln, t: m.flow[ln, t] >= -m.f_max[ln]
    )

    def balance_rule(m, k, t):
        gen = sum(
            m.q0[n, t] + m.dq_up[n, t] - m.dq_down[n, t]
            for n in m.N
            if gen_area[n] == k
        )
        sto = sum(m.s0[i, t] for i in m.I if sto_area[i] == k)
        flow_out = sum(m.flow[ln, t] for ln in m.L if bus0[ln] == k) - sum(
            m.flow[ln, t] for ln in m.L if bus1[ln] == k
        )
        return gen + sto - m.d[k, t] - flow_out == 0

    m.balance = pyo.Constraint(m.K, m.T, rule=balance_rule)

    def obj_rule(m):
        return sum(m.c[n] * (m.dq_up[n, t] - m.dq_down[n, t]) for n in m.N for t in m.T)

    m.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize)

    return m


def extract_redispatch_results(m: pyo.ConcreteModel) -> dict:
    dq_up = pd.DataFrame({n: {t: pyo.value(m.dq_up[n, t]) for t in m.T} for n in m.N})
    dq_down = pd.DataFrame(
        {n: {t: pyo.value(m.dq_down[n, t]) for t in m.T} for n in m.N}
    )
    dispatch = pd.DataFrame(
        {
            n: {
                t: pyo.value(m.q0[n, t])
                + pyo.value(m.dq_up[n, t])
                - pyo.value(m.dq_down[n, t])
                for t in m.T
            }
            for n in m.N
        }
    )
    flow = pd.DataFrame({ln: {t: pyo.value(m.flow[ln, t]) for t in m.T} for ln in m.L})
    for df in (dq_up, dq_down, dispatch, flow):
        df.index.name = "datetime"

    def cost_at_t(t):
        return sum(
            pyo.value(m.c[n]) * (pyo.value(m.dq_up[n, t]) - pyo.value(m.dq_down[n, t]))
            for n in m.N
        )

    cost = pd.Series({t: cost_at_t(t) for t in m.T}, name="redispatch_cost")
    cost.index.name = "datetime"

    return {
        "dq_up": dq_up,
        "dq_down": dq_down,
        "dispatch": dispatch,
        "flow": flow,
        "cost": cost,
        "total_cost": pyo.value(m.obj),
    }


def solve_model(m: pyo.ConcreteModel) -> None:
    solver_name = get_supported_solver_pyomo("appsi_highs")
    solver = pyo.SolverFactory(solver_name)
    results = solver.solve(m, tee=False)
    status = results.solver.termination_condition
    if status != pyo.TerminationCondition.optimal:
        raise RuntimeError(f"Solver did not find an optimal solution: {status}")


def extract_results(m: pyo.ConcreteModel, representation: str) -> dict:
    prices = pd.DataFrame({k: {t: m.dual[m.balance[k, t]] for t in m.T} for k in m.K})
    prices.index.name = "datetime"

    dispatch = pd.DataFrame({n: {t: pyo.value(m.q[n, t]) for t in m.T} for n in m.N})
    dispatch.index.name = "datetime"

    storage_net = pd.DataFrame(
        {
            i: {t: pyo.value(m.q_dis[i, t]) - pyo.value(m.q_ch[i, t]) for t in m.T}
            for i in m.I
        }
    )
    storage_net.index.name = "datetime"

    soc = pd.DataFrame({i: {t: pyo.value(m.soc[i, t]) for t in m.T} for i in m.I})
    soc.index.name = "datetime"

    def cost_at_t(t):
        gen_cost = sum(pyo.value(m.c[n]) * pyo.value(m.q[n, t]) for n in m.N)
        sto_cost = sum(
            pyo.value(m.c_ch[i]) * pyo.value(m.q_ch[i, t])
            + pyo.value(m.c_dis[i]) * pyo.value(m.q_dis[i, t])
            for i in m.I
        )
        return gen_cost + sto_cost

    cost = pd.Series({t: cost_at_t(t) for t in m.T}, name="system_cost")
    cost.index.name = "datetime"

    out = {
        "prices": prices,
        "dispatch": dispatch,
        "storage_net": storage_net,
        "soc": soc,
        "cost": cost,
        "total_cost": pyo.value(m.obj),
    }

    if representation == "nodal":
        out["flow"] = pd.DataFrame(
            {ln: {t: pyo.value(m.flow[ln, t]) for t in m.T} for ln in m.L}
        )
        out["flow"].index.name = "datetime"

    return out


def run(representation: str, data: dict) -> dict:
    m = build_model(data, representation)
    solve_model(m)
    return extract_results(m, representation)


def run_redispatch(data: dict, zonal: dict) -> dict:
    m = build_redispatch_model(data, zonal)
    solve_model(m)
    return extract_redispatch_results(m)


def main() -> None:
    data = load_data(n_hours=4)

    nodal = run("nodal", data)
    zonal = run("zonal", data)
    redispatch = run_redispatch(data, zonal)

    RESULTS_DIR.mkdir(exist_ok=True)
    for name, res in (("nodal", nodal), ("zonal", zonal)):
        res["prices"].to_csv(RESULTS_DIR / f"prices_{name}.csv")
        res["dispatch"].to_csv(RESULTS_DIR / f"dispatch_{name}.csv")
        res["storage_net"].to_csv(RESULTS_DIR / f"storage_net_{name}.csv")
        res["soc"].to_csv(RESULTS_DIR / f"soc_{name}.csv")
        res["cost"].to_csv(RESULTS_DIR / f"cost_{name}.csv")
    nodal["flow"].to_csv(RESULTS_DIR / "flow_nodal.csv")
    redispatch["dq_up"].to_csv(RESULTS_DIR / "redispatch_up.csv")
    redispatch["dq_down"].to_csv(RESULTS_DIR / "redispatch_down.csv")
    redispatch["dispatch"].to_csv(RESULTS_DIR / "dispatch_zonal_plus_redispatch.csv")
    redispatch["flow"].to_csv(RESULTS_DIR / "flow_redispatch.csv")
    redispatch["cost"].to_csv(RESULTS_DIR / "cost_redispatch.csv")

    # --- absolute system costs over the whole horizon: always printed ---
    zonal_plus_redispatch = zonal["total_cost"] + redispatch["total_cost"]
    print("=== Absolute system cost over the simulated horizon (EUR) ===")
    print(f"nodal:               {nodal['total_cost']:.2f}")
    print(f"zonal:               {zonal['total_cost']:.2f}")
    print(f"redispatch (on top): {redispatch['total_cost']:.2f}")
    print(f"zonal + redispatch:  {zonal_plus_redispatch:.2f}")

    cost_comparison = pd.DataFrame(
        {
            "nodal": nodal["cost"],
            "zonal": zonal["cost"],
            "redispatch": redispatch["cost"],
        }
    )
    cost_comparison["zonal_plus_redispatch"] = (
        cost_comparison["zonal"] + cost_comparison["redispatch"]
    )
    cost_comparison.to_csv(RESULTS_DIR / "system_cost_comparison.csv")


if __name__ == "__main__":
    main()
