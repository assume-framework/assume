# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

"""
Relaxes the perfect-competition assumption of ``bilevel_grid_fee_kkt.py``:
storage no longer behaves as a price taker. Instead it submits a strategic
bid price ``p`` (one value per storage unit per hour -- the same symbol used
with opposite signs for discharge/charge in the handwritten Lower Level
Problem, not two separate variables), Lower clears the market *given* that
bid (an ordinary LP), and Middle maximizes storage profit at the resulting
market-clearing price ``lambda*`` -- which depends on ``p`` only through
Lower's own optimum. That is a genuine MPEC (Middle's profit-maximization
has Lower's optimality embedded).

The dynamic grid fee (gamma_dis/gamma_ch) is FIXED DATA here, not optimized
-- this script is run twice, once with gamma=0 and once with the Gurobi-
found optimum from ``bilevel_grid_fee_kkt.py``, specifically so the
resulting system costs can be compared against every scenario built so far.
Because gamma is fixed, this Lower+Middle MPEC is the same size/shape of
problem ``bilevel_grid_fee_kkt.py`` already solves exactly for Upper+Lower
(8 embedded KKT variables, a bilinear profit term) -- so the same method
applies directly: embed Lower's KKT conditions (stationarity + Big-M
complementary slackness) into Middle's profit-maximization and solve the
resulting MIQP with Gurobi NonConvex=2. No grid search: for a fixed gamma,
Gurobi solves this exact shape of problem directly.

Lower level here (embedded via KKT), for time t -- note: NO c_ch/c_dis term
at all, only the bid price p, matching the handwritten Lower Level Problem
literally. lambda is a single SYSTEM-WIDE price (one aggregate balance
constraint, no zone/bus index at all), matching the sketch's single
lambda_t per hour -- same fix as in ``bilevel_grid_fee_kkt.py``:

    min   sum_n c_n*q_{n,t} + sum_i [p_{i,t}*q_dis_{i,t} - p_{i,t}*q_ch_{i,t}]

    s.t.  0 <= q_{n,t} <= P_n^max_t                          : mu_gen_lb/ub
          0 <= q_ch_{i,t} <= P_i^ch,max                      : mu_ch_lb/ub
          0 <= q_dis_{i,t} <= P_i^dis,max                    : mu_dis_lb/ub
          SoC_i^min <= SoC_{i,t} <= SoC_i^max                : mu_soc_lb/ub
          SoC_{i,t} = SoC_{i,t-1} + eta_ch*q_ch - q_dis/eta_dis : nu
          sum_n q_{n,t} + sum_i(q_dis_{i,t}-q_ch_{i,t}) - d_t = 0         : lambda

Middle level (the only free variable is p; gamma is fixed data here):

    max_p sum_t sum_i [(lambda_t + gamma_dis_{k(i),t})*q_dis_{i,t}
                        - (lambda_t - gamma_ch_{k(i),t})*q_ch_{i,t}]

Profit is paid at the *clearing* price lambda*, not at storage's own bid p
-- the classic mechanism by which withholding/bidding above cost raises the
clearing price and profits on the unit's own cleared quantity. lambda*q_dis
and lambda*q_ch are genuinely bilinear (both are embedded decision
variables here, and unlike the aggregate wholesale-payment term in
``bilevel_grid_fee_kkt.py``, there is no balance-constraint trick available
for a *single* unit's own lambda*q term), hence Gurobi NonConvex=2.

As in ``bilevel_grid_fee_kkt.py``: P_min is not part of the lower level;
``validate_no_pmin`` raises if any plant's min_power is nonzero.
"""

import pandas as pd
import pyomo.environ as pyo
from bilevel_grid_fee_kkt import (
    build_bilevel_model,
    extract_results,
    solve_model,
    validate_no_pmin,
)
from lower_level_market_clearing import (
    RESULTS_DIR,
    build_redispatch_model,
    extract_redispatch_results,
    generator_capacity,
    generator_marginal_cost,
    load_data,
    run,
    run_redispatch,
)


def build_market_power_mpec(
    data: dict,
    gamma_dis_fixed: pd.DataFrame,
    gamma_ch_fixed: pd.DataFrame,
    p_bound: float | None = None,
) -> pyo.ConcreteModel:
    plants = data["plants"]
    storages = data["storages"]
    demand_df = data["demand_df"]
    availability_df = data["availability_df"]
    fuel_prices = data["fuel_prices"]

    validate_no_pmin(plants)

    sto_bus = {i: row["node"] for i, row in storages.iterrows()}

    time_steps = list(demand_df.index)

    m = pyo.ConcreteModel(name="market_power_mpec")
    m.T = pyo.Set(initialize=time_steps, ordered=True)
    m.N = pyo.Set(initialize=list(plants.index))
    m.I = pyo.Set(initialize=list(storages.index))

    mc = generator_marginal_cost(plants, fuel_prices)
    m.c = pyo.Param(m.N, initialize=mc.to_dict())
    m.p_max = pyo.Param(
        m.N, m.T, initialize=generator_capacity(plants, availability_df, time_steps)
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

    # single system-wide demand per hour (one aggregate balance, no
    # zone/bus index at all -- see module docstring)
    m.d_total = pyo.Param(m.T, initialize=demand_df.sum(axis=1).to_dict())

    # fixed data (not optimized here): the dynamic grid fee, per bus/hour
    gamma_dis_dict = {
        (k, t): gamma_dis_fixed.loc[t, k] for k in gamma_dis_fixed.columns for t in m.T
    }
    gamma_ch_dict = {
        (k, t): gamma_ch_fixed.loc[t, k] for k in gamma_ch_fixed.columns for t in m.T
    }

    max_cost = max([*mc.to_dict().values(), 1.0])
    if p_bound is None:
        p_bound = 10.0 * max_cost
    M_DUAL = 20.0 * max_cost + 20.0 * p_bound

    # ---------------- Middle-level decision variable: the strategic bid ----------------
    # one value per (storage, hour) -- the same symbol p_{i,t} is used with
    # opposite signs for discharge/charge in the objective below, matching
    # the handwritten Lower Level Problem (no separate p_ch/p_dis).
    m.p = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals, bounds=(0, p_bound))

    # ---------------- embedded lower-level primal variables ----------------
    m.q = pyo.Var(m.N, m.T, within=pyo.NonNegativeReals)
    m.q_ch = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)
    m.q_dis = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)
    m.soc = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)

    # ---------------- embedded lower-level dual variables ----------------
    # single system-wide price per hour, no zone/bus index -- see docstring
    m.lam = pyo.Var(m.T, within=pyo.Reals)
    m.nu = pyo.Var(m.I, m.T, within=pyo.Reals)
    m.mu_gen_ub = pyo.Var(m.N, m.T, within=pyo.NonNegativeReals)
    m.mu_gen_lb = pyo.Var(m.N, m.T, within=pyo.NonNegativeReals)
    m.mu_ch_ub = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)
    m.mu_ch_lb = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)
    m.mu_dis_ub = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)
    m.mu_dis_lb = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)
    m.mu_soc_ub = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)
    m.mu_soc_lb = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)

    # ---------------- Big-M binaries for complementary slackness ----------------
    m.z_gen_ub = pyo.Var(m.N, m.T, within=pyo.Binary)
    m.z_gen_lb = pyo.Var(m.N, m.T, within=pyo.Binary)
    m.z_ch_ub = pyo.Var(m.I, m.T, within=pyo.Binary)
    m.z_ch_lb = pyo.Var(m.I, m.T, within=pyo.Binary)
    m.z_dis_ub = pyo.Var(m.I, m.T, within=pyo.Binary)
    m.z_dis_lb = pyo.Var(m.I, m.T, within=pyo.Binary)
    m.z_soc_ub = pyo.Var(m.I, m.T, within=pyo.Binary)
    m.z_soc_lb = pyo.Var(m.I, m.T, within=pyo.Binary)

    # ================= lower-level primal feasibility =================
    m.gen_ub = pyo.Constraint(m.N, m.T, rule=lambda m, n, t: m.q[n, t] <= m.p_max[n, t])
    m.ch_ub = pyo.Constraint(
        m.I, m.T, rule=lambda m, i, t: m.q_ch[i, t] <= m.P_ch_max[i]
    )
    m.dis_ub = pyo.Constraint(
        m.I, m.T, rule=lambda m, i, t: m.q_dis[i, t] <= m.P_dis_max[i]
    )
    m.soc_ub_c = pyo.Constraint(
        m.I, m.T, rule=lambda m, i, t: m.soc[i, t] <= m.soc_max[i]
    )
    m.soc_lb_c = pyo.Constraint(
        m.I, m.T, rule=lambda m, i, t: m.soc[i, t] >= m.soc_min[i]
    )

    def soc_rule(m, i, t):
        t_idx = time_steps.index(t)
        previous_soc = m.soc_init[i] if t_idx == 0 else m.soc[i, time_steps[t_idx - 1]]
        return (
            m.soc[i, t]
            == previous_soc + m.eta_ch[i] * m.q_ch[i, t] - m.q_dis[i, t] / m.eta_dis[i]
        )

    m.soc_dynamics = pyo.Constraint(m.I, m.T, rule=soc_rule)

    def lower_balance_rule(m, t):
        gen = sum(m.q[n, t] for n in m.N)
        sto = sum(m.q_dis[i, t] - m.q_ch[i, t] for i in m.I)
        return gen + sto - m.d_total[t] == 0

    m.lower_balance = pyo.Constraint(m.T, rule=lower_balance_rule)

    # ================= lower-level stationarity =================
    def stat_gen_rule(m, n, t):
        return m.c[n] + m.mu_gen_ub[n, t] - m.mu_gen_lb[n, t] - m.lam[t] == 0

    m.stat_gen = pyo.Constraint(m.N, m.T, rule=stat_gen_rule)

    def stat_ch_rule(m, i, t):
        return (
            m.lam[t]
            + m.nu[i, t] * m.eta_ch[i]
            + m.mu_ch_ub[i, t]
            - m.mu_ch_lb[i, t]
            - m.p[i, t]
            == 0
        )

    m.stat_ch = pyo.Constraint(m.I, m.T, rule=stat_ch_rule)

    def stat_dis_rule(m, i, t):
        return (
            m.lam[t]
            + m.nu[i, t] / m.eta_dis[i]
            - m.mu_dis_ub[i, t]
            + m.mu_dis_lb[i, t]
            - m.p[i, t]
            == 0
        )

    m.stat_dis = pyo.Constraint(m.I, m.T, rule=stat_dis_rule)

    def stat_soc_rule(m, i, t):
        t_idx = time_steps.index(t)
        term = m.mu_soc_ub[i, t] - m.mu_soc_lb[i, t] - m.nu[i, t]
        if t_idx < len(time_steps) - 1:
            term = term + m.nu[i, time_steps[t_idx + 1]]
        return term == 0

    m.stat_soc = pyo.Constraint(m.I, m.T, rule=stat_soc_rule)

    # ================= complementary slackness (Big-M) =================
    m.comp_gen_ub_slack = pyo.Constraint(
        m.N,
        m.T,
        rule=lambda m, n, t: (
            (m.p_max[n, t] - m.q[n, t]) <= m.p_max[n, t] * m.z_gen_ub[n, t]
        ),
    )
    m.comp_gen_ub_dual = pyo.Constraint(
        m.N,
        m.T,
        rule=lambda m, n, t: m.mu_gen_ub[n, t] <= M_DUAL * (1 - m.z_gen_ub[n, t]),
    )
    m.comp_gen_lb_slack = pyo.Constraint(
        m.N, m.T, rule=lambda m, n, t: m.q[n, t] <= m.p_max[n, t] * m.z_gen_lb[n, t]
    )
    m.comp_gen_lb_dual = pyo.Constraint(
        m.N,
        m.T,
        rule=lambda m, n, t: m.mu_gen_lb[n, t] <= M_DUAL * (1 - m.z_gen_lb[n, t]),
    )

    m.comp_ch_ub_slack = pyo.Constraint(
        m.I,
        m.T,
        rule=lambda m, i, t: (
            (m.P_ch_max[i] - m.q_ch[i, t]) <= m.P_ch_max[i] * m.z_ch_ub[i, t]
        ),
    )
    m.comp_ch_ub_dual = pyo.Constraint(
        m.I,
        m.T,
        rule=lambda m, i, t: m.mu_ch_ub[i, t] <= M_DUAL * (1 - m.z_ch_ub[i, t]),
    )
    m.comp_ch_lb_slack = pyo.Constraint(
        m.I, m.T, rule=lambda m, i, t: m.q_ch[i, t] <= m.P_ch_max[i] * m.z_ch_lb[i, t]
    )
    m.comp_ch_lb_dual = pyo.Constraint(
        m.I,
        m.T,
        rule=lambda m, i, t: m.mu_ch_lb[i, t] <= M_DUAL * (1 - m.z_ch_lb[i, t]),
    )

    m.comp_dis_ub_slack = pyo.Constraint(
        m.I,
        m.T,
        rule=lambda m, i, t: (
            (m.P_dis_max[i] - m.q_dis[i, t]) <= m.P_dis_max[i] * m.z_dis_ub[i, t]
        ),
    )
    m.comp_dis_ub_dual = pyo.Constraint(
        m.I,
        m.T,
        rule=lambda m, i, t: m.mu_dis_ub[i, t] <= M_DUAL * (1 - m.z_dis_ub[i, t]),
    )
    m.comp_dis_lb_slack = pyo.Constraint(
        m.I,
        m.T,
        rule=lambda m, i, t: m.q_dis[i, t] <= m.P_dis_max[i] * m.z_dis_lb[i, t],
    )
    m.comp_dis_lb_dual = pyo.Constraint(
        m.I,
        m.T,
        rule=lambda m, i, t: m.mu_dis_lb[i, t] <= M_DUAL * (1 - m.z_dis_lb[i, t]),
    )

    def comp_soc_ub_slack(m, i, t):
        rng = m.soc_max[i] - m.soc_min[i]
        return (m.soc_max[i] - m.soc[i, t]) <= rng * m.z_soc_ub[i, t]

    def comp_soc_lb_slack(m, i, t):
        rng = m.soc_max[i] - m.soc_min[i]
        return (m.soc[i, t] - m.soc_min[i]) <= rng * m.z_soc_lb[i, t]

    m.comp_soc_ub_slack = pyo.Constraint(m.I, m.T, rule=comp_soc_ub_slack)
    m.comp_soc_ub_dual = pyo.Constraint(
        m.I,
        m.T,
        rule=lambda m, i, t: m.mu_soc_ub[i, t] <= M_DUAL * (1 - m.z_soc_ub[i, t]),
    )
    m.comp_soc_lb_slack = pyo.Constraint(m.I, m.T, rule=comp_soc_lb_slack)
    m.comp_soc_lb_dual = pyo.Constraint(
        m.I,
        m.T,
        rule=lambda m, i, t: m.mu_soc_lb[i, t] <= M_DUAL * (1 - m.z_soc_lb[i, t]),
    )

    # ================= middle-level objective: maximize storage profit =================
    def obj_rule(m):
        profit = sum(
            (m.lam[t] + gamma_dis_dict[sto_bus[i], t]) * m.q_dis[i, t]
            - (m.lam[t] - gamma_ch_dict[sto_bus[i], t]) * m.q_ch[i, t]
            for i in m.I
            for t in m.T
        )
        return -profit

    m.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize)

    return m


def extract_market_power_results(m: pyo.ConcreteModel) -> dict:
    p = pd.DataFrame({i: {t: pyo.value(m.p[i, t]) for t in m.T} for i in m.I})
    dispatch = pd.DataFrame({n: {t: pyo.value(m.q[n, t]) for t in m.T} for n in m.N})
    storage_net = pd.DataFrame(
        {
            i: {t: pyo.value(m.q_dis[i, t]) - pyo.value(m.q_ch[i, t]) for t in m.T}
            for i in m.I
        }
    )
    soc = pd.DataFrame({i: {t: pyo.value(m.soc[i, t]) for t in m.T} for i in m.I})
    lam = pd.Series({t: pyo.value(m.lam[t]) for t in m.T}, name="lambda_star")
    for df in (p, dispatch, storage_net, soc, lam):
        df.index.name = "datetime"

    return {
        "p": p,
        "dispatch": dispatch,
        "storage_net": storage_net,
        "soc": soc,
        "lambda_star": lam,
        "storage_profit": -pyo.value(m.obj),
    }


def true_system_cost(data: dict, result: dict, redispatch: dict) -> float:
    """True generator/storage cost at the final, redispatch-corrected
    dispatch -- never p or lambda*.

    ``redispatch["dispatch"]`` is already q0 + dq_up - dq_down (the final,
    corrected quantity), so its cost (gen_cost below) already includes the
    redispatch correction. Do NOT also add ``redispatch["total_cost"]`` --
    that is exactly the same correction's cost a second time.
    """
    plants = data["plants"]
    storages = data["storages"]
    mc = generator_marginal_cost(plants, data["fuel_prices"])
    gen_cost = sum(
        mc[n] * redispatch["dispatch"].at[t, n]
        for n in plants.index
        for t in result["dispatch"].index
    )
    storage_cost = sum(
        storages.at[i, "additional_cost_charge"]
        * max(-result["storage_net"].at[t, i], 0.0)
        + storages.at[i, "additional_cost_discharge"]
        * max(result["storage_net"].at[t, i], 0.0)
        for i in storages.index
        for t in result["storage_net"].index
    )
    return gen_cost + storage_cost


def run_scenario(
    data: dict, gamma_dis_fixed: pd.DataFrame, gamma_ch_fixed: pd.DataFrame
) -> dict:
    m = build_market_power_mpec(data, gamma_dis_fixed, gamma_ch_fixed)
    solve_model(m, use_gurobi=True)
    result = extract_market_power_results(m)

    zonal_like = {"dispatch": result["dispatch"], "storage_net": result["storage_net"]}
    rd_model = build_redispatch_model(data, zonal_like)
    solve_model(rd_model)  # plain LP here -- HiGHS path (use_gurobi defaults to False)
    redispatch = extract_redispatch_results(rd_model)

    result["redispatch"] = redispatch
    result["true_cost"] = true_system_cost(data, result, redispatch)
    return result


def main() -> None:
    data = load_data(n_hours=4)
    hours = list(data["demand_df"].index)
    buses = list(data["buses"].index)

    zero_fee = pd.DataFrame(0.0, index=hours, columns=buses)

    # regenerate the Gurobi-optimal gamma from the perfect-competition model
    # (extract_results' total_system_cost is used below as the "bilevel,
    # opt. gamma" reference row -- gamma=0's total_system_cost always
    # matches zonal+redispatch exactly, already validated in
    # bilevel_grid_fee_kkt.py, so it is not re-solved here)
    m_opt = build_bilevel_model(data)
    solve_model(m_opt, use_gurobi=True)
    bilevel_opt = extract_results(m_opt)
    gamma_dis_opt = bilevel_opt["gamma_dis"]
    gamma_ch_opt = bilevel_opt["gamma_ch"]

    scenario_gamma0 = run_scenario(data, zero_fee, zero_fee)
    scenario_gammaopt = run_scenario(data, gamma_dis_opt, gamma_ch_opt)

    nodal = run("nodal", data)
    zonal = run("zonal", data)
    redispatch_pc = run_redispatch(data, zonal)
    zonal_plus_redispatch = zonal["total_cost"] + redispatch_pc["total_cost"]

    print("=== True system cost comparison (EUR, 4h horizon) ===")
    print(f"Nodal:                                   {nodal['total_cost']:.2f}")
    print(f"Zonal + redispatch:                      {zonal_plus_redispatch:.2f}")
    print(f"Bilevel perfect competition (gamma=0):    {zonal_plus_redispatch:.2f}")
    print(
        f"Bilevel perfect competition (opt. gamma): "
        f"{bilevel_opt['total_system_cost']:.2f}"
    )
    print(
        f"Market power MPEC (gamma=0):              {scenario_gamma0['true_cost']:.2f}"
    )
    print(
        f"Market power MPEC (opt. gamma):           {scenario_gammaopt['true_cost']:.2f}"
    )
    print()
    print("optimal bid price p, gamma=0 scenario:")
    print(scenario_gamma0["p"])
    print("optimal bid price p, gamma=optimum scenario:")
    print(scenario_gammaopt["p"])
    print(f"storage profit, gamma=0: {scenario_gamma0['storage_profit']:.2f}")
    print(f"storage profit, gamma=optimum: {scenario_gammaopt['storage_profit']:.2f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    for name, scenario in (
        ("gamma0", scenario_gamma0),
        ("gammaopt", scenario_gammaopt),
    ):
        scenario["p"].to_csv(RESULTS_DIR / f"market_power_{name}_p.csv")
        scenario["dispatch"].to_csv(RESULTS_DIR / f"market_power_{name}_dispatch.csv")
        scenario["storage_net"].to_csv(
            RESULTS_DIR / f"market_power_{name}_storage_net.csv"
        )
        scenario["lambda_star"].to_csv(RESULTS_DIR / f"market_power_{name}_price.csv")
        scenario["redispatch"]["dispatch"].to_csv(
            RESULTS_DIR / f"market_power_{name}_dispatch_final.csv"
        )


if __name__ == "__main__":
    main()
