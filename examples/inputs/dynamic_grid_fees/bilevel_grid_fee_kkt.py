# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

"""
Bilevel reformulation of the tri-level dynamic-grid-fee problem, under the
perfect-competition assumption for the wholesale market: storage is a price
taker (no strategic bidding), so the "Middle Level Problem" of the
handwritten tri-level sketch collapses into the "Lower Level Problem"'s
market clearing -- exactly ``lower_level_market_clearing.build_model(data,
"zonal")``, extended with the dynamic-grid-fee terms gamma_dis/gamma_ch
that the storage (still, as a price taker) reacts to. gamma_dis/gamma_ch
are set per BUS: a locational grid fee has to be able to vary by location.
The wholesale price lambda, by contrast, is a single SYSTEM-WIDE price (one
aggregate balance constraint, not one per zone/bus) -- matching the
handwritten Lower Level Problem, which has exactly one balance equation and
one lambda_t per hour, with no zone index on either.

This leaves a genuine BILEVEL problem:

    Upper level (leader): sets the dynamic grid fee (gamma_dis, gamma_ch)
    and the redispatch (dq_up, dq_down) *jointly*, in one combined
    problem. This joint formulation (instead of nesting "set fee" and
    "redispatch" as two separate levels) is justified by the write-up
    accompanying this model: the true system cost is *additively*
    separable into [cost of the fee-driven market clearing] +
    [redispatch correction cost], because both terms use the same
    marginal costs c_n -- the simplest possible case (coefficient a=1) of
    the affine-equivalence argument Grimm et al. (2016) use to collapse
    their own levels 1 and 3. This additive separability holds regardless
    of the real-world operational timing (fee set at the start of the
    day, redispatch after clearing), because the model is deterministic /
    perfect-foresight: no uncertainty resolves between the two decisions
    that the joint optimization could not already anticipate.

    Lower level (follower): the merged market-clearing problem (storage as
    a price taker, facing gamma_dis/gamma_ch as an adjustment to its own
    opportunity cost of discharging/charging).

Because the lower level is a linear program, its optimality is embedded
into the upper level as its KKT conditions (stationarity + primal/dual
feasibility + complementary slackness). Complementary slackness is
linearized with the standard Big-M / Fortuny-Amat-McCarl trick (one binary
per bound), which keeps the lower-level embedding itself a MILP.

The upper level's objective is the LITERAL one from the handwritten
sketch (redispatch cost + wholesale payments + dynamic-fee flows), not a
rewritten "true cost" version -- a TSO minimizing its own true resource
cost is a different model from a TSO minimizing its own net payment
position, and the sketch (like the bilevel market models this is meant to
match) is the latter. Two simplifications are applied to that literal
objective, one exact and one not:

  * sum_n lambda*q_n + sum_i lambda*(q_dis_i-q_ch_i) collapses *exactly*
    to lambda*d_t, via the lower level's own (single, system-wide) balance
    constraint (the sum of everything dispatched equals total system
    demand d_t). Since d_t is data, not a variable, this stays perfectly
    linear -- nothing is lost, it is the same number, just written
    differently.

  * gamma_dis_t*q_dis_{i,t} and gamma_ch_t*q_ch_{i,t} do NOT simplify this
    way and are kept as genuine bilinear terms (gamma_dis/gamma_ch are
    upper-level decision variables, q_dis/q_ch are embedded lower-level
    variables). Substituting gamma_dis via its own stationarity condition
    and using complementary slackness kills two of its four resulting
    terms exactly (c_dis*q_dis stays linear, and mu_ub*q_dis becomes
    mu_ub*P_dis_max via complementary slackness) but leaves lambda*q_dis
    and nu*q_dis/eta_dis behind: complementary slackness only applies to
    inequalities with a *constant* bound, and neither the balance
    constraint (lambda's RHS is the whole zone's demand, not this one
    unit's dispatch) nor the SoC dynamics (nu's constraint, an equality
    with no complementarity structure at all) has that shape for a single
    storage unit's own quantity.

This means the model, as formulated, is a MIQP (Big-M MILP plus two
genuinely bilinear, non-convex terms in the objective), not a plain MILP.
Solving it for gamma_dis/gamma_ch needs either a non-convex solver
(Gurobi NonConvex=2) or treating them as fixed data and grid-searching
over them (which keeps every solve in between a plain, HiGHS-solvable
MILP).

gamma_dis and gamma_ch are two independent decision variables (one fee
for discharging, one for charging). To collapse them into a single fee
(gamma_dis == gamma_ch at all times), uncomment the ``gamma_equal``
constraint below.

By default, the dynamic grid fee only ever applies to storage (the
handwritten sketch's Middle Level Problem is about storage specifically).
``build_bilevel_model(..., generators_see_fee=True)`` extends gamma_dis to
conventional generators as well, treating generation the same way as
storage discharge: a generator's stationarity condition gains the same
``- gamma_dis_{n(k),t}`` term storage's stat_dis already has (so
lambda = c_n - gamma_dis at the margin, instead of lambda = c_n), and the
objective's fee-flow term gains the matching
``+ sum_n gamma_dis_{n(k),t}*q_{n,t}`` piece. There is no generator analog
of gamma_ch (generators don't charge).

As requested: P_min is NOT part of the lower level (the handwritten sketch
never uses it either). ``validate_no_pmin`` raises a ValueError if any
plant's min_power is nonzero, instead of silently ignoring it.

    Lower level (embedded via KKT), for bus k, time t:

        min   sum_n c_n*q_{n,t}
            + sum_i [c_ch_i*q_ch_{i,t} + c_dis_i*q_dis_{i,t}
                     - gamma_dis_{k(i),t}*q_dis_{i,t} - gamma_ch_{k(i),t}*q_ch_{i,t}]

        s.t.  0 <= q_{n,t} <= P_n^max_t                          : mu_gen_lb/ub
              0 <= q_ch_{i,t} <= P_i^ch,max                      : mu_ch_lb/ub
              0 <= q_dis_{i,t} <= P_i^dis,max                    : mu_dis_lb/ub
              SoC_i^min <= SoC_{i,t} <= SoC_i^max                : mu_soc_lb/ub
              SoC_{i,t} = SoC_{i,t-1} + eta_ch*q_ch - q_dis/eta_dis : nu
              sum_n q_{n,t} + sum_i(q_dis_{i,t}-q_ch_{i,t}) - d_t = 0       : lambda

    Upper level (literal objective, lambda*d_t simplification applied to
    the wholesale-payment part only):

        min   sum_t sum_n c_n*(dq+_{n,t}-dq-_{n,t})                  redispatch cost
            + sum_t lambda_t*d_t                                     wholesale payment
            + sum_t sum_i [gamma_dis_{k(i),t}*q_dis_{i,t}
                            + gamma_ch_{k(i),t}*q_ch_{i,t}]            fee flow (bilinear)

        s.t.  0 <= dq+_{n,t} <= P_n^max_t - q_{n,t}
              0 <= dq-_{n,t} <= q_{n,t}
              -F_l^max <= flow_{l,t} <= F_l^max
              sum_{n(k)}(q_{n,t}+dq+_{n,t}-dq-_{n,t}) + sum_{i(k)}(q_dis_{i,t}-q_ch_{i,t})
                  - d_{k,t} - flow_out_{k,t} = 0
              [lower level's KKT conditions, see above]

        decision variables: gamma_dis_{k,t}, gamma_ch_{k,t} (per bus k),
        dq+_{n,t}, dq-_{n,t}, flow_{l,t} (jointly, with the lower level's
        own primal/dual variables, which become variables of this same
        combined problem).
"""

import pandas as pd
import pyomo.environ as pyo
from lower_level_market_clearing import (
    RESULTS_DIR,
    demand_by_area,
    generator_capacity,
    generator_marginal_cost,
    load_data,
    run,
)

from assume.common.utils import get_supported_solver_pyomo


def validate_no_pmin(plants: pd.DataFrame) -> None:
    if (plants["min_power"] != 0).any():
        bad = plants.loc[plants["min_power"] != 0].index.tolist()
        raise ValueError(
            "This formulation has no P_min constraint in the lower level "
            f"(see module docstring). Units with nonzero min_power: {bad}. "
            "Set min_power to 0 for these units before running this model."
        )


def build_bilevel_model(
    data: dict,
    fee_bound: float | None = None,
    generators_see_fee: bool = False,
) -> pyo.ConcreteModel:
    buses = data["buses"]
    lines = data["lines"]
    plants = data["plants"]
    storages = data["storages"]
    demand_units = data["demand_units"]
    demand_df = data["demand_df"]
    availability_df = data["availability_df"]
    fuel_prices = data["fuel_prices"]

    validate_no_pmin(plants)

    nodal_of_bus = {b: b for b in buses.index}

    gen_bus = {n: row["node"] for n, row in plants.iterrows()}
    sto_bus = {i: row["node"] for i, row in storages.iterrows()}

    time_steps = list(demand_df.index)

    m = pyo.ConcreteModel(name="bilevel_grid_fee_kkt")
    m.T = pyo.Set(initialize=time_steps, ordered=True)
    m.K = pyo.Set(initialize=list(buses.index), ordered=True)
    m.N = pyo.Set(initialize=list(plants.index))
    m.I = pyo.Set(initialize=list(storages.index))
    m.L = pyo.Set(initialize=list(lines.index))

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
    m.c_ch = pyo.Param(m.I, initialize=storages["additional_cost_charge"].to_dict())
    m.c_dis = pyo.Param(m.I, initialize=storages["additional_cost_discharge"].to_dict())

    # single system-wide demand per hour (one aggregate balance, no zone
    # index at all -- see module docstring)
    m.d_total = pyo.Param(m.T, initialize=demand_df.sum(axis=1).to_dict())
    m.d_bus = pyo.Param(
        m.K, m.T, initialize=demand_by_area(demand_units, demand_df, nodal_of_bus)
    )

    m.f_max = pyo.Param(m.L, initialize=(lines["s_nom"] * lines["s_max_pu"]).to_dict())
    bus0 = lines["bus0"].to_dict()
    bus1 = lines["bus1"].to_dict()

    # Big-M constants: the dual-side M is sized off the cost data (generous
    # safety factor); the primal-side M always uses the constraint's own
    # physical bound instead of one global constant, for tighter numerics.
    max_cost = max([*mc.to_dict().values(), 1.0])
    if fee_bound is None:
        fee_bound = 10.0 * max_cost
    M_DUAL = 20.0 * max_cost + 20.0 * fee_bound

    # ---------------- upper-level decision variables ----------------
    # gamma_dis/gamma_ch are set per BUS (m.K): a dynamic grid fee is a
    # locational signal. The wholesale price lambda, by contrast, is a
    # single system-wide value (m.T only, no bus/zone index at all) -- see
    # module docstring.
    m.gamma_dis = pyo.Var(m.K, m.T, within=pyo.Reals, bounds=(-fee_bound, fee_bound))
    m.gamma_ch = pyo.Var(m.K, m.T, within=pyo.Reals, bounds=(-fee_bound, fee_bound))
    m.dq_up = pyo.Var(m.N, m.T, within=pyo.NonNegativeReals)
    m.dq_down = pyo.Var(m.N, m.T, within=pyo.NonNegativeReals)
    m.flow = pyo.Var(m.L, m.T, within=pyo.Reals)
    m.redispatch_cost = pyo.Var(m.T, within=pyo.Reals)
    m.system_payments = pyo.Var(m.T, within=pyo.Reals)

    # Optional: force a single fee (gamma_dis == gamma_ch at every bus/time)
    # instead of two independent discharge/charge fees. Comment this block
    # out to let them vary independently again.
    m.gamma_equal = pyo.Constraint(
        m.K, m.T, rule=lambda m, k, t: m.gamma_dis[k, t] == -m.gamma_ch[k, t]
    )

    # ---------------- embedded lower-level primal variables ----------------
    m.q = pyo.Var(m.N, m.T, within=pyo.NonNegativeReals)
    m.q_ch = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)
    m.q_dis = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)
    m.soc = pyo.Var(m.I, m.T, within=pyo.NonNegativeReals)

    # ---------------- embedded lower-level dual variables ----------------
    # single system-wide price per hour (dual of the one aggregate balance
    # constraint below) -- no zone index, see module docstring.
    m.lam = pyo.Var(m.T, within=pyo.Reals)
    m.nu = pyo.Var(m.I, m.T, within=pyo.Reals)
    # dual of the terminal SoC constraint below (soc_terminal) -- an
    # equality, like soc_dynamics' own nu, so no Big-M/complementary
    # slackness is needed for it either.
    m.nu_term = pyo.Var(m.I, within=pyo.Reals)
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

    # binary for the no-simultaneous-charge/discharge Big-M below -- a pure
    # tie-breaking device (like the CS binaries above), not a genuine
    # optimality condition of the handwritten lower-level LP: the LP's own
    # optimum never *needs* both > 0 at once (c_ch == c_dis == 0 makes it
    # merely *not punished*), so restricting to z_cycle's exclusive vertices
    # only rules out spurious degenerate alternates, it doesn't change the
    # optimal value or require its own dual/stationarity term.
    m.z_cycle = pyo.Var(m.I, m.T, within=pyo.Binary)

    # ================= lower-level primal feasibility =================
    m.gen_ub = pyo.Constraint(m.N, m.T, rule=lambda m, n, t: m.q[n, t] <= m.p_max[n, t])
    m.ch_ub = pyo.Constraint(
        m.I, m.T, rule=lambda m, i, t: m.q_ch[i, t] <= m.P_ch_max[i]
    )
    m.dis_ub = pyo.Constraint(
        m.I, m.T, rule=lambda m, i, t: m.q_dis[i, t] <= m.P_dis_max[i]
    )
    m.no_simultaneous_ch = pyo.Constraint(
        m.I, m.T, rule=lambda m, i, t: m.q_ch[i, t] <= m.P_ch_max[i] * m.z_cycle[i, t]
    )
    m.no_simultaneous_dis = pyo.Constraint(
        m.I,
        m.T,
        rule=lambda m, i, t: m.q_dis[i, t] <= m.P_dis_max[i] * (1 - m.z_cycle[i, t]),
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

    # closed-loop storage: force the storage back to its initial SoC by the
    # end of the horizon. Without this, the objective (redispatch cost
    # only, with c_ch == c_dis == 0) is indifferent to leftover SoC or to
    # wasteful simultaneous charge/discharge -- any trajectory hitting the
    # same minimal redispatch cost is an equally valid optimum, so the
    # solver has no reason to pick one that empties the storage again.
    m.soc_terminal = pyo.Constraint(
        m.I, rule=lambda m, i: m.soc[i, time_steps[-1]] == m.soc_init[i]
    )

    def lower_balance_rule(m, t):
        gen = sum(m.q[n, t] for n in m.N)
        sto = sum(m.q_dis[i, t] - m.q_ch[i, t] for i in m.I)
        return gen + sto - m.d_total[t] == 0

    m.lower_balance = pyo.Constraint(m.T, rule=lower_balance_rule)

    # ================= lower-level stationarity =================
    def stat_gen_rule(m, n, t):
        fee_term = m.gamma_dis[gen_bus[n], t] if generators_see_fee else 0
        return m.c[n] - fee_term + m.mu_gen_ub[n, t] - m.mu_gen_lb[n, t] - m.lam[t] == 0

    m.stat_gen = pyo.Constraint(m.N, m.T, rule=stat_gen_rule)

    def stat_ch_rule(m, i, t):
        k = sto_bus[i]
        return (
            m.lam[t]
            + m.nu[i, t] * m.eta_ch[i]
            + m.mu_ch_ub[i, t]
            - m.mu_ch_lb[i, t]
            - m.gamma_ch[k, t]
            + m.c_ch[i]
            == 0
        )

    m.stat_ch = pyo.Constraint(m.I, m.T, rule=stat_ch_rule)

    def stat_dis_rule(m, i, t):
        k = sto_bus[i]
        return (
            m.lam[t]
            + m.nu[i, t] / m.eta_dis[i]
            - m.mu_dis_ub[i, t]
            + m.mu_dis_lb[i, t]
            - m.c_dis[i]
            + m.gamma_dis[k, t]
            == 0
        )

    m.stat_dis = pyo.Constraint(m.I, m.T, rule=stat_dis_rule)

    def stat_soc_rule(m, i, t):
        t_idx = time_steps.index(t)
        term = m.mu_soc_ub[i, t] - m.mu_soc_lb[i, t] - m.nu[i, t]
        if t_idx < len(time_steps) - 1:
            term = term + m.nu[i, time_steps[t_idx + 1]]
        else:
            # soc[i, t_last] also appears in soc_terminal (dual nu_term)
            term = term + m.nu_term[i]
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

    # ================= upper-level (redispatch + fee) constraints =================
    m.dq_up_max = pyo.Constraint(
        m.N, m.T, rule=lambda m, n, t: m.dq_up[n, t] <= m.p_max[n, t] - m.q[n, t]
    )
    m.dq_down_max = pyo.Constraint(
        m.N, m.T, rule=lambda m, n, t: m.dq_down[n, t] <= m.q[n, t]
    )
    m.flow_ub = pyo.Constraint(
        m.L, m.T, rule=lambda m, ln, t: m.flow[ln, t] <= m.f_max[ln]
    )
    m.flow_lb = pyo.Constraint(
        m.L, m.T, rule=lambda m, ln, t: m.flow[ln, t] >= -m.f_max[ln]
    )

    def upper_balance_rule(m, k, t):
        gen = sum(
            m.q[n, t] + m.dq_up[n, t] - m.dq_down[n, t] for n in m.N if gen_bus[n] == k
        )
        sto = sum(m.q_dis[i, t] - m.q_ch[i, t] for i in m.I if sto_bus[i] == k)
        flow_out = sum(m.flow[ln, t] for ln in m.L if bus0[ln] == k) - sum(
            m.flow[ln, t] for ln in m.L if bus1[ln] == k
        )
        return gen + sto - m.d_bus[k, t] - flow_out == 0

    m.upper_balance = pyo.Constraint(m.K, m.T, rule=upper_balance_rule)

    # m.redispatch_cost[t] can't be assigned a sum directly (`[t] = ...` sets
    # a Var's *value*, which needs a plain number -- it can't hold a
    # pyomo expression of other variables still being solved for). Tying it
    # to the redispatch terms needs its own equality constraint; the
    # per-hour ">= 0" is then a separate constraint on that same variable.
    def redispatch_cost_def_rule(m, t):
        return m.redispatch_cost[t] == sum(
            m.c[n] * (m.dq_up[n, t] - m.dq_down[n, t]) for n in m.N
        )

    m.redispatch_cost_def = pyo.Constraint(m.T, rule=redispatch_cost_def_rule)

    def no_strategic_redispatch(m, t):
        return m.redispatch_cost[t] >= 0

    m.no_strategic_redispatch = pyo.Constraint(m.T, rule=no_strategic_redispatch)

    def system_payments_def_rule(m, t):
        return m.system_payments[t] == m.lam[t] * m.d_total[t]

    m.system_payments_def = pyo.Constraint(m.T, rule=system_payments_def_rule)

    def no_strategic_system_payments(m, t):
        return m.system_payments[t] >= 0

    m.no_strategic_system_payments = pyo.Constraint(
        m.T, rule=no_strategic_system_payments
    )

    # only allow gamma to be unequal 0 in time steps 1 and 3 -- m.T holds the
    # actual pandas Timestamps (from demand_df.index), not plain integers, so
    # comparing `t != 1` always evaluates True (a Timestamp is never equal to
    # a bare int) and zeroed gamma out everywhere. Compare against the real
    # Timestamps at those positions instead.
    congested_hours = {time_steps[1], time_steps[3]}
    m.gamma_dis_nonzero = pyo.Constraint(
        m.K,
        m.T,
        rule=lambda m, k, t: (
            pyo.Constraint.Skip if t in congested_hours else m.gamma_dis[k, t] == 0
        ),
    )
    m.gamma_ch_nonzero = pyo.Constraint(
        m.K,
        m.T,
        rule=lambda m, k, t: (
            pyo.Constraint.Skip if t in congested_hours else m.gamma_ch[k, t] == 0
        ),
    )

    # m.flow_def = pyo.Constraint(m.L, m.T, rule=flow_def_rule)

    # ================= fee magnitude (|gamma_dis| + |gamma_ch|, linearized) =================
    # standard epigraph linearization of |gamma|: each _abs var is only
    # pinned down to the true absolute value at the optimum because the
    # objective below has a positive coefficient on it (minimizing pushes it
    # down onto the tighter of the two bounds). Per bus/time (not aggregated
    # like the fee flow itself), so each individual gamma_dis[k,t]/
    # gamma_ch[k,t] is penalized directly -- this is what pins the fee down
    # to a specific, non-degenerate value instead of letting it roam freely
    # as long as some aggregate nets out to zero.
    # Not used by the current objective (no fee_magnitude term) -- commented
    # out rather than removed since re-adding a fee-magnitude penalty is one
    # of the objective variants still being explored.
    # m.gamma_dis_abs = pyo.Var(m.K, m.T, within=pyo.NonNegativeReals)
    # m.gamma_dis_abs_pos = pyo.Constraint(
    #     m.K, m.T, rule=lambda m, k, t: m.gamma_dis_abs[k, t] >= m.gamma_dis[k, t]
    # )
    # m.gamma_dis_abs_neg = pyo.Constraint(
    #     m.K, m.T, rule=lambda m, k, t: m.gamma_dis_abs[k, t] >= -m.gamma_dis[k, t]
    # )
    # m.gamma_ch_abs = pyo.Var(m.K, m.T, within=pyo.NonNegativeReals)
    # m.gamma_ch_abs_pos = pyo.Constraint(
    #     m.K, m.T, rule=lambda m, k, t: m.gamma_ch_abs[k, t] >= m.gamma_ch[k, t]
    # )
    # m.gamma_ch_abs_neg = pyo.Constraint(
    #     m.K, m.T, rule=lambda m, k, t: m.gamma_ch_abs[k, t] >= -m.gamma_ch[k, t]
    # )

    # ================= upper-level (master) objective: literal sketch =================
    def obj_rule(m):
        # redispatch_cost = sum(
        #    m.c[n] * (m.dq_up[n, t] - m.dq_down[n, t]) for n in m.N for t in m.T
        # )

        # real resource/engineering cost of the pre-redispatch clearing
        # (c_n*q_n, c_ch_i*q_ch_i, c_dis_i*q_dis_i) -- plain linear, in place
        # of the wholesale settlement (lambda_t*d_total_t) the literal sketch
        # uses: this makes the TSO minimize true system cost instead of its
        # own net payment position. Not used by the current objective, kept
        # for testing a "true system cost" objective variant.
        # system_cost = sum(m.c[n] * m.q[n, t] for n in m.N for t in m.T) + sum(
        #     m.c_ch[i] * m.q_ch[i, t] + m.c_dis[i] * m.q_dis[i, t]
        #     for i in m.I
        #     for t in m.T
        # )

        # fee_magnitude penalizes |gamma_dis| + |gamma_ch| (needs the
        # gamma_*_abs block above, also commented out). Not used by the
        # current objective.
        # fee_magnitude = sum(
        #     m.gamma_dis_abs[k, t] + m.gamma_ch_abs[k, t] for k in m.K for t in m.T
        # )

        # fee_flow is the literal sketch's bilinear fee-flow term (gamma*q
        # for storage, plus generators when generators_see_fee). Not used by
        # the current objective.
        # fee_flow = sum(
        #     m.gamma_dis[sto_bus[i], t] * m.q_dis[i, t]
        #     + m.gamma_ch[sto_bus[i], t] * m.q_ch[i, t]
        #     for i in m.I
        #     for t in m.T
        # )
        # if generators_see_fee:
        #     fee_flow += sum(
        #         m.gamma_dis[gen_bus[n], t] * m.q[n, t] for n in m.N for t in m.T
        #     )

        # system payments: market price * total system demand (see module
        # docstring's "lambda*d_t simplification"). Not used by the current
        # objective (redispatch cost only).
        # system_payments = sum(m.lam[t] * m.d_total[t] for t in m.T)
        # system_payments = sum(m.system_payments[t] for t in m.T)

        # bilinear system payment and redispatch costs simplified to only have engpassrent in it
        # return sum(
        #    (m.lam[t] - m.c[n]) * m.dq_down[n, t] + (-m.lam[t] + m.c[n]) * m.dq_up[n, t]
        #    for n in m.N
        #    for t in m.T
        # )

        return sum(m.redispatch_cost[t] for t in m.T)  # + fee_flow + fee_magnitude

    m.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize)

    return m


def solve_model(m: pyo.ConcreteModel, use_gurobi: bool = False) -> None:
    """``use_gurobi=False`` uses HiGHS (appsi_highs) -- only valid for a
    plain MILP, i.e. with gamma_dis/gamma_ch fixed (see module docstring).
    ``use_gurobi=True`` uses Gurobi's non-convex solver, needed once
    gamma_dis/gamma_ch are free variables (genuinely bilinear objective).

    Note: pyomo's legacy "gurobi_direct"/"gurobi" plugins call gurobipy's
    addConstr(..., sense=...) with a keyword signature that newer gurobipy
    releases (here: 12.0.3) no longer accept -- that raises
    ``TypeError: addConstr() got an unexpected keyword argument 'sense'``.
    The APPSI interface ("appsi_gurobi") uses a different, maintained code
    path and does not have this problem.
    """
    if use_gurobi:
        solver = pyo.SolverFactory("appsi_gurobi")
        solver.gurobi_options["NonConvex"] = 2
        solver.gurobi_options["MIPGap"] = 0.01
        results = solver.solve(m)
    else:
        solver_name = get_supported_solver_pyomo("appsi_highs")
        solver = pyo.SolverFactory(solver_name)
        results = solver.solve(m, tee=False)
    status = results.solver.termination_condition
    if status != pyo.TerminationCondition.optimal:
        raise RuntimeError(f"Solver did not find an optimal solution: {status}")


def extract_results(m: pyo.ConcreteModel) -> dict:
    gamma_dis = pd.DataFrame(
        {k: {t: pyo.value(m.gamma_dis[k, t]) for t in m.T} for k in m.K}
    )
    gamma_ch = pd.DataFrame(
        {k: {t: pyo.value(m.gamma_ch[k, t]) for t in m.T} for k in m.K}
    )
    dispatch = pd.DataFrame({n: {t: pyo.value(m.q[n, t]) for t in m.T} for n in m.N})
    dq_up = pd.DataFrame({n: {t: pyo.value(m.dq_up[n, t]) for t in m.T} for n in m.N})
    dq_down = pd.DataFrame(
        {n: {t: pyo.value(m.dq_down[n, t]) for t in m.T} for n in m.N}
    )
    storage_net = pd.DataFrame(
        {
            i: {t: pyo.value(m.q_dis[i, t]) - pyo.value(m.q_ch[i, t]) for t in m.T}
            for i in m.I
        }
    )
    soc = pd.DataFrame({i: {t: pyo.value(m.soc[i, t]) for t in m.T} for i in m.I})
    # single system-wide price per hour (no zone index, see module docstring)
    lam = pd.Series({t: pyo.value(m.lam[t]) for t in m.T}, name="lambda_star")
    flow = pd.DataFrame({ln: {t: pyo.value(m.flow[ln, t]) for t in m.T} for ln in m.L})

    for df in (
        gamma_dis,
        gamma_ch,
        dispatch,
        dq_up,
        dq_down,
        storage_net,
        soc,
        lam,
        flow,
    ):
        df.index.name = "datetime"

    redispatch_cost = sum(
        pyo.value(m.c[n]) * (pyo.value(m.dq_up[n, t]) - pyo.value(m.dq_down[n, t]))
        for n in m.N
        for t in m.T
    )
    # "system costs" -- variable cost * quantity (c_n*q_n, c_dis_i*q_dis_i,
    # c_ch_i*q_ch_i). This is a real resource/engineering cost, independent
    # of the market price. NOT the same thing as "system payments" below.
    generator_costs = sum(
        pyo.value(m.c[n]) * pyo.value(m.q[n, t]) for n in m.N for t in m.T
    )
    storage_costs = sum(
        pyo.value(m.c_ch[i]) * pyo.value(m.q_ch[i, t])
        + pyo.value(m.c_dis[i]) * pyo.value(m.q_dis[i, t])
        for i in m.I
        for t in m.T
    )
    system_costs = generator_costs + storage_costs
    # true engineering cost (redispatch + generation + storage), reported
    # for comparison only -- it is NOT what m.obj optimizes (m.obj is the
    # TSO's literal net payment position, see module docstring).
    total_system_cost = redispatch_cost + system_costs

    # "system payments" -- market price * quantity (lambda_t*q_n for
    # generators, lambda_t*(q_dis_i-q_ch_i) for storage: a discharge is a
    # sale into the market, a charge is a purchase from it). This is the
    # actual EUR that changes hands at the wholesale price, independent of
    # any unit's own variable cost -- do not confuse with "system costs".
    generator_payments = sum(
        pyo.value(m.lam[t]) * pyo.value(m.q[n, t]) for n in m.N for t in m.T
    )
    storage_payments = sum(
        pyo.value(m.lam[t]) * (pyo.value(m.q_dis[i, t]) - pyo.value(m.q_ch[i, t]))
        for i in m.I
        for t in m.T
    )
    system_payments = generator_payments + storage_payments

    total_system_payments = generator_payments + storage_payments + redispatch_cost

    # per-hour versions of the same breakdowns, for time-resolved plots
    # (the scalars above are just these summed over m.T).
    redispatch_cost_t = pd.Series(
        {
            t: sum(
                pyo.value(m.c[n])
                * (pyo.value(m.dq_up[n, t]) - pyo.value(m.dq_down[n, t]))
                for n in m.N
            )
            for t in m.T
        },
        name="redispatch_cost",
    )
    generator_costs_t = pd.Series(
        {t: sum(pyo.value(m.c[n]) * pyo.value(m.q[n, t]) for n in m.N) for t in m.T},
        name="generator_costs",
    )
    storage_costs_t = pd.Series(
        {
            t: sum(
                pyo.value(m.c_ch[i]) * pyo.value(m.q_ch[i, t])
                + pyo.value(m.c_dis[i]) * pyo.value(m.q_dis[i, t])
                for i in m.I
            )
            for t in m.T
        },
        name="storage_costs",
    )
    system_costs_t = (generator_costs_t + storage_costs_t).rename("system_costs")
    generator_payments_t = pd.Series(
        {t: pyo.value(m.lam[t]) * sum(pyo.value(m.q[n, t]) for n in m.N) for t in m.T},
        name="generator_payments",
    )
    storage_payments_t = pd.Series(
        {
            t: pyo.value(m.lam[t])
            * sum(pyo.value(m.q_dis[i, t]) - pyo.value(m.q_ch[i, t]) for i in m.I)
            for t in m.T
        },
        name="storage_payments",
    )
    for s in (
        redispatch_cost_t,
        generator_costs_t,
        storage_costs_t,
        system_costs_t,
        generator_payments_t,
        storage_payments_t,
    ):
        s.index.name = "datetime"

    return {
        "gamma_dis": gamma_dis,
        "gamma_ch": gamma_ch,
        "dispatch": dispatch,
        "dq_up": dq_up,
        "dq_down": dq_down,
        "storage_net": storage_net,
        "soc": soc,
        "lambda_star": lam,
        "flow": flow,
        "redispatch_cost": redispatch_cost,
        "total_system_cost": total_system_cost,
        "objective_value": pyo.value(m.obj),
        "generator_costs": generator_costs,
        "storage_costs": storage_costs,
        "system_costs": system_costs,
        "generator_payments": generator_payments,
        "storage_payments": storage_payments,
        "system_payments": system_payments,
        "total_system_payments": total_system_payments,
        "redispatch_cost_t": redispatch_cost_t,
        "generator_costs_t": generator_costs_t,
        "storage_costs_t": storage_costs_t,
        "system_costs_t": system_costs_t,
        "generator_payments_t": generator_payments_t,
        "storage_payments_t": storage_payments_t,
    }


def main() -> None:
    data = load_data(n_hours=4)

    # --- validation: gamma_dis/gamma_ch fixed at 0. It must then
    # reproduce the *same dispatch and price* as the existing zonal
    # clearing element-for-element (not the same objective value anymore:
    # m.obj is now the TSO's literal net payment, not true cost). Fixing
    # gamma no longer makes this a plain MILP: the current objective has a
    # lam[t]*dq_up/dq_down[n,t] bilinear term regardless of gamma, so this
    # needs Gurobi's non-convex solver too, not just the free-gamma case
    # below.
    m0 = build_bilevel_model(data)
    for k in m0.K:
        for t in m0.T:
            m0.gamma_dis[k, t].fix(0.0)
            m0.gamma_ch[k, t].fix(0.0)
    solve_model(m0, use_gurobi=True)
    result0 = extract_results(m0)

    zonal = run("zonal", data)

    print(
        "=== Validation: gamma_dis/gamma_ch fixed at 0 vs. existing zonal clearing ==="
    )
    print(
        "max |dispatch difference|:",
        (result0["dispatch"] - zonal["dispatch"]).abs().max().max(),
    )
    print(
        "max |price difference|:   ",
        (result0["lambda_star"] - zonal["prices"]["DE"]).abs().max(),
    )
    print(f"total system cost (bilevel, gamma=0): {result0['total_system_cost']:.4f}")
    print(f"literal objective (gamma=0):          {result0['objective_value']:.4f}")
    print(
        f"system costs (c*q):     {result0['system_costs']:.4f} "
        f"(generators {result0['generator_costs']:.4f}, "
        f"storage {result0['storage_costs']:.4f})"
    )
    print(
        f"system payments (lam*q): {result0['system_payments']:.4f} "
        f"(generators {result0['generator_payments']:.4f}, "
        f"storage {result0['storage_payments']:.4f})"
    )
    print(
        f"total system payments (lam*q + redispatch): {result0['total_system_payments']:.4f}"
    )
    print()

    # --- actual run: gamma_dis/gamma_ch free, solved with Gurobi's
    # non-convex solver (genuinely bilinear objective, see docstring) ---
    m = build_bilevel_model(data)
    solve_model(m, use_gurobi=True)
    result = extract_results(m)

    print("=== gamma_dis/gamma_ch free, solved with Gurobi NonConvex=2 ===")
    print(f"literal objective (optimal):  {result['objective_value']:.4f}")
    print(
        f"  (vs. gamma=0 literal objective: {result0['objective_value']:.4f}, "
        f"improvement {result0['objective_value'] - result['objective_value']:.4f})"
    )
    print(f"total system cost at this solution:    {result['total_system_cost']:.4f}")
    print(
        f"system costs (c*q):     {result['system_costs']:.4f} "
        f"(generators {result['generator_costs']:.4f}, "
        f"storage {result['storage_costs']:.4f})"
    )
    print(
        f"system payments (lam*q): {result['system_payments']:.4f} "
        f"(generators {result['generator_payments']:.4f}, "
        f"storage {result['storage_payments']:.4f})"
    )
    print(
        f"total system payments (lam*q + redispatch): {result['total_system_payments']:.4f}"
    )
    print()
    print("optimal gamma_dis (discharge fee):")
    print(result["gamma_dis"])
    print("optimal gamma_ch (charge fee):")
    print(result["gamma_ch"])

    RESULTS_DIR.mkdir(exist_ok=True)
    result["gamma_dis"].to_csv(RESULTS_DIR / "bilevel_gamma_dis.csv")
    result["gamma_ch"].to_csv(RESULTS_DIR / "bilevel_gamma_ch.csv")
    result["dispatch"].to_csv(RESULTS_DIR / "bilevel_dispatch.csv")
    result["dq_up"].to_csv(RESULTS_DIR / "bilevel_redispatch_up.csv")
    result["dq_down"].to_csv(RESULTS_DIR / "bilevel_redispatch_down.csv")
    result["storage_net"].to_csv(RESULTS_DIR / "bilevel_storage_net.csv")
    result["soc"].to_csv(RESULTS_DIR / "bilevel_soc.csv")
    result["flow"].to_csv(RESULTS_DIR / "bilevel_flow.csv")


if __name__ == "__main__":
    main()
