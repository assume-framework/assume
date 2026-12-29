# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

"""Tools to build and solve the optimization problems of the market coupling with linopy."""

import logging
from typing import Any

import linopy
import numpy as np
import pandas as pd
import scipy.sparse as sp
import xarray as xr
from linopy.solvers import Solver

logging.getLogger("linopy").setLevel(logging.WARNING)

# Options for a reproducible result.
SOLVER_OPTIONS: dict[str, dict[str, Any]] = {
    "highs": {"output_flag": False, "threads": 1, "random_seed": 0},
    "gurobi": {"OutputFlag": 0, "Threads": 1},
}
# Without these options, SCIP simplifies the problem and returns wrong shadow prices.
LINEAR_OPTIONS = {
    "scip": {
        "presolving/maxrounds": 0,
        "propagating/maxrounds": 0,
        "propagating/maxroundsroot": 0,
    }
}
# The solver of HiGHS for quadratic problems does not always come to an end.
QUADRATIC_OPTIONS = {"highs": {"qp_iteration_limit": 20000}}
# Options of integer problems, {gap} is the absolute gap in €. The welfare contains the value of
# price-taking demand at the maximum price, therefore a relative gap is not meaningful.
INTEGER_OPTIONS: dict[str, dict[str, Any]] = {
    "highs": {
        "mip_rel_gap": 0.0,
        "mip_abs_gap": "{gap}",
        # take a large part of the time in large auctions without a better result
        "mip_heuristic_run_root_reduced_cost": False,
        "mip_heuristic_run_rins": False,
    },
    "gurobi": {"MIPGap": 0.0, "MIPGapAbs": "{gap}"},
    "scip": {"limits/gap": 0.0, "limits/absgap": "{gap}"},
}
# Additional options of integer problems with critical elements, for the same reason. Without
# them, this heuristic is needed for a good result.
FLOW_BASED_OPTIONS = {"highs": {"mip_heuristic_run_rens": False}}
# names of the options for the maximum number of nodes in the search tree
NODE_OPTIONS = {
    "highs": "mip_max_nodes",
    "gurobi": "NodeLimit",
    "scip": "limits/nodes",
}


def data(values, dim: str) -> xr.DataArray:
    """Returns an array with a numbered dimension, as needed by linopy."""
    values = np.asarray(values)
    coords = {dim: np.arange(len(values))}
    return xr.DataArray(values, dims=[dim], coords=coords)


def index(size: int, dim: str) -> list[pd.RangeIndex]:
    """Returns the coordinates of a numbered dimension."""
    return [pd.RangeIndex(size, name=dim)]


def sparse_dot(matrix, variable, row_dim: str):
    """
    Returns the linear expression ``matrix @ variable`` for a sparse matrix.

    Every row gets an entry with the coefficient zero. Otherwise linopy treats rows without
    an entry as missing and drops them from every sum they are part of.
    """
    matrix = sp.coo_array(matrix)
    dim = variable.dims[0]
    n_rows = matrix.shape[0]
    rows = np.r_[matrix.row, np.arange(n_rows)]
    columns = np.r_[matrix.col, np.zeros(n_rows, dtype=int)]
    values = np.r_[matrix.data, np.zeros(n_rows)]
    entries = 1 * variable.isel({dim: data(columns, "entry")})
    if dim in entries.coords:
        entries = entries.drop_vars(dim)
    rows = data(rows, "entry").rename(row_dim)
    return (entries * data(values, "entry")).groupby(rows).sum()


def total(expressions: list):
    """Returns the sum of a list with at least one expression."""
    result = expressions[0]
    for expression in expressions[1:]:
        result = result + expression
    return result


class Problem:
    """
    A linopy model which can be solved several times with changed bounds.

    Solvers with an in-memory interface keep the model and start from the last solution. The
    other ones get the whole model each time.

    Args:
        model (linopy.Model): The model.
        solver_name (str): Name of a solver supported by linopy.
        user_options (dict): Options which overwrite the default ones.
        gap (float | None): Absolute gap in € for integer problems.
        max_nodes (int | None): Maximum number of nodes of the search tree in integer problems.
    """

    def __init__(
        self,
        model: linopy.Model,
        solver_name: str,
        user_options: dict | None = None,
        gap: float | None = None,
        max_nodes: int | None = None,
    ):
        self.model = model
        self.solver_name = solver_name
        self.gap = gap or 0.0
        options = dict(SOLVER_OPTIONS.get(solver_name, {}))
        if gap is not None:
            for key, value in INTEGER_OPTIONS.get(solver_name, {}).items():
                options[key] = gap if value == "{gap}" else value
            if max_nodes is not None and solver_name in NODE_OPTIONS:
                options[NODE_OPTIONS[solver_name]] = max_nodes
        else:
            options |= LINEAR_OPTIONS.get(solver_name, {})
        if model.is_quadratic:
            options |= QUADRATIC_OPTIONS.get(solver_name, {})
        self.options = options | (user_options or {})
        self.solver = None
        if Solver.from_name(solver_name).supports_persistent_update:
            self.solver = Solver.from_name(
                solver_name,
                model,
                io_api="direct",
                track_updates=True,
                options=self.options,
            )

    def solve(self) -> bool:
        """
        Solves the model.

        Returns:
            bool: Whether there is a solution. For integer problems, this can also be the best
            one found within the limits of the solver, see ``bound``.
        """
        if self.solver is not None:
            result = self.solver.solve(model=self.model)
            self.condition = result.status.termination_condition.value
            solution = result.solution
            found = False
            if solution is not None and np.isfinite(solution.objective):
                found = True
                # faster than writing the result to the model
                self.primal = np.asarray(solution.primal)
                self.duals = np.asarray(solution.dual)
                self.objective = float(solution.objective)
            report = result.report
        else:
            _, self.condition = self.model.solve(
                solver_name=self.solver_name, **self.options
            )
            objective = self.model.objective.value
            found = False
            if objective is not None and np.isfinite(objective):
                found = True
                self.objective = float(objective)
            report = self.model.solver.report
        self.is_optimal = self.condition == "optimal"
        self.is_infeasible = "infeasible" in self.condition
        self.bound = getattr(report, "dual_bound", None)
        if self.bound is None or not np.isfinite(self.bound):
            # the best possible value can be lower by the accepted gap
            is_solved = found and self.is_optimal
            self.bound = self.objective - self.gap if is_solved else -np.inf
        if self.model.type in ("MILP", "MIQP"):
            return found and not self.is_infeasible
        return found and self.is_optimal

    def value(self, name: str) -> np.ndarray:
        """Returns the solution of a variable."""
        variable = self.model.variables[name]
        if self.solver is None:
            return variable.solution.values
        return self.primal[variable.labels.values]

    def dual(self, name: str) -> np.ndarray:
        """Returns the shadow prices of a constraint."""
        constraint = self.model.constraints[name]
        if self.solver is None:
            # conditions without any variable, e.g. of a zone without orders, have none
            return np.nan_to_num(constraint.dual.values)
        return self.duals[constraint.labels.values]
