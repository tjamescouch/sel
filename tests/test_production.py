"""A ChatGPT-written production-planning QP: a four-week, three-product
factory with inventory, backlog, overtime, and capacity constraints, priced
in dollars. One edit from the original: parentheses around the inner k-sum
of the objective -- as literally written the overtime term fell inside the
reduction body (pricing overtime 3x), which sel's trailing-term warning
flagged; this is the grouping the author meant. The dollar scale (cost
gradient ~50 against constraint rows ~1) used to stall the lbfgs augmented
Lagrangian at a violation of 1e-3 and earn a feasible convex program the
note "constraints appear infeasible"; the AL now solves its subproblem
per-unit internally. The optimum 960.374 is pinned by two independent
routes: sel via newton, and scipy SLSQP polished from sel's point
(cold-start SLSQP stalls at 965.403 -- worse than sel)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program  # noqa: E402

PLAN = """
demand = [
  [8, 5, 4],
  [6, 8, 5],
  [10, 4, 7],
  [7, 6, 6]
]

machine_hours = [1.0, 1.4, 0.8]
labor_hours   = [0.5, 0.8, 1.2]

unit_cost    = [12, 9, 15]
holding_cost = [0.8, 0.6, 1.0]
late_cost    = [40, 35, 50]

overtime_cost = 22.0

machine_capacity = [20.0, 19.5, 19.5, 22.5]
labor_capacity   = [18.0, 20.0, 18.0, 20.0]

overtime_limit = [1.5, 2.0, 2.0, 1.5]
warehouse_capacity = [4.0, 4.0, 4.0, 4.0]

plan = @[make: [4, 3] >= 0,
         stock: [5, 3] >= 0,
         backlog: [5, 3] >= 0,
         overtime: [4] >= 0]

  +[t: 0..3] (
    (+[k: 0..2] (
      unit_cost[k] * make[t,k]
      + 0.03 * make[t,k]^2
      + holding_cost[k] * stock[t+1,k]
      + late_cost[k] * backlog[t+1,k]
    ))
    + overtime_cost * overtime[t]
  )

  st
    stock[0,k] = 0,
    backlog[0,k] = 0,

    stock[t+1,k] - backlog[t+1,k]
      = stock[t,k] - backlog[t,k]
        + make[t,k] - demand[t,k],

    +[k] machine_hours[k] * make[t,k]
      <= machine_capacity[t] + overtime[t],

    +[k] labor_hours[k] * make[t,k]
      <= labor_capacity[t],

    +[k] stock[t+1,k] <= warehouse_capacity[t],

    overtime[t] <= overtime_limit[t],

    stock[4,k] = 0,
    backlog[4,k] = 0

plan via lbfgs
"""


def test_dollar_priced_qp_converges_under_the_al():
    w = Program(PLAN).run("plan")
    assert w.converged, w.note
    assert w.violation < 1e-5
    assert float(w.objective) == pytest.approx(960.374, abs=2e-2)
    # the plan itself: overtime only in the tight third week, no backlog left
    assert float(np.asarray(w["overtime"])[2]) > 1.0
    assert float(np.abs(np.asarray(w["backlog"])).max()) < 1e-3
