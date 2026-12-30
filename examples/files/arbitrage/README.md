# Free money in a table of quotes, or a proof there is none

`arbitrage.sel` reads a table of currency quotes and asks one question twice.
`trade` looks for the round trip that earns the most. `fair` looks for prices
that explain every quote. No trade can earn more than the fair prices leave
unexplained, so when the two meet, each proves the other:

```math
\max_{0\le x\le 1}\ \sum_{ij}(G_{ij}-1)\,x_{ij}\ \ \text{s.t.}\ \ \sum_i G_{ij}x_{ij}\ge\sum_i x_{ji}\qquad=\qquad\min_{p\ge 1}\ \sum_{ij}\big(G_{ij}\,p_j-p_i\big)_+
```

```sel
trade = ^[x: [4, 4]] +[i, j] (G[i, j] - 1) x[i, j]
  st o (G * x) - x o >= 0, x >= 0, x <= 1
trade via lbfgs

fair = @[p: [4], s: [4, 4]] +[i, j] s[i, j]
  st s >= gap, s >= 0, p >= 1
  where gap[i, j] = G[i, j] p[j] - p[i]
fair via lbfgs
```

`G[i, j]` is what a dollar of currency `i` is worth after it becomes `j`, costs
included. `x[i, j]` is how many dollars to turn, at most one per pair, and the
first constraint says no currency may go short.

```
python examples/files/arbitrage/run.py          # about 20 s; writes arbitrage.png
```

<img src="arbitrage.png" width="860" alt="Left: four currencies, with the trades SEL makes in red, dollars to euros to pounds and back. Right: profit against how far EUR/GBP is marked up; SEL's trade and its fair-price bound both sit on the linear program's line, flat at zero until costs are covered">

**The quotes are invented.** They are consistent apart from one pair, EUR/GBP,
marked up by a chosen amount. Trading costs 0.02% to 0.07% per pair.

**A mispricing is not yet an arbitrage.** Marked up 0.05%, the pair is wrong
and there is still no profit: three trades cost more than that. `trade`
returns zero, and `fair` returns prices that show why.

**At 0.5% the round trip is dollars, euros, pounds, dollars.** It returns
1.003996 per dollar. The same loop stays the best one up to 1%.

## If it were burned into a chip

Nothing here has been built in hardware. This is what the mathematics offers a
chip, and where that might be worth having.

The search is slow and the proof is fast. `trade` is an iterative solve. But
once `fair` has produced prices `p`, checking a quote against them is one
multiplication and one comparison:

```math
Q_{ij}\,p_j\gt p_i
```

```
alarm when   Q[i, j] * p[j] > p[i]
```

Multiply that around any loop and the prices cancel. So if every quote passes,
no loop returns more than it costs, and a silent alarm is a proof. This holds
for any positive prices, in integers, with no rounding. Stale prices can only
cause false alarms, never a miss. The checks are independent, so a chip can do
all twelve at once while software refreshes the prices at leisure.

Where that shape could fit:

- **Checking your own prices before they leave.** A market maker quoting many
  related pairs can hand out free money by mistake. A check in the sending
  path can hold back a table that contradicts itself. This looks like the best
  fit: the quotes are your own, so there is no race to win.
- **An exchange's guard rail.** The same test on incoming orders flags a price
  that disagrees with every other, such as a misplaced decimal point.
- **A filter in front of a slower system.** Most updates change nothing. The
  alarm drops those and wakes the full solver for the rest.
- **Hunting for arbitrage.** The obvious use and the hardest to profit from.
  The chip answers "is there one" quickly, but the profit depends on being
  first, on the quoted size being real and on every leg filling.
- **Networks that are not money.** Goods, power or data moved with a loss on
  each hop have the same structure: a loop that returns more than it took
  means a meter or a table is wrong.

**Why perhaps not an ASIC.** A custom chip costs a great deal before the first
one works, and then cannot change. Currencies and prices fit in memory, so
those can. The rules of a market cannot. An FPGA does the same arithmetic and
can be reprogrammed, so it is the sensible first step. An ASIC would need high
volume, or a delay so tight that nothing else meets it.
[sel2rtl](https://github.com/tjamescouch/sel2rtl) is the route from SEL to
Verilog; this example has not been through it.

## What is left out

Every trade is assumed to fill, at once, at the quoted price. Real quotes have
limited size, go stale and move when you trade, and that usually eats the
profit. This is an example of a method, not trading advice.

## What is checked

- **Each proves the other.** `trade` and `fair` are separate solves. At all
  seven mark-ups they agree to 2e-7 (measured 6e-8).
- **A different solver.** `reference.py` states the same trade as a textbook
  linear program for scipy, with no SEL. It agrees to 2e-7.
- **The definition.** Every round trip through two, three or four currencies is
  multiplied out in exact fractions. SEL finds a profit exactly when one of
  them returns more than 1.
- **The alarm.** 1,500 tables with random jitter: 281 held free money and the
  integer alarm caught all 281. It also rang on 688 of the 1,219 that held
  none, because the jitter is about as large as the costs. A table
  that fits the prices is silent.

`tests/test_arbitrage.py` runs these in CI, at five mark-ups and on 600 tables.
