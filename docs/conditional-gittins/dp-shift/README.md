# DP Shift for Conditional Gittins

DP Shift replaces Conditional's empirical root multiplier with a common
per-item penalty inside the single-arm dynamic program. It changes acquisition
only. The paid pilot, F4 prior, item correction, first-visit rule, recommendation
and budget accounting follow [Conditional](../README.md).

## Paired comparison

The four methods use the **same 40 confirmation seeds (4000–4039)**. Mean
Simple Regret is averaged over **[1%, 10%)** of exhaustive evaluation cost.
Lower is better. Each row compares DP Shift with the indicated baseline.

| Baseline | Baseline regret | DP Shift regret | Relative reduction [95% interval] | Lower / tied / higher |
|---|---:|---:|---:|---:|
| S | 0.004156 | 0.002729 | 34.33% [30.87%, 37.79%] | 9 / 1 / 2 |
| G | 0.006891 | 0.002729 | 60.39% [58.40%, 62.32%] | 11 / 1 / 0 |
| Conditional | 0.003070 | 0.002729 | 11.09% [9.46%, 12.81%] | 9 / 1 / 2 |

**Where it helps.** MMLU Small and Medium account for 92.4% of the net
reduction relative to Conditional across the 12 equally weighted settings.
The penalty activates in every run for these groups. On MMLU Small Cost-aware,
mean regret drops from 0.004504 to 0.003049. Simply removing the multiplier
and retaining the original costs gives 0.009592 there and 0.004137 overall.

**Where it falls short.** DP Shift trails Conditional on PIQA Unit-cost
(0.006716 vs 0.006667) and MMLU Large Cost-aware (0.000216 vs 0.000214).
It trails S on AlpacaEval Unit-cost and GSM8K Cost-aware. All four methods
tie at zero on AlpacaEval Cost-aware over the averaging interval.
Counts describe numerical differences, with a tie tolerance of $10^{-10}$.

The top and bottom rows show Unit-cost and Cost-aware. Curves span 0–10%
and begin at the first grid point with valid recommendations for the whole
group. The vertical scale expands the 0–0.05 range. Shading shows ±1 SE
across subjects after averaging seeds for MMLU, and across runs elsewhere.

![Simple Regret on MMLU Small, Medium and Large](mmlu.png)

![Simple Regret on AlpacaEval, GSM8K and PIQA](other.png)

## Deriving the penalty

### 1. Price a commitment to finish one arm

Use the frozen F4 prior for a hypothetical unobserved arm. Under the Gaussian
model, $\theta\sim\mathcal N(\mu,v)$ and observations are conditionally
independent with mean $\theta$ and noise variance $t=0.25$. With $N$ items
per arm, the full-row mean has predictive variance $v+t/N$.
Fix the outside option at $\mu$. Suppose we pick an arm uniformly, commit
to evaluating all its items, then choose the better of its score and $\mu$.
Writing $z_+=\max(z,0)$ and $\phi$ for the standard normal density, the
expected gain before charging for observations is

$$
A=\mathbb E[(\bar Y-\mu)_+]
=\sqrt{v+t/N}\int_0^\infty z\phi(z)\,dz
=\sqrt{\frac{v+t/N}{2\pi}}.
$$

Let $c_i$ be the actual item price of arm $i$, $\bar c=K^{-1}\sum_i c_i$
the mean over **arms** (including repeated prices), and $\lambda=10^{-4}$
the existing cost scale. A common additional penalty $\delta$ per item
gives the commitment strategy expected net value

$$
J_{\mathrm{commit}}(\delta)=A-N(\lambda\bar c+\delta).
$$

**Calibration assumption.** Require that this uniform, irrevocable strategy
has no positive expected net value. Choose the smallest nonnegative penalty
that meets this requirement. Since the slope is $-N$, the solution is

$$
\boxed{\delta^\star=\left[\frac{1}{N}\sqrt{\frac{v+t/N}{2\pi}}-\lambda\bar c\right]_+}.
$$

This preserves the pairwise differences $\lambda(c_i-c_j)$ in acquisition
costs. Cheap arms and the option to stop early can still have positive value.
With $N=100$, $v=0.02$ and all prices equal to one, $A\approx0.059841$
and the DP cost rises from 0.000100 to 0.000598. Each observation still
uses one unit of budget. With $N=1000$ and the same variance and prices,
the additional penalty is zero.

### 2. Move the penalty inside the Bellman recursion

Let $n$ be the number of observations and $h_n=(1/v+n/t)^{-1}$ the latent
posterior variance. Under the unadjusted model, write $m_n$ for the posterior
mean of $\theta$ and $T_n$ for the observed sum. The posterior expectation
of the **full-row mean** is

$$
M_n=\frac{T_n+(N-n)m_n}{N}
=\left(1+\frac{t}{Nv}\right)m_n-\frac{t\mu}{Nv}.
$$

The second equality follows from $T_n=t(m_n/h_n-\mu/v)$. The conditional
variance of the innovation in $m_n$ is $h_n-h_{n+1}$ by total variance.
Thus the standard deviation of the increment in $M_n$ is

$$
s_n=\left(1+\frac{t}{Nv}\right)\sqrt{h_n-h_{n+1}}.
$$

Write $x$ for the gap between $M_n$ and a fixed outside value. With
$Z\sim\mathcal N(0,1)$, the single-item continuation recursion is

$$
Q_{i,N}(x)=x,\qquad
Q_{i,n}(x)=\mathbb E\left[\left(Q_{i,n+1}(x+s_n Z)\right)_+\right]
-(\lambda c_i+\delta^\star).
$$

The positive part allows retirement after the next observation. Solve
$Q_{i,n}(r_{i,n})=0$ using the existing numerical root table. Select the
unfinished arm with largest $M_{i,n}-r_{i,n}$. Conditional instead multiplies
the original root by $\min(1,1.1\sqrt{N/(N+220)})$. DP Shift always uses
multiplier one, even when the surcharge vanishes.

The terminal function is increasing and independent of the penalty.
Expectation and the positive part preserve order. Backward induction then
gives increasing continuation values in $x$ and nonincreasing values in the
penalty. For a fixed state, increasing the penalty can only raise the
zero-crossing or leave it unchanged. The raw index can therefore only fall
or stay fixed. This comparison is against the **unscaled** DP with identical
state. Different arms and stages can move by different amounts.

**Scope.** The formula solves the stated commitment constraint exactly.
The constraint is a modeling choice. It does not establish optimality for
multi-arm fixed-budget Simple Regret or order the regrets of two policies.
The remaining budget acts as a stopping boundary. Arm count enters through
the mean price. The pilot state and current best competitor do not enter the
calibration. Item correction and the fractional-score first visit remain
heuristics, so the Gaussian transition law is an approximation in the policy.

## Running the reference policy

With the project installed or `PYTHONPATH=src`, pass the same matrix, seed
and prices to both rules. Omitting `index_rule` keeps Conditional.

```python
import numpy as np
from conditional_gittins import conditional_trace

matrix = np.random.default_rng(1).integers(0, 2, (32, 100))
for rule in ("conditional", "dp_shift"):
    trace = conditional_trace(matrix, np.ones(32), pilot_batch=2,
                              budget=320, seed=7, index_rule=rule)
    print(rule, trace[-1].recommendation, trace[-1].cost)
```

The [implementation](../../../src/conditional_gittins.py) computes the
penalty once after the pilot and reuses the existing single-item solver.
For zero penalty it preserves the original floating-point pricing order.
The [tests](../../../tests/test_conditional_gittins.py) check the break-even
condition, zero floor, cost inputs, budget debits, pilot and replay behavior.

## Experiment and data

- The [original ablations](../README.md) used seeds 3000–3039. We screened
  calibration rules on those orders, then froze DP Shift for the comparison
  here. There are 68 response matrices × 2 price modes × 40 new seeds, or
  5,440 runs per policy. The benchmark matrices are unchanged.
- Each policy sees the same per-arm permutations within a run. GSM8K and
  PIQA retain their matrix-specific seed offsets. S uses its configured
  prior and G uses (0.5, 0.04). Both keep their original batches. Conditional
  and DP Shift share the same paid pilot and item order.
- Simple Regret is the best complete row mean minus that of the recommended
  arm. We average 900 grid points from 1.00% to 9.99% in 0.01 percentage
  point steps, then average seeds within each matrix, matrices within each
  setting, and the 12 settings equally. Relative reduction is one minus
  the ratio of aggregate means.
- The 95% intervals resample the 40 seed IDs jointly across policies,
  matrices and modes (20,000 paired draws). They capture random-order
  variation on these matrices. They do not quantify transfer to new tasks.
- The research simulator generated the curves. We replayed both rules in
  Python with its explicit pilot arms and permutations for seed 4000 on
  abstract_algebra and the first PIQA matrix (Cost-aware), plus AlpacaEval
  and the first GSM8K matrix (Unit-cost). All 8,008 grid entries matched,
  counting an unavailable recommendation before the pilot as a distinct
  outcome. Raw matrices, traces and the simulator are outside this snapshot.

[Per-setting means](per_group.csv) · [Budget checkpoints](summary.csv) ·
[Comparisons and intervals](overview.csv) · [Penalty activation](activation.csv) ·
[Paired seed means](paired_seeds.csv)

In `summary.csv`, `delta` is DP Shift minus S and `se` is the paired SE.
In `activation.csv`, `active` is the fraction with a positive penalty,
`delta` is the mean added penalty, and `old`, `unscaled` and `shift` give
regret for Conditional, raw roots and DP Shift. Blank ratios denote zero
denominators. To reproduce the aggregate intervals from this directory, run

```python
import numpy as np

a = np.loadtxt("paired_seeds.csv", delimiter=",", skiprows=1)[:, 1:]
ids = np.random.default_rng(27).integers(len(a), size=(20000, len(a)))
b = a[ids].mean(axis=1)
print(a.mean(axis=0))  # S, G, Conditional, DP Shift
print(np.quantile(1 - b[:, 3:] / b[:, :3], [0.025, 0.975], axis=0))
```
