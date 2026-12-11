# Forward-Start Options under the Heston Model: Pricing, Hedging and Simulation

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-SciPy-013243?logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/status-completed-success)

Research project carried out at **École Polytechnique** (CMAP), under the supervision of **Prof. Eduardo Abi Jaber**.
Authors: **Frank Dzikouk**, Christèle Jasser, Anas Dahbi.

📄 **Full report (in French):** [`Rapport_EA_recherche_P1.pdf`](Rapport_EA_recherche_P1.pdf)

---

## TL;DR

- We derive a **closed-form price** for a forward-start call under Heston, valid **at any time** $`t \le T_2`$ (before and after the strike-fixing date $`T_1`$), by Fourier inversion of the conditional characteristic function of $`\ln(S_{T_2}/S_{T_1})`$.
- We compute the **optimal quadratic hedging strategy** in this incomplete market, in explicit form, together with the minimal hedging error.
- Using the closed form as an exact benchmark, we compare two simulation schemes for the variance process, **iVi** (Abi Jaber, 2025) and **QE** (Andersen, 2008), on a path-dependent product. iVi is accurate with as few as **2 time steps**, even in extreme regimes where the Feller condition is strongly violated.

---

## 1. The problem

A **forward-start call** is a European option whose strike is only set at a future date $`T_1`$, as a fraction of the spot at that date. Its payoff at maturity $`T_2 > T_1`$ is

```math
\xi = \left( \frac{S_{T_2}}{S_{T_1}} - k \right)^{+}.
```

It pays the *performance* of the asset over the future window $`[T_1, T_2]`$. Forward-starts are the building blocks of **cliquet (ratchet) options**, and their value depends directly on the forward smile, i.e. on the dynamics of volatility. They are a natural test case for stochastic volatility models.

The underlying follows the **Heston model** under the risk-neutral measure:

```math
\begin{aligned}
dS_t &= r S_t\,dt + \sqrt{V_t}\, S_t\, dB_t, \\
dV_t &= \kappa(\theta - V_t)\,dt + \gamma \sqrt{V_t}\, dW_t, \qquad d\langle B, W \rangle_t = \rho\, dt.
\end{aligned}
```

The market is **incomplete** as soon as $`|\rho| < 1`$: the variance risk cannot be fully replicated with the underlying alone.

## 2. Pricing: a closed-form formula at any time

Let $`\Psi(u, t, T_1, T_2) = \mathbb{E}\big[e^{iu \ln(S_{T_2}/S_{T_1})} \,\big|\, \mathcal{F}_t\big]`$ be the conditional characteristic function of the forward log-return. We compute it explicitly in both regimes:

- **$`t \le T_1`$** (strike not yet fixed): by conditioning on $`\mathcal{F}_{T_1}`$, $`\Psi`$ combines the Heston characteristic function on $`[T_1, T_2]`$ with the Laplace transform of the non-central chi-square law of $`V_{T_1}`$ given $`V_t`$;
- **$`T_1 \le t \le T_2`$** (strike fixed): $`\Psi`$ reduces to the standard affine form $`e^{\phi(T_2 - t, u) + \psi(T_2 - t, u) V_t + iu \ln(S_t / S_{T_1})}`$.

A Fourier inversion (Lewis-type contour shift) then gives the price at any time $`t \le T_2`$:

```math
P(t) =
\begin{cases}
e^{-r(T_1 - t)} - e^{-r(T_2 - t)}\, I(t), & t \le T_1, \\[1ex]
\dfrac{S_t}{S_{T_1}} - e^{-r(T_2 - t)}\, I(t), & T_1 \le t \le T_2,
\end{cases}
```

where

```math
I(t) = \frac{k}{\pi} \int_0^{\infty} \mathrm{Re}\!\left( \frac{k^{-i(u - i/2)}}{u^2 + 1/4}\, \Psi(u - i/2, t, T_1, T_2) \right) du.
```

The first terms come from $`\Psi(-i, t, T_1, T_2) = \mathbb{E}\big[S_{T_2}/S_{T_1} \,\big|\, \mathcal{F}_t\big]`$, computed with the martingale property of the discounted price. This formula is the **analytical reference** used to measure the bias of the Monte Carlo schemes. All numerical experiments below use $`r = 0`$.

## 3. Hedging: quadratic (mean-variance) hedging

Since perfect replication is impossible when $`|\rho| < 1`$, we look for the self-financing portfolio $`X_T = X_0 + \int_0^T \alpha_t\, dB_t`$ (in discounted units) that minimises the expected squared hedging error

```math
J(X_0, \alpha) = \mathbb{E}\big[(X_T - \xi)^2\big].
```

Writing the martingale $`\mathbb{E}[\xi \mid \mathcal{F}_t]`$ through its integrands $`Z_t`$ and $`Z_t^{\perp}`$ against two independent Brownian motions, we obtain

```math
X_0^{*} = \mathbb{E}[\xi], \qquad \alpha_t^{*} = \rho Z_t + \sqrt{1 - \rho^2}\, Z_t^{\perp},
\qquad
J^{*} = \mathbb{E}\!\left[ \int_0^T \big( Z_t^2 + (Z_t^{\perp})^2 - (\alpha_t^{*})^2 \big)\, dt \right].
```

$`Z_t`$ and $`Z_t^{\perp}`$ are computed in **closed form** by applying Itô's formula under the Fourier integral. When $`|\rho| = 1`$ the market is complete and the hedge is perfect ($`J^{*} = 0`$).

## 4. Simulation: iVi versus QE

Monte Carlo pricing of forward-starts requires simulating the variance $`V`$, the integrated variance $`U_{s,t} = \int_s^t V_r\,dr`$, and the stochastic integral $`Z_{s,t} = \int_s^t \sqrt{V_r}\, dW_r`$. Two schemes are compared:

| Scheme | Idea |
|---|---|
| **QE** (Quadratic Exponential, Andersen 2008) | Moment-matches the conditional law of $`V_{t+\Delta t}`$ with a quadratic-Gaussian or exponential mixture; integrated variance approximated by a trapezoidal rule. |
| **iVi** (Integrated Variance implicit, Abi Jaber 2025) | Simulates the **integrated variance** directly with an Inverse Gaussian draw, using an implicit discretisation of the integrated dynamics (Dambis-Dubins-Schwarz time change). Positivity is preserved by construction. |

Three parameter sets are tested, covering three regimes of the model. All of them **violate the Feller condition** $`2\kappa\theta \ge \gamma^2`$, where simulating the variance is hardest:

| Case | Regime | $`V_0`$ | $`\kappa`$ | $`\theta`$ | $`\gamma`$ | $`\rho`$ | $`T_1`$ | $`T_2`$ |
|---|---|---|---|---|---|---|---|---|
| 1 | Extreme | 0.006 | 17.25 | 0.018 | 2.95 | -0.68 | 0.5 | 1 |
| 2 | Moderate | 0.023 | 2.15 | 0.057 | 0.86 | -0.70 | 0.5 | 1 |
| 3 | Long maturity | 0.04 | 0.5 | 0.04 | 1.0 | -0.9 | 5 | 10 |

Case 1 combines a very high vol-of-vol with fast mean reversion; case 2 is calibrated on typical market levels; case 3 is the first test case of Andersen (2008), with milder parameters and a long maturity. The pricing experiments use 1.4 million paths. For hedging, cases 4 and 5 repeat case 1 with $`\rho = -1`$ and $`\rho = 1`$ (complete market).

## 5. Results

**Forward implied volatility, case 1, with 2, 6 and 36 time steps.** With only 2 steps, iVi already matches the Fourier reference across the whole strike range, while QE is visibly biased on low strikes. QE needs many more steps to reach the same accuracy.

![Implied volatility, case 1](figures/implied_vol_case1.png)

**Price of the forward-start along one simulated path (case 1, 36 steps).** The analytical price is tracked through time, including the regime change at $`T_1`$ when the strike is fixed. Bottom panels: underlying and variance paths.

![Price along a path, case 1](figures/price_path_case1.png)

**Hedging.** For cases 1 to 3 the hedging error distribution is concentrated near zero but not degenerate, as expected in an incomplete market. For $`\rho = \pm 1`$ (cases 4 and 5) the error drops sharply, confirming the completeness result; the remaining error comes from time discretisation.

### Key takeaways

1. The closed-form price provides an exact benchmark for path-dependent products under Heston, at any date.
2. **iVi clearly outperforms QE at coarse time grids**, including in extreme regimes: a strong argument for iVi on products driven by integrated variance (forward-starts, cliquets, variance products).
3. The quality of the quadratic hedge is governed by the correlation $`\rho`$, which measures how much of the variance risk can be spanned by the underlying.

## Repository structure

```
.
├── forward start pricing.ipynb          # closed-form pricing, iVi / QE simulation, implied vol comparison
├── Prices at every step of time.ipynb   # price of the forward-start along simulated paths
├── Hedging of forward start.ipynb       # quadratic hedging strategy and hedging error distributions
├── Rapport_EA_recherche_P1.pdf          # full report with all proofs (French)
├── figures/                             # figures used in this README
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/FrankDZIKOUK/Forward-start-options-pricing-under-Heston-s-Model.git
cd Forward-start-options-pricing-under-Heston-s-Model
pip install -r requirements.txt
jupyter notebook
```

Note: the experiments use 1.4 million paths and require a substantial amount of RAM. Reduce the number of paths in the simulation cells for a quick run.

## References

1. E. Abi Jaber. *Simulation of square-root processes made simple: applications to the Heston model.* École Polytechnique, CMAP, 2025.
2. L. Andersen. *Simple and efficient simulation of the Heston stochastic volatility model.* Journal of Computational Finance, 2008.
3. S. L. Heston. *A closed-form solution for options with stochastic volatility with applications to bond and currency options.* Review of Financial Studies, 1993.
4. H. Sandler. *Forward start options in the Heston model.* Master's thesis, Lund University, 2021.
