# Characterization metrics

This page defines every reservoir metric **as the code computes it**, with the
thresholds used to call a result "linear", and the results recorded so far.
The code is in `characterization/` (API: [MODES m1–m3, NONLINEARITY n1–n7](../api/characterization/class_reservoir_validator.md))
and [`scripts/ipc_dambre.py`](../api/scripts/ipc_dambre.md). How to run them is
in the [user guide](../user-guide/characterization.md). Background on the
reservoir itself: [Reservoir computing](reservoir-computing.md).

## The question

A static optical reservoir maps an input vector $u\in\mathbb R^K$ (strip
amplitudes, tone amplitudes, …) to a complex output field
$E(u)\in\mathbb C^F$ on a sensor (a near-field line, a far-field screen, one or
more wavelength bins). A trained **linear** readout then acts on some decode of
that field: the field itself (coherent detection), $|E|$ or $|E|^2$
(photodetectors), or a signed amplitude. "How good is the reservoir" splits into
two questions (`RC - How good is reservoir`):

- **Capacity** — how many independent channels does the (linear part of the) map provide? → MODES, m1–m3.
- **Nonlinearity** — how much, and of which polynomial order, does the map (or the map plus detector) add beyond linear? → n1–n7.

```mermaid
flowchart LR
  U["inputs u (K)"] --> R["reservoir<br/>(FDTD forward run)"]
  R --> E["complex field E (F)"]
  E -- "field view" --> A["Validator: m1-m3, n1-n7"]
  E -- "intensity view (squared)" --> B["Validator: m1-m3, n1-n7"]
  E -- "four decodes" --> C["scripts/ipc_dambre.py"]
```

**Notation.** $M$ probes (forward runs), $K$ inputs, $F$ output features
(flattened field samples × components × wavelength bins). Probe matrices are
$X\in\mathbb C^{M\times K}$ (inputs) and $Y\in\mathbb C^{M\times F}$
(outputs); several modules use the transposed convention with probes as columns.
$X^{+}$ is the Moore–Penrose pseudo-inverse (`np.linalg.pinv`).

!!! note "Field and intensity views"
    Datasets always store the raw complex field (project rule since 2026-07-14:
    "Datasets should always be just reservoir, without $|\cdot|^2$"). The
    [`Validator`](../api/characterization/class_reservoir_validator.md#validator)
    analyses each dataset twice: as stored (**field**) and squared,
    $|E|^2$ (**intensity**). For a passive LC reservoir the field map is exactly
    linear and all nonlinearity is the detector's; for a saturable-gain design
    the field map itself is nonlinear.

## Parity: why only odd orders

A saturable gain medium has the steady-state map $f(E)=g(|E|^2)\,E$ with a real,
intensity-dependent gain $g$ (`RC - Why only odd non-linearity`). Then

$$f(-E)=g(|E|^2)(-E)=-f(E),$$

so the map is exactly **odd** and its expansion contains only odd powers; for
$g(I)=g_0/(1+I/I_\text{sat})$:

$$f(E)=g_0E-\frac{g_0}{I_\text{sat}}|E|^2E+\frac{g_0}{I_\text{sat}^2}|E|^4E-\dots$$

Consequences used throughout this page:

- Field readouts of the signal polarization carry **odd** orders only (degrees 1, 3, 5; intermods $2f_1-f_2$, $3f_1$, … but no $2f_1$, $f_1+f_2$, DC).
- $|E|^2$ and $|E|$ are **even** in the drive: they annihilate every odd target and carry only even orders.
- The pump channel (Ez, re-radiated pump modulated by the inversion $N(|E|^2)$) carries **even** orders.
- A bias $E_0+u$ (e.g. drive $70+40u$) mixes parities in $u$.

Recorded on `05_adding_mirror` (p150, R0.5): $\pm u$ parity probe 0.00 % even
content on Ex/Ey, 100 % even on Ez; IPC on Ex/Ey at odd degrees only (2.00 / 3.97 /
5.21), Ez even only (2.99 at degree 2, 4.74 at degree 4);
harmonics at drive 1 at orders 1, 3, 5 only, THD 2.96 %, IMD 0.128 %.

## MODES (capacity)

### m1 — Best linear approximation and SVD

([`m1_best_linear_approx`](../api/characterization/m1_best_linear_approx.md))
With probes as columns, $X\in\mathbb C^{f_\text{in}\times n}$,
$Y\in\mathbb C^{f_\text{out}\times n}$, the best linear approximation is

$$G=Y X^{+},\qquad G=U\,\mathrm{diag}(s)\,V^H .$$

$G$ is Miller's coupling operator (the T-matrix): $s_j$ are the strengths of
independent, cross-talk-free channels ($|s_j|^2$ = power coupling), $V$ the
input modes $\psi_S$, $U$ the output modes $\phi_R$ (Miller 2019). Reported:

| quantity | definition |
|---|---|
| `power` | $s_j^2/s_1^2$ |
| `n_eff` | $N_\text{eff}=\left(\sum_j s_j^2\right)^2/\sum_j s_j^4$ (participation ratio: 1 if one channel dominates, $N$ if all equal) |
| `sum_rule` = `throughput` | $S=\sum_j s_j^2=\sum_{ij}\lvert G_{ij}\rvert^2=\lVert G\rVert_F^2$ |
| `cond` | $s_1/s_\text{min}$ (≈ 1: flat spectrum, every channel usable) |
| `n_significant` | $\#\{s_j^2\ge0.01\,s_1^2\}$ |
| `rank` | $\#\{s_j>10^{-9}s_1\}$ |
| `residual_fraction` | held-out $1-R^2$ (see n2), only with `test_frac > 0` |

$G$ can have rank at most $\min(f_\text{in}, f_\text{out})$: for 4 input strips
the linear capacity is at most 4, however many pixels are read.

### m2 — Output-covariance PCA

([`m2_covariance_PCA`](../api/characterization/m2_covariance_PCA.md))
Model-free: eigenvalues of the output covariance,
$\lambda_k=\sigma_k^2/(n-1)$ with $\sigma_k$ the singular values of the
centred output matrix; explained ratio $\lambda_k/\sum\lambda$; effective
dimension $N_\text{eff}=(\sum\lambda)^2/\sum\lambda^2$; `n_significant`
$=\#\{\lambda_k\ge0.01\lambda_1\}$; `cum_counts[t]` = smallest $k$ with
cumulative ratio ≥ $t$. With inputs:

$$\text{expansion ratio}=N_\text{eff}^\text{out}/N_\text{eff}^\text{in}.$$

A linear map cannot exceed the input dimension, so a ratio > 1 signals a
nonlinear feature lift. (Being a ratio of participation ratios, it is below 1
whenever the output spectrum is less flat than the input's, even for a linear map.)

### m3 — Sum rule and mixing

([`m3_sum_rule_and_mixing`](../api/characterization/m3_sum_rule_and_mixing.md))
Sum rule $S=\lVert G\rVert_F^2$ (no SVD; an upper bound on channel count and a
check against the diffraction ceiling). Mixing — the identity has full
mode count and zero mixing, so the capacity numbers need it:

$$\text{offdiag}=1-\frac{\sum_i\lvert G_{ii}\rvert^2}{\sum_{ij}\lvert G_{ij}\rvert^2}\ \text{(square }G\text{ only)},\qquad
\mathrm{IPR}_j=\frac{1}{\sum_ip_{ij}^2},\ p_{ij}=\frac{\lvert V_{ji}\rvert^2}{\sum_i\lvert V_{ji}\rvert^2},$$

`delocalization` = mean of $(\mathrm{IPR}_j-1)/(N-1)\in[0,1]$ over the
`round(hi_frac·k)` strongest channels (default half).

## NONLINEARITY

### n1 — Superposition test

([`n1_superposition`](../api/characterization/n1_superposition.md))
The definition of linearity, $f(\alpha E_1+\beta E_2)=\alpha f(E_1)+\beta f(E_2)$,
tested per trial $t$:

$$v_t=\frac{\lVert f(\alpha_tE_{1t}+\beta_tE_{2t})-\alpha_tf(E_{1t})-\beta_tf(E_{2t})\rVert}{\lVert f(\alpha_tE_{1t}+\beta_tE_{2t})\rVert},\qquad R^2=1-\overline{v^2}.$$

Linear if $\bar v<10^{-6}$. Needs three forward runs per trial.

### n2 — Held-out linear residual

([`n2_linear_residual`](../api/characterization/n2_linear_residual.md))

$$1-R^2=\frac{\lVert Y_\text{te}-G_\text{tr}X_\text{te}\rVert_F^2}{\lVert Y_\text{te}-\bar Y_\text{tr}\rVert_F^2},\qquad G_\text{tr}=Y_\text{tr}X_\text{tr}^{+},$$

averaged over 5 random 70/30 splits. 0 = linear (threshold $10^{-6}$); values
> 1 mean worse than the training mean. A held-out split is required: with
$n\le f_\text{in}$ an in-sample fit is exact. No intercept, so an affine map is
not "linear" here.

### n3 — Amplitude-dependent BLA

([`n3_amplitude_dependant`](../api/characterization/n3_amplitude_dependant.md))
Pintelon–Schoukens: refit $G_\ell=Y_\ell X_\ell^{+}$ at each drive level
$L_\ell$ (same directions, scaled) and measure

$$\text{drift}_\ell=\frac{\lVert G_\ell-G_\text{ref}\rVert_F}{\lVert G_\text{ref}\rVert_F},\qquad
\text{sv\_drift}_\ell=\frac{\lVert s_\ell-s_\text{ref}\rVert}{\lVert s_\text{ref}\rVert}.$$

The least-squares fit is already scale-invariant for a linear map, so the raw
$G_\ell$ is compared (`norm_by_scale=False`). For linear optics followed by
$|E|^2$, $G_\ell\propto L_\ell$ and $\text{drift}_\ell=L_\ell/L_\text{ref}-1$ —
pure readout. Unlike the other methods, the drift curve shows **at what drive**
the nonlinearity turns on.

### n4 — Harmonic and intermodulation distortion

([`n4_harmonics_distortion`](../api/characterization/n4_harmonics_distortion.md))
Drive integer tones over a phase sweep $t_j=2\pi j/N_t$,
$E_\text{in}(t_j)=\sum_kA_k\cos(f_kt_j)u_k$, one forward run per $t_j$; then

$$F_\nu=\frac1{N_t}\sum_{j}y_j\,e^{-2\pi i\nu j/N_t},\qquad P_\nu=\sum_\text{features}\lvert F_\nu\rvert^2 .$$

Each bin $\nu$ is attributed to the lowest-order decomposition
$\nu=\sum_ka_kf_k$, order $\sum_k|a_k|\le$ `max_order` (DC = order 0;
fundamental = order 1; harmonic = one non-zero $a_k$; intermod otherwise;
"other" if unreachable). Bins below `rel_thresh`·total are ignored. Metrics:

$$\mathrm{THD}=\sqrt{P_\text{harm}/P_\text{fund}},\qquad \mathrm{IMD}=P_\text{im}/P_\text{fund},\qquad
\text{distortion\_frac}=\frac{P_\text{harm}+P_\text{im}+P_\text{other}}{P_\text{tot}-P_\text{dc}}.$$

THD and IMD are infinite when the fundamental vanishes — which is exactly what an
$|E|^2$ readout of a two-tone drive does to a linear device (it produces the
whole order-2 set, DC, $f_2-f_1$, $2f_1$, $f_1+f_2$, $2f_2$, and no
fundamentals). Hence: feed complex fields. The ladder of orders in the spectrum
gives the order of the nonlinearity; odd-only means an odd map.

### n5 — Volterra series

([`n5_voltera_series`](../api/characterization/n5_voltera_series.md))
Least-squares fit of $E_\text{out}=W_0+\sum_{d\ge1}W_d\,\phi_d(a)$ with
$a=[E,E^*]$ and $\phi_d$ all degree-$d$ monomials of $a$ (so
$|E_k|^2=E_kE_k^*$ is degree 2). Nested held-out fits give $R^2(d)$ for features
of degree ≤ $d$ and

$$g_d=R^2(d)-R^2(d-1),\quad \text{nonlinear fraction}=\frac{\sum_{d\ge2}\max(g_d,0)}{\sum_{d\ge1}\max(g_d,0)} .$$

### n6 — Information processing capacity (Dambre)

([`n6_dambre`](../api/characterization/n6_dambre.md), Dambre et al. 2012)
With i.i.d. inputs $u_k\sim\mathcal U[-1,1]$, the normalized Legendre
polynomials $\tilde P_n=\sqrt{2n+1}\,P_n$ are orthonormal, and so are the
products

$$y_{\mathbf d}(u)=\prod_{k=1}^{K}\tilde P_{d_k}(u_k),\qquad |\mathbf d|=\sum_kd_k .$$

Dambre's delayed-input products become channel products here (the reservoir is
single-shot and spatial, the delay axis collapses). The capacity of target $y$
is the fraction of its variance a linear readout of the state $x$ reconstructs,

$$C[y]=\frac{\lVert \hat y\rVert^2}{\lVert y-\bar y\rVert^2}\in[0,1],$$

and $\mathrm{IPC}_d=\sum_{|\mathbf d|=d}C[y_{\mathbf d}]$. The number of targets
of degree $d$ is $\binom{d+K-1}{K-1}$ (for $K=4$: 4, 10, 20, 35, 56; 34 up to
degree 3, 125 up to degree 5), which is also the maximum of $\mathrm{IPC}_d$. The
total is bounded by the number of independent readout channels.

Two implementations differ in how $\hat y$ and the noise floor are obtained:

| | [`n6.dambre_ipc`](../api/characterization/n6_dambre.md#dambre_ipc) (Validator) | [`scripts/ipc_dambre.py`](../api/scripts/ipc_dambre.md) |
|---|---|---|
| readout | least squares on $[x,1]$, **in-sample** projection (optional ridge) | ridge, λ from {1e-3 … 100} on a 200-probe validation split, **out-of-sample** $R^2$ on `--test` probes |
| targets | $\tilde P$ products | plain $P$ products standardized on train |
| channels | capped at `max(8, M//10)` (evenly spaced) or PCA-reduced by the Validator to `min(max(4, M//10), max(4, rank))` | all features of the decode |
| noise floor | $2F_\text{eff}/M$, $F_\text{eff}=2F$ for complex state; $C\le$ floor → 0 | 99th percentile of $C$ with row-shuffled targets; $C\le$ floor → 0, clipped to [0, 1] |
| default degree | 3 (Validator hard-codes 3) | 5 |

The in-sample floor $2F/M$ is the finite-sample bias of $R^2$ with $F$
regressors and $M$ samples; with $F\gtrsim M$ it exceeds 1 and zeroes every
capacity (design 17: 802 outputs, 400 probes, floor 4.01). Hence the channel cap
and PCA reduction, and the switch to out-of-sample scoring in `ipc_dambre.py`.

!!! warning "Comparability"
    IPC totals grow roughly linearly with the readout channel count $k$ and
    with the maximum degree, and do not saturate. Compare totals only at
    **matched $k$ and matched maximum degree**; for sensor comparisons plot
    IPC($k$) curves. `nonlinear_fraction` is a ratio and can move when only the
    linear part changes: quote absolute degree ≥ 2 capacity (memory note
    `feedback_ipc_totals_need_matched_budget`: the same data gave 19.05 at degree 3
    and 25.60 at degree 5; n2f vs monitor_2 looked 25.6 vs 41.9 at unmatched $k$
    and agreed within 4 % at matched $k$).

### n7 — Dimension expansion

([`n7_dimention_expansion`](../api/characterization/n7_dimention_expansion.md))
PCA of the output matrix: $\lambda=S^2$, $\mathrm{PR}=(\sum\lambda)^2/\sum\lambda^2$,
$d_{99}$ = components for 99 % of the variance. And the affine fit on the first $k$
inputs,

$$R^2(k)=1-\frac{\lVert Y_\text{te}-[X_{\text{te},:k},\mathbf 1]\beta_k\rVert^2}{\lVert Y_\text{te}-\bar Y_\text{tr}\rVert^2},$$

held-out, clipped at 0, averaged over 5 splits. Linear if $R^2(K)>0.999$. For a
linear map PR ≲ K; $|E|^2$ lives in the span of $\mathrm{Re}(x_ix_j^*)$,
$\mathrm{Im}(x_ix_j^*)$, giving up to about $K^2+K$ dimensions (the report prints
$k(k+1)/2+k$ as a reference ceiling).

## Stationary operating point

([`i_sat_search`](../api/characterization/i_sat_search.md)) For the CW space
reservoir the stationary state is the self-consistent pair

$$I^*=\mathcal B[N_3^*],\qquad N_3^*=\frac{N_{3,0}}{1+I^*/I_\text{sat}},$$

where $\mathcal B$ is a paraxial split-step propagation through gain
$g(x,y)=(g_0L/L_x)\,N_3/N_{3,0}$ on the amplitude ($dA/dx=gA/2$). Solved by
damped fixed-point iteration $N_3\leftarrow(1-\delta)N_3+\delta N_{3,0}/(1+I)$,
$\delta=0.5$, until $\max\lvert\Delta N_3\rvert/N_{3,0}<10^{-4}$. The operating point
is the per-strip drive at which the mean depletion $1-\langle N_3\rangle/N_{3,0}$
is closest to 0.5. The µs inversion dynamics themselves cannot be run in FDTD
(230 µs ≈ $7\times10^{10}$ time units; memory note `feedback_reservoir_memory_not_fdtd`).

## Verdict thresholds

| metric | "linear" when | field of passive LC | $\lvert E\rvert^2$ of passive LC |
|---|---|---|---|
| n1 violation | $<10^{-6}$ | 0.0 | 1.79 |
| n2 $1-R^2$ | $<10^{-6}$ | ≈ 1e-31 | ≈ 2–3 |
| n3 max drift | $<10^{-6}$ | 0.0 | $L_\text{max}/L_\text{min}-1$ |
| n4 nonlinear power | $<$ `rel_thresh`·total | ~0 | order 2, fundamentals annihilated |
| n5 nonlinear fraction | $<10^{-6}$ | 0 | 1 (order 2) |
| n6 degree ≥ 2 capacity | $<10^{-6}$ | deg 1 only | deg 2 only |
| n7 $R^2(K)$ | $>0.999$ | 1.0 | ≈ 0.004–0.009 |

Values from the cached `01_2D_director` / `02_2D_Q_tensor` stats and
`RC - How good is reservoir`.

## Recorded results

**Director vs Q-tensor relaxation** (same 2D geometry, 4 inputs; `RC - How good is reservoir` §4):

| metric | director | Q-tensor |
|---|---|---|
| field $N_\text{eff}$ | 3.96 / 4 | 3.83 / 4 |
| condition number | 1.2 | 1.3 |
| throughput $\sum s^2$ | (higher) | ~0.39× |
| complex correlation of $G$ | — | 0.13 |
| field $1-R^2$ | 6e-31 | 6e-31 |
| $\lvert E\rvert^2$ expansion | 1.68 | 1.94 |
| post-detection $N_\text{eff}$ | 6.3 | 7.1 |

Different operators, equivalent reservoirs. Linear metrics do not predict the
post-$|E|^2$ ranking ($|E|^2$ lives in the symmetric square of $G$).

![SVD spectrum, 02_2D_Q_tensor](img/char_m1_02_2D_Q_tensor.png)

**Design 04 (LC + dye gain), harmonics on the complex far field** (tones 3 and 5,
amp 10, $N_t=64$; `RC - How good is reservoir` §4b): order 1 5.86e3, order 3
9.51, order 5 2.8e-2, even orders 0; THD 3.57e-2, IMD 3.52e-4,
distortion_frac 1.62e-3 — a weakly nonlinear cubic reservoir. Read as intensity,
the same data showed `distortion_frac` 1.000 and no fundamentals. The cached
figure of this design:

![n4, 04_adding_LC field](img/char_n4_04_adding_LC_field.png)

**IPC, `04_LC_4src`** (Validator, degree ≤ 3): field degree 1 4.00, degree 3
19.43 (97 % of 20), total 23.43; intensity degree 2 10.00, degree 3 0.92.

![n6 field, 04_LC_4src](img/char_n6_04_LC_4src_field.png)

**05d and successors** ([`ipc_dambre.py`](../api/scripts/ipc_dambre.md), degree ≤ 5,
1000 probes, 800/200; `RC - Project history`):

| configuration | decode | total of 125 |
|---|---|---|
| 05d signed ±70, Ey@1064 | $\lvert E\rvert$ / $\lvert E\rvert^2$ / signed / Re-Im | 15.7 / 20.2 / 15.1 / 30.3 |
| 05d signed ±70, Ex+Ey+Ez@1064 | same | 35.6 / 40.1 / 44.5 / 61.0 |
| 05d span 70+40u, Ey@1064 | $\lvert E\rvert$ / Re-Im | 25.9 / 26.5 |
| 05d phase only | — | 8–14 |
| 06 (exit mirror R≈0.09), Ex+Ey+Ez@1064 | Re-Im | 46.1 |
| comb, 4 tones ±35, Ex+Ey+Ez all 61 bins | Re-Im | 21.8 |
| random 4→252 sigmoid ELM, gain 1 | — | 115 |

**Design 17** (threshold resonator, 802 intensity outputs, 400 probes,
out-of-sample 300/100 + shuffle): degree 1 0.02 (= floor), degree 2 10.00/10,
degree 3 0.10 — a linear cavity field plus quadratic detection
(`RC - Chat Notes`, 2026-07-13/14).

**Balance Scale** (degree-2 task): logistic on raw features 0.861, identity MLP
0.866, sigmoid MLP 0.947 (`balance_scale_nn_summary.json`); 05_cav_4src Ex+Ey
readout with 200 detectors: field 0.955, intensity 0.903.

## References

- D. A. B. Miller, "Waves, modes, communications, and optics: a tutorial," *Adv. Opt. Photon.* 11, 679 (2019), arXiv:1904.05427 — coupling operator, singular values, sum rule.
- J. Dambre, D. Verstraeten, B. Schrauwen, S. Massar, "Information processing capacity of dynamical systems," *Sci. Rep.* 2, 514 (2012).
- R. Pintelon, J. Schoukens, *System Identification: A Frequency Domain Approach* — best linear approximation of nonlinear systems.
