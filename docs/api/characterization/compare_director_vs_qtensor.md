# `compare_director_vs_qtensor`

`characterization/compare_director_vs_qtensor.py` — checks that the director
relaxation and the Q-tensor relaxation of **the same 2D reservoir** (same random
boundary conditions) give the same **linear** reservoir. It loads the two
T-matrices and

1. checks both are linear: probe each $G$ with 200 random complex inputs, fit a
   BLA with [`best_linear_approx`](m1_best_linear_approx.md#best_linear_approx)
   (`test_frac=0.3`), read $1-R^2$ and how well $G$ is recovered;
2. compares abilities: singular-value spectra, $n_\text{eff}$, and
   $G_\text{director}$ vs $G_Q$ directly after removing a global complex gauge.

[`cmp_dq_v2.py`](cmp_dq_v2.md) is a byte-identical copy of this file.

## Command line

```bash
python characterization/compare_director_vs_qtensor.py
```

No flags. **Inputs:** `<RES>/cmp_director_2d/simulation_T/T_matrix.npz` and
`<RES>/cmp_qtensor_2d/simulation_T/T_matrix.npz`, key `T_Ey` (shape
`(N_y, N_in)`), where `RES` is the first existing directory of
`/home/cernez/resevoir/data`, `~/Orion/resevoir/data`, `<repo>/data` (fallback
`~/Orion/resevoir/data`). The T-matrices were built by the `analysis_T` /
`class_simulation_T` pipeline (the latter removed from the repo root in commit
`4d17990`).

**Outputs:** printed report and `<RES>/director_vs_qtensor.png` (singular
values of both; element-wise scatter of $\mathrm{Re}(cG_d)$ vs $\mathrm{Re}(G_q)$).
Exit status 0.

## Functions

### `load_T`

```python
load_T(tag) -> ndarray   # complex (N_y, N_in)
```

Loads `T_Ey` from `<RES>/cmp_<tag>_2d/simulation_T/T_matrix.npz`.

### `linear_check`

```python
linear_check(G, n_probe=200, seed=0) -> (res, recov_err)
```

Random complex probes $E_\text{in}$, outputs $E_\text{out}=G E_\text{in}$
(exactly linear by construction), BLA fit; `recov_err`
$=\lVert G_\text{fit}-G\rVert/\lVert G\rVert$. Because the outputs are
generated from $G$, this checks the fitting code, not the physics.

### `main`

Prints per operator $n_\text{eff}$, `n_significant`, cond, singular values and
the linearity verdict ($1-R^2<10^{-6}$). Then the equivalence block:

- gauge $c=\langle G_d,G_q\rangle/\langle G_d,G_d\rangle$ (best complex scalar with $G_q\approx cG_d$);
- relative difference $\lVert G_q-cG_d\rVert/\lVert G_q\rVert$;
- complex correlation $\lvert\langle G_d,G_q\rangle\rvert/(\lVert G_d\rVert\lVert G_q\rVert)$;
- spectrum difference $\lVert s_d-s_q\rVert/\lVert s_d\rVert$;
- verdict "SAME reservoir" if correlation > 0.98 and spectrum difference < 0.05, else "DIFFER".

## Recorded results

![director vs Q-tensor](img/director_vs_qtensor.png)

From `RC - How good is reservoir` §4: complex correlation 0.13 (the figure title
shows 0.131), so the script's verdict is "DIFFER"; field $n_\text{eff}$ 3.96 vs
3.83, cond 1.2 vs 1.3, Q-tensor throughput ~0.39× the director's, both
$1-R^2$ 6e-31. The vault conclusion: different operators, but **equivalent as
reservoirs** (same capacity and conditioning; after $|E|^2$ the Q-tensor
expands slightly more, 1.94 vs 1.68). Raw correlation of $G$ was the wrong
metric.
