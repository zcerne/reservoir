# `svd_test.py`

A synthetic check, with known ground truth, of the question "does an SVD of the reservoir outputs reveal nonlinearity?". No simulation; it runs in well under a second with NumPy only.

**Setup.** Two inputs $x, y$ on a 100 × 100 grid over $[-1, 1]^2$ (10 000 probes). The toy "medium" exposes three features $[x,\ y,\ xy]$. A linear medium could produce only $x$ and $y$, so

- rank 2 = linear medium (one mode per input);
- rank 3 = the product exists, i.e. genuine nonlinearity.

The features are mixed into `n_det = 20` detectors by a random Gaussian matrix (seed 0), because a real sensor sees mixtures. An invertible mixing preserves the rank, so if the SVD still reports 3 it has recovered the dimension rather than read it off the layout.

Probes are on $[-1,1]$, not $[0,1]$: on $[0,1]$ the three features are strongly correlated and the modes come out mixed; on a symmetric range $xy$ is orthogonal to $x$ and $y$.

## Output (stdout)

1. Singular values of the centred detector matrix, normalised values, and the rank (count of $s_i/s_1 > 10^{-8}$).
2. Per mode: $s_i/s_1$, $R^2$ of a linear fit of the mode amplitude on $[1, x, y]$, and $R^2$ with quadratic terms $[1, x, y, xy, x^2, y^2]$; a mode is tagged "nonlinear direction" when $R^2_\text{lin} < 0.5 \le R^2_\text{quad}$.
3. The sum of $R^2_\text{lin}$ over the modes ("linear dimensions in the span", equal to the number of inputs for a linear medium), the total rank, and their difference ("NONLINEAR dimensions"). After mixing a single mode is an arbitrary rotation inside the span, so only this sum is invariant.
4. An XOR readout on the four corners $(\pm1, \pm1)$: $R^2$ of a linear fit of the XOR label using the linear state $[1, x, y]$ vs the state with the product $[1, x, y, xy]$.

## Functions

### `xor`

```python
xor(x, y) -> x * y
```

The product feature (named for its role in the XOR task).

### `r2`

```python
r2(target, A) -> float
```

Fraction of the variance of the centred `target` explained by a least-squares fit on the columns of `A`: $1 - \operatorname{var}(t - A w)/\operatorname{var}(t)$. It also prints `w.shape` (a leftover debug print).

## Run

```bash
python svd_test.py
```

The point it makes is the one used in [Theory → linear vs nonlinear readout](../../theory/reservoir-computing.md#linear-vs-nonlinear-readout): a linear readout separates XOR only once a product mode exists in the state.
