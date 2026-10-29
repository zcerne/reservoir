# `lsqv_test.py`

A scratch demonstration of `np.linalg.lstsq` for a straight-line fit. No functions besides `f`, no CLI, no files written.

- `f(x) = 3x + 2 + U[0,1)` noise (`np.random.rand`, unseeded).
- 100 points on $[-2, 2]$; design matrix `A = [1, x]`; `w = lstsq(A, y)[0]` = `[intercept, slope]`.
- Plots the data (blue dots) and the fit (red line) with `plt.show()`, so it needs an interactive matplotlib backend.

### `f`

```python
f(x) -> 3 * x + 2 + np.random.rand(len(x))
```

The fitted intercept comes out near 2.5, not 2, because the noise has mean 0.5.

It is the same least-squares step that [`svd_test.r2`](svd_test.md#r2) uses.
