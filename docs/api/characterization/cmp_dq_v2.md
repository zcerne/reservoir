# `cmp_dq_v2`

`characterization/cmp_dq_v2.py` is a **byte-identical copy** of
[`compare_director_vs_qtensor.py`](compare_director_vs_qtensor.md)
(`diff` shows no difference; both were touched together by commit `674917d`,
which fixed their stale `a_best_linear_approx` import).

It defines the same three functions with the same behaviour:

| function | see |
|---|---|
| `load_T(tag)` | [`compare_director_vs_qtensor.load_T`](compare_director_vs_qtensor.md#load_t) |
| `linear_check(G, n_probe=200, seed=0)` | [`compare_director_vs_qtensor.linear_check`](compare_director_vs_qtensor.md#linear_check) |
| `main()` | [`compare_director_vs_qtensor.main`](compare_director_vs_qtensor.md#main) |

```bash
python characterization/cmp_dq_v2.py      # same inputs, same output figure path
```

Running either file overwrites the same `<RES>/director_vs_qtensor.png`.
One of the two can be deleted without loss (listed in
[known issues](../../known-issues-analysis.md)).
