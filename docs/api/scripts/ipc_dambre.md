# `ipc_dambre`

`scripts/ipc_dambre.py` — Dambre information processing capacity on a static
IPC dataset, computed **out of sample** and compared across four
interpretations of the same complex exit field:

| decode | features | parity it can see |
|---|---|---|
| $\lvert E\rvert$ | amplitude (phase-insensitive detector) | even |
| $\lvert E\rvert^2$ | intensity (square-law detector) | even |
| $\mathrm{sign}(\text{phase})\lvert E\rvert$ | signed amplitude, sign = $\mathrm{sign}\,\mathrm{Re}(E\,\bar r)$ with a per-pixel reference phase $r$ | odd |
| `Re/Im (linear)` | real and imaginary parts concatenated | strictly linear in the field |

This is the script behind the 2026-09 encoding, comb and 06-vs-05d verdicts. It
differs from [`n6_dambre.dambre_ipc`](../characterization/n6_dambre.md#dambre_ipc)
(in-sample projection, $2F/M$ floor): here every capacity is a held-out $R^2$
from a ridge readout, and the floor comes from shuffled targets.

## Command line

```bash
python scripts/ipc_dambre.py --npz <ipc.npz> [--max-deg 5] [--test 200] [--seed 0] \
    [--fig out.png] [--title "..."]
```

| flag | type | default | meaning |
|---|---|---|---|
| `--npz` | str | `/home/ziga/Lips/resevoir/data/signal_modulation/05d_ampsweep/datasets/ipc.npz` | dataset |
| `--max-deg` | int | `5` | highest total Legendre degree |
| `--test` | int | `200` | held-out probes (the last `--test` of a seeded permutation) |
| `--seed` | int | `0` | permutation and shuffle seed |
| `--fig` | str | `None` | stacked-bar figure of capacity by degree per decode |
| `--title` | str | `None` | figure title (default: "Dambre IPC by output interpretation — <file name>") |

**Input keys:** `inputs` `(M, 4)` in [−1, 1]; `outputs` `(M, n_c·n_λ·n_y)` complex,
component-major then wavelength-major; `m2_freqs` `(n_λ,)`; `components`
(optional, `n_c` = 1 without it). The script keeps only the bin nearest
$f=1/1.064$ µm⁻¹ of every component:
`Ek = outputs.reshape(M, n_c, n_λ, n_y)[:, :, k, :].reshape(M, -1)` (one
component assumed before commit `7b2a62f`). Datasets with a
single fake `m2_freqs` (from [`make_comb_decodes.py`](make_comb_decodes.md)) are
read whole.

**Output:** printed per decode — feature rank (of the centred training
features), chosen ridge λ, noise floor, total, capacity by degree, odd and even
sums, top 6 targets; optional PNG.

## Protocol (module-level code)

1. Split: `perm = default_rng(seed).permutation(M)`; train = all but the last
   `--test`, test = the last `--test`.
2. Reference phase for the signed decode: complex least squares
   $E\approx c_0+\sum_i c_iu_i$ on the train set, $r=c_0/\lvert c_0\rvert$ per pixel.
3. Targets: all multi-indices $c\in\{0..D\}^4$ with $1\le\sum c\le D$ (125 for $D=5$),
   $z_c=\prod_i P_{c_i}(u_i)$ (plain Legendre), then standardized with the
   **train** mean and std.
4. [`capacities`](#capacities) per decode; noise floor = 99th percentile of the
   capacities obtained with row-shuffled targets (same pipeline), clipped at 0;
   capacity = $\mathrm{clip}(c,0,1)$ where $c>$ floor, else 0.

## Functions

### `capacities`

```python
capacities(X, Zt) -> (r2_per_target, best_lambda)
```

Standardizes `X` on the train rows; inner split of the train set into fit
(`tr[:-200]`) and validation (`tr[-200:]`); for each λ in
`LAMBDAS = [1e-3, 1e-2, 1e-1, 1, 10, 100]` fits ridge by SVD,
$W=V\,\mathrm{diag}(s/(s^2+\lambda))\,U^T(Z-\bar Z)$, and keeps the λ with the
largest summed validation $R^2$ (clipped to [0, 1]); refits on the whole train
set with that λ and returns the test $R^2$ per target. Uses the module globals
`tr`, `te`.

### `leg`

```python
leg(n, x) -> ndarray
```

Legendre $P_n(x)$ via `legval(x, [0]*n + [1])` (not normalized; the targets are
standardized afterwards).

### `_r2`

```python
_r2(pred, z) -> ndarray
```

Column-wise $1-\sum(z-\hat z)^2/\sum(z-\bar z)^2$.

!!! warning "Hard-coded assumptions"
    - Exactly **4 inputs** (`itertools.product(..., repeat=4)`).
    - The validation split is a fixed 200 probes regardless of `--test`; `M − test` must exceed 200.
    - The 1.064 µm bin is hard-coded; other designs need a decode file with a single `m2_freqs`.
    - The default `--npz` lives on the `~/Lips` sshfs mount.
    - Totals are only comparable at the same `--max-deg` and feature budget (memory note `feedback_ipc_totals_need_matched_budget`).

## Example

```bash
python scripts/ipc_dambre.py \
    --npz data/signal_modulation/06_recurrent_R01/datasets/ipc_signed70.npz \
    --fig data/signal_modulation/06_recurrent_R01/figures/ipc_dambre_signed70_Ey.png
```

## Recorded results

Matched decode sets, deg ≤ 5, 800/200, seed 0
(`data/signal_modulation/06_recurrent_R01/figures/ipc_dambre_matched_06_vs_05d.txt`,
`RC - Project history` 2026-09-15), totals for `|E|` / `|E|^2` / signed / Re-Im:

| readout (bin) | 05d amp ±70 | 06 R≈0.09 mirror |
|---|---|---|
| Ey, 1064 | 15.7 / 20.2 / 15.1 / **30.3** | 15.6 / 19.9 / 13.9 / **28.4** |
| Ex+Ey+Ez, 1064 | 35.6 / 40.1 / 44.5 / **61.0** | 33.7 / 37.7 / 39.3 / **46.1** |
| Ex+Ey+Ez, 0.808 pump bin | 34.4 / 39.1 / 41.6 / **55.2** | 31.0 / 36.0 / 41.6 / **32.4** |

Parity: on Ey@1064 the Re-Im decode is odd-only (05d odd 30.25 / even 0.08), the
amplitude decodes even-only; the even half of the 3-component capacity is the
Ez pump channel. Encoding verdicts on 05d (Ey, 1064): signed ±70 Re-Im 30.3,
span 70+40u $\lvert E\rvert$ 25.9 / Re-Im 26.5, phase-only 8–14. Comb (4 tones,
±35): 3-component all-bin Re-Im 21.8 vs 61 for the strips.

![05d 3-component IPC by decode](img/ipc_dambre_05d_3comp1064.png)
