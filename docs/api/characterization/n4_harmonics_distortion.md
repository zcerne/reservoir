# `n4_harmonics_distortion`

`characterization/n4_harmonics_distortion.py` — **NONLINEARITY method D**,
harmonic and intermodulation distortion. The reservoir is driven with one or
more integer tones through a phase-sweep parameter $t$,

$$E_\text{in}(t_j)=\sum_k A_k\,\cos(f_k t_j)\,u_k,\qquad t_j=2\pi j/N_t,$$

(the generator applies the real part, see
[`generate_harmonics_data.py`](../data_gen/generate_harmonics_data.md)), each
$t_j$ is one forward run, and the outputs are Fourier-transformed over $j$. A
linear map keeps power only at the driven tones; a nonlinearity puts power at
DC, harmonics $m f_k$ and intermodulation products $a f_1 + b f_2$. The orders
that appear give the order of the nonlinearity.

Used by [`Validator.harmonics`](class_reservoir_validator.md#harmonics),
[`campaign_report`](../scripts/campaign_report.md),
[`plot_nonlinearity_vs_amp`](../scripts/plot_nonlinearity_vs_amp.md),
[`balance_nn_frequency_analysis`](../scripts/balance_nn_frequency_analysis.md) and
[`random_sigmoid_reference`](random_sigmoid_reference.md). Plot:
[`plot_function_n4_harmonics_distortion`](../plotting/plot_function_n4_harmonics_distortion.md).
Formulas: [Theory](../../theory/characterization.md#n4-harmonic-and-intermodulation-distortion).

## Functions

### `harmonic_specter`

```python
harmonic_specter(harmonic_data, max_order=6, rel_thresh=1e-9) -> dict
```

| name | type | default | meaning |
|---|---|---|---|
| `harmonic_data` | dict | — | `outputs` `(N_t, ...)` sampled over the sweep (flattened after axis 0); `tones` integer tone frequencies (any number); optional `inputs` (provenance) |
| `max_order` | int | `6` | largest $\sum_k\lvert a_k\rvert$ a bin is attributed to; anything not reachable lands in `"other"` |
| `rel_thresh` | float | `1e-9` | bins with power below `rel_thresh * total` are skipped as numerical zero |

**Algorithm.** `F = fft(Y, axis=0) / N_t`, power per bin
$P_\nu=\sum_\text{features}\lvert F_\nu\rvert^2$, integer bin frequencies
`fftfreq(N_t, 1/N_t)` (so negative frequencies appear as negative integers and
are classified too). Each significant bin is classified with the lowest-order
integer decomposition $\nu=\sum_k a_k f_k$ from [`_build_lookup`](#internal-helpers).

**Returns:**

| key | meaning |
|---|---|
| `power_by_kind` | `{"dc", "fundamental", "harmonic", "intermod", "other"}` → summed power |
| `power_by_order` | `{order: power}`; order 0 is DC |
| `thd` | $\sqrt{P_\text{harm}/P_\text{fund}}$, `inf` when the fundamental is below threshold |
| `imd` | $P_\text{intermod}/P_\text{fund}$ (a power ratio, no square root), `inf` likewise |
| `distortion_frac` | $(P_\text{harm}+P_\text{intermod}+P_\text{other})/(P_\text{total}-P_\text{dc})$ — fundamental-independent, 0 linear, 1 purely nonlinear |
| `max_order` | highest order ≥ 2 with significant power (0 if none) |
| `n_t`, `tones` | sweep length, tones as ints |
| `linear` | nonlinear power below `rel_thresh * total` |
| `spec_nu`, `spec_power`, `spec_kind`, `spec_order`, `spec_label` | per-bin spectrum over the non-negative bins, sorted (order `-1` = unclassified; labels like `"2f1-f2"`) — what the plot draws |

!!! warning "Gotchas"
    - **Feed the complex field, not $|E|^2$.** Squaring a perfectly linear field already creates the whole order-2 set and annihilates the fundamentals, so a linear device scores "NONLINEAR order 2" and `thd`/`imd` become `inf` (`RC - How good is reservoir` §3).
    - `thd` is an amplitude-like ratio (square root of powers), `imd` a power ratio.
    - Tones must be well separated and $N_t > 2\cdot\text{max\_order}\cdot\max f$ (help text of `balance_nn_frequency_analysis.py`), or bins alias onto each other.
    - An odd-only spectrum means an odd map $f(-E)=-f(E)$ (saturable gain); even orders on the signal path usually mean an intensity readout leaked in.

### `report`

```python
report(res) -> str
```

Tones and $N_t$; power by kind; THD, IMD, `distortion_frac`; power by order;
verdict `LINEAR` or `NONLINEAR (order n)`.

## Internal helpers

| name | what it does |
|---|---|
| `_build_lookup(tones, max_order)` | dict `ν → (order, coeffs)` over all integer coefficient vectors with $1\le\sum\lvert a_k\rvert\le$ `max_order`, keeping the lowest order; handles any number of tones (commit `43ed875` fixed the earlier 2-tone hard-coding) |
| `_bin_label(coeffs)` | readable name, positive terms first: `(2,0)` → `"2f1"`, `(-1,1)` → `"f2-f1"` |
| `_classify_bin(nu, lookup)` | `(order, kind)` with kind `"dc"`, `"fundamental"` (order 1), `"harmonic"` (one non-zero coefficient), `"intermod"`, or `(None, "other")` |

## Recorded results

Design 04 (LC + dye gain), complex Ey of the far field, tones 3 and 5, amp 10,
$N_t=64$ (`RC - How good is reservoir` §4b, 2026-07-28): order-1 power 5.86e3,
order 3 9.51 (0.16 % of the fundamental), order 5 2.8e-2, all even orders 0;
THD 3.57e-2, IMD 3.52e-4, `distortion_frac` 1.62e-3. The figure below is the
cached plot of that design (title values THD 3.59e-2, IMD 3.54e-4,
`distortion_frac` 1.64e-3; it shows small even-order bins at 1e-2–1e-1, which
the vault table reports as 0).

![n4 spectrum, 04_adding_LC field](../../theory/img/char_n4_04_adding_LC_field.png)
