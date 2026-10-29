# `make_comb_decodes`

`scripts/make_comb_decodes.py` — builds four **decode sets** for
[`ipc_dambre.py`](ipc_dambre.md) from the assembled wavelength-channel (comb)
IPC dataset of `data/frequency_modulation/01_4tone_comb`. Each set is written
with a single fake `m2_freqs = [1/1.064]`, so `ipc_dambre.py` takes the whole
`outputs` vector instead of selecting a 1.064 µm bin.

| file | outputs |
|---|---|
| `comb_Ey1064.npz` | Ey at the carrier bin (apples-to-apples with the strip datasets) |
| `comb_Ey_all.npz` | Ey, all comb-aligned bins (61 in the recorded dataset) |
| `comb_3c_all.npz` | Ex+Ey+Ez, all bins (the full readout) |
| `comb_3c_tones.npz` | Ex+Ey+Ez at the carrier bin and the 4 tone bins (k = −2, −1, +1, +2 × 30 GHz) |

## Command line

Positional arguments, no `argparse`:

```bash
python scripts/make_comb_decodes.py <src ipc_wl.npz> <out_dir>
```

**Input keys:** `m2_freqs` (bins, µm⁻¹), `inputs` `(M, 4)`, and
`m2_Ex`, `m2_Ey`, `m2_Ez`, each `(M, n_bins, n_y)` (the per-bin extras written
by the IPC generator and kept by [`assemble_stream.py`](../data_gen/assemble_stream.md)).

**Constants:** carrier $f_0=1/1.064$ µm⁻¹; tone spacing
$\Delta f = 30\times10^{9}/c\cdot10^{-6}\approx1.0007\times10^{-4}$ µm⁻¹
($c$ = 299 792 458 m/s); bins chosen by nearest frequency.

**Output:** the four `.npz` files in `out_dir`, each with `inputs`, `outputs`
(flattened per probe) and `m2_freqs`; prints the chosen bin indices and
`"wrote 4 decode sets, M = …, ny = …"`.

## Recorded results

Dambre on these sets (deg ≤ 5, 800/200, seed 0; `figures/ipc_dambre_wl_decodes.txt`,
`RC - Project history` 2026-09-15), totals for $\lvert E\rvert$ / $\lvert E\rvert^2$ / signed / Re-Im:

| readout | totals |
|---|---|
| Ey, carrier bin only | 2.0 / 1.1 / 0.0 / 3.7 |
| Ey, all 61 bins | 9.2 / 8.4 / 12.8 / 11.6 |
| Ex+Ey+Ez, carrier + 4 tone bins | 5.0 / 6.9 / 14.6 / 8.2 |
| Ex+Ey+Ez, all 61 bins | 12.9 / 8.7 / 15.1 / **21.8** |

Reference: spatial strips (05d ±70) 30.3 (Ey@1064) and 61.0 (3-component).
