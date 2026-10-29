# `plotting/plot_encoding_parity.py`

IPC degree spectrum under **amplitude** encoding against **intensity** encoding, field and intensity readout in each.

Under amplitude encoding an intensity readout is even in the drive, so it reaches only even degrees; the odd capacities are exactly 0.00. That is a selection rule from the u → −u symmetry, not a property of the medium. Intensity encoding removes the symmetry (the drive is non-negative, and A²ᵏ = vᵏ), so the module predicts degree 1 on the intensity readout going from 0.00 to 4.00, the ceiling for 4 inputs.

Per the module docstring, the intensity/intensity pair is the cleanly interpretable one: the readout's \|·\|² undoes the encoder's square root, so degree 1 is the linear response and every higher degree comes from the medium. A field readout under intensity encoding sees √v and mixes encoder nonlinearity into its spectrum.

## Command line

```text
python plotting/plot_encoding_parity.py --amp AMP --int INTEN
       [--amp-label AMP_LABEL] [--int-label INT_LABEL]
       [--max-degree MAX_DEGREE] [--out OUT]
```

| flag | default | meaning |
|---|---|---|
| `--amp` | **required** | amplitude-encoded IPC npz |
| `--int` | **required** | intensity-encoded npz (stored as `inten`) |
| `--amp-label` | `"amplitude encoding"` | left panel title |
| `--int-label` | `"intensity encoding"` | right panel title |
| `--max-degree` | `5` | highest target degree |
| `--out` | `<repo>/data/reservoir_types/encoding_parity.png` | figure path |

**Outputs:** `<out>` (160 dpi), `<out>.pdf`, and a printed per-degree table.

```bash
python plotting/plot_encoding_parity.py --amp <ipc npz> --int <readouts npz>
```

![Encoding parity](img/encoding_parity.png)

*Example output `encoding_parity.png` (2026-08-12).*

## Functions

### `spectra`

```python
spectra(U, X, max_degree) -> dict
```

`{"field": res, "intensity": res}`: [`_reduce_state`](plot_ipc_by_drive.md#internal-helpers) then `n6.dambre_ipc(..., max_features=…)` on `X` and on `|X|²`.

### `main`

```python
main() -> None
```

Two panels (amplitude, intensity encoding), field and intensity bars per degree, values annotated.

## Module constants

`COL = {"field": "#2a72c4", "intensity": "#e08a1e"}`.

## Gotchas

- Both panel annotations are fixed text: "odd degrees exactly 0" on the left and "degree 1 = 4.00, the ceiling" on the right. They state the expected result, not the measured one; the right one is only correct for 4 inputs and a matching outcome.
