# `balance_nn_frequency_analysis`

`scripts/balance_nn_frequency_analysis.py` — method-D harmonics of the trained
**balance-scale MLP**, treating its hidden layer as the "reservoir state". The
same tone drives both inputs of one side of the scale:

$$x(t)=A\cos(f_1t)\,[1,1,0,0]+A\cos(f_2t)\,[0,0,1,1].$$

The identity network may keep only the fundamentals; the sigmoid network puts
power at harmonics and intermodulation products. The balance rule itself is
degree 2 ($LW\cdot LD-RW\cdot RD$), whose signature under this drive sits at
DC, $2f_1$ and $2f_2$.

## Command line

```bash
python scripts/balance_nn_frequency_analysis.py
python scripts/balance_nn_frequency_analysis.py \
    --model data/NN_data/6_linearNN_balance/balance_scale_model.npz \
    --out data/reservoir_clasifications/19_linear_NN_Balance
```

| flag | type | default | meaning |
|---|---|---|---|
| `--model` | str | `data/NN_data/6_nonlinearNN_balance/balance_scale_model.npz` | model from [`train_balance_scale_nn.py`](train_balance_scale_nn.md) (`W1`, `b1`, `activation`) |
| `--out` | str | `data/reservoir_clasifications/19_nonlinear_NN_Balance` | output design folder |
| `--tones` | str | `"3,5"` | integer tones; the inputs are split into `len(tones)` contiguous groups (must divide `n_in`) |
| `--amp` | float | `1.0` | cosine amplitude in standardized input units (~σ); inputs are fed as is, without the model's `mu`/`sd` |
| `--n_t` | int | `64` | phase samples; needs `n_t > 2·max_order·max_tone` |

**Outputs:**

- `<out>/datasets/harmonics.npz`: `outputs` (hidden activations, float64), `inputs`, `t`, `tones`, `amps`, `components="hidden"`;
- `<out>/stats_data/n4.npz`: `n4_field` (hidden state) and `n4_intensity` (state squared) from [`harmonic_specter`](../characterization/n4_harmonics_distortion.md#harmonic_specter), saved **without** the `_src_fp` fingerprint, so a later `Validator` recomputes rather than reuses it;
- `<out>/figures/` n4 figure with suffix `_state`;
- both `n4.report` blocks printed.

## Functions

### `load_forward`

```python
load_forward(model_path) -> (forward, n_in, activation)
```

`forward(x)` returns `act(x @ W1.T + b1)`, identity when `activation ==
"identity"`, else logistic sigmoid. `x` is reduced to its real part and
flattened.

### `main`

CLI entry point.
