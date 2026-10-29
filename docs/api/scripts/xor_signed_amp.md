# `xor_signed_amp`

`scripts/xor_signed_amp.py` — XOR2 with the **signed amplitude** decode
$\mathrm{sign}(\cos(\varphi-\varphi_\text{ref}))\,|E|=\mathrm{sign}(\mathrm{Re}(E\,\bar r))\,|E|$,
per pixel, with the reference phase $r=e_0/|e_0|$ from the intercept of the
linear field fit. Compares the real reservoir, the linear-field surrogate and
the residual, plus the fully linear quadrature $\mathrm{Re}(E\,\bar r)$ for
reference, and prints how binary the phase is (fraction of pixels within 45° of
0 or π).

`python scripts/xor_signed_amp.py --npz <ipc.npz>` (required; same data
handling as [`xor_linear_control`](xor_linear_control.md)).

## Functions

| function | what it does |
|---|---|
| `signed(E)` | $\mathrm{sign}(\mathrm{Re}(E\,\bar r))\,\lvert E\rvert$ |
| `quad(E)` | `Re(E·conj(ref))` (linear projection) |
| `run(X, name)` | logistic readout as in [`xor_linear_control`](xor_linear_control.md) |

The signed decode is the one adopted by [`ipc_dambre.py`](ipc_dambre.md)
(`sign(phase)|E|`).
