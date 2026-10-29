# `xor_linear_control`

`scripts/xor_linear_control.py` — control experiment for the XOR result on the
05d IPC dataset: does $|E|$ of the **best linear field model** already solve
XOR? It fits $E_\text{lin}(u)=e_0+\sum_iu_ie_i$ per pixel (complex least squares,
train split only), then trains the same linear (logistic) readout on
$|E_\text{lin}|$. If that matches the real reservoir, XOR comes from the detector
modulus acting on interference, not from mixing in the medium.

```bash
python scripts/xor_linear_control.py --npz <05d design>/datasets/ipc.npz
```

`--npz` is required (the recorded run read a scratchpad copy, `ipc_05d.npz`;
the path was hard-coded until commit `7b2a62f`).

**Data:** `inputs` `(M, 4)`, `outputs` reshaped `(M, n_comp, n_λ, n_y)`
(component-major; `n_comp` from the `components` key, 1 if absent), 1.064 µm
bin of every stored component (`n_y` = 252 per component). Target XOR2 $=[u_0u_1<0]$. Split: seeded
permutation, last 200 probes test.

**Readout** (`run(X, name)`): features standardized on train, single-unit
logistic regression, Adam (lr 1e-3, β 0.9/0.999), 400 full-batch epochs, L2
1e-4; prints train and test accuracy. Runs on $|E|$ (real), $|E_\text{lin}|$
(surrogate) and $|E|-|E_\text{lin}|$ (residual = medium only), after printing the
median relative residual of the linear field fit.

## Functions

| function | what it does |
|---|---|
| `run(X, name)` | the readout above; uses module globals `tr`, `te`, `Y`, `rng` |

## Recorded results

05d, amp ±70, 1000 probes (`RC - Project history`, `RC - My Notes`): XOR2 91 %
linear on $|E|$; the linear-field surrogate gets 90 %; the residual alone 75 %
("medium certificate").
