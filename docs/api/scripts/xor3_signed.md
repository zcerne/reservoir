# `xor3_signed`

`scripts/xor3_signed.py` — parity of **three** strips (an odd function,
$[u_0u_1u_2<0]$) with the sign-faithful decodes. If the saturable gain writes
odd field products $u_iu_ju_k$, the signed amplitude and the strictly linear
Re/Im decodes should beat chance on XOR3 even though they sit at chance on the
even XOR2.

`python scripts/xor3_signed.py --npz <ipc.npz>` (required; same data
handling as [`xor_linear_control`](xor_linear_control.md)).

For each task (XOR3 odd, XOR2 even as reference) it runs the logistic readout
of [`xor_linear_control`](xor_linear_control.md) on: signed amplitude of the
real reservoir, signed amplitude of the linear surrogate, Re/Im of the real
field, $|E|$.

## Functions

| function | what it does |
|---|---|
| `signed(E)` | signed amplitude with the intercept reference phase |
| `run(X, Y, name)` | logistic readout (Adam, 400 epochs), prints train/test accuracy |

## Recorded results

05d, amp ±70 (`RC - My Notes`, table "XOR of input signs"): XOR3 linear on
$|E|$ ~chance, linear on Re/Im **70.5 %**, MLP on Re/Im 96.0 %. XOR2: 91.0 % /
49.5 % / 98.5 %. Parity rule: even targets are readable only through the
modulus, odd ones only from the field.
