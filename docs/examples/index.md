# Examples

Three walk-throughs of the core pipeline, each built on data that is stored in the repository's `data/` tree, with the recorded numbers.

| example | what it shows | runs FDTD? |
|---|---|---|
| [T-matrix and MNIST](tmatrix-mnist.md) | a stored transfer matrix of a 3D LC block as a feature map for MNIST; linear readout on raw pixels vs on detector intensities | no (uses the stored `T_matrix.npz`) |
| [IPC dataset and the XOR readout](ipc-xor.md) | generating a probe dataset on the gain reservoir 05d with the index/assemble engine, then asking whether a linear readout can compute XOR | yes (one GPUmeep/MEEP run per probe) |
| [Two-electrode optimisation](two-electrode.md) | the July 2026 campaign: voltage profiles and electrode shapes optimised for focusing and far-field targets | legacy code; results read from `data/twoelectrode/` |

All commands are run from the repository root. Paths such as `data/signal_modulation/05d_ampsweep` refer to the Nextcloud tree; on the clusters the same relative paths sit under the run tree (`/home/cernez/resevoir` on Orion/smaug, `/project/cerneziga/resevoir` on lips). See [Running](../user-guide/running.md).

!!! note "What is not here"
    The capacity analyses (Validator, Dambre IPC, Volterra, harmonics) that consume these datasets are documented in [Characterization](../user-guide/characterization.md), and the figure scripts in [Figures](../user-guide/figures.md).
