# Reservoir

**Reservoir** is the experiment layer of an **optical reservoir computer built from a liquid crystal**. The input is written into the light (amplitude, phase or wavelength channels). It passes through an LC cell (optionally with a dye or Nd:YAG-like gain medium and mirrors), and a trained readout acts on the output field.

The physics runs in three sibling libraries:

- **LCrelax** relaxes the LC texture;
- **SimpleSim** builds the cell from `simulation_data.json` and drives the FDTD;
- **MEEP** or **GPUmeep** run the optics.

This repository adds the reservoir-specific parts:

- input encodings and dataset generators (one FDTD per probe);
- readouts and training;
- the tasks: MNIST, Iris, Balance Scale, XOR;
- the T-matrix and memory analyses;
- characterization by information processing capacity (IPC), nonlinearity order and rank;
- the plotting tools for all of it.

```mermaid
flowchart LR
    D[design folder<br/>simulation_data.json] --> R[LC relax<br/>LCrelax]
    R --> F[FDTD<br/>MEEP / GPUmeep via SimpleSim]
    F --> DS[datasets/*.npz<br/>raw complex fields]
    F --> T[T-matrix<br/>linear reservoirs]
    DS --> C[characterization<br/>IPC, nonlinearity, rank]
    DS --> TR[readout training<br/>XOR, Balance Scale]
    T --> NN[MNIST / Iris]
    C --> P[plotting/]
```

## Where the project stands

The numbers below are from [Theory → Recorded capacity results](theory/reservoir-computing.md#recorded-capacity-results). They are Dambre IPC values for design 05d with an Ey readout of 252 pixels at 1064 nm, 1000 probes, and Legendre targets up to degree 5 (125 targets).

| encoding | best decode | capacity |
|---|---|---|
| amplitude ±70 | Re/Im | 30.3 / 125 |
| amplitude ±70, adding the pump Ez channel | Re/Im | 61.0 / 125 |
| span 30–110 | Re/Im | 26.5 / 125 |
| phase 110 | Re/Im | 14.1 / 125 |
| reference: a 4 → 252 random sigmoid network | | 115 / 125 |

The crystal fills about a quarter of the basis. Only odd nonlinear orders appear, for a structural reason explained in [Why only odd nonlinearity](theory/reservoir-computing.md#why-only-odd-nonlinearity). The memory comes from the population inversion, which relaxes on a 230 µs scale. FDTD cannot reach that time scale, so it is modelled with a rate equation.

!!! warning "Branch state"
    The repo is on branch `minimal-focusproject-style`. Commit `4d17990` (2026-07-28) stripped the root to a thin SimpleSim wrapper, so several older scripts import modules that no longer exist. The pages mark them **legacy**; the [Known issues](known-issues-core.md) pages list them.

## How the documentation is organised

| Section | What you find there |
|---|---|
| [Installation](install.md) | Environments, sibling libraries, env vars, clusters |
| [User guide](user-guide/overview.md) | The pipeline end to end; data and design formats; running each stage; characterizing a reservoir; regenerating figures |
| [Theory](theory/reservoir-computing.md) | Physical reservoir computing, the T-matrix, readouts, odd nonlinearity, gain and memory; the definitions of every characterization metric |
| [API reference](api/root/run.md) | Every script and function: root, `data_gen/`, `opt_2electrode/`, `analysis_T/`, `characterization/`, `scripts/`, `diagnostics/`, `plotting/` |
| [Examples](examples/index.md) | T-matrix + MNIST, IPC and XOR, the two-electrode optimization |
| [Tests and diagnostics](tests.md) | The checks that exist and how to run them |
| Known issues | Problems found while writing these pages, split into [core](known-issues-core.md), [analysis](known-issues-analysis.md) and [plotting](known-issues-plotting.md) |

!!! note "Building this site"
    The site is plain Markdown in `docs/` plus `mkdocs.yml`. To preview it locally:

    ```bash
    uvx --with mkdocs-material==9.5.39 --from mkdocs==1.6.1 mkdocs serve
    ```
