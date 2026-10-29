# Reservoir computing with a liquid-crystal optical medium

This page collects the physics the core code is built on and the results recorded so far. Result numbers are quoted from the project notes in the KnowledgeVault ("RC - Chat Notes", "RC - My Notes", "RC - Project history", "RC - How good is reservoir", "RC - Why only odd non-linearity") and from stored files in `data/`; the source is given with each.

## Physical reservoir computing

A **reservoir computer** maps an input $\mathbf u$ through a fixed, untrained dynamical system (the reservoir) to a high-dimensional state $\mathbf x(\mathbf u)$, and trains only a simple readout, usually linear: $y = \mathbf w^\mathsf T \mathbf x + b$. The reservoir has to do two things a linear readout cannot do on the raw input: **mix** the inputs (spread them over many independent state directions) and **lift** them nonlinearly (create products such as $u_a u_b$). If it also keeps a fading trace of past inputs it has **memory**, which time-series tasks need.

In this project the reservoir is light propagating through a structured medium:

```mermaid
flowchart LR
    U["input u<br/>(strip amplitudes,<br/>wavelengths, voltages)"] --> S["sources<br/>E_in"]
    S --> M["medium<br/>LC texture ± gain"]
    M --> O["output field<br/>E_out(y), far field"]
    O --> R["detector<br/>#124;E#124;, #124;E#124;², or Re/Im"]
    R --> W["trained readout<br/>linear / MLP"]
```

- **Input encoding.** Each input is the amplitude of one source strip (spatial channels), the amplitude of one wavelength (frequency channels, `frequency_modulation/01_4tone_comb`), or, in the legacy voltage reservoir, an electrode voltage that changes the LC texture.
- **Medium.** A nematic LC block whose director texture is set by the boundary anchoring (random, smoothed, defect-carrying patterns; see [`functions_boundaries`](../api/root/functions_boundaries.md)) and relaxed with LCrelax. Birefringence $\Delta n \approx 0.1$–0.2 mixes polarisation and spatial modes in every pass. Optionally a gain medium (dye or Nd:YAG-like 4-level atoms, the `sted` block) adds an intrinsic field nonlinearity.
- **Readout.** A line monitor behind the medium (`monitor_2`, near field) or a near-to-far projection (`n2f_map`), read as complex field, amplitude or intensity.

With a static LC texture and no gain, the device is a fixed random-feature encoder (an extreme-learning-machine type of reservoir, cf. Saade 2016, Pierangeli 2021) rather than a dynamical reservoir with memory. Recurrence needs a cavity or LC dynamics (RC My Notes / Project note).

## The T-matrix formalism

Maxwell's equations are linear in the field. For a fixed medium without gain, the output field is a linear function of the source amplitudes $a_j$:

$$E_c(\mathbf r_k) = \sum_{j=1}^{N_\text{strips}} T_{c,kj}\, a_j,\qquad c \in \{x, y, z\},$$

with one complex matrix $T_c$ of shape $(N_\text{pixels}, N_\text{strips})$ per component. Column $j$ is the output field when strip $j$ alone is driven with unit amplitude, so $N_\text{strips}$ basis runs give the whole map, and any input afterwards costs a matrix product instead of an FDTD run. This is what `simulation_T/T_matrix.npz` stores ([format](../user-guide/data-and-designs.md#t-matrix-files-simulation_t)) and what [`fun_training.py`](../api/root/fun_training.md) and [`class_cavity_T.py`](../api/analysis_T/class_cavity_T.md) use.

**Normalisation.** A time-domain DFT accumulates the steady field over the run, so a T-matrix built from pulsed or windowed runs is divided by `run_until` before use (`use_cw = False` in the file). A CW build (`use_cw = True`) stores steady-state amplitudes directly.

**Capacity view.** $T$ is the coupling operator $G$ of Miller's "waves, modes, communications" picture: its singular value decomposition $G = \sum_j s_j\,|\phi_j\rangle\langle\psi_j|$ gives independent input→output channels of strength $s_j$. The effective channel count is the participation ratio $N_\text{eff} = (\sum_j s_j^2)^2/\sum_j s_j^4$, and the sum rule $\sum_j |s_j|^2 = \sum_{ij}|G_{ij}|^2$ bounds it (RC How good is reservoir). The same operator can be fitted from random probes (best linear approximation) when no basis runs exist; the capacity and nonlinearity measures built on it are in [Characterization theory](characterization.md).

**Validity.** The T-matrix holds only while the field map is linear. It was validated against direct runs (`analysis_T/compare_T_vs_meep.py`, and MEEP basis vs GPUmeep direct on `source_mnist`, [`plot_tmatrix_vs_gpumeep.py`](../api/analysis_T/plot_tmatrix_vs_gpumeep.md)). It does **not** hold for gain designs: there every probe is a full FDTD run through [`open_reservoir`](../api/data_gen/gen_common.md#open_reservoir).

The basis-run builder (`class_simulation_T.py`) was removed on 2026-07-28; stored T-matrices remain usable.

### The cavity model

[`class_cavity_T.py`](../api/analysis_T/class_cavity_T.md) closes a Fabry–Pérot loop around a T-matrix with an in-cavity phase SLM $D = \operatorname{diag}(e^{i\phi})$:

$$M_\text{rt} = r^2 T^\mathsf T D^2 T,\qquad E_\text{cav} = (I - M_\text{rt})^{-1} t\,\mathbf 1,\qquad E_\text{out} = t\,D\,T E_\text{cav},$$

with the backward pass $T^\mathsf T$ from Lorentz reciprocity. The resolvent $(I-M_\text{rt})^{-1} = \sum_n M_\text{rt}^n$ is the multi-pass (Born-series-like) sum that makes the cavity output a nonlinear function of the SLM phases even though each pass is linear in the field.

## Linear vs nonlinear readout

**A passive LC reservoir is exactly linear in the field.** With the texture fixed, the field→field map has a best-linear-approximation residual $1 - R^2 \approx 6\times10^{-31}$ for both director and Q-tensor relaxed reservoirs (2026-06-26, RC Project history). Static defects add no nonlinearity: the physical 5CB core size (~1.4 nm) is below the grid, the order parameter stays near $S_\text{eq}$, and defects only enrich the linear mixing (RC How good is reservoir, §3).

**All of its nonlinearity is the detector.** An intensity readout

$$I_k = \Big|\sum_j T_{kj} a_j\Big|^2 = \sum_{j,l} T_{kj}\,\overline{T_{kl}}\; a_j \overline{a_l}$$

is a quadratic form in the inputs. A linear readout on $I$ is therefore a quadratic classifier in $\mathbf a$: it lives in the symmetric square of $T$, and the linear metrics of $T$ do not predict how well the intensity features separate (they can even rank two reservoirs in the opposite order; RC How good is reservoir, §3).

**Example: MNIST.** On `source_mnist` (3D LC block, 14 × 14 source pixels), a linear `DenseNN` on 196 detector intensities reached 0.945 validation accuracy against 0.921 for the same linear net on the 196 raw pixels (`data/NN_data/2_*_mnist/model_history.json`; [walk-through](../examples/tmatrix-mnist.md)). For scale, a sigmoid MLP of the same shape on raw pixels reaches 0.959 test accuracy (`scripts/train_mnist_classifiers.py`, RC Project history 2026-07-03/04).

**The XOR test.** XOR of the signs, $y = [u_a u_b < 0]$, is not linearly separable in $\mathbf u$; a linear readout solves it only if the state contains a product mode. The synthetic [`svd_test.py`](../api/root/svd_test.md) shows the idea: the state $[x, y]$ gives XOR $R^2 = 0$, the state $[x, y, xy]$ gives 1. With a real device the product can come from two places:

1. the **detector**: $|E_a + E_b|^2$ contains $2\operatorname{Re}(E_a\overline{E_b}) \propto u_a u_b$ even for a linear medium;
2. the **medium**: a nonlinear field map writes products into $E$ itself.

Only (2) is the reservoir's work. [`train_xor_ipc.py`](../api/root/train_xor_ipc.md) therefore defaults to the amplitude $|E|$ and offers the strictly linear $(\operatorname{Re}E, \operatorname{Im}E)$ readout; a linear-field surrogate control measures how much of a score the detector alone explains.

**Datasets always store the complex field** for the same reason: an $|E|^2$ dataset of a linear device already shows all second-order products and no fundamentals, so a harmonics analysis of it reports "nonlinear, order 2" (this happened once on design 04, 2026-07-28; RC How good is reservoir, §3).

**Gain makes the field map nonlinear.** With an inverted gain medium the output field depends on the field through the saturated gain. Design 04 (LC + dye, amplitude 10) measured order-3 power at 0.16 % of the fundamental and THD 3.6 % in the complex far field, with every even order at zero (RC How good is reservoir, §4b).

## Why only odd nonlinearity

(After "RC - Why only odd non-linearity", 2026-07-31.) The steady-state map of a saturable gain medium is

$$f(E) = g\big(|E|^2\big)\,E,$$

where the gain $g$ depends on the field only through the intensity: the inversion $N$ is driven by the cycle-averaged $|E|^2$, and the polarisation is $P \propto N\,E$. Flipping the input sign,

$$f(-E) = g(|E|^2)(-E) = -f(E),$$

so the map is **exactly odd** and its expansion has odd orders only. For $g(I) = g_0/(1 + I/I_\text{sat})$:

$$f(E) = g_0 E - \frac{g_0}{I_\text{sat}}|E|^2E + \frac{g_0}{I_\text{sat}^2}|E|^4E - \dots$$

Two tones then produce only odd combinations ($2\omega_1 - \omega_2$, $3\omega_1$, …), never $2\omega_1$ or $\omega_1 \pm \omega_2$. This is the centrosymmetry argument of nonlinear optics ($\chi^{(2)} = 0$).

Even orders do exist, but in the **pump channel**: the inversion itself oscillates at even combinations, and the $E_z$ pump field multiplied by $N(t)$ carries them. Recorded on `05_adding_mirror` (RC Why only odd non-linearity):

| probe | signal path ($E_x, E_y$) | pump channel ($E_z$) |
|---|---|---|
| $\pm u$ parity probe (drive 1 and 10) | 0.00 % even content | 100 % even |
| IPC capacities, degrees 1–5 | odd only: 2.00 / 3.97 / 5.21 | even only: 2.99 (deg 2), 4.74 (deg 4) |
| harmonic spectrum (drive 1) | orders 1, 3, 5 only; THD 2.96 %, IMD 0.128 % | even harmonics present |

**Consequences for encodings and decodes** (RC Project history, 2026-09-09→14):

- Under **signed amplitude encoding** ($a = 70u$) the field carries only odd capacity and a modulus decode ($|E|$, $|E|^2$) only even capacity: the *parity selection rule*. Pair-XOR (even) is read through $|E|$; three-strip parity (odd) only through the field.
- A **bias** $a = a_0 + s\,u$ breaks the symmetry in $u$: an odd function of $a_0 + su$ contains all powers of $u$. The knee-biased span encoding $a = 70 + 40u$ (30–110) removes the parity walls, and a plain amplitude detector reads all degrees.
- **Intensity encoding** ($a = s\sqrt{(u+1)/2}$, [`generate_ipc_data.py --encode intensity`](../api/data_gen/generate_ipc_data.md)) makes an intensity readout span all degrees.
- **Phase-only encoding** keeps each strip's intensity constant, so the intensity-driven gain barely moves; it starves the medium (capacity 8–14 vs 30 with amplitude encoding).

## Gain: dye blocks and pump on/off

The gain medium is SimpleSim's `sted` block: a MEEP `MultilevelAtom` with four levels (1 ground, 2 lower laser level, 3 upper laser level, 4 pump band). The pump excites 1 → 4, level 4 decays fast to 3 (`rate_43`), stimulated emission 3 → 2 at the signal line amplifies the signal (strength `SGMA`, linewidth `gammaE`), and level 2 empties fast to 1 (`rate_21`). Starting populations are `[N1_0, 0, N3_0, 0]`; `rate_32` (default 0) is an optional non-radiative 3 → 2 decay, i.e. a finite upper-state lifetime ([format](../user-guide/data-and-designs.md#simulation_datajson)).

### Dye blocks (July 2026)

Parameters ported from the light-by-light resonator paper (Vellaichamy et al., Nat. Photon. 2025): absorption 530 nm, emission 550 nm, $\gamma$ 0.13, $\sigma$ 0.006, $\Gamma_{43}$ 10, $\Gamma_{21}$ 100 (RC Chat Notes). Findings (memory note `project_sted_reservoir_linear_gain_unsaturated`, RC Project history 2026-07-06/07):

| question | result |
|---|---|
| does the gain model work? | pre-inverted ($N_3 = 25$, $N_1 = 0$) single pass: 68× gain vs the no-gain baseline |
| can the pump invert from ground? | CW from ground absorbs; pump sweep single pass: amplitude 300 → 3.08×, 1000 → 7.67×, ≥ 3000 → ASE runaway |
| is the gain nonlinear? | at pump 1000, normalised output vs signal amplitude ×1/×10/×100/×1000: 1.00 / 0.83 / 0.66 / 0.22 (compressive saturation); pump-off control 0.9995 (linear) |
| what does a cavity add? | at pump 300: single pass 3.08×, cavity T = 0.3 141×, T = 0.1 342×; inside the T = 0.1 cavity the normalised output falls 1.000 / 0.123 / 0.0037 at ×1/×10/×100 |
| is a weakly driven gain reservoir nonlinear? | 13_2D_sted at drives ≤ 10: superposition $R^2 = 1.0000$, gain 1.003 at ×10, i.e. linear; 1.34 at ×100, 5.5 at ×300 |

The rule that came out of it: small-signal gain multiplies every input by the same factor and stays linear; the nonlinearity is gain **saturation**, so the operating point must sit near saturation.

**Pump on/off.** The clean measure of gain is the ratio of two runs with the same fill, pump on and pump off (not a comparison with an empty cell, which is a different resonator). The legacy scripts [`pump_on_off_gain.py`](../api/root/pump_on_off_gain.md) and [`simplesim_gain_test.py`](../api/root/simplesim_gain_test.md) did exactly this; [`_run_pumponly.py`](../api/root/run_pumponly.md) runs the complementary case, the pump alone, to map the inversion it builds.

### Nd:YAG-like crystal (September 2026)

The `signal_modulation/` line uses a 1064 nm signal and an 808 nm side pump in an isotropic crystal (memory notes, RC Chat Notes). Design 05d (60 µm crystal, four 2-µm Ey strips at 2.5 µm pitch in a 10 µm slab, SGMA 1.86e-5, pump amplitude 100) is the production design:

![05d amplitude sweep](img/ampsweep05d_results.png)

*`data/signal_modulation/05d_ampsweep/figures/ampsweep05d_results.png`: steady $N_3$ fraction vs drive per strip (left; half-burn at amp_sat ≈ 73), output field at y = 0 vs drive (middle; compression above ~10), and output profiles normalised to their maximum (right; the shape changes only slightly).*

Saturation is read from the inversion burn, not from the output gain ratio: in design 05 the output-based gain compressed only ~11 % over the range where $N_3$ fell to half, because unamplified throughput dominates the output (memory note `project_05_reservoir_operating_point`).

The gain model has a numerical ceiling: in design03 (real-scale doping) the populations were healthy at drive 300, went negative at 450 and diverged at 700 (RC Project history, 2026-09-04).

## Memory from the population inversion

A real Nd:YAG upper level lives $\tau \approx 230$ µs. That is the natural fading memory of the crystal: a strong symbol burns inversion, and the burn recovers over $\tau$. It **cannot be simulated in FDTD**: 230 µs is $6.9\times10^{10}$ t.u., about $2.8\times10^{12}$ time steps (memory note `feedback_reservoir_memory_not_fdtd`). The FDTD designs therefore run with `rate_32 = 0`: the upper level does not decay, a pre-loaded inversion only burns, and the pump is the only refill.

The slow layer is a **rate equation**. In its simplest two-level form (standard laser rate equation; the model behind the figure below),

$$\frac{dN_3}{dt} = R_p\,(N_\text{tot} - N_3) \;-\; \frac{N_3}{\tau} \;-\; \frac{\sigma I}{h\nu}\,N_3 ,$$

with pump rate $R_p$ and signal intensity $I$. Without pump, the stationary inversion under a signal is

$$N_3 = \frac{N_3^{(0)}}{1 + I/I_\text{sat}},\qquad I_\text{sat} = \frac{h\nu}{\sigma\tau},$$

and the gain recovers with $\tau_\text{eff} = \tau/(1 + I/I_\text{sat})$ (a strong pump shortens it further). For the real-scale crystal $I_\text{sat} \approx 2.9$ kW/cm², about drive amplitude 0.035 per strip, far below the drives used in the FDTD sweeps (memory note `feedback_reservoir_memory_not_fdtd`).

![Rate-equation inversion relaxation](img/population_relaxation_230us_rateeq.png)

*`data/signal_modulation/design03_realscale/figures/population_relaxation_230us_rateeq.png`: rate-equation model (not FDTD). The pump builds inversion, a strong signal burst burns it, then all sources are off and $N_3$ relaxes over τ = 230 µs.*

Consequences recorded in the notes:

- **Time reservoir**: needs pulsed input, ps pulses spaced at a fraction of $\tau_\text{eff}$, so each pulse only partly burns the inversion and the residual is the memory (depth ≈ $\tau_\text{eff}$/spacing). Full refill between pulses means no memory; too dense a train bleaches the crystal. CW or slow amplitude modulation bleaches it.
- **Space reservoir**: instantaneous spatial mixing through a shared inversion needs no memory and can run CW near $I_\text{sat}$; the stationary state is the readout. The channels share one inversion, so the local total intensity should be near $I_\text{sat}$.
- In-run memory needs an artificial lifetime: `05_test_design` uses `rate_32 = 2e-4` (τ₃₂ ≈ 16.7 ps) to show the mechanism inside one FDTD run (RC Chat Notes, 2026-09-09).
- The `mem_*` symbol-drive designs measure the round-trip memory of a pre-inverted dye cavity instead ([`memory_curve.py`](../api/analysis_T/memory_curve.md); read its caveats before using the numbers).

## Recorded capacity results

Dambre information processing capacity (IPC) of the 05d design, Ey only, one bin at 1064 nm (252 pixels), 1000 probes, Legendre targets up to degree 5 (125 targets), out-of-sample $R^2$ (computed by [`scripts/ipc_dambre.py`](../api/scripts/ipc_dambre.md); method in [Characterization theory](characterization.md)):

![IPC by encoding and decode](img/ipc_dambre_Ey_comparison.png)

*`data/signal_modulation/05d_ampsweep/figures/ipc_dambre_Ey_comparison.png`: capacity per degree for three encodings (signed ±70, span 30–110, phase 110) and four decodes.*

| encoding | \|E\| | \|E\|² | sign(φ)\|E\| | Re/Im |
|---|---|---|---|---|
| amplitude ±70 | 15.7 | 20.2 | 15.1 | 30.3 |
| span 30–110 | 25.8 | 18.9 | 21.6 | 26.5 |
| phase 110 | 11.4 | 10.2 | 7.9 | 14.1 |

Other recorded numbers (RC Project history, RC Chat Notes, 2026-09):

- Adding the transmitted-pump $E_z$ polarisation to the ±70 readout lifts the linear Re/Im capacity from 30.3 to 61.0/125. As recorded, the $E_z$ content at 1064 is the finite-window DFT skirt of the CW pump, whose amplitude follows the pump depletion; a clean version needs a bin at 0.808 µm.
- A 4 → 252 random sigmoid network on the same probes reaches 115/125: the crystal fills about a quarter of the basis.
- A partial exit mirror (06_recurrent_R01, R ≈ 0.09) adds nothing on the signal channel (Re/Im 30.3 → 28.4) and loses on the pump channel (61 → 46).
- Four wavelength channels (comb) reach about a third of the strip capacity (3-component Re/Im 21.8 vs 61).

!!! note "Comparing capacities"
    IPC totals are comparable only at the same number of readout channels and the same maximum degree: the total grows roughly linearly with the readout budget (memory note `feedback_ipc_totals_need_matched_budget`). The table above uses one fixed readout (252 Ey pixels, degree ≤ 5).

## Director vs Q-tensor reservoirs

The foundational comparison (2026-06-26; RC How good is reservoir §4): the same 2D geometry relaxed with a director model and with a Landau–de Gennes Q-tensor model gives different operators (complex correlation 0.13) that are equivalent as reservoirs:

| metric | director | Q-tensor |
|---|---|---|
| field $N_\text{eff}$ (of 4) | 3.96 | 3.83 |
| condition number | 1.2 | 1.3 |
| throughput $\sum s^2$ | 1 | ~0.39 |
| $1-R^2$ (field) | 6e-31 | 6e-31 |
| $\lvert E\rvert^2$ dimension expansion | 1.68 | 1.94 |

## References

- J. Dambre, D. Verstraeten, B. Schrauwen, S. Massar, "Information processing capacity of dynamical systems", Sci. Rep. 2, 514 (2012).
- R. Legenstein, W. Maass, "Edge of chaos and prediction of computational performance for neural circuit models", Neural Networks 20, 323 (2007) (kernel and generalisation rank; [`generate_gr_data.py`](../api/data_gen/generate_gr_data.md)).
- D. A. B. Miller, "Waves, modes, communications, and optics", Adv. Opt. Photon. 11, 679 (2019) (coupling operator, sum rule).
- F. Xia et al., "Nonlinear optical encoding enabled by recurrent linear scattering", Nat. Photon. 18, 1067 (2024).
- A. Saade et al., "Random projections through multiple optical scattering", ICASSP 2016; D. Pierangeli et al., "Photonic extreme learning machine by free-space optical propagation", Photon. Res. 9, 1446 (2021).
- Vellaichamy et al., Nat. Photon. (2025) (dye gain parameters, as cited in RC Chat Notes).
