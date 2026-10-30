"""1000-probe Dambre IPC with a PHYSICAL activation: the dye logic-gate chain
(input SA -> converter -> amplifier -> output SA) of the LogicGates rate model,
compared with the random-sigmoid reference of nn_ipc_1000.py.

Same layer as characterization/random_sigmoid_reference.py (4 -> N units, W, b ~ N(0,1),
W/sqrt(4), seed 0), same probes (u ~ Uniform[-1,1]^4, max_degree 5). Only the activation
changes: z = gain*(Wu + b) -> input power P = P*(1 + z), clipped at 0 W (no negative
light), where P* is the first crossing of the chain with P_out = P_in (the threshold);
output (f(P) - P*) scaled to [-1, 1] over the plotted window (an affine output change
does not affect IPC; the W-per-unit scale P* does, like the sigmoid gain).
Chain: LogicGates/gitcode/scripts/rate_model.chain, R*tau converter 20 / amplifier 80
(flattest clamp, TheoreticalSolutions Fig. 4). User 2026-10-30.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

REPO = "/home/ziga/Nextcloud/Doktorski/Projects/Reservoir/gitcode"
LG_SCRIPTS = "/home/ziga/Nextcloud/Doktorski/Projects/LogicGates/gitcode/scripts"
sys.path[:0] = [os.path.join(REPO, "characterization"), os.path.join(REPO, "plotting"), REPO, LG_SCRIPTS]
from random_sigmoid_reference import make_nn                   # noqa: E402
import n6_dambre as n6                                          # noqa: E402
from plot_function_n6_dambre_ipc import plot_n6_dambre_ipc      # noqa: E402
import rate_model as rm                                         # noqa: E402

RT_CONV, RT_AMP = 20, 80
OUT = f"{REPO}/data/reservoir_types"


def chain(P):
    return rm.chain(np.maximum(P, 1e-12), rt_conv=RT_CONV, rt_amp=RT_AMP)


P_grid = np.logspace(-4, 2, 6000)
_i = np.where(np.diff(np.sign(chain(P_grid) - P_grid)) != 0)[0][0]
P_STAR = brentq(lambda p: chain(np.array([p]))[0] - p, P_grid[_i], P_grid[_i + 1])
Z_MAX = 10.0                                                    # window z in [-1, 10] -> P in [0, 11 P*]
_f = chain(P_STAR * (1 + np.linspace(-1, Z_MAX, 4000)))
_LO, _HI = _f.min(), _f.max()


def chain_act(z):
    """z = 0 at the threshold crossing; 1 unit = P*; dark below P = 0; output affinely mapped to [-1, 1] on the window
    (one affine map, so the curve's shape and its IPC are unchanged)."""
    return 2 * (chain(P_STAR * (1 + z)) - _LO) / (_HI - _LO) - 1


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def layer(act, gain, n_out, n_in=4, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(n_out, n_in)) / np.sqrt(n_in)
    b = rng.normal(size=n_out)
    return lambda x: act(gain * (x @ W.T + b))


def ipc(act, gain, n_out, U):
    kw = {} if n_out >= 100 else {"max_features": n_out}        # n_out=200: same default (100 used) as nn_ipc_1000
    return n6.dambre_ipc({"inputs": U, "outputs": layer(act, gain, n_out)(U)}, max_degree=5, **kw)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    U = rng.uniform(-1.0, 1.0, size=(1000, 4))
    # the layer reproduces the reference exactly for the sigmoid
    assert np.allclose(layer(sigmoid, 1.5, 200)(U), make_nn(n_in=4, n_out=200, gain=1.5, seed=0)(U))
    print(f"chain Rτ {RT_CONV}/{RT_AMP}: first crossing P* = {P_STAR:.3f} W")

    gains = (0.5, 1.0, 1.5, 3.0)
    res = {}
    for name, act in (("sigmoid", sigmoid), ("chain", chain_act)):
        for n_out in (20, 200):
            for g in gains:
                r = ipc(act, g, n_out, U); res[name, n_out, g] = r
                byd = " ".join(f"{v:.1f}" for d, v in sorted(r["ipc_by_degree"].items()))
                print(f"{name:7s} N={n_out:3d} gain {g:3.1f}: total {r['ipc_total']:6.2f}  NL {r['nonlinear_fraction']:.3f}  deg1-5 {byd}")

    print("wrote", plot_n6_dambre_ipc(res["chain", 200, 1.5], OUT, "_nn1000_chain2080"))

    fig, ax = plt.subplots(1, 4, figsize=(17, 3.9), constrained_layout=True)
    z = np.linspace(-4, 6, 1000)
    ax[0].plot(z, 2 * sigmoid(1.5 * z) - 1, label="sigmoid (gain 1.5), scaled to [−1, 1]")
    ax[0].plot(z, chain_act(1.5 * z), label=f"chain Rτ {RT_CONV}/{RT_AMP} (gain 1.5)")
    ax[0].axhline(0, color="k", lw=0.5); ax[0].axvline(0, color="k", lw=0.5)
    ax[0].set_xlabel("pre-activation  Wu + b"); ax[0].set_ylabel("unit output")
    ax[0].set_title(f"activations (0 = threshold, P* = {P_STAR:.2f} W)"); ax[0].legend(fontsize=7.5)
    degs = np.arange(1, 6)
    for k, n_out in ((1, 200), (2, 20)):
        for j, (name, c) in enumerate((("sigmoid", "C0"), ("chain", "C1"))):
            r = res[name, n_out, 1.5]
            ax[k].bar(degs + (j - 0.5) * 0.38, [r["ipc_by_degree"].get(d, 0) for d in degs], 0.38, color=c,
                      label=f"{name}: total {r['ipc_total']:.1f}, NL {r['nonlinear_fraction']:.2f}")
        ax[k].set_xlabel("degree"); ax[k].set_ylabel("capacity"); ax[k].legend(fontsize=7.5)
        ax[k].set_title(f"IPC by degree, N = {n_out}, gain 1.5")
    for name, c in (("sigmoid", "C0"), ("chain", "C1")):
        for n_out, ls in ((200, "-"), (20, "--")):
            ax[3].plot(gains, [res[name, n_out, g]["ipc_total"] / n_out for g in gains], ls, color=c, marker="o",
                       label=f"{name}, N = {n_out}")
    ax[3].set_xlabel("gain"); ax[3].set_ylabel("total IPC / N"); ax[3].set_title("total vs gain"); ax[3].legend(fontsize=7.5)
    fig.suptitle("Random 4→N layer, 1000 probes u ~ U[−1,1]⁴, degree ≤ 5: sigmoid vs dye-gate chain activation")
    path = os.path.join(OUT, "nn1000_sigmoid_vs_chain2080.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print("wrote", path)
