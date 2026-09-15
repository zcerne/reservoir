"""Decode sets for ipc_dambre.py from the assembled comb IPC (wavelength channels):
  comb_Ey1064   Ey at the carrier bin (apples-to-apples with the strip sets)
  comb_Ey_all   Ey, all 61 comb-aligned bins
  comb_3c_all   Ex+Ey+Ez, all 61 bins (the full readout)
  comb_3c_tones Ex+Ey+Ez at the 5 bins nearest the carrier and the 4 tones (k=-2,-1,+1,+2 x 30 GHz)
Each written with a single fake m2_freqs so the script takes the whole vector."""
import numpy as np, sys
src, out_dir = sys.argv[1], sys.argv[2]
d = np.load(src); f = np.asarray(d["m2_freqs"]); U = np.asarray(d["inputs"])
c = 299792458.0; f0 = 1/1.064                                  # MEEP units (um^-1)
df = 30e9 / c * 1e-6 * 1.0                                      # 30 GHz in um^-1: f = c/lam -> df = 30e9/c [1/m] -> *1e-6 [1/um]
i0 = int(np.argmin(np.abs(f - f0)))
tone_bins = [int(np.argmin(np.abs(f - (f0 + k * df)))) for k in (-2, -1, 1, 2)]
print("bins: carrier", i0, f[i0], "tones", tone_bins, [round(float(f[i]), 6) for i in tone_bins], "df", df)
Ex, Ey, Ez = (np.asarray(d[k]) for k in ("m2_Ex", "m2_Ey", "m2_Ez"))
fake = np.array([1/1.064])
np.savez(f"{out_dir}/comb_Ey1064.npz", inputs=U, outputs=Ey[:, i0, :], m2_freqs=fake)
np.savez(f"{out_dir}/comb_Ey_all.npz", inputs=U, outputs=Ey.reshape(len(U), -1), m2_freqs=fake)
np.savez(f"{out_dir}/comb_3c_all.npz", inputs=U, outputs=np.concatenate([Ex, Ey, Ez], axis=2).reshape(len(U), -1), m2_freqs=fake)
sel = [i0] + tone_bins
np.savez(f"{out_dir}/comb_3c_tones.npz", inputs=U, outputs=np.concatenate([Ex[:, sel, :], Ey[:, sel, :], Ez[:, sel, :]], axis=1).reshape(len(U), -1), m2_freqs=fake)
print("wrote 4 decode sets, M =", len(U), "ny =", Ey.shape[-1])
