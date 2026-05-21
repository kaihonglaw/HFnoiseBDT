import pickle
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# User paths
# ---------------------------------------------------------
SPLIT_PATH = "/vols/cms/khl216/hinvisible_HF_noise_jet_classifier/HFnoiseBDT/outputs/280426/HFnoise_Run3_2023_with_abs_eta/train_val_test_split.pkl"

eta_bins = [3.0, 3.25, 4.0, 5.0]
pt_bins  = [100, 150, 200, 300, 500]

# ---------------------------------------------------------
# HF-noise selection configuration
# ---------------------------------------------------------
def get_hf_cleaning():
    return {
        "mid_eta_sel": {
            "pt_eta_range": {"min_pt": 80.0, "min_eta": 2.964, "max_eta": 4.0},
            "diagonal_sigma": {"min_value": 0.02},
            "corner_sel": {
                "hfsigmaEtaEta": {"max_value": 0.02},
                "hfsigmaPhiPhi": {"max_value": 0.02},
            },
        },
        "high_eta_sel": {
            "pt_eta_range": {"min_pt": 80.0, "min_eta": 4.0, "max_eta": 5.2},
            "hfsigmaEtaEta": {"min_value": 0.1},
            "hfsigmaPhiPhi": {"max_value": 0.02},
        },
        "strip_size": {
            "pt_eta_range": {"min_pt": 80.0, "min_eta": 2.964, "max_eta": 5.2},
            "hfcentralEtaStripSize": {"min_value": 3},
        },
    }

# ---------------------------------------------------------
# Helper selection functions
# ---------------------------------------------------------
def pt_eta_selection(obj, min_pt, min_eta, max_eta):
    return (obj["cleaned_HF_Jet_pt"] >= min_pt), \
           ((obj["cleaned_HF_Jet_abs_eta"] >= min_eta) &
            (obj["cleaned_HF_Jet_abs_eta"] < max_eta))

def generic_selection(obj, variable, min_value=None, max_value=None):
    x = obj[variable]
    mask = np.ones(len(x), dtype=bool)
    if min_value is not None:
        mask &= (x >= min_value)
    if max_value is not None:
        mask &= (x <= max_value)
    return mask

# ---------------------------------------------------------
# HF-noise cut-based selection
# ---------------------------------------------------------
def get_hf_noise_selection(jets, hf_selections):
    diagonal_sigma = jets["cleaned_HF_Jet_hfsigmaEtaEta"] - jets["cleaned_HF_Jet_hfsigmaPhiPhi"]
    jets = jets.copy()
    jets["diagonal_sigma"] = diagonal_sigma

    hf_noise_mask = np.zeros(len(jets), dtype=bool)

    for sel_name, sel_cuts in hf_selections.items():
        pt_mask, eta_mask = pt_eta_selection(jets, **sel_cuts["pt_eta_range"])

        if sel_name == "mid_eta_sel":
            region_sel = generic_selection(jets, "diagonal_sigma", **sel_cuts["diagonal_sigma"])
            corner = generic_selection(jets, "cleaned_HF_Jet_hfsigmaEtaEta",
                                      **sel_cuts["corner_sel"]["hfsigmaEtaEta"])
            corner &= generic_selection(jets, "cleaned_HF_Jet_hfsigmaPhiPhi",
                                        **sel_cuts["corner_sel"]["hfsigmaPhiPhi"])
            region_sel |= corner

        elif sel_name == "high_eta_sel":
            region_sel = generic_selection(jets, "cleaned_HF_Jet_hfsigmaEtaEta",
                                          **sel_cuts["hfsigmaEtaEta"])
            region_sel |= generic_selection(jets, "cleaned_HF_Jet_hfsigmaPhiPhi",
                                            **sel_cuts["hfsigmaPhiPhi"])

        elif sel_name == "strip_size":
            region_sel = generic_selection(jets, "cleaned_HF_Jet_hfcentralEtaStripSize",
                                          **sel_cuts["hfcentralEtaStripSize"])

        hf_noise_mask |= (region_sel & pt_mask & eta_mask)

    return hf_noise_mask

# ---------------------------------------------------------
# Load test data
# ---------------------------------------------------------
with open(SPLIT_PATH, "rb") as f:
    data = pickle.load(f)

X_test = data["X_test"]
y_test = np.asarray(data["y_test"])

eta = X_test["cleaned_HF_Jet_abs_eta"].values
pt  = X_test["cleaned_HF_Jet_pt"].values

# ---------------------------------------------------------
# Apply cut-based HF-noise selection
# ---------------------------------------------------------
hf_mask = get_hf_noise_selection(X_test, get_hf_cleaning())

# ---------------------------------------------------------
# Efficiency maps
# ---------------------------------------------------------
eff_map = {}
err_map = {}
heatmap_eff = np.zeros((len(eta_bins)-1, len(pt_bins)-1))
heatmap_err = np.zeros_like(heatmap_eff)

for i in range(len(eta_bins) - 1):
    eta_lo, eta_hi = eta_bins[i], eta_bins[i+1]
    mask_eta = (eta >= eta_lo) & (eta < eta_hi)

    effs, errs = [], []

    for j in range(len(pt_bins) - 1):
        pt_lo, pt_hi = pt_bins[j], pt_bins[j+1]
        mask_pt = (pt >= pt_lo) & (pt < pt_hi)
        mask = mask_eta & mask_pt

        mask_noisy = mask & (y_test == 1)

        n_total = np.sum(mask_noisy)
        n_tagged = np.sum(mask_noisy & hf_mask)

        if n_total > 0:
            eff = n_tagged / n_total
            err = np.sqrt(eff * (1 - eff) / n_total)
        else:
            eff, err = np.nan, np.nan

        effs.append(eff)
        errs.append(err)
        heatmap_eff[i, j] = eff
        heatmap_err[i, j] = err

    eff_map[(eta_lo, eta_hi)] = effs
    err_map[(eta_lo, eta_hi)] = errs

# ---------------------------------------------------------
# Plot efficiency vs pT
# ---------------------------------------------------------
plt.figure(figsize=(10, 7))
pt_centers = 0.5 * (np.array(pt_bins[:-1]) + np.array(pt_bins[1:]))

color_map = {(3.0, 3.25): "red", (3.25, 4.0): "green", (4.0, 5.0): "blue"}

for (eta_lo, eta_hi), effs in eff_map.items():
    errs = err_map[(eta_lo, eta_hi)]
    plt.errorbar(pt_centers, effs, yerr=errs, marker="o", capsize=3,
                 color=color_map[(eta_lo, eta_hi)],
                 label=f"{eta_lo} ≤ η < {eta_hi}")

plt.xlabel("Jet pT [GeV]", fontsize=18)
plt.ylabel("Noise tagging efficiency (cut-based)", fontsize=18)
plt.title("Cut-based method noisy jet tagging efficiency vs pT", fontsize=20)
plt.grid(True)

plt.ylim(0.4, 1.4)
plt.xlim(100, 450)
plt.yticks(np.arange(0.4, 1.41, 0.1), fontsize=14)
plt.xticks(fontsize=14)

plt.legend(fontsize=16)
plt.tight_layout()
plt.savefig("cut_based_noise_eff_vs_pt.pdf")
plt.show()

# ---------------------------------------------------------
# Efficiency heatmap
# ---------------------------------------------------------
plt.figure(figsize=(8, 6))
eta_edges = np.array(eta_bins)
pt_edges  = np.array(pt_bins)

plt.pcolormesh(eta_edges, pt_edges, heatmap_eff.T,
               cmap="viridis", vmin=0.5, vmax=1.0, shading="flat")

plt.xlabel("Jet |η|", fontsize=18)
plt.ylabel("Jet pT [GeV]", fontsize=18)
plt.title("Cut-based method noisy jet tagging efficiency", fontsize=20)

eta_centers = 0.5 * (eta_edges[:-1] + eta_edges[1:])
pt_centers  = 0.5 * (pt_edges[:-1] + pt_edges[1:])

for i, eta_c in enumerate(eta_centers):
    for j, pt_c in enumerate(pt_centers):
        eff = heatmap_eff[i, j]
        err = heatmap_err[i, j]
        text = f"{eff:.2f}\n±{err:.2f}" if not np.isnan(eff) else "N/A"
        plt.text(eta_c, pt_c, text, ha="center", va="center",
                 color="black", fontsize=10, fontweight="bold")

plt.yticks(fontsize=14)
plt.xticks(fontsize=14)

cbar = plt.colorbar(label="Efficiency")
cbar.set_label("Efficiency", fontsize=18)
cbar.ax.tick_params(labelsize=14)

plt.tight_layout()
plt.savefig("cut_based_noise_eff_heatmap.pdf")
plt.show()

# ---------------------------------------------------------
# Print overall noisy-jet efficiency (cut-based)
# ---------------------------------------------------------
total_noisy = np.sum(y_test == 1)
total_noisy_tagged = np.sum((y_test == 1) & hf_mask)

overall_noise_eff = total_noisy_tagged / total_noisy

print("\n==============================")
print(" OVERALL CUT-BASED NOISY-JET EFFICIENCY")
print("==============================")
print(f" Total noisy jets:        {total_noisy}")
print(f" Tagged noisy jets:       {total_noisy_tagged}")
print(f" Overall efficiency:      {overall_noise_eff:.4f}")
print("==============================\n")

# Bin-averaged efficiency (ignoring NaNs)
bin_avg_noise_eff = np.nanmean(heatmap_eff)
print(f" Bin-averaged noisy-jet efficiency: {bin_avg_noise_eff:.4f}\n")


# ---------------------------------------------------------
# Physics-jet efficiency maps
# ---------------------------------------------------------
phys_eff_map = {}
phys_err_map = {}

phys_heatmap_eff = np.zeros((len(eta_bins)-1, len(pt_bins)-1))
phys_heatmap_err = np.zeros_like(phys_heatmap_eff)

for i in range(len(eta_bins) - 1):
    eta_lo, eta_hi = eta_bins[i], eta_bins[i+1]
    mask_eta = (eta >= eta_lo) & (eta < eta_hi)

    effs, errs = [], []

    for j in range(len(pt_bins) - 1):
        pt_lo, pt_hi = pt_bins[j], pt_bins[j+1]
        mask_pt = (pt >= pt_lo) & (pt < pt_hi)
        mask = mask_eta & mask_pt

        mask_phys = mask & (y_test == 0)

        n_total = np.sum(mask_phys)
        n_pass = np.sum(mask_phys & (~hf_mask))  # physics jets should NOT be tagged

        if n_total > 0:
            eff = n_pass / n_total
            err = np.sqrt(eff * (1 - eff) / n_total)
        else:
            eff, err = np.nan, np.nan

        effs.append(eff)
        errs.append(err)
        phys_heatmap_eff[i, j] = eff
        phys_heatmap_err[i, j] = err

    phys_eff_map[(eta_lo, eta_hi)] = effs
    phys_err_map[(eta_lo, eta_hi)] = errs

# ---------------------------------------------------------
# Physics-jet efficiency vs pT
# ---------------------------------------------------------
plt.figure(figsize=(10, 7))
pt_centers = 0.5 * (np.array(pt_bins[:-1]) + np.array(pt_bins[1:]))

color_map = {(3.0, 3.25): "red", (3.25, 4.0): "green", (4.0, 5.0): "blue"}

for (eta_lo, eta_hi), effs in phys_eff_map.items():
    errs = phys_err_map[(eta_lo, eta_hi)]
    plt.errorbar(pt_centers, effs, yerr=errs, marker="o", capsize=3,
                 color=color_map[(eta_lo, eta_hi)],
                 label=f"{eta_lo} ≤ η < {eta_hi}")

plt.xlabel("Jet pT [GeV]", fontsize=18)
plt.ylabel("Physics-jet efficiency (cut-based)", fontsize=18)
plt.title("Cut-based method physics jet efficiency vs pT", fontsize=20)
plt.grid(True)
plt.ylim(0.4, 1.4)
plt.xlim(100, 450)
plt.yticks(np.arange(0.4, 1.41, 0.1), fontsize=14)
plt.xticks(fontsize=14)
plt.legend(fontsize=16)
plt.tight_layout()
plt.savefig("cut_based_physics_eff_vs_pt.pdf")
plt.show()

# ---------------------------------------------------------
# Physics-jet efficiency heatmap
# ---------------------------------------------------------
plt.figure(figsize=(8, 6))
eta_edges = np.array(eta_bins)
pt_edges  = np.array(pt_bins)

plt.pcolormesh(eta_edges, pt_edges, phys_heatmap_eff.T,
               cmap="viridis", vmin=0.5, vmax=1.0, shading="flat")

plt.xlabel("Jet |η|", fontsize=18)
plt.ylabel("Jet pT [GeV]", fontsize=18)
plt.title("Cut-based method physics jet efficiency", fontsize=20)

eta_centers = 0.5 * (eta_edges[:-1] + eta_edges[1:])
pt_centers  = 0.5 * (pt_edges[:-1] + pt_edges[1:])

for i, eta_c in enumerate(eta_centers):
    for j, pt_c in enumerate(pt_centers):
        eff = phys_heatmap_eff[i, j]
        err = phys_heatmap_err[i, j]
        text = f"{eff:.2f}\n±{err:.2f}" if not np.isnan(eff) else "N/A"
        plt.text(eta_c, pt_c, text, ha="center", va="center",
                 color="black", fontsize=10, fontweight="bold")

plt.yticks(fontsize=14)
plt.xticks(fontsize=14)

cbar = plt.colorbar(label="Efficiency")
cbar.set_label("Efficiency", fontsize=18)
cbar.ax.tick_params(labelsize=14)

plt.tight_layout()
plt.savefig("cut_based_physics_eff_heatmap.pdf")
plt.show()

# ---------------------------------------------------------
# Print overall physics-jet efficiency (cut-based)
# ---------------------------------------------------------
total_phys = np.sum(y_test == 0)
total_phys_pass = np.sum((y_test == 0) & (~hf_mask))

overall_phys_eff = total_phys_pass / total_phys

print("\n==============================")
print(" OVERALL CUT-BASED PHYSICS-JET EFFICIENCY")
print("==============================")
print(f" Total physics jets:      {total_phys}")
print(f" Passing physics jets:    {total_phys_pass}")
print(f" Overall efficiency:      {overall_phys_eff:.4f}")
print("==============================\n")

# Bin-averaged efficiency (ignoring NaNs)
bin_avg_phys_eff = np.nanmean(phys_heatmap_eff)
print(f" Bin-averaged physics-jet efficiency: {bin_avg_phys_eff:.4f}\n")
