import pickle
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt

# -----------------------------
# User settings
# -----------------------------
MODEL_PATH = "/vols/cms/khl216/hinvisible_HF_noise_jet_classifier/HFnoiseBDT/outputs/280426/HFnoise_Run3_2023_reduced_features_new/best_model.json"
SPLIT_PATH = "/vols/cms/khl216/hinvisible_HF_noise_jet_classifier/HFnoiseBDT/outputs/280426/HFnoise_Run3_2023_reduced_features_new/train_val_test_split.pkl"
#BDT_THRESHOLD = 0.9552  # eta instead of abs(eta) in training
#BDT_THRESHOLD = 0.9535 # abs(eta) in training
#BDT_THRESHOLD = 0.9751 # reduced features (no pt or eta)
#BDT_THRESHOLD = 0.9574 # reduced features + abs(eta)
BDT_THRESHOLD = 0.9422
#BDT_THRESHOLD = 0.9759

# Different BDT thresholds per eta region
THRESHOLDS = {
    #(3.0, 3.25): 0.9759,
    (3.0, 3.25): 0.98,
    #(3.25, 4.0): 0.9109,
    (3.25, 4.0): 0.94,
    #(4.0, 5.0): 0.6836,
    (4.0, 5.0): 0.94,
}


eta_bins = [3.0, 3.25, 4.0, 5.0]
pt_bins  = [100, 150, 200, 300, 500]

# -----------------------------
# Load model
# -----------------------------
model = xgb.Booster()
model.load_model(MODEL_PATH)

# Extract the exact feature list used during training
model_features = model.feature_names

# -----------------------------
# Load test split
# -----------------------------
with open(SPLIT_PATH, "rb") as f:
    data = pickle.load(f)

X_test = data["X_test"]
y_test = np.asarray(data["y_test"])

# Keep pt and eta for plotting
eta = X_test["cleaned_HF_Jet_abs_eta"].values
pt  = X_test["cleaned_HF_Jet_pt"].values

# -----------------------------
# Predict uncalibrated BDT scores
# -----------------------------
# Align test features to the model's expected feature list
X_test_model = X_test[model_features]

dtest = xgb.DMatrix(X_test_model)
scores = model.predict(dtest)

#tagged = scores > BDT_THRESHOLD

# -----------------------------------------
# Apply region-specific BDT thresholds
# -----------------------------------------
tagged = np.zeros_like(scores, dtype=bool)

for (eta_lo, eta_hi), thr in THRESHOLDS.items():
    mask = (eta >= eta_lo) & (eta < eta_hi)
    tagged[mask] = scores[mask] > thr

# -----------------------------
# Efficiency + statistical uncertainty
# -----------------------------
eff_map = {}      # (eta_lo, eta_hi) → list of efficiencies
err_map = {}      # same structure for uncertainties

heatmap_eff = np.zeros((len(eta_bins)-1, len(pt_bins)-1))
heatmap_err = np.zeros_like(heatmap_eff)

for i in range(len(eta_bins) - 1):
    eta_lo = eta_bins[i]
    eta_hi = eta_bins[i+1]

    mask_eta = (eta >= eta_lo) & (eta < eta_hi)

    effs = []
    errs = []

    for j in range(len(pt_bins) - 1):
        pt_lo = pt_bins[j]
        pt_hi = pt_bins[j+1]

        mask_pt = (pt >= pt_lo) & (pt < pt_hi)
        mask = mask_eta & mask_pt

        # Only noisy jets
        mask_noisy = mask & (y_test == 1)

        n_total = np.sum(mask_noisy)
        n_tagged = np.sum(mask_noisy & tagged)

        if n_total > 0:
            eff = n_tagged / n_total
            # Binomial uncertainty
            err = np.sqrt(eff * (1 - eff) / n_total)
        else:
            eff = np.nan
            err = np.nan

        effs.append(eff)
        errs.append(err)

        heatmap_eff[i, j] = eff
        heatmap_err[i, j] = err

    eff_map[(eta_lo, eta_hi)] = effs
    err_map[(eta_lo, eta_hi)] = errs

# -----------------------------
# Plot efficiency vs pT for each η bin
# -----------------------------

plt.figure(figsize=(10, 7))

pt_centers = 0.5 * (np.array(pt_bins[:-1]) + np.array(pt_bins[1:]))

color_map = {
    (3.0, 3.25): "red",
    (3.25, 4.0): "green",
    (4.0, 5.0): "blue",
}

for (eta_lo, eta_hi), effs in eff_map.items():
    errs = err_map[(eta_lo, eta_hi)]
    color = color_map[(eta_lo, eta_hi)]
    
    plt.errorbar(
        pt_centers, effs, yerr=errs,
        marker="o", capsize=3,
        color=color,
        label=f"{eta_lo} ≤ η < {eta_hi}"
    )

plt.xlabel("Jet pT [GeV]", fontsize=18)
plt.ylabel("Noise jet tagging efficiency", fontsize=18)
#plt.title(f"Noisy jet tagging efficiency vs pT\nBDT threshold = {BDT_THRESHOLD}", fontsize=20)
plt.title(f"Noisy jet tagging efficiency vs pT (BDT)", fontsize=20)

plt.grid(True)

plt.ylim(0.4, 1.4)
plt.xlim(100, 450)
plt.yticks(np.arange(0.4, 1.41, 0.1), fontsize=14)
plt.xticks(fontsize=14)

plt.legend(fontsize=16)

plt.tight_layout()
#plt.show()
plt.savefig("noise_tagging_efficiency_vs_pt_varied_thresholds_reduced_features_new.pdf")

# -----------------------------
# Efficiency heatmap (η on x‑axis, pT on y‑axis)
# -----------------------------
plt.figure(figsize=(8, 6))

# Create 2D grid of bin edges
eta_edges = np.array(eta_bins)
pt_edges  = np.array(pt_bins)

# pcolormesh expects array shape (Ny, Nx)
# Our heatmap is (3 eta bins, 4 pt bins) → transpose to (4, 3)
plt.pcolormesh(
    eta_edges,
    pt_edges,
    heatmap_eff.T,     # shape (4, 3)
    cmap="viridis",
    vmin=0.5,
    vmax=1.0,
    shading="flat"     # ensures no interpolation
)

plt.xlabel("Jet |η|", fontsize=18)
plt.ylabel("Jet pT [GeV]", fontsize=18)
#plt.title(
#    f"Noisy jet tagging efficiency \nBDT threshold = {BDT_THRESHOLD}",
#    fontsize=20
#)
plt.title(
    f"Noisy jet tagging efficiency (BDT)",
    fontsize=20
)

# Annotate each bin
eta_centers = 0.5 * (eta_edges[:-1] + eta_edges[1:])
pt_centers  = 0.5 * (pt_edges[:-1] + pt_edges[1:])

for i, eta_c in enumerate(eta_centers):
    for j, pt_c in enumerate(pt_centers):
        eff = heatmap_eff[i, j]
        err = heatmap_err[i, j]

        if not np.isnan(eff):
            text = f"{eff:.2f}\n±{err:.2f}"
        else:
            text = "N/A"

        plt.text(
            eta_c, pt_c, text,
            ha="center", va="center",
            color="black", fontsize=10, fontweight="bold"
        )

plt.tight_layout()

plt.yticks(fontsize=14)
plt.xticks(fontsize=14)
cbar = plt.colorbar(label="Efficiency")
cbar.set_label("Efficiency", fontsize=18)
cbar.ax.tick_params(labelsize=14)   # <-- increase tick font size

#plt.show()

plt.savefig("noise_tagging_efficiency_heatmap_varied_thresholds_reduced_features_new.pdf")

# -----------------------------
# Print overall noisy-jet efficiency
# -----------------------------
total_noisy = np.sum(y_test == 1)
total_noisy_tagged = np.sum((y_test == 1) & tagged)

overall_noise_eff = total_noisy_tagged / total_noisy
print("\n==============================")
print(" OVERALL NOISY-JET EFFICIENCY")
print("==============================")
print(f" Total noisy jets:        {total_noisy}")
print(f" Tagged noisy jets:       {total_noisy_tagged}")
print(f" Overall efficiency:      {overall_noise_eff:.4f}")
print("==============================\n")

# Also print bin-averaged efficiency (ignoring NaNs)
bin_avg_noise_eff = np.nanmean(heatmap_eff)
print(f" Bin-averaged noisy-jet efficiency: {bin_avg_noise_eff:.4f}\n")

# -----------------------------
# Compute noise transfer factor
# -----------------------------
TF = np.zeros_like(heatmap_eff)
TF_err = np.zeros_like(heatmap_err)

for i in range(heatmap_eff.shape[0]):
    for j in range(heatmap_eff.shape[1]):
        eff = heatmap_eff[i, j]
        err = heatmap_err[i, j]

        if eff > 0 and eff < 1 and not np.isnan(eff):
            mistag = 1 - eff
            TF[i, j] = mistag / eff

            # Error propagation:
            # TF = (1 - e)/e
            # dTF = TF * sqrt( (σ/e)^2 + (σ/(1-e))^2 )
            TF_err[i, j] = TF[i, j] * np.sqrt((err/eff)**2 + (err/mistag)**2)
        else:
            TF[i, j] = np.nan
            TF_err[i, j] = np.nan

# -----------------------------
# Transfer factor heatmap
# -----------------------------
plt.figure(figsize=(8, 6))

plt.pcolormesh(
    eta_edges,
    pt_edges,
    TF.T,
    cmap="turbo",
    shading="flat",
    vmin = 0.0,
    vmax = 0.8
)

plt.xlabel("Jet |η|", fontsize=18)
plt.ylabel("Jet pT [GeV]", fontsize=18)
plt.title("HF noise transfer factor", fontsize=20)

# Annotate bins
for i, eta_c in enumerate(eta_centers):
    for j, pt_c in enumerate(pt_centers):
        tf = TF[i, j]
        tf_e = TF_err[i, j]

        if not np.isnan(tf):
            text = f"{tf:.2f}\n±{tf_e:.2f}"
        else:
            text = ""

        plt.text(
            eta_c, pt_c, text,
            ha="center", va="center",
            color="black", fontsize=10, fontweight="bold"
        )

plt.tight_layout()
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
cbar = plt.colorbar(label="hf noise TF")
cbar.ax.tick_params(labelsize=20)

plt.savefig("noise_transfer_factor_heatmap_varied_thresholds_reduced_features_new.pdf")

# -----------------------------
# Physics-jet efficiency (label = 0)
# -----------------------------
phys_eff_map = {}
phys_err_map = {}

phys_heatmap_eff = np.zeros((len(eta_bins)-1, len(pt_bins)-1))
phys_heatmap_err = np.zeros_like(phys_heatmap_eff)

for i in range(len(eta_bins) - 1):
    eta_lo = eta_bins[i]
    eta_hi = eta_bins[i+1]

    mask_eta = (eta >= eta_lo) & (eta < eta_hi)

    effs = []
    errs = []

    for j in range(len(pt_bins) - 1):
        pt_lo = pt_bins[j]
        pt_hi = pt_bins[j+1]

        mask_pt = (pt >= pt_lo) & (pt < pt_hi)
        mask = mask_eta & mask_pt

        # Only physics jets
        mask_phys = mask & (y_test == 0)

        n_total = np.sum(mask_phys)
        n_pass = np.sum(mask_phys & (~tagged))   # physics jets should NOT be tagged

        if n_total > 0:
            eff = n_pass / n_total
            err = np.sqrt(eff * (1 - eff) / n_total)
        else:
            eff = np.nan
            err = np.nan

        effs.append(eff)
        errs.append(err)

        phys_heatmap_eff[i, j] = eff
        phys_heatmap_err[i, j] = err

    phys_eff_map[(eta_lo, eta_hi)] = effs
    phys_err_map[(eta_lo, eta_hi)] = errs

# -----------------------------
# Physics-jet efficiency vs pT
# -----------------------------
plt.figure(figsize=(10, 7))

for (eta_lo, eta_hi), effs in phys_eff_map.items():
    errs = phys_err_map[(eta_lo, eta_hi)]
    color = color_map[(eta_lo, eta_hi)]

    plt.errorbar(
        pt_centers, effs, yerr=errs,
        marker="o", capsize=3,
        color=color,
        label=f"{eta_lo} ≤ η < {eta_hi}"
    )

plt.xlabel("Jet pT [GeV]", fontsize=18)
plt.ylabel("Physics jet efficiency", fontsize=18)
#plt.title(f"Physics jet efficiency vs pT\nBDT threshold = {BDT_THRESHOLD}", fontsize=20)
plt.title(f"Physics jet efficiency vs pT (BDT)", fontsize=20)

plt.grid(True)
plt.ylim(0.4, 1.4)
plt.xlim(100, 450)
plt.yticks(np.arange(0.4, 1.41, 0.1), fontsize=14)
plt.xticks(fontsize=14)
plt.legend(fontsize=16)

plt.tight_layout()
#plt.show()
plt.savefig("physics_jet_efficiency_vs_pt_varied_thresholds_reduced_features_new.pdf")

# -----------------------------
# Physics-jet efficiency heatmap
# -----------------------------
plt.figure(figsize=(8, 6))

plt.pcolormesh(
    eta_edges,
    pt_edges,
    phys_heatmap_eff.T,
    cmap="viridis",
    vmin=0.5,
    vmax=1.0,
    shading="flat"
)

plt.xlabel("Jet |η|", fontsize=18)
plt.ylabel("Jet pT [GeV]", fontsize=18)
plt.title(f"Physics jet efficiency (BDT)", fontsize=20)
    #f"Physics jet efficiency \nBDT threshold = {BDT_THRESHOLD}",
    #fontsize=20
#)

# Annotate bins
for i, eta_c in enumerate(eta_centers):
    for j, pt_c in enumerate(pt_centers):
        eff = phys_heatmap_eff[i, j]
        err = phys_heatmap_err[i, j]

        if not np.isnan(eff):
            text = f"{eff:.2f}\n±{err:.2f}"
        else:
            text = "N/A"

        plt.text(
            eta_c, pt_c, text,
            ha="center", va="center",
            color="black", fontsize=10, fontweight="bold"
        )

# Bin boundaries
for x in eta_edges:
    plt.axvline(x, color="white", alpha=0.3)
for y in pt_edges:
    plt.axhline(y, color="white", alpha=0.3)

plt.yticks(fontsize=14)
plt.xticks(fontsize=14)

cbar = plt.colorbar(label="Efficiency")
cbar.set_label("Efficiency", fontsize=18)
cbar.ax.tick_params(labelsize=14)

plt.tight_layout()
#plt.show()
plt.savefig("physics_jet_efficiency_heatmap_varied_thresholds_reduced_features_new.pdf")

# -----------------------------
# Print overall physics-jet efficiency
# -----------------------------
total_phys = np.sum(y_test == 0)
total_phys_pass = np.sum((y_test == 0) & (~tagged))

overall_phys_eff = total_phys_pass / total_phys
print("\n==============================")
print(" OVERALL PHYSICS-JET EFFICIENCY")
print("==============================")
print(f" Total physics jets:      {total_phys}")
print(f" Passing physics jets:    {total_phys_pass}")
print(f" Overall efficiency:      {overall_phys_eff:.4f}")
print("==============================\n")

# Also print bin-averaged efficiency (ignoring NaNs)
bin_avg_phys_eff = np.nanmean(phys_heatmap_eff)
print(f" Bin-averaged physics-jet efficiency: {bin_avg_phys_eff:.4f}\n")

# ---------------------------------------------------------
# Save noisy‑jet tagging efficiency, mistag, and TF to ROOT
# ---------------------------------------------------------
'''
root_file = ROOT.TFile("/vols/cms/khl216/hinvisible_HF_noise_jet_classifier/HFnoiseBDT/noise_tagging_efficiency/noise_tagging_efficiency_histograms_2023_0p98.root", "RECREATE")

# Histogram: DATA_eff (noise tagging efficiency)
h_eff = ROOT.TH2F(
    "DATA_eff",
    "Noisy Jet Tagging Efficiency;|#eta|;p_{T} [GeV]",
    len(eta_bins) - 1,
    np.array(eta_bins, dtype="float64"),
    len(pt_bins) - 1,
    np.array(pt_bins, dtype="float64"),
)

# Histogram: DATA_mistag (1 - efficiency)
h_mistag = ROOT.TH2F(
    "DATA_mistag",
    "Mistag Efficiency (1 - Noise Tagging);|#eta|;p_{T} [GeV]",
    len(eta_bins) - 1,
    np.array(eta_bins, dtype="float64"),
    len(pt_bins) - 1,
    np.array(pt_bins, dtype="float64"),
)

# Histogram: hf_noise_TF = mistag / efficiency
h_tf = ROOT.TH2F(
    "hf_noise_TF",
    "HF Noise Transfer Factor (mistag / eff);|#eta|;p_{T} [GeV]",
    len(eta_bins) - 1,
    np.array(eta_bins, dtype="float64"),
    len(pt_bins) - 1,
    np.array(pt_bins, dtype="float64"),
)

# Fill histograms
for i in range(len(eta_bins) - 1):
    for j in range(len(pt_bins) - 1):

        eff = heatmap_eff[i, j]
        err = heatmap_err[i, j]

        #Interpolate efficiency for empty bins (if needed)!
        if i == 2 and j == 3:  # (4.0 ≤ η < 5.0, 300 ≤ pT < 500) is empty
            eff = heatmap_eff[2, 2]  # use (4.0 ≤ η < 5.0, 200 ≤ pT < 300) as proxy
            err = heatmap_err[2, 2]

        bin_idx = h_eff.GetBin(i + 1, j + 1)

        if not np.isnan(eff) and eff > 0:
            # Efficiency
            h_eff.SetBinContent(bin_idx, eff)
            h_eff.SetBinError(bin_idx, err)

            # Mistag = 1 - eff
            mistag = 1.0 - eff
            h_mistag.SetBinContent(bin_idx, mistag)
            h_mistag.SetBinError(bin_idx, err)

            # Transfer factor = mistag / eff
            tf = mistag / eff
            # Error propagation: σ(tf) = tf * sqrt( (σ/eff)^2 + (σ/mistag)^2 )
            # but if mistag is small, we avoid division by zero
            if mistag > 0:
                rel_err_eff = err / eff
                rel_err_mistag = err / mistag
                tf_err = tf * np.sqrt(rel_err_eff**2 + rel_err_mistag**2)
            else:
                tf_err = 0.0

            h_tf.SetBinContent(bin_idx, tf)
            h_tf.SetBinError(bin_idx, tf_err)

        else:
            # Empty or undefined bins
            h_eff.SetBinContent(bin_idx, 0.0)
            h_eff.SetBinError(bin_idx, 0.0)
            h_mistag.SetBinContent(bin_idx, 0.0)
            h_mistag.SetBinError(bin_idx, 0.0)
            h_tf.SetBinContent(bin_idx, 0.0)
            h_tf.SetBinError(bin_idx, 0.0)



# Write all histograms
h_eff.Write()
h_mistag.Write()
h_tf.Write()

root_file.Close()

print("Saved ROOT histograms: DATA_eff, DATA_mistag, hf_noise_TF")
'''

np.savez(
    "noise_efficiency_maps_2023_0p98.npz",
    eff=heatmap_eff,
    eff_err=heatmap_err,
    eta_edges=np.array(eta_bins),
    pt_edges=np.array(pt_bins),
)