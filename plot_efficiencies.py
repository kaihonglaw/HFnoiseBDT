import pickle
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt

# -----------------------------
# User settings
# -----------------------------
MODEL_PATH = "/vols/cms/khl216/hinvisible_HF_noise_jet_classifier/HFnoiseBDT/outputs/280426/HFnoise_Run3_2023_with_abs_eta/best_model.json"
SPLIT_PATH = "/vols/cms/khl216/hinvisible_HF_noise_jet_classifier/HFnoiseBDT/outputs/280426/HFnoise_Run3_2023_with_abs_eta/train_val_test_split.pkl"
#BDT_THRESHOLD = 0.9552  # eta instead of abs(eta) in training
#BDT_THRESHOLD = 0.9535 # abs(eta) in training
#BDT_THRESHOLD = 0.9751 # reduced features (no pt or eta)
#BDT_THRESHOLD = 0.9574 # reduced features + abs(eta)
BDT_THRESHOLD = 0.9422
#BDT_THRESHOLD = 0.9759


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

tagged = scores > BDT_THRESHOLD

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
plt.title(f"Noisy jet tagging efficiency vs pT\nBDT threshold = {BDT_THRESHOLD}", fontsize=20)

plt.grid(True)

plt.ylim(0.4, 1.4)
plt.xlim(100, 450)
plt.yticks(np.arange(0.4, 1.41, 0.1), fontsize=14)
plt.xticks(fontsize=14)

plt.legend(fontsize=16)

plt.tight_layout()
#plt.show()
plt.savefig("noise_tagging_efficiency_vs_pt_with_abs_eta.pdf")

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
plt.title(
    f"Noisy jet tagging efficiency \nBDT threshold = {BDT_THRESHOLD}",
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

plt.savefig("noise_tagging_efficiency_heatmap_with_abs_eta.pdf")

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
plt.title(f"Physics jet efficiency vs pT\nBDT threshold = {BDT_THRESHOLD}", fontsize=20)

plt.grid(True)
plt.ylim(0.4, 1.4)
plt.xlim(100, 450)
plt.yticks(np.arange(0.4, 1.41, 0.1), fontsize=14)
plt.xticks(fontsize=14)
plt.legend(fontsize=16)

plt.tight_layout()
#plt.show()
plt.savefig("physics_jet_efficiency_vs_pt_with_abs_eta.pdf")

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
plt.title(
    f"Physics jet efficiency \nBDT threshold = {BDT_THRESHOLD}",
    fontsize=20
)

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
plt.savefig("physics_jet_efficiency_heatmap_with_abs_eta.pdf")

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

