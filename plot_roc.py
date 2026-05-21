import pickle
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from scipy.special import expit

# ---------------------------------------------------------
# User paths
# ---------------------------------------------------------
MODEL_PATH = "/vols/cms/khl216/hinvisible_HF_noise_jet_classifier/HFnoiseBDT/outputs/280426/HFnoise_Run3_2023_reduced_features_new/best_model.json"
SPLIT_PATH = "/vols/cms/khl216/hinvisible_HF_noise_jet_classifier/HFnoiseBDT/outputs/280426/HFnoise_Run3_2023_reduced_features_new/train_val_test_split.pkl"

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
# Load model
# ---------------------------------------------------------
model = xgb.Booster()
model.load_model(MODEL_PATH)
model_features = model.feature_names

# ---------------------------------------------------------
# Load test data
# ---------------------------------------------------------
with open(SPLIT_PATH, "rb") as f:
    data = pickle.load(f)

X_test_full = data["X_test"]
y_test = np.asarray(data["y_test"])

# Align features to model
X_test = X_test_full[model_features]

# ---------------------------------------------------------
# Predict BDT scores
# ---------------------------------------------------------
dtest = xgb.DMatrix(X_test)
logits = model.predict(dtest, output_margin=True)
scores = expit(logits)

# ---------------------------------------------------------
# Compute ROC curve
# ---------------------------------------------------------
fpr, tpr, _ = roc_curve(y_test, scores)
auc = roc_auc_score(y_test, scores)

# ---------------------------------------------------------
# Compute HF-noise cut-based efficiencies
# ---------------------------------------------------------
hf_mask = get_hf_noise_selection(X_test_full, get_hf_cleaning())

# True positive rate (noisy jets)
tpr_cut = np.sum(hf_mask & (y_test == 1)) / np.sum(y_test == 1)

# False positive rate (physics jets)
fpr_cut = 1 - (np.sum((~hf_mask) & (y_test == 0)) / np.sum(y_test == 0))

print(f"Cut-based TPR = {tpr_cut:.4f}")
print(f"Cut-based FPR = {fpr_cut:.4f}")

# ---------------------------------------------------------
# Plot ROC + cut-based point
# ---------------------------------------------------------
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, label=f"BDT ROC (AUC = {auc:.4f})", linewidth=2)
plt.scatter([fpr_cut], [tpr_cut], color="red", s=120, label="HF noise cuts", zorder=5)

plt.xlabel("False Positive Rate (physics jets mistag rate)", fontsize=16)
plt.ylabel("True Positive Rate (noisy jets tagging rate)", fontsize=16)
#plt.title("ROC Curve with Cut-Based HF-Noise Point", fontsize=18)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
plt.grid(True)
plt.legend(fontsize=16)
plt.tight_layout()
#plt.show()
plt.savefig("ROC_curve_with_reference_point_reduced_features_new.pdf")

# ---------------------------------------------------------
# ROC curve ONLY for jets with 3.0 < |eta| < 3.25
# ---------------------------------------------------------

eta = X_test_full["cleaned_HF_Jet_abs_eta"].values
mask_eta_slice = (eta >= 3.0) & (eta < 3.25)

print(f"Jets in eta slice 3.0–3.25: {np.sum(mask_eta_slice)}")

# Slice arrays
scores_slice = scores[mask_eta_slice]
y_slice = y_test[mask_eta_slice]
hf_mask_slice = hf_mask[mask_eta_slice]

# Compute ROC in this eta slice
fpr_slice, tpr_slice, _ = roc_curve(y_slice, scores_slice)
auc_slice = roc_auc_score(y_slice, scores_slice)

print(f"AUC (3.0 < |eta| < 3.25): {auc_slice:.4f}")

# ---------------------------------------------------------
# Cut-based reference point in this eta slice
# ---------------------------------------------------------

# TPR = noisy-jet tagging efficiency
tpr_cut_slice = np.sum(hf_mask_slice & (y_slice == 1)) / np.sum(y_slice == 1)

# FPR = physics-jet mistag rate
fpr_cut_slice = 1 - (np.sum((~hf_mask_slice) & (y_slice == 0)) / np.sum(y_slice == 0))

print(f"Cut-based TPR (slice) = {tpr_cut_slice:.4f}")
print(f"Cut-based FPR (slice) = {fpr_cut_slice:.4f}")

# ---------------------------------------------------------
# Plot ROC for this eta slice
# ---------------------------------------------------------
plt.figure(figsize=(10, 8))

plt.plot(
    fpr_slice, tpr_slice,
    label=f"BDT ROC (3.0 < |eta| < 3.25), AUC = {auc_slice:.4f}",
    linewidth=2
)

plt.scatter(
    [fpr_cut_slice], [tpr_cut_slice],
    color="red", s=120, zorder=5,
    label="HF noise cuts (3.0 < |eta| < 3.25)"
)

plt.xlabel("False Positive Rate (physics jets mistag rate)", fontsize=16)
plt.ylabel("True Positive Rate (noisy jets tagging rate)", fontsize=16)
plt.grid(True)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
plt.legend(fontsize=16)
plt.tight_layout()
plt.savefig("ROC_curve_eta_3p0_3p25_only_reduced_features_new.pdf")
#plt.show()

# ---------------------------------------------------------
# ROC curve ONLY for jets with 3.25 < |eta| < 4.0
# ---------------------------------------------------------

mask_eta_slice = (eta >= 3.25) & (eta < 4.0)

scores_slice = scores[mask_eta_slice]
y_slice = y_test[mask_eta_slice]
hf_mask_slice = hf_mask[mask_eta_slice]

print(f"Jets in eta slice 3.25–4.0: {np.sum(mask_eta_slice)}")

# ROC
fpr_slice, tpr_slice, _ = roc_curve(y_slice, scores_slice)
auc_slice = roc_auc_score(y_slice, scores_slice)

print(f"AUC (3.25 < |eta| < 4.0): {auc_slice:.4f}")

# Cut-based reference point
tpr_cut_slice = np.sum(hf_mask_slice & (y_slice == 1)) / np.sum(y_slice == 1)
fpr_cut_slice = 1 - (np.sum((~hf_mask_slice) & (y_slice == 0)) / np.sum(y_slice == 0))

print(f"Cut-based TPR (slice) = {tpr_cut_slice:.4f}")
print(f"Cut-based FPR (slice) = {fpr_cut_slice:.4f}")

# Plot
plt.figure(figsize=(10, 8))
plt.plot(fpr_slice, tpr_slice,
         label=f"BDT ROC (3.25 < |eta| < 4.0), AUC = {auc_slice:.4f}",
         linewidth=2)

plt.scatter([fpr_cut_slice], [tpr_cut_slice],
            color="red", s=120, label="HF noise cuts (3.25 < |eta| < 4.0)", zorder=5)

plt.xlabel("False Positive Rate (physics jets mistag rate)", fontsize=16)
plt.ylabel("True Positive Rate (noisy jets tagging rate)", fontsize=16)
plt.grid(True)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
plt.legend(fontsize=16)
plt.tight_layout()
plt.savefig("ROC_curve_eta_3p25_4p0_only_reduced_features_new.pdf")
#plt.show()

# ---------------------------------------------------------
# ROC curve ONLY for jets with 4.0 < |eta| < 5.0
# ---------------------------------------------------------

mask_eta_slice = (eta >= 4.0) & (eta < 5.0)

scores_slice = scores[mask_eta_slice]
y_slice = y_test[mask_eta_slice]
hf_mask_slice = hf_mask[mask_eta_slice]

print(f"Jets in eta slice 4.0–5.0: {np.sum(mask_eta_slice)}")

# ROC
fpr_slice, tpr_slice, _ = roc_curve(y_slice, scores_slice)
auc_slice = roc_auc_score(y_slice, scores_slice)

print(f"AUC (4.0 < |eta| < 5.0): {auc_slice:.4f}")

# Cut-based reference point
tpr_cut_slice = np.sum(hf_mask_slice & (y_slice == 1)) / np.sum(y_slice == 1)
fpr_cut_slice = 1 - (np.sum((~hf_mask_slice) & (y_slice == 0)) / np.sum(y_slice == 0))

print(f"Cut-based TPR (slice) = {tpr_cut_slice:.4f}")
print(f"Cut-based FPR (slice) = {fpr_cut_slice:.4f}")

# Plot
plt.figure(figsize=(10, 8))
plt.plot(fpr_slice, tpr_slice,
         label=f"BDT ROC (4.0 < |eta| < 5.0), AUC = {auc_slice:.4f}",
         linewidth=2)

plt.scatter([fpr_cut_slice], [tpr_cut_slice],
            color="red", s=120, label="HF noise cuts (4.0 < |eta| < 5.0)", zorder=5)

plt.xlabel("False Positive Rate (physics jets mistag rate)", fontsize=16)
plt.ylabel("True Positive Rate (noisy jets tagging rate)", fontsize=16)
plt.grid(True)
plt.legend(fontsize=16)
plt.yticks(fontsize=16)
plt.xticks(fontsize=16)
plt.tight_layout()
plt.savefig("ROC_curve_eta_4p0_5p0_only_reduced_features_new.pdf")
#plt.show()

