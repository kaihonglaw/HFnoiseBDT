import pickle
import numpy as np
from sklearn.metrics import roc_curve
import xgboost as xgb
from scipy.special import expit
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss

# -----------------------------
# User settings
# -----------------------------
MODEL_PATH = "/vols/cms/khl216/hinvisible_HF_noise_jet_classifier/HFnoiseBDT/outputs/280426/HFnoise_Run3_2023_reduced_features_new/best_model.json"
SPLIT_PATH = "/vols/cms/khl216/hinvisible_HF_noise_jet_classifier/HFnoiseBDT/outputs/280426/HFnoise_Run3_2023_reduced_features_new/train_val_test_split.pkl"
TARGET_FPR = 0.2404   # desired false positive rate
#TARGET_FPR = 0.2
# Different target FPRs for each eta region
TARGET_FPR_DICT = {
    (3.0, 3.25): 0.1955,
    (3.25, 4.0): 0.2703,
    (4.0, 5.0): 0.2640,
}

# -----------------------------
# Temperature scaling utilities
# -----------------------------
def find_optimal_temperature(logits, y_true, sample_weight=None):
    """Fit temperature T* by minimising weighted log-loss."""
    def objective(T):
        probs = expit(logits / T)
        probs = np.vstack([1 - probs, probs]).T
        return log_loss(y_true, probs, sample_weight=sample_weight, labels=[0, 1])

    res = minimize_scalar(objective, bounds=(1e-2, 10), method="bounded")
    return float(res.x)

# -----------------------------
# Load model (XGBoost Booster)
# -----------------------------
model = xgb.Booster()
model.load_model(MODEL_PATH)

# Extract the exact feature list used during training
model_features = model.feature_names

# -----------------------------
# Load train/val/test split
# -----------------------------
with open(SPLIT_PATH, "rb") as f:
    data = pickle.load(f)

X_test = data["X_test"]
y_test = np.asarray(data["y_test"])
w_test = np.asarray(data["w_test"])

# Drop columns not used during training
cols_to_drop = ["calc_weight", "label"]
X_test_model = X_test.drop(columns=[c for c in cols_to_drop if c in X_test.columns])

# IMPORTANT: reorder columns to match model training order
X_test_model = X_test_model[model_features]

# Predict
dtest = xgb.DMatrix(X_test_model)
logits = model.predict(dtest, output_margin=True)

# Convert logits → probabilities
probs_uncal = expit(logits)
scores_uncal = probs_uncal

'''
# -----------------------------
# Fit temperature scaling
# -----------------------------
T_opt = find_optimal_temperature(logits, y_test, sample_weight=w_test)
print(f"Optimal temperature T* = {T_opt:.6f}")

# -----------------------------
# Calibrated probabilities
# -----------------------------
probs_cal = expit(logits / T_opt)
scores_cal = probs_cal
'''
# -----------------------------
# ROC curves
# -----------------------------
fpr_uncal, tpr_uncal, thr_uncal = roc_curve(y_test, scores_uncal, sample_weight=w_test)
#fpr_cal,   tpr_cal,   thr_cal   = roc_curve(y_test, scores_cal,   sample_weight=w_test)

# -----------------------------
# Find thresholds closest to target FPR
# -----------------------------
idx_uncal = np.argmin(np.abs(fpr_uncal - TARGET_FPR))
#idx_cal   = np.argmin(np.abs(fpr_cal   - TARGET_FPR))

best_thr_uncal = thr_uncal[idx_uncal]
#best_thr_cal   = thr_cal[idx_cal]

print("====================================")
print(" UNCAlibrated threshold")
print("------------------------------------")
print(f" Target FPR:        {TARGET_FPR:.4f}")
print(f" Achieved FPR:      {fpr_uncal[idx_uncal]:.4f}")
print(f" TPR at threshold:  {tpr_uncal[idx_uncal]:.4f}")
print(f" Threshold:         {best_thr_uncal:.6f}")

'''
print("====================================")
print(" CALIBRATED threshold (after TS)")
print("------------------------------------")
print(f" Target FPR:        {TARGET_FPR:.4f}")
print(f" Achieved FPR:      {fpr_cal[idx_cal]:.4f}")
print(f" TPR at threshold:  {tpr_cal[idx_cal]:.4f}")
print(f" Threshold:         {best_thr_cal:.6f}")
print("====================================")
'''

def find_threshold_in_eta_slice(eta_min, eta_max, eta, scores, y, w, target_fpr):
    mask = (eta >= eta_min) & (eta < eta_max)

    scores_slice = scores[mask]
    y_slice = y[mask]
    w_slice = w[mask]

    fpr, tpr, thr = roc_curve(y_slice, scores_slice, sample_weight=w_slice)
    idx = np.argmin(np.abs(fpr - target_fpr))

    return {
        "eta_range": (eta_min, eta_max),
        "threshold": thr[idx],
        "achieved_fpr": fpr[idx],
        "achieved_tpr": tpr[idx],
        "n_jets": np.sum(mask),
        "n_noisy": np.sum(mask & (y == 1)),
        "n_phys": np.sum(mask & (y == 0)),
    }

eta = X_test["cleaned_HF_Jet_abs_eta"].values

regions = [
    (3.0, 3.25),
    (3.25, 4.0),
    (4.0, 5.0),
]

print("\n====================================")
print(" THRESHOLDS PER ETA REGION (custom FPR targets)")
print("====================================")

for (lo, hi) in regions:
    target_fpr = TARGET_FPR_DICT[(lo, hi)]

    res = find_threshold_in_eta_slice(
        lo, hi,
        eta,
        scores_uncal,
        y_test,
        w_test,
        target_fpr
    )

    print(f"\n|eta| in [{lo}, {hi}):")
    print(f"  Jets in region:     {res['n_jets']}")
    print(f"    Noisy jets:       {res['n_noisy']}")
    print(f"    Physics jets:     {res['n_phys']}")
    print(f"  Target FPR:         {target_fpr:.4f}")
    print(f"  Achieved FPR:       {res['achieved_fpr']:.4f}")
    print(f"  TPR:                {res['achieved_tpr']:.4f}")
    print(f"  Threshold:          {res['threshold']:.6f}")


