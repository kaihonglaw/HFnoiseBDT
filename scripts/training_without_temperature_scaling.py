from datetime import datetime
import os
import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import joblib
import optuna
import pickle
from scipy.special import softmax, expit
import json
import logging
import uproot
from types import SimpleNamespace
import mplhep as hep
hep.style.use("CMS")

CMS_LABEL = dict(
    data=True,
    label="Work in progress",
    com=13.6,
    loc=0
)

# ----------------------- Argument parser ----------------------
parser = argparse.ArgumentParser(description='Train a BDT model for jet->tau FFs processes')
parser.add_argument('--config', type=str, required=True)
parser.add_argument("--process", default="QCD", choices=["QCD", "Wjets", "WjetsMC", "ttbarMC"])
parser.add_argument('--global_variables', type=str, choices=['True', 'False'], default='True')
parser.add_argument('--binary', action='store_true')
parser.add_argument('--file_format', type=str, choices=['parquet', 'root'], default='parquet')
parser.add_argument('--tree_name', type=str, default='ntuple')
args = parser.parse_args()

ff_process = args.process
global_setting = args.global_variables
global_prefix = "_withGlobal" if global_setting == 'True' else "_noGlobal"

# ----------------------- Logging ----------------------
class ColoredFormatter(logging.Formatter):
    COLORS = {
        'DEBUG': '\033[36m',
        'INFO': '\033[32m',
        'WARNING': '\033[33m',
        'ERROR': '\033[31m',
        'CRITICAL': '\033[35m',
    }
    RESET = '\033[0m'

    def format(self, record):
        color = self.COLORS.get(record.levelname, self.RESET)
        formatted = super().format(record)
        return f"{color}{formatted}{self.RESET}"

logger = logging.getLogger()
logger.setLevel(logging.INFO)
for h in logger.handlers[:]:
    logger.removeHandler(h)
console_handler = logging.StreamHandler()
console_handler.setFormatter(ColoredFormatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
logger.addHandler(console_handler)

# -------------------- Data loader -------------------------
def load_data(file_paths, jet_base_vars, max_jets=3, file_format='parquet', tree_name='ntuple'):
    if not file_paths:
        return pd.DataFrame()

    era_to_label = {era: i for i, era in enumerate(file_paths.keys())}
    dfs = []

    jet_cols = [f"{v}_{j}" for v in jet_base_vars for j in range(1, max_jets + 1)]
    base_cols = ["calc_weight"]
    branches = jet_cols + base_cols

    for era, file_path in file_paths.items():
        if file_format == 'parquet':
            df_evt = pd.read_parquet(file_path, columns=branches)
        else:
            with uproot.open(file_path) as f:
                df_evt = f[tree_name].arrays(branches, library='pd')

        df_evt["era_label"] = era_to_label[era]

        jet_frames = []
        for j in range(1, max_jets + 1):
            df_j = df_evt[[f"{v}_{j}" for v in jet_base_vars]].copy()
            df_j.columns = jet_base_vars
            df_j["calc_weight"] = df_evt["calc_weight"]
            df_j["era_label"] = df_evt["era_label"]
            jet_frames.append(df_j)

        df_jets = pd.concat(jet_frames, ignore_index=True)
        mask_valid = ~(df_jets[jet_base_vars].eq(-9999).all(axis=1))
        df_jets = df_jets[mask_valid]
        dfs.append(df_jets)

    return pd.concat(dfs, ignore_index=True)

def file_maps(era_config):
    """Build era->path maps. For WjetsMC/ttbarMC (no data) return data maps as None."""

    #include_data = True
    include_data = False
    data_iso_map = {} if include_data else None
    data_aiso_map = {} if include_data else None
    mc_iso_map, mc_aiso_map = {}, {}

    for era, paths in era_config.items():
        mc_iso_map[era] = paths['mc_iso_file']
        mc_aiso_map[era] = paths['mc_aiso_file']
        if include_data:
            data_iso_map[era] = paths['data_iso_file']
            data_aiso_map[era] = paths['data_aiso_file']
        else:
            logging.warning(f"Data files not used")
    return data_iso_map, data_aiso_map, mc_iso_map, mc_aiso_map

def objective(trial):
    """Objective function for Optuna hyperparameter optimisation."""
    params = build_xgb_params(
        trial,
        hyperparameters_cfg,
        binary=args.binary,
        device="cpu",
        seed=42
    )

    # Use TRAIN + VALIDATION only
    dtrain = xgb.DMatrix(X_train, label=y_train, weight=w_train)
    dval   = xgb.DMatrix(X_val,   label=y_val,   weight=w_val)

    evals_result = {}
    bst = xgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=50,
        evals_result=evals_result,
        verbose_eval=False
    )

    # Predict on VALIDATION set (NOT test!)
    logits = bst.predict(dval, output_margin=True)

    if args.binary:
        probs = expit(logits)
        probs = np.vstack([1 - probs, probs]).T
        labels = [0, 1]
    else:
        probs = softmax(logits, axis=1)
        labels = [0, 1, 2, 3]

    # Compute validation loss
    base_loss = log_loss(y_val, probs, sample_weight=w_val, labels=labels)

    # Custom penalty (multiclass only)
    if not args.binary:
        margin = 0.0
        lam = trial.suggest_float("pairwise_lambda", 0.5, 5.0, log=True)

        v1 = probs[:, 2] - probs[:, 0] + margin
        v2 = probs[:, 3] - probs[:, 1] + margin

        w = np.asarray(w_val, dtype=float)
        penalty = np.sum(w * (np.maximum(0.0, v1)**2 + np.maximum(0.0, v2)**2)) / np.sum(w)

        loss = base_loss + lam * penalty
    else:
        loss = base_loss

    return loss

def build_xgb_params(trial, hyperparams, binary, device, seed):
    """Construct XGBoost parameters from hyperparameter search space."""
    hp = dict(hyperparams)
    hp["reg_alpha"] = tuple(float(v) for v in hp["reg_alpha"])
    hp["reg_lambda"] = tuple(float(v) for v in hp["reg_lambda"])
    params = {
        "seed": seed,
        "max_depth": trial.suggest_int("max_depth", *hp["max_depth"]),
        "learning_rate": trial.suggest_float("learning_rate", *hp["learning_rate"], log=True),
        "subsample": trial.suggest_float("subsample", *hp["subsample"]),
        "colsample_bytree": trial.suggest_float("colsample_bytree", *hp["colsample_bytree"]),
        "min_child_weight": trial.suggest_int("min_child_weight", *hp["min_child_weight"]),
        "reg_alpha": trial.suggest_float("reg_alpha", *hp["reg_alpha"], log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", *hp["reg_lambda"], log=True),
        "gamma": trial.suggest_float("gamma", *hp.get("gamma", [0.0, 0.0]), log=True) if "gamma" in hp else 0.0,
        "max_delta_step": 1.0,
        "objective": "binary:logistic" if binary else "multi:softprob",
        "eval_metric": "logloss" if binary else "mlogloss",
        "tree_method": "hist",
        "device": device,
        "nthread": 2,
    }
    if not binary:
        params["num_class"] = 4
    return params

def enrich_params(raw_params, *, binary: bool, device: str = "cpu", seed: int = 42):
    """Add fixed XGB fields to raw Optuna params and ensure plain Python types."""
    p = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in dict(raw_params).items()}
    p["objective"]   = "binary:logistic" if binary else "multi:softprob"
    p["eval_metric"] = "logloss" if binary else "mlogloss"
    if not binary:
        p["num_class"] = 4
    p["tree_method"] = "hist"
    p["device"]      = device
    p["seed"]        = seed
    return p

# -------------------- Calibration-free ECE -------------------------
def expected_calibration_error(y_true, probs, sample_weight=None, n_bins=15):
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    if sample_weight is None:
        sample_weight = np.ones_like(y_true, float)
    else:
        sample_weight = np.asarray(sample_weight, float)

    confid = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true).astype(float)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total_w = sample_weight.sum()

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b+1]
        mask = (confid >= lo) & (confid < hi if b < n_bins - 1 else confid <= hi)
        w_bin = sample_weight[mask].sum()
        if w_bin == 0:
            continue
        acc_bin = np.average(correct[mask], weights=sample_weight[mask])
        conf_bin = np.average(confid[mask], weights=sample_weight[mask])
        ece += (w_bin / total_w) * abs(acc_bin - conf_bin)

    return float(ece)

# -------------------- Reliability plot -------------------------
def plot_reliability(y_true, probs, sample_weight=None, n_bins=15, title="Reliability", outpath=None):
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    if sample_weight is None:
        sample_weight = np.ones_like(y_true, float)
    else:
        sample_weight = np.asarray(sample_weight, float)

    confid = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true).astype(float)

    order = np.argsort(confid)
    c_sorted = confid[order]
    w_sorted = sample_weight[order]
    cw = np.cumsum(w_sorted) / w_sorted.sum()
    targets = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.interp(targets, cw, c_sorted)
    bin_edges[0], bin_edges[-1] = 0.0, 1.0
    bin_edges = np.unique(bin_edges)

    conf_vals, acc_vals, err_low, err_high = [], [], [], []

    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i+1]
        mask = (confid >= lo) & (confid < hi if i < len(bin_edges) - 2 else confid <= hi)
        if not np.any(mask):
            continue

        w_bin = sample_weight[mask]
        conf_vals.append(np.average(confid[mask], weights=w_bin))
        p_hat = np.average(correct[mask], weights=w_bin)
        acc_vals.append(p_hat)
        se = np.sqrt(max(p_hat * (1 - p_hat) / w_bin.sum(), 0.0))
        err_low.append(p_hat - se)
        err_high.append(p_hat + se)

    fig = plt.figure(figsize=(18, 15))
    ax1 = fig.add_axes([0.12, 0.42, 0.82, 0.52])
    ax1.plot([0, 1], [0, 1], "--", alpha=0.6)
    if conf_vals:
        yerr = np.vstack([np.array(acc_vals) - np.array(err_low),
                          np.array(err_high) - np.array(acc_vals)])
        ax1.errorbar(conf_vals, acc_vals, yerr=yerr, fmt="o", capsize=3)
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)
    ax1.set_xlabel("Confidence"); ax1.set_ylabel("Accuracy")
    ax1.set_title(title)
    hep.cms.label(**CMS_LABEL, ax=ax1)

    ax2 = fig.add_axes([0.12, 0.10, 0.82, 0.24], sharex=ax1)
    ax2.hist(confid, bins=np.linspace(0, 1, 21), weights=sample_weight, edgecolor="black")
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Confidence"); ax2.set_ylabel("Weight")

    if outpath:
        plt.savefig(outpath, bbox_inches="tight")
    plt.close(fig)

# -------------------- ROC & feature importance -------------------------
def plot_loss_curves(eval_results, out, binary):
    metric = "logloss" if binary else "mlogloss"
    plt.figure(figsize=(10, 8))
    plt.plot(eval_results["train"][metric], label="Training")
    plt.plot(eval_results["val"][metric], label="Validation")
    plt.xlabel("Boosting Round")
    plt.ylabel("Log-loss")
    plt.legend(); plt.grid()
    hep.cms.label(**CMS_LABEL)
    plt.savefig(out / "loss_curve.pdf")
    plt.close()
    logging.info(f"Loss curves saved to {out / 'loss_curve.pdf'}")

def plot_roc(y_true, probs, out, binary):
    if binary:
        fpr, tpr, _ = roc_curve(y_true, probs[:, 1])
        auc = roc_auc_score(y_true, probs[:, 1])
        plt.figure(figsize=(12, 8))
        plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        plt.legend(); plt.grid()
        hep.cms.label(**CMS_LABEL)
        plt.savefig(out / "roc_binary.pdf")
        plt.close()
        with open(out / "auc_scores.txt", "w") as f:
            f.write(f"Binary AUC: {auc:.4f}\n")
        logging.info(f"Binary ROC curve saved to {out / 'roc_binary.pdf'}")
    else:
        class_names = ["Data ISO", "Data AISO", "MC ISO", "MC AISO"]
        plt.figure(figsize=(12, 8))
        for k in range(probs.shape[1]):
            y_bin = (y_true == k).astype(int)
            fpr, tpr, _ = roc_curve(y_bin, probs[:, k])
            auc = roc_auc_score(y_bin, probs[:, k])
            plt.plot(fpr, tpr, label=f"{class_names[k]} AUC = {auc:.4f}")
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        plt.legend(); plt.grid()
        hep.cms.label(**CMS_LABEL)
        plt.savefig(out / "roc_multiclass.pdf")
        plt.close()
        with open(out / "auc_scores.txt", "w") as f:
            for k, v in aucs.items():
                f.write(f"{k}: {v:.4f}\n")
        logging.info(f"Multiclass ROC curves saved to {out / 'roc_multiclass.pdf'}")


def save_feature_importance(bst, out, top_n=20, normalize=True):
    for kind in ["weight", "gain", "cover"]:
        scores = pd.Series(bst.get_score(importance_type=kind), dtype=float)
        if scores.empty:
            continue
        scores = scores.sort_values(ascending=False).head(top_n)
        if normalize:
            scores = 100 * scores / scores.sum()
            xlabel = "Relative importance [%]"
            fmt = lambda x: f"{x:.1f}%"
        else:
            xlabel = {"weight": "F score (splits)",
                      "gain": "Average gain",
                      "cover": "Average cover"}[kind]
            fmt = lambda x: f"{x:.1f}"

        labels = [s.replace("_", " ") for s in scores.index]
        fig, ax = plt.subplots(figsize=(30, max(4, 0.35 * len(scores))))
        bars = ax.barh(range(len(scores)), scores.values)
        ax.set_yticks(range(len(scores))); ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_title(f"Feature Importance ({kind})")
        hep.cms.label(ax=ax, **CMS_LABEL)
        ax.grid(axis="x", linestyle="--", alpha=0.5)

        # annotate bar values
        for i, (val, rect) in enumerate(zip(scores.values, bars)):
            ax.text(val * 1.01, rect.get_y() + rect.get_height()/2,
                    fmt(val), va="center", ha="left", fontsize=9)

        fig.tight_layout()
        fig.savefig(out / f"feature_importance_{kind}.pdf", bbox_inches="tight")
        plt.close(fig)
    
    # also dump raw dicts to JSON
    fi = {k: bst.get_score(importance_type=k) for k in ["weight", "gain", "cover"]}
    with open(out / "feature_importance.json", "w") as f:
        json.dump(fi, f, indent=2)
    logging.info(f"Feature importance data saved to {out / 'feature_importance.json'}")
# -------------------- Main ----------------------------
with open(args.config, "r") as f:
    config = yaml.safe_load(f)
    logging.info(f"Loaded configuration from {args.config}")

era_cfg = config['era']
output_dir = config['output_dir']
os.makedirs(output_dir, exist_ok=True)
training_cfg = config['training']
hyperparameters_cfg = config['hyperparameters']

combined_dfs = []
data_iso_map, data_aiso_map, mc_iso_map, mc_aiso_map = file_maps(era_cfg)

jet_base_vars = training_cfg["jet_variables"]
max_jets = 3

data_iso  = load_data(data_iso_map,  jet_base_vars, max_jets, args.file_format, args.tree_name) if data_iso_map else None
data_aiso = load_data(data_aiso_map, jet_base_vars, max_jets, args.file_format, args.tree_name) if data_aiso_map else None
mc_iso    = load_data(mc_iso_map,    jet_base_vars, max_jets, args.file_format, args.tree_name)
mc_aiso   = load_data(mc_aiso_map,   jet_base_vars, max_jets, args.file_format, args.tree_name)

if args.binary:
    mc_iso['label'] = 0; combined_dfs.append(mc_iso)
    mc_aiso['label'] = 1; combined_dfs.append(mc_aiso)
else:
    data_iso['label'] = 0; combined_dfs.append(data_iso)
    data_aiso['label'] = 1; combined_dfs.append(data_aiso)
    mc_iso['label'] = 2; combined_dfs.append(mc_iso)
    mc_aiso['label'] = 3; combined_dfs.append(mc_aiso)

combined_df = pd.concat(combined_dfs, ignore_index=True)

# Diagnostic info on combined dataframe
logging.info(f"Combined dataframe shape: {combined_df.shape}")
logging.info(f"Columns: {combined_df.columns.tolist()}")

# NaN counts per column
nan_counts = combined_df.isna().sum()
logging.info(f"NaN counts per column:\n{nan_counts}")

# Head of dataframe
logging.info(f"Head of dataframe:\n{combined_df.head()}")

# Label distribution
label_counts = combined_df['label'].value_counts(dropna=False)
logging.info(f"Label distribution:\n{label_counts}")

# Value counts for era_label
era_label_counts = combined_df['era_label'].value_counts(dropna=False)
logging.info(f"era_label value counts:\n{era_label_counts}")

# Clean weights
w = combined_df["calc_weight"]
combined_df = combined_df[np.isfinite(w)]
combined_df = combined_df[w > 0]

# Label distribution
label_counts = combined_df['label'].value_counts(dropna=False)
logging.info(f"Label distribution final:\n{label_counts}")

# Value counts for era_label
era_label_counts = combined_df['era_label'].value_counts(dropna=False)
logging.info(f"era_label value counts final:\n{era_label_counts}")

# Add |eta|
if "cleaned_HF_Jet_eta" in combined_df.columns:
    combined_df["cleaned_HF_Jet_abs_eta"] = np.abs(combined_df["cleaned_HF_Jet_eta"])
    combined_df.drop(columns=["cleaned_HF_Jet_eta"], inplace=True)
    logging.info("Added cleaned_HF_Jet_abs_eta and removed cleaned_HF_Jet_eta")

# Keep a full copy of the dataset (including pt and abs_eta)
X_full = combined_df.copy()

drop_cols = {"calc_weight", "label", "cleaned_HF_Jet_pt"}
X = combined_df[[c for c in combined_df.columns if c not in drop_cols]]
y = combined_df["label"].astype(int)
w = combined_df["calc_weight"]

# Split training features
X_train, X_temp, y_train, y_temp, w_train, w_temp = train_test_split(
    X, y, w, test_size=0.4, stratify=y, random_state=42
)

# Split full dataset using the same indices
X_full_train = X_full.loc[X_train.index]
X_full_temp  = X_full.loc[X_temp.index]

# Second split: validation vs test
X_val, X_test, y_val, y_test, w_val, w_test = train_test_split(
    X_temp, y_temp, w_temp, test_size=0.5, stratify=y_temp, random_state=42
)

X_full_val  = X_full_temp.loc[X_val.index]
X_full_test = X_full_temp.loc[X_test.index]

with open(f"{output_dir}/train_val_test_split.pkl", "wb") as f:
    pickle.dump({
        "X_train": X_full_train,
        "X_val": X_full_val,
        "X_test": X_full_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "w_train": w_train,
        "w_val": w_val,
        "w_test": w_test
    }, f)

logging.info(f"Training and testing splits saved to {output_dir}/train_val_test_split.pkl")

# -------------------- Hyperparameter optimisation -------------------------
best_hp_path = os.path.join(output_dir, "best_hyperparameters.json")
if os.path.exists(best_hp_path):
    logging.warning(f"Found existing {best_hp_path}; loading and skipping Optuna search.")
    with open(best_hp_path, "r") as f:
        cached = json.load(f)
    cached_params = cached.get("params", cached)
    best_params = enrich_params(cached_params, binary=args.binary, device="cpu", seed=42)
    study = SimpleNamespace(best_trial=SimpleNamespace(params=best_params))
else:
    study = optuna.create_study(direction="minimize")
    study.optimize(
        lambda trial: objective(trial),
        n_trials=hyperparameters_cfg.get("n_trials", 50),
        n_jobs=hyperparameters_cfg.get("n_jobs", 1),
    )
    best_params = enrich_params(study.best_trial.params, binary=args.binary, device="cpu", seed=42)
    with open(best_hp_path, "w") as f:
        json.dump({"params": best_params}, f, indent=2)
    logging.info(f"Best hyperparameters saved to {best_hp_path}")

logging.info(f"Best trial: {study.best_trial.params}")

# -------------------- Train final model -------------------------
eval_results = {}
dtrain = xgb.DMatrix(X_train, label=y_train, weight=w_train)
dval   = xgb.DMatrix(X_val,   label=y_val,   weight=w_val)

bst = xgb.train(
    best_params,
    dtrain,
    num_boost_round=hyperparameters_cfg["num_boost_round"],
    evals=[(dtrain, "train"), (dval, "val")],
    evals_result=eval_results,
    early_stopping_rounds=hyperparameters_cfg["early_stopping_rounds"],
    verbose_eval=True
)

bst.save_model(f"{output_dir}/best_model.json")
joblib.dump(bst, f"{output_dir}/best_model.pkl")

with open(f"{output_dir}/eval_results.json", "w") as f:
    json.dump(eval_results, f, indent=2)

# -------------------- Evaluate on TEST SET (NO TS) -------------------------
dtest = xgb.DMatrix(X_test, label=y_test, weight=w_test)
w_test = np.asarray(w_test)

logits = bst.predict(dtest, output_margin=True)

if args.binary:
    probs = expit(logits)
    probs = np.vstack([1 - probs, probs]).T
else:
    probs = softmax(logits, axis=1)

labels_list = [0, 1] if args.binary else [0, 1, 2, 3]
ll = log_loss(y_test, probs, sample_weight=w_test, labels=labels_list)
logging.info(f"Log loss: {ll:.6f}")

ece = expected_calibration_error(y_test, probs, sample_weight=w_test, n_bins=30)
logging.info(f"ECE: {ece:.6f}")

plot_reliability(
    y_test, probs, sample_weight=w_test, n_bins=30,
    title="Reliability",
    outpath=os.path.join(output_dir, "reliability.pdf")
)

plot_loss_curves(eval_results, out=Path(output_dir), binary=args.binary)
plot_roc(y_test, probs, out=Path(output_dir), binary=args.binary)
save_feature_importance(bst, out=Path(output_dir))

logging.info("Training and evaluation complete.")
