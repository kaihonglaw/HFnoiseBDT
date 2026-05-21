import argparse
import gc
import logging
import numpy as np
import pandas as pd
from pathlib import Path
import pyarrow.parquet as pq
import yaml

# Set up argument parser
parser = argparse.ArgumentParser(description="Process files with tau selection.")
parser.add_argument("--eras", required=True, type=str, help="Comma-separated list of eras (e.g. Run3_2022,Run3_2023).")
parser.add_argument("--process", required=False, default="HF_noise", choices=["all", "HF_noise", "QCD", "Wjets", "WjetsMC", "ttbarMC"], help="Select the FF process to run (default: all).")
parser.add_argument("--region", required=False, default="all", choices=["all", "determination", "validation"], help="Select the FF region to run (default: all).")

args = parser.parse_args()

eras = [e.strip() for e in args.eras.split(",") if e.strip()]
ff_process = args.process
regions = ["determination", "validation"] if args.region == "all" else [args.region]


# ----------------------- Logging ----------------------
class ColoredFormatter(logging.Formatter):
    """Custom formatter to add colors to log levels."""

    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'CRITICAL': '\033[35m',  # Magenta
    }
    RESET = '\033[0m'  # Reset to default color

    def format(self, record):
        # Get the color for this log level
        color = self.COLORS.get(record.levelname, self.RESET)

        # Format the message
        formatted = super().format(record)

        # Add color to the entire message
        return f"{color}{formatted}{self.RESET}"


# Set up colored logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Remove any existing handlers
for handler in logger.handlers[:]:
    logger.removeHandler(handler)

# Create console handler with colored formatter
console_handler = logging.StreamHandler()
colored_formatter = ColoredFormatter(
    "%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
console_handler.setFormatter(colored_formatter)
logger.addHandler(console_handler)


# -------------------- Helpers -------------------------


def calculate_delta_phi(phi1, phi2):
    """
    Calculate the difference in azimuthal angles while handling angle wrapping.

    Parameters:
        phi1 (array-like): Azimuthal angles of the first object.
        phi2 (array-like): Azimuthal angles of the second object.

    Returns:
        array: Array of calculated delta_phi values.
    """

    delta_phi = phi1 - phi2
    delta_phi = (delta_phi + np.pi) % (2 * np.pi) - np.pi
    return delta_phi


def iterate_in_chunks(path, columns=None):
    """Iterate over a Parquet file in chunks."""
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=1000, columns=columns):
        yield batch.to_pandas()

'''
def select(df, condition, format_dict):
    """Apply a query condition to a DataFrame with formatted strings."""
    formatted_condition = condition.format(**format_dict)
    print("COLUMNS:", df.columns.tolist())
    print("QUERY:", formatted_condition)
    result = df.query(formatted_condition)
    print("RESULT TYPE:", type(result))
    return result.copy()
'''

def select(df, condition, format_dict):
    formatted_condition = condition.format(**format_dict)
    #print("COLUMNS:", df.columns.tolist())
    #print("QUERY:", formatted_condition)

    # SAFE HANDLING of constant false conditions
    if formatted_condition.replace(" ", "") in ["0==1", "False"]:
        return df.iloc[0:0].copy()

    mask = df.eval(formatted_condition)
    return df[mask].copy()

def feature_engineering(df, name, process):
    """Add derived columns to the DataFrame based on existing columns and remove negative values."""
    if {"seeding_jpt_1", "pt_1"}.issubset(df.columns):
        df.loc[:, "jpt_pt_1"] = df["seeding_jpt_1"] / df["pt_1"]
    if {"seeding_jpt_2", "pt_2"}.issubset(df.columns):
        df.loc[:, "jpt_pt_2"] = df["seeding_jpt_2"] / df["pt_2"]

    # QCD-style MET vars
    if process == "QCD":
        if {"met_pt", "pt_1", "met_dphi_1"}.issubset(df.columns):
            df.loc[:, "met_var_qcd_1"] = (df["met_pt"] / df["pt_1"]) * np.cos(df["met_dphi_1"])
        if {"met_pt", "pt_2", "met_dphi_2"}.issubset(df.columns):
            df.loc[:, "met_var_qcd_2"] = (df["met_pt"] / df["pt_2"]) * np.cos(df["met_dphi_2"])

    # W+jets-style MET var
    elif process in {"Wjets", "WjetsMC"}:
        if {"met_pt", "pt_1", "pt_2", "met_dphi_1"}.issubset(df.columns):
            # Calculate the vector sum of MET + lepton
            met_plus_lep_px = df["met_pt"] * np.cos(df["met_phi"]) + df["pt_1"] * np.cos(df["phi_1"])
            met_plus_lep_py = df["met_pt"] * np.sin(df["met_phi"]) + df["pt_1"] * np.sin(df["phi_1"])
            met_plus_lep_pt = np.sqrt(met_plus_lep_px**2 + met_plus_lep_py**2)
            met_plus_lep_phi = np.arctan2(met_plus_lep_py, met_plus_lep_px)

            # Calculate angle between (MET+lepton) vector and tau
            dphi_met_lep_tau = calculate_delta_phi(met_plus_lep_phi, df["phi_2"])

            # Calculate the W+jets-style MET variable
            df.loc[:, "met_var_w"] = (met_plus_lep_pt / df["pt_2"]) * np.cos(dphi_met_lep_tau)
    # Remove events with negative values in derived columns
    negative_cols = []
    if "jpt_pt_1" in df.columns:
        negative_cols.append("jpt_pt_1")
    if "jpt_pt_2" in df.columns:
        negative_cols.append("jpt_pt_2")
    if "met_var_qcd_1" in df.columns:
        negative_cols.append("met_var_qcd_1")
    if "met_var_qcd_2" in df.columns:
        negative_cols.append("met_var_qcd_2")
    if "met_var_w" in df.columns:
        negative_cols.append("met_var_w")
    if negative_cols:
        for col in negative_cols:
            df = df[df[col] >= 0]
            logging.info(f"Removed events with negative values in '{col}'. Removed {len(df[df[col] < 0])} events.")
    return df


def process_selection(data_path, mc_path, output_dir, baseline, selections):
    """Process Data and MC Parquet files with tau-specific selections."""
    fmt = {
        "baseline": baseline
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

     # Data selections
    data_iso_parts = []
    data_aiso_parts = []
    if data_path is not None:
        for data_df in iterate_in_chunks(data_path):
            if data_df.empty:
                continue
            data_iso_parts.append(select(data_df, selections["data_iso"]["condition"], fmt))
            data_aiso_parts.append(select(data_df, selections["data_aiso"]["condition"], fmt))

    iso_data_df = pd.concat(data_iso_parts, ignore_index=True) if data_iso_parts else pd.DataFrame()
    aiso_data_df = pd.concat(data_aiso_parts, ignore_index=True) if data_aiso_parts else pd.DataFrame()

    # MC selections
    mc_iso_parts = []
    mc_aiso_parts = []
    mc_iso_neg_parts = []
    mc_aiso_neg_parts = []
    for mc_df in iterate_in_chunks(mc_path):
        if mc_df.empty:
            continue
        mc_iso_parts.append(select(mc_df, selections["mc_iso"]["condition"], fmt)) 
        mc_aiso_parts.append(select(mc_df, selections["mc_aiso"]["condition"], fmt))
        mc_iso_neg_parts.append(select(mc_df, selections["mc_iso_neg"]["condition"], fmt))
        mc_aiso_neg_parts.append(select(mc_df, selections["mc_aiso_neg"]["condition"], fmt))
    iso_mc_df = pd.concat(mc_iso_parts, ignore_index=True) if mc_iso_parts else pd.DataFrame()
    aiso_mc_df = pd.concat(mc_aiso_parts, ignore_index=True) if mc_aiso_parts else pd.DataFrame()
    iso_mc_neg_df = pd.concat(mc_iso_neg_parts, ignore_index=True) if mc_iso_neg_parts else pd.DataFrame()
    aiso_mc_neg_df = pd.concat(mc_aiso_neg_parts, ignore_index=True) if mc_aiso_neg_parts else pd.DataFrame()

    logging.info(f" Events before migration: "
                 f"data_iso={len(iso_data_df)}  data_aiso={len(aiso_data_df)}  "
                 f"mc_iso={len(iso_mc_df)}  mc_aiso={len(aiso_mc_df)}  "
                 f"mc_iso_neg={len(iso_mc_neg_df)}  mc_aiso_neg={len(aiso_mc_neg_df)}"
                 )

    # Negative MC event migration to data-like categories
    if not iso_mc_neg_df.empty:
        iso_mc_neg_df.loc[:, "calc_weight"] = np.abs(iso_mc_neg_df["calc_weight"])
        iso_data_df = pd.concat([iso_data_df, iso_mc_neg_df], ignore_index=True)
    if not aiso_mc_neg_df.empty:
        aiso_mc_neg_df.loc[:, "calc_weight"] = np.abs(aiso_mc_neg_df["calc_weight"])
        aiso_data_df = pd.concat([aiso_data_df, aiso_mc_neg_df], ignore_index=True)

    # Add derived features
    '''
    for name, df in [
        ("iso_data", iso_data_df),
        ("aiso_data", aiso_data_df),
        ("iso_mc", iso_mc_df),
        ("aiso_mc", aiso_mc_df)
    ]:
        if not df.empty:
            feature_engineering(df, name, ff_process)
    '''

    # Write output files
    if not iso_data_df.empty:
        iso_data_df.to_parquet(output_dir / f"data_iso.parquet")
    if not aiso_data_df.empty:
        aiso_data_df.to_parquet(output_dir / f"data_aiso.parquet")
    if not iso_mc_df.empty:
        iso_mc_df.to_parquet(output_dir / f"mc_iso.parquet")
    if not aiso_mc_df.empty:
        aiso_mc_df.to_parquet(output_dir / f"mc_aiso.parquet")

    stats = {
        "n_data_iso": len(iso_data_df),
        "n_data_aiso": len(aiso_data_df),
        "n_mc_iso": len(iso_mc_df),
        "n_mc_aiso": len(aiso_mc_df),
    }

    # Free references (memory-saving)
    del iso_data_df, aiso_data_df, iso_mc_df, aiso_mc_df, iso_mc_neg_df, aiso_mc_neg_df
    gc.collect()

    return stats


# -------------------- Main ----------------------------
for era in eras:
    for region in regions:
        logging.info(f"==== Processing era: {era} | region: {region} ====")
        cfg_path = Path(f"configs/HF_noise.yaml")
        if not cfg_path.exists():
            logging.error(f"Missing config file: {cfg_path}")
            continue
        with cfg_path.open("r") as f:
            try:
                config = yaml.safe_load(f)
                logging.info(f"Loaded config: {cfg_path}")
            except Exception as e:
                logging.error(f"YAML load failed {cfg_path}: {e}")
                continue
        input_folder = config["input_folder"].format(era=era)
        input_files = config["input_files"]
        output_dir = Path(config["output_dir"].format(era=era, region=region))
        output_dir.mkdir(parents=True, exist_ok=True)

        # Data input file (skip for WjetsMC and ttbarMC)
        data_input_file = None
        if ff_process not in ["WjetsMC", "ttbarMC"]:
            data_input_file = Path(input_folder) / input_files["data"].format(era=era)
            logging.info(f"Loading data file: {data_input_file}")

        # MC input file
        mc_input_file = Path(input_folder) / input_files["mc"].format(era=era)

        logging.info(f"Data input file: {data_input_file}")
        logging.info(f"MC input file: {mc_input_file}")
        logging.info(f"Output directory: {output_dir}")

        baseline = config["categories"][f"{region}"]["baseline"]
        print("baseline = ", baseline)
        stats = process_selection(
            data_input_file,
            mc_input_file,
            output_dir,
            baseline,
            config["selections"]
        )
        logging.info(f"Events after migration: "
                        f"data_iso={stats['n_data_iso']}  data_aiso={stats['n_data_aiso']}  "
                        f"mc_iso={stats['n_mc_iso']}  mc_aiso={stats['n_mc_aiso']}"
                        )
