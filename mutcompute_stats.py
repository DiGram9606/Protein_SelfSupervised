import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

# Import class ordering from your base model
from cnn import AA_LIST  # ['ALA','ARG',...,'VAL']


# =========================================================
# Section 1: Amino-acid mappings and class definitions
# =========================================================

# 3-letter to 1-letter AA code mapping
AA3_TO1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}

# Canonical 1-letter AA order used in CNN_protein_landscape stats_cnn.csv
AA1_ORDER = [
    "A", "R", "N", "D", "C",
    "Q", "E", "G", "H", "I",
    "L", "K", "M", "F", "P",
    "S", "T", "W", "Y", "V",
]

# Sanity check: AA_LIST order must match AA1_ORDER via AA3_TO1 mapping
AA1_FROM_AA_LIST = [AA3_TO1[aa3] for aa3 in AA_LIST]
assert AA1_FROM_AA_LIST == AA1_ORDER, (
    "AA_LIST order does not match AA1_ORDER; "
    "update AA1_ORDER or mapping accordingly."
)

# Amino-acid classes (mirroring CNN_protein_landscape, but with clear names)
AA_CLASSES = {
    "aliphatic": ["M", "L", "I", "V", "A"],
    "polar":     ["C", "S", "T", "N", "Q"],
    "positive":  ["R", "K"],
    "negative":  ["D", "E"],
    "aromatic":  ["H", "Y", "F", "W"],
    # In the original code, "unique" = ['P', 'G'], written out as q_proline
    "proline":   ["P", "G"],
}

CLASS_ORDER = ["aliphatic", "polar", "positive", "negative", "aromatic", "proline"]


# =========================================================
# Section 2: Utility functions (entropy, class frequencies)
# =========================================================

def shannon_entropy(probs):
    """
    Compute Shannon entropy:
        H = - sum_i p_i * log(p_i)
    with natural logs, skipping p_i = 0 to avoid log(0).
    """
    total = 0.0
    for p in probs:
        p = float(p)
        if p > 0.0:
            total += p * math.log(p)
    return -total


def effective_number(entropy):
    """
    n_eff = exp(H), where H is Shannon entropy.
    """
    return math.exp(entropy)


def compute_class_frequencies(freq_by_aa1):
    """
    Given a dict mapping 1-letter AAs -> probability,
    compute class-level frequencies using AA_CLASSES.
    
    Returns:
        class_freq_dict: {class_name: total_probability}
        class_freq_list: [freq_aliphatic, freq_polar, ..., freq_proline]
    """
    class_freq_dict = {name: 0.0 for name in CLASS_ORDER}
    
    for class_name, aa_list in AA_CLASSES.items():
        s = 0.0
        for aa in aa_list:
            s += freq_by_aa1.get(aa, 0.0)
        class_freq_dict[class_name] = s
    
    class_freq_list = [class_freq_dict[name] for name in CLASS_ORDER]
    return class_freq_dict, class_freq_list


def find_class_for_aa(aa1):
    """
    Given a 1-letter AA, return the class name it belongs to.
    """
    for class_name, aa_list in AA_CLASSES.items():
        if aa1 in aa_list:
            return class_name
    return None  # should not happen for standard AAs


# =========================================================
# Section 3: Main stats computation
# =========================================================

def main():
    # Paths (relative to this script / project root)
    VOXEL_DATA_FILE = Path("voxel_data.pkl")
    MODEL_FILE = Path("substitution_model.h5")

    STATS_OUT = Path("stats_cnn_ours.csv")
    MAXFREQ_OUT = Path("cnn_wt_max_freq_ours.csv")

    if not VOXEL_DATA_FILE.exists():
        raise FileNotFoundError(f"{VOXEL_DATA_FILE} not found. "
                                f"Run cnn.py once to create the dataset.")

    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"{MODEL_FILE} not found. "
                                f"Train or save the model via cnn.py first.")

    # Load dataset: data list, voxel tensor X, labels y, label_encoder
    print(f"Loading voxel data from {VOXEL_DATA_FILE}...")
    with open(VOXEL_DATA_FILE, "rb") as f:
        data, X, y, label_encoder = pickle.load(f)

    print(f"Loaded {len(data)} residues.")
    print("Loading trained model...")
    model = tf.keras.models.load_model(MODEL_FILE)

    stats_rows = []
    maxfreq_rows = []

    # Loop over all residues
    for idx, entry in enumerate(data):
        # Metadata
        gene = entry["pdb"]          # e.g. "1", "2", or "1abc"
        chain_id = entry["chain"]
        position = int(entry["position"])   # residue index as in PDB

        wt_aa3 = entry["wtAA"]       # 3-letter, e.g. "ALA"
        wt_aa1 = AA3_TO1.get(wt_aa3)
        if wt_aa1 is None:
            # Skip any non-standard residues just in case
            continue

        # Extract voxel and predict probabilities
        voxel = X[idx]                        # shape (16,16,16,4)
        voxel_batch = voxel[np.newaxis, ...]  # shape (1,16,16,16,4)

        probs = model.predict(voxel_batch, verbose=0)[0]
        probs = np.asarray(probs, dtype=float)
        if probs.shape[0] != len(AA_LIST):
            raise ValueError(f"Expected {len(AA_LIST)} outputs, "
                             f"got shape {probs.shape} at index {idx}")

        # Build mapping 1-letter AA -> probability
        freq_by_aa1 = {}
        for i, aa3 in enumerate(AA_LIST):
            aa1 = AA3_TO1[aa3]
            freq_by_aa1[aa1] = float(probs[i])

        # Probability list in canonical AA1_ORDER
        q_list = [freq_by_aa1[aa] for aa in AA1_ORDER]

        # Entropy and effective diversity for full 20-way distribution
        entropy = shannon_entropy(q_list)
        n_eff = effective_number(entropy)

        # Class-level frequencies, entropy, and n_eff
        class_freq_dict, class_freq_list = compute_class_frequencies(freq_by_aa1)
        class_entropy = shannon_entropy(class_freq_list)
        class_n_eff = effective_number(class_entropy)

        # Predicted best amino acid (argmax over probs)
        pred_idx = int(np.argmax(probs))
        pred_aa3 = AA_LIST[pred_idx]
        pred_aa1 = AA3_TO1[pred_aa3]
        pred_prob = float(probs[pred_idx])

        # CNN probability assigned to wild-type amino acid
        wt_prob = freq_by_aa1[wt_aa1]

        # Dominant class for predicted AA
        pred_class = find_class_for_aa(pred_aa1)
        pred_class_freq = class_freq_dict[pred_class] if pred_class is not None else 0.0

        # Class for wild-type AA
        wt_class = find_class_for_aa(wt_aa1)
        wt_class_freq = class_freq_dict[wt_class] if wt_class is not None else 0.0

        # ----------------------------
        # Row for stats_cnn_ours.csv
        # ----------------------------

        stats_row = {
            "position": position,
            "gene": gene,
            "wt_aa": wt_aa1,
        }

        # Add q_A, q_R, ..., q_V in the canonical order
        for aa, q in zip(AA1_ORDER, q_list):
            stats_row[f"q_{aa}"] = q

        stats_row["entropy"] = entropy
        stats_row["n_eff"] = n_eff

        # Class-level frequencies in the order:
        # q_aliphatic, q_polar, q_positive, q_negative, q_aromatic, q_proline
        stats_row["q_aliphatic"] = class_freq_dict["aliphatic"]
        stats_row["q_polar"] = class_freq_dict["polar"]
        stats_row["q_positive"] = class_freq_dict["positive"]
        stats_row["q_negative"] = class_freq_dict["negative"]
        stats_row["q_aromatic"] = class_freq_dict["aromatic"]
        stats_row["q_proline"] = class_freq_dict["proline"]

        stats_row["entropy_class"] = class_entropy
        stats_row["n_eff_class"] = class_n_eff

        stats_rows.append(stats_row)

        # -----------------------------------
        # Rows for cnn_wt_max_freq_ours.csv
        # -----------------------------------

        # Row: predicted best AA
        maxfreq_rows.append({
            "gene": gene,
            "group": "predicted",
            "position": position,
            "aa": pred_aa1,
            "freq": pred_prob,
            "aa_class": pred_class,
            "class_freq": pred_class_freq,
        })

        # Row: wild-type AA
        maxfreq_rows.append({
            "gene": gene,
            "group": "wt",
            "position": position,
            "aa": wt_aa1,
            "freq": wt_prob,
            "aa_class": wt_class,
            "class_freq": wt_class_freq,
        })

    # Convert to DataFrames and save
    print(f"Writing {len(stats_rows)} rows to {STATS_OUT}...")
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(STATS_OUT, index=False)

    print(f"Writing {len(maxfreq_rows)} rows to {MAXFREQ_OUT}...")
    maxfreq_df = pd.DataFrame(maxfreq_rows)
    maxfreq_df.to_csv(MAXFREQ_OUT, index=False)

    print("Done. Generated:")
    print(f"  - {STATS_OUT}")
    print(f"  - {MAXFREQ_OUT}")


if __name__ == "__main__":
    main()
