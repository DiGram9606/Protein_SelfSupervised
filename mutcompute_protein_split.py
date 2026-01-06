import os
import math
import gc
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models

# ================================
# Configuration
# ================================

UNSUPERVISED_PKL = "unsupervised_data.pkl"

MODEL_FILE = "mutcompute_cnn_protein_split.keras"

PREDICTIONS_CSV = "predictions_protein_split.csv"
STATS_CSV = "stats_cnn_protein_split.csv"
MAX_FREQ_CSV = "cnn_wt_max_freq_protein_split.csv"

# fraction of PDBs used for training
TRAIN_PROTEIN_FRACTION = 0.8

# total residues to use (train + val) to control memory
MAX_TOTAL_RESIDUES = 25000

BATCH_SIZE = 32
EPOCHS = 8
RANDOM_STATE = 42

# amino acid ordering (must match label indices)
AA1_ORDER = ['H', 'E', 'D', 'R', 'K',
             'S', 'T', 'N', 'Q', 'A',
             'V', 'L', 'I', 'M', 'F',
             'Y', 'W', 'P', 'G', 'C']

AA3_ORDER = ['HIS', 'GLU', 'ASP', 'ARG', 'LYS',
             'SER', 'THR', 'ASN', 'GLN', 'ALA',
             'VAL', 'LEU', 'ILE', 'MET', 'PHE',
             'TYR', 'TRP', 'PRO', 'GLY', 'CYS']

AA3_TO_AA1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
}

AA3_TO_INDEX = {aa3: i for i, aa3 in enumerate(AA3_ORDER)}
AA1_TO_INDEX = {aa1: i for i, aa1 in enumerate(AA1_ORDER)}

# class groupings similar to CNN_protein_landscape
UNIQUE_AA = {'P', 'G'}
ALIPHATIC_AA = {'M', 'L', 'I', 'V', 'A'}
SMALL_POLAR_AA = {'C', 'S', 'T', 'N', 'Q'}
NEGATIVE_AA = {'D', 'E'}
POSITIVE_AA = {'R', 'K'}
AROMATIC_AA = {'H', 'Y', 'F', 'W'}


def aa_to_class(aa1: str) -> str:
    if aa1 == 'P':
        return 'proline'
    if aa1 in ALIPHATIC_AA:
        return 'aliphatic'
    if aa1 in NEGATIVE_AA:
        return 'negative'
    if aa1 in POSITIVE_AA:
        return 'positive'
    if aa1 in AROMATIC_AA:
        return 'aromatic'
    return 'polar'


def safe_entropy(prob_list):
    probs = np.asarray(prob_list, dtype=np.float64)
    mask = probs > 0
    if not np.any(mask):
        return 0.0
    return float(-np.sum(probs[mask] * np.log(probs[mask])))


def get_class_freq(aa_probs_dict):
    class_dict = {
        "unique": 0.0,
        "aliphatic": 0.0,
        "small_polar": 0.0,
        "negative": 0.0,
        "positive": 0.0,
        "aromatic": 0.0
    }
    for aa, p in aa_probs_dict.items():
        if aa in UNIQUE_AA:
            class_dict["unique"] += p
        if aa in ALIPHATIC_AA:
            class_dict["aliphatic"] += p
        if aa in SMALL_POLAR_AA:
            class_dict["small_polar"] += p
        if aa in NEGATIVE_AA:
            class_dict["negative"] += p
        if aa in POSITIVE_AA:
            class_dict["positive"] += p
        if aa in AROMATIC_AA:
            class_dict["aromatic"] += p

    class_freq_list = [
        class_dict["unique"],
        class_dict["aliphatic"],
        class_dict["small_polar"],
        class_dict["negative"],
        class_dict["positive"],
        class_dict["aromatic"],
    ]
    return class_dict, class_freq_list


def create_classifier(input_shape, num_classes=20):
    regularizer = tf.keras.regularizers.l2(0.0002)
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv3D(128, 3, activation='relu', padding='same',
                      kernel_regularizer=regularizer)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling3D(2)(x)

    x = layers.Conv3D(256, 3, activation='relu', padding='same',
                      kernel_regularizer=regularizer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling3D(2)(x)
    x = layers.Dropout(0.05)(x)

    x = layers.Conv3D(512, 3, activation='relu', padding='same',
                      kernel_regularizer=regularizer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling3D()(x)

    x = layers.Dense(512, activation='relu', kernel_regularizer=regularizer)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=2e-4,
        decay_steps=500,
        decay_rate=0.8
    )
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=lr_schedule,
        clipnorm=1.0
    )

    model = models.Model(inputs, outputs)
    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def main():
    # GPU setup
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print("Using GPUs:", gpus)
        except Exception as e:
            print("Could not set memory growth:", e)
    else:
        print("No GPU found, running on CPU.")

    if not os.path.exists(UNSUPERVISED_PKL):
        raise FileNotFoundError(f"Could not find {UNSUPERVISED_PKL}")

    print(f"Loading voxel dataset from {UNSUPERVISED_PKL} ...")
    with open(UNSUPERVISED_PKL, "rb") as f:
        data_dict = pickle.load(f)

    X_raw = data_dict["data"]
    metadata_raw = data_dict["metadata"]
    N_total = X_raw.shape[0]
    print(f"Total residues in unsupervised_data.pkl: {N_total}")
    print(f"Raw voxel shape: {X_raw.shape}")

    # ensure channels_last (N,16,16,16,4)
    if X_raw.shape[1] == 4:
        X_raw = np.transpose(X_raw, (0, 2, 3, 4, 1))
        print("Transposed X_raw from (N,4,16,16,16) to (N,16,16,16,4).")
    else:
        print("Assuming X_raw already channels_last (N,16,16,16,4).")

    rng = np.random.default_rng(RANDOM_STATE)

    # group indices by protein (pdb_file) and filter to standard AAs
    pdb_to_indices = {}
    for idx, meta in enumerate(metadata_raw):
        pdb_id = meta.get("pdb_file", None)
        aa3 = meta.get("true_label", "").upper()
        if pdb_id is None:
            continue
        if aa3 not in AA3_TO_INDEX:
            continue
        pdb_to_indices.setdefault(pdb_id, []).append(idx)

    all_pdbs = list(pdb_to_indices.keys())
    rng.shuffle(all_pdbs)

    n_train_pdbs = max(1, int(len(all_pdbs) * TRAIN_PROTEIN_FRACTION))
    train_pdbs = set(all_pdbs[:n_train_pdbs])
    val_pdbs = set(all_pdbs[n_train_pdbs:])

    print(f"Total PDBs with usable residues: {len(all_pdbs)}")
    print(f"Train PDBs: {len(train_pdbs)}  Val PDBs: {len(val_pdbs)}")

    train_indices_all = []
    val_indices_all = []
    for pdb_id, idx_list in pdb_to_indices.items():
        if pdb_id in train_pdbs:
            train_indices_all.extend(idx_list)
        else:
            val_indices_all.extend(idx_list)

    rng.shuffle(train_indices_all)
    rng.shuffle(val_indices_all)

    # limit total residues for memory
    if MAX_TOTAL_RESIDUES is not None:
        max_train = int(MAX_TOTAL_RESIDUES * TRAIN_PROTEIN_FRACTION)
        max_val = MAX_TOTAL_RESIDUES - max_train
        train_indices = train_indices_all[:max_train]
        val_indices = val_indices_all[:max_val]
    else:
        train_indices = train_indices_all
        val_indices = val_indices_all

    print(f"Selected {len(train_indices)} train residues and {len(val_indices)} val residues.")

    subset_indices = train_indices + val_indices
    split_labels = ['train'] * len(train_indices) + ['val'] * len(val_indices)

    X_list = []
    y_idx_list = []
    metadata_subset = []
    skipped = 0
    for idx, split in zip(subset_indices, split_labels):
        meta = metadata_raw[idx]
        aa3 = meta.get("true_label", "").upper()
        if aa3 not in AA3_TO_INDEX:
            skipped += 1
            continue
        X_list.append(X_raw[idx])
        y_idx_list.append(AA3_TO_INDEX[aa3])
        meta_copy = dict(meta)
        meta_copy["split"] = split
        metadata_subset.append(meta_copy)

    print(f"Kept {len(X_list)} residues in subset after filtering, skipped {skipped}.")

    X = np.stack(X_list, axis=0)
    y_idx = np.array(y_idx_list, dtype=np.int64)
    num_classes = len(AA3_ORDER)

    # free full dataset
    del X_raw, metadata_raw, data_dict, X_list, y_idx_list, subset_indices
    del train_indices, val_indices, train_indices_all, val_indices_all, pdb_to_indices
    gc.collect()
    print("Freed full dataset from memory, working only with subset.")

    y_cat = tf.keras.utils.to_categorical(y_idx, num_classes=num_classes)

    split_array = np.array([m["split"] for m in metadata_subset])
    train_mask = split_array == "train"
    val_mask = split_array == "val"

    X_train = X[train_mask]
    y_train = y_cat[train_mask]
    X_val = X[val_mask]
    y_val = y_cat[val_mask]

    print(f"Final train samples: {X_train.shape[0]}")
    print(f"Final val samples: {X_val.shape[0]}")

    # model training or loading
    if os.path.exists(MODEL_FILE):
        print(f"Loading existing model from {MODEL_FILE} ...")
        model = tf.keras.models.load_model(MODEL_FILE)
    else:
        print("Training new model on protein-split subset...")
        model = create_classifier(input_shape=X_train.shape[1:], num_classes=num_classes)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                patience=5, restore_best_weights=True, monitor="val_loss"
            )
        ]
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=2
        )
        model.save(MODEL_FILE)
        print(f"Saved trained model to {MODEL_FILE}")

    # report accuracies
    train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"Train accuracy (protein split): {train_acc:.4f}")
    print(f"Val accuracy   (protein split): {val_acc:.4f}")

    # compute predictions for all subset residues
    print(f"Computing predictions for {X.shape[0]} subset residues...")
    probs_pred = model.predict(X, batch_size=BATCH_SIZE, verbose=1)

    predictions_rows = []
    stats_rows = []
    maxfreq_rows = []
    eps = 1e-8

    for meta, prob_vec in zip(metadata_subset, probs_pred):
        pdb_file = meta.get("pdb_file", "")
        gene = os.path.splitext(pdb_file)[0].lower()
        chain_id = meta.get("chain_id", "")
        position = int(meta.get("residue_id", -1))
        wt_aa3 = meta.get("true_label", "").upper()
        split = meta.get("split", "")

        if wt_aa3 not in AA3_TO_AA1:
            continue

        wt_aa1 = AA3_TO_AA1[wt_aa3]

        aa_probs = {}
        for aa1, aa3 in zip(AA1_ORDER, AA3_ORDER):
            idx = AA3_TO_INDEX[aa3]
            aa_probs[aa1] = float(prob_vec[idx])

        pred_idx = int(np.argmax(prob_vec))
        pred_aa3 = AA3_ORDER[pred_idx]
        pred_aa1 = AA3_TO_AA1[pred_aa3]

        wt_prob = float(aa_probs[wt_aa1])
        pred_prob = float(prob_vec[pred_idx])

        avg_log_ratio = float(math.log((pred_prob + eps) / (wt_prob + eps)))

        # predictions csv row
        row_pred = {
            "pdb": gene,
            "chain_id": chain_id,
            "position": position,
            "wtAA3": wt_aa3,
            "wtAA1": wt_aa1,
            "predAA3": pred_aa3,
            "predAA1": pred_aa1,
            "wt_prob": wt_prob,
            "pred_prob": pred_prob,
            "avg_log_ratio": avg_log_ratio,
            "split": split,
        }
        for aa1 in AA1_ORDER:
            row_pred[f"q_{aa1}"] = aa_probs[aa1]
        predictions_rows.append(row_pred)

        # stats csv row
        freq_list = [aa_probs[aa] for aa in AA1_ORDER]
        entropy = safe_entropy(freq_list)
        n_eff = float(math.exp(entropy))

        class_dict, class_freq_list = get_class_freq(aa_probs)
        entropy_class = safe_entropy(class_freq_list)
        n_eff_class = float(math.exp(entropy_class))

        q_aliphatic = class_dict["aliphatic"]
        q_polar = class_dict["small_polar"] + aa_probs["G"]
        q_positive = class_dict["positive"]
        q_negative = class_dict["negative"]
        q_aromatic = class_dict["aromatic"]
        q_proline = aa_probs["P"]

        stats_row = {
            "position": position,
            "gene": gene,
            "wt_aa": wt_aa3,
            "split": split,
        }
        for aa1 in AA1_ORDER:
            stats_row[f"q_{aa1}"] = aa_probs[aa1]
        stats_row["entropy"] = entropy
        stats_row["n_eff"] = n_eff
        stats_row["q_aliphatic"] = q_aliphatic
        stats_row["q_polar"] = q_polar
        stats_row["q_positive"] = q_positive
        stats_row["q_negative"] = q_negative
        stats_row["q_aromatic"] = q_aromatic
        stats_row["q_proline"] = q_proline
        stats_row["entropy_class"] = entropy_class
        stats_row["n_eff_class"] = n_eff_class
        stats_rows.append(stats_row)

        # max freq csv rows
        class_values = {
            "aliphatic": q_aliphatic,
            "polar": q_polar,
            "positive": q_positive,
            "negative": q_negative,
            "aromatic": q_aromatic,
            "proline": q_proline,
        }

        pred_class = aa_to_class(pred_aa1)
        maxfreq_rows.append({
            "gene": gene,
            "group": "predicted",
            "position": position,
            "aa": pred_aa1,
            "freq": pred_prob,
            "aa_class": pred_class,
            "class_freq": class_values[pred_class],
            "split": split,
        })

        wt_class = aa_to_class(wt_aa1)
        maxfreq_rows.append({
            "gene": gene,
            "group": "wt",
            "position": position,
            "aa": wt_aa1,
            "freq": wt_prob,
            "aa_class": wt_class,
            "class_freq": class_values[wt_class],
            "split": split,
        })

    print(f"Saving {PREDICTIONS_CSV} with {len(predictions_rows)} rows...")
    df_pred = pd.DataFrame(predictions_rows)
    df_pred.to_csv(PREDICTIONS_CSV, index=False)

    stats_cols = (
        ["position", "gene", "wt_aa", "split"] +
        [f"q_{aa}" for aa in AA1_ORDER] +
        ["entropy", "n_eff",
         "q_aliphatic", "q_polar", "q_positive", "q_negative", "q_aromatic", "q_proline",
         "entropy_class", "n_eff_class"]
    )
    print(f"Saving {STATS_CSV} with {len(stats_rows)} rows...")
    df_stats = pd.DataFrame(stats_rows)
    df_stats = df_stats[stats_cols]
    df_stats.to_csv(STATS_CSV, index=False)

    print(f"Saving {MAX_FREQ_CSV} with {len(maxfreq_rows)} rows...")
    df_max = pd.DataFrame(maxfreq_rows)
    df_max.to_csv(MAX_FREQ_CSV, index=False)

    print("Done.")


if __name__ == "__main__":
    main()
