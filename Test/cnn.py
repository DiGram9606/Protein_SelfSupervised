import os
import math
import numpy as np
from Bio.PDB import PDBParser
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
from tqdm import tqdm
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("Using GPUs:", gpus)
    except RuntimeError as e:
        print("GPU config error:", e)
else:
    print("No GPUs visible to TensorFlow; running on CPU.")
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ================================
# Configuration
# ================================
AA_LIST = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY',
           'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER',
           'THR', 'TRP', 'TYR', 'VAL']
GRID_SIZE = 16
RESOLUTION = 0.8
SIGMA = 1
ATOM_TYPES = ['C', 'N', 'O', 'S']
KERNEL_RADIUS = 3

# For MutCompute-style stats
AA3_TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D",
    "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# Canonical 1-letter AA order (matches CNN_protein_landscape)
AA1_ORDER = [
    "A", "R", "N", "D", "C",
    "Q", "E", "G", "H", "I",
    "L", "K", "M", "F", "P",
    "S", "T", "W", "Y", "V",
]

# Check that AA_LIST order matches AA1_ORDER when mapped to 1-letter
AA1_FROM_AA_LIST = [AA3_TO1[aa3] for aa3 in AA_LIST]
assert AA1_FROM_AA_LIST == AA1_ORDER, (
    "AA_LIST order does not match AA1_ORDER; "
    "if this fails, adjust AA1_ORDER or AA_LIST."
)

# Amino-acid classes for class-level stats
AA_CLASSES = {
    "aliphatic": ["M", "L", "I", "V", "A"],
    "polar":     ["C", "S", "T", "N", "Q"],
    "positive":  ["R", "K"],
    "negative":  ["D", "E"],
    "aromatic":  ["H", "Y", "F", "W"],
    # Special group: proline + glycine
    "proline":   ["P", "G"],
}
CLASS_ORDER = ["aliphatic", "polar", "positive", "negative", "aromatic", "proline"]

# ================================
# Voxel Grid Generation
# ================================
def precompute_gaussian_kernel(sigma: float, kernel_radius: int = 3) -> np.ndarray:
    ax = np.linspace(-kernel_radius, kernel_radius, 2 * kernel_radius + 1)
    xx, yy, zz = np.meshgrid(ax, ax, ax, indexing='ij')
    kernel = np.exp(-(xx**2 + yy**2 + zz**2) / (2 * sigma**2))
    return kernel

# Precompute the kernel once
GAUSSIAN_KERNEL = precompute_gaussian_kernel(SIGMA, KERNEL_RADIUS)

def generate_residue_voxel(structure, residue_id, target_chain=None, kernel=GAUSSIAN_KERNEL) -> np.ndarray:
    target_residue = None
    for model in structure:
        for chain in model:
            if target_chain and chain.id != target_chain:
                continue
            for residue in chain:
                if residue.id[1] == residue_id and residue.resname in AA_LIST:
                    target_residue = residue
                    break
            if target_residue:
                break
        if target_residue:
            break

    if not target_residue:
        raise ValueError(f"Residue {residue_id} not found")

    # Calculate residue center and grid parameters
    coords = np.array([atom.coord for atom in target_residue.get_atoms()])
    center = np.mean(coords, axis=0)
    max_extent = 2 * np.max(np.linalg.norm(coords - center, axis=1))

    resolution = RESOLUTION
    if max_extent > GRID_SIZE * resolution:
        resolution = max_extent / GRID_SIZE

    grid_radius = (GRID_SIZE - 1) * resolution / 2
    voxel = np.zeros((len(ATOM_TYPES), GRID_SIZE, GRID_SIZE, GRID_SIZE), dtype=np.float32)

    for atom in structure.get_atoms():
        if atom.element not in ATOM_TYPES:
            continue

        centered = atom.coord - center + np.array([grid_radius] * 3)
        i, j, k = (centered / resolution).astype(int)
        i, j, k = np.clip([i, j, k], 0, GRID_SIZE - 1)

        i_min = max(0, i - KERNEL_RADIUS)
        j_min = max(0, j - KERNEL_RADIUS)
        k_min = max(0, k - KERNEL_RADIUS)
        i_max = min(GRID_SIZE, i + KERNEL_RADIUS + 1)
        j_max = min(GRID_SIZE, j + KERNEL_RADIUS + 1)
        k_max = min(GRID_SIZE, k + KERNEL_RADIUS + 1)

        ki = KERNEL_RADIUS - (i - i_min)
        kj = KERNEL_RADIUS - (j - j_min)
        kk = KERNEL_RADIUS - (k - k_min)

        try:
            channel = ATOM_TYPES.index(atom.element)
            voxel[channel, i_min:i_max, j_min:j_max, k_min:k_max] += \
                kernel[ki:ki + i_max - i_min,
                       kj:kj + j_max - j_min,
                       kk:kk + k_max - k_min]
        except Exception as e:
            print(f"Warning: {e}")

    voxel /= np.max(voxel) + 1e-8
    return np.transpose(voxel, (1, 2, 3, 0))  # channels_last

# ================================
# Dataset Creation
# ================================
def create_dataset(input_dir: str):
    input_path = Path(input_dir)
    pdb_files = list(input_path.glob("*.pdb"))

    print(f"Found {len(pdb_files)} PDB files")

    data = []
    label_encoder = LabelEncoder()
    label_encoder.fit(AA_LIST)

    total_residues = 0
    success_count = 0
    fail_count = 0

    parser = PDBParser(QUIET=True)
    for pdb_file in tqdm(pdb_files, desc="Processing PDB files"):
        structure = parser.get_structure(pdb_file.stem, str(pdb_file))
        residues = []
        for model in structure:
            for chain in model:
                for residue in chain.get_residues():
                    if residue.resname in AA_LIST:
                        residues.append((chain.id, residue))
        total_residues += len(residues)

        for chain_id, residue in tqdm(residues, desc=f"Processing {pdb_file.name} residues", leave=False):
            try:
                voxel = generate_residue_voxel(structure, residue.id[1], target_chain=chain_id)

                # Data sanity checks
                assert not np.isnan(voxel).any(), f"NaN values in {pdb_file.name} residue {residue.id[1]}"
                assert 0 <= voxel.min() and voxel.max() <= 1.0, \
                    f"Invalid voxel range [{voxel.min():.2f}, {voxel.max():.2f}] in {pdb_file.name} residue {residue.id[1]}"

                data.append({
                    'pdb': pdb_file.stem,
                    'chain': chain_id,
                    'position': residue.id[1],
                    'wtAA': residue.resname,
                    'voxel': voxel
                })
                success_count += 1
            except Exception as e:
                print(f"Error processing {pdb_file.name} residue {residue.id[1]}: {e}")
                fail_count += 1

    print(f"Total residues found: {total_residues}")
    print(f"Successfully processed: {success_count}")
    print(f"Failed residues: {fail_count}")

    if not data:
        raise ValueError("No valid residues found in dataset")

    X = np.stack([entry['voxel'] for entry in data])
    y = label_encoder.transform([entry['wtAA'] for entry in data])
    y = tf.keras.utils.to_categorical(y, num_classes=len(AA_LIST))

    return data, X, y, label_encoder

# ================================
# Model Architecture
# ================================
def create_classifier(input_shape):
    regularizer = tf.keras.regularizers.l2(0.0002)  # Reduced L2 regularization
    inputs = layers.Input(shape=input_shape)

    # Conv Block 1
    x = layers.Conv3D(128, 3, activation='relu', padding='same', kernel_regularizer=regularizer)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling3D(2)(x)

    # Conv Block 2
    x = layers.Conv3D(256, 3, activation='relu', padding='same', kernel_regularizer=regularizer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling3D(2)(x)
    x = layers.Dropout(0.05)(x)  # Adjusted from 0.2

    # Conv Block 3
    x = layers.Conv3D(512, 3, activation='relu', padding='same', kernel_regularizer=regularizer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling3D()(x)

    # Dense Layers
    x = layers.Dense(512, activation='relu', kernel_regularizer=regularizer)(x)

    outputs = layers.Dense(len(AA_LIST), activation='softmax')(x)

    # Optimizer with learning rate decay
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=0.0002,
        decay_steps=500,
        decay_rate=0.8
    )

    model = models.Model(inputs, outputs)
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=lr_schedule,
        clipnorm=1.0  # Gradient clipping
    )
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# ================================
# Prediction Pipeline
# ================================
def predict_substitutions(pdb_path, chain_id, residue_id, model):
    """
    Compute full 20-AA probability distribution for a given residue.
    Note: wild-type AA is taken from the dataset entry, not from argmax.
    """
    try:
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(pdb_path.stem, str(pdb_path))
        voxel = generate_residue_voxel(structure, residue_id, target_chain=chain_id)
        voxel = np.expand_dims(voxel, axis=0)
        probs = model.predict(voxel, verbose=0)[0]

        results = []
        for i, aa in enumerate(AA_LIST):
            results.append({
                'amino_acid': aa,         # 3-letter code
                'probability': float(probs[i])
            })

        results.sort(key=lambda x: x['probability'], reverse=True)

        return {
            'pdb': pdb_path.stem,
            'chain': chain_id,
            'position': residue_id,
            'predictions': results
        }
    except Exception as e:
        print(f"Prediction error: {e}")
        return None

# ================================
# Plotting Functions
# ================================
def plot_training_history(history):
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig('Accuracy_para.png')
    plt.show()

def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.title('Confusion Matrix')
    plt.savefig('Confusion_Matrix.png')
    plt.show()

# ================================
# Stats helpers (entropy, classes)
# ================================
def shannon_entropy(probs):
    total = 0.0
    for p in probs:
        p = float(p)
        if p > 0.0:
            total += p * math.log(p)
    return -total

def effective_number(entropy):
    return math.exp(entropy)

def compute_class_frequencies(freq_by_aa1):
    class_freq_dict = {name: 0.0 for name in CLASS_ORDER}
    for class_name, aa_list in AA_CLASSES.items():
        s = 0.0
        for aa in aa_list:
            s += freq_by_aa1.get(aa, 0.0)
        class_freq_dict[class_name] = s
    class_freq_list = [class_freq_dict[name] for name in CLASS_ORDER]
    return class_freq_dict, class_freq_list

def find_class_for_aa(aa1):
    for class_name, aa_list in AA_CLASSES.items():
        if aa1 in aa_list:
            return class_name
    return None

# ================================
# Training and Output
# ================================
if __name__ == "__main__":
    STRUCTURES_DIR = "structures"
    MODEL_FILE = "substitution_model.h5"
    OUTPUT_FILE = "predictions.csv"
    VOXEL_DATA_FILE = "voxel_data.pkl"

    # Load or create dataset
    if Path(VOXEL_DATA_FILE).exists():
        print(f"Loading saved voxel data from {VOXEL_DATA_FILE}...")
        with open(VOXEL_DATA_FILE, 'rb') as f:
            data, X, y, label_encoder = pickle.load(f)
    else:
        print("Creating dataset...")
        data, X, y, label_encoder = create_dataset(STRUCTURES_DIR)
        print(f"Saving voxel data to {VOXEL_DATA_FILE}...")
        with open(VOXEL_DATA_FILE, 'wb') as f:
            pickle.dump((data, X, y, label_encoder), f)

    print(f"Dataset shape: {X.shape}")
    print(f"Labels shape: {y.shape}")

    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")

    # Create or load model
    if Path(MODEL_FILE).exists():
        print("Loading existing model...")
        model = models.load_model(MODEL_FILE)
        history = None
    else:
        print("Training new model...")
        model = create_classifier(input_shape=X_train.shape[1:])

        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=25,
            batch_size=32,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)]
        )

        model.save(MODEL_FILE)
        print(f"Saved model to {MODEL_FILE}")

    # Plot training history if available
    if history:
        plot_training_history(history)

    # Evaluate on validation set
    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"Validation Accuracy: {val_accuracy:.3f}")

    # Confusion matrix and report
    y_val_pred = model.predict(X_val, verbose=0)
    y_val_pred_classes = np.argmax(y_val_pred, axis=1)
    y_val_true_classes = np.argmax(y_val, axis=1)

    plot_confusion_matrix(y_val_true_classes, y_val_pred_classes, classes=AA_LIST)
    print("Classification Report:")
    print(classification_report(y_val_true_classes, y_val_pred_classes, target_names=AA_LIST))

    # Generate predictions + stats
    print("Generating predictions and MutCompute-style stats...")

    output_rows = []       # For predictions.csv
    stats_rows = []        # For stats_cnn_ours.csv
    maxfreq_rows = []      # For cnn_wt_max_freq_ours.csv

    epsilon = 1e-12

    for entry in tqdm(data, desc="Generating predictions"):
        pdb_path = Path(STRUCTURES_DIR) / f"{entry['pdb']}.pdb"
        chain_id = entry['chain']
        position = entry['position']
        wtAA_3 = entry['wtAA']            # 3-letter wild-type code from PDB
        wtAA_1 = AA3_TO1[wtAA_3]          # 1-letter wild-type

        pred = predict_substitutions(pdb_path, chain_id, position, model)
        if pred is None:
            continue

        # Build a dict of probabilities per 3-letter AA
        prob_by_aa3 = {p['amino_acid']: p['probability'] for p in pred['predictions']}

        # Probability assigned to the true wild-type AA
        wt_prob = prob_by_aa3[wtAA_3]

        # Best-predicted amino acid (3-letter) and its probability
        best = pred['predictions'][0]
        bestAA_3 = best['amino_acid']
        best_prob = best['probability']

        # Safe log-ratio
        wt_prob_eps = max(wt_prob, epsilon)
        best_prob_eps = max(best_prob, epsilon)
        avg_log_ratio = np.log(best_prob_eps / wt_prob_eps)

        # Row for predictions.csv
        row = {
            'pdb': pred['pdb'],
            'chain_id': pred['chain'],
            'position': pred['position'],
            'wtAA': wtAA_3,                        # 3-letter true wild-type
            'prAA': bestAA_3,                      # 3-letter predicted best
            'wt_prob': wt_prob,
            'pred_prob': best_prob,
            'avg_log_ratio': avg_log_ratio,
        }

        # Per-AA probabilities (3-letter columns)
        for aa3 in AA_LIST:
            row[f"pr{aa3}"] = prob_by_aa3[aa3]

        output_rows.append(row)

        # ===== MutCompute-style stats (per residue) =====

        # 1-letter AA probabilities
        freq_by_aa1 = {}
        for aa3 in AA_LIST:
            aa1 = AA3_TO1[aa3]
            freq_by_aa1[aa1] = prob_by_aa3[aa3]

        # 20-way list in fixed order [A,R,...,V]
        q_list = [freq_by_aa1[aa] for aa in AA1_ORDER]

        entropy = shannon_entropy(q_list)
        n_eff = effective_number(entropy)

        class_freq_dict, class_freq_list = compute_class_frequencies(freq_by_aa1)
        class_entropy = shannon_entropy(class_freq_list)
        class_n_eff = effective_number(class_entropy)

        # Best AA in 1-letter code
        bestAA_1 = AA3_TO1[bestAA_3]

        # Classes for best and wild-type
        best_class = find_class_for_aa(bestAA_1)
        best_class_freq = class_freq_dict[best_class] if best_class is not None else 0.0

        wt_class = find_class_for_aa(wtAA_1)
        wt_class_freq = class_freq_dict[wt_class] if wt_class is not None else 0.0

        # stats_cnn_ours.csv row
        stats_row = {
            "position": position,
            "gene": pred['pdb'],
            "wt_aa": wtAA_1,
        }
        for aa, q in zip(AA1_ORDER, q_list):
            stats_row[f"q_{aa}"] = q

        stats_row["entropy"] = entropy
        stats_row["n_eff"] = n_eff
        stats_row["q_aliphatic"] = class_freq_dict["aliphatic"]
        stats_row["q_polar"] = class_freq_dict["polar"]
        stats_row["q_positive"] = class_freq_dict["positive"]
        stats_row["q_negative"] = class_freq_dict["negative"]
        stats_row["q_aromatic"] = class_freq_dict["aromatic"]
        stats_row["q_proline"] = class_freq_dict["proline"]
        stats_row["entropy_class"] = class_entropy
        stats_row["n_eff_class"] = class_n_eff

        stats_rows.append(stats_row)

        # cnn_wt_max_freq_ours.csv rows

        # Predicted AA row
        maxfreq_rows.append({
            "gene": pred['pdb'],
            "group": "predicted",
            "position": position,
            "aa": bestAA_1,
            "freq": best_prob,
            "aa_class": best_class,
            "class_freq": best_class_freq,
        })

        # Wild-type AA row
        maxfreq_rows.append({
            "gene": pred['pdb'],
            "group": "wt",
            "position": position,
            "aa": wtAA_1,
            "freq": wt_prob,
            "aa_class": wt_class,
            "class_freq": wt_class_freq,
        })

    # Save predictions.csv
    pd.DataFrame(output_rows).to_csv(OUTPUT_FILE, index=False)
    print(f"Predictions saved to {OUTPUT_FILE}")

    # Save stats_cnn_ours.csv
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv("stats_cnn_ours.csv", index=False)
    print("MutCompute-style stats saved to stats_cnn_ours.csv")

    # Save cnn_wt_max_freq_ours.csv
    maxfreq_df = pd.DataFrame(maxfreq_rows)
    maxfreq_df.to_csv("cnn_wt_max_freq_ours.csv", index=False)
    print("Max-freq summary saved to cnn_wt_max_freq_ours.csv")
