import math
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tqdm import tqdm

from Bio.PDB import PDBParser, MMCIFParser, NeighborSearch

# Must match mutcompute_protein_split.keras training order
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

GRID_SIZE = 16
RESOLUTION = 0.8
SIGMA = 1.0
ATOM_TYPES = ['C', 'N', 'O', 'S']
KERNEL_RADIUS = 3

def set_tf_memory_growth():
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

def precompute_gaussian_kernel(sigma: float, kernel_radius: int = 3) -> np.ndarray:
    ax = np.linspace(-kernel_radius, kernel_radius, 2 * kernel_radius + 1)
    xx, yy, zz = np.meshgrid(ax, ax, ax, indexing='ij')
    kernel = np.exp(-(xx**2 + yy**2 + zz**2) / (2 * sigma**2))
    return kernel.astype(np.float32)

GAUSSIAN_KERNEL = precompute_gaussian_kernel(SIGMA, KERNEL_RADIUS)

def load_structure(struct_path: Path):
    suffix = struct_path.suffix.lower()
    if suffix == ".pdb":
        parser = PDBParser(QUIET=True)
    elif suffix == ".cif":
        parser = MMCIFParser(QUIET=True)
    else:
        raise ValueError(f"Unsupported format: {suffix}")
    return parser.get_structure(struct_path.stem, str(struct_path))

def iter_standard_residues(structure):
    model = next(iter(structure))
    for chain in model:
        for residue in chain:
            hetfield, resseq, icode = residue.id
            if hetfield != " ":
                continue
            resname = residue.resname.upper()
            if resname not in AA3_TO_AA1:
                continue
            yield chain.id, residue

def residue_center_and_resolution(residue):
    coords = np.array([atom.coord for atom in residue.get_atoms()], dtype=np.float32)
    center = coords.mean(axis=0)
    max_extent = 2.0 * np.max(np.linalg.norm(coords - center, axis=1))

    resolution = RESOLUTION
    if max_extent > GRID_SIZE * resolution:
        resolution = max_extent / GRID_SIZE

    grid_radius = (GRID_SIZE - 1) * resolution / 2.0
    return center, resolution, grid_radius

def build_neighbor_search(structure):
    atoms = []
    atom_type_index = []
    atom_id_to_type = {}

    for atom in structure.get_atoms():
        elem = (atom.element or "").strip().upper()
        if elem in ATOM_TYPES:
            atoms.append(atom)
            idx = ATOM_TYPES.index(elem)
            atom_type_index.append(idx)
            atom_id_to_type[id(atom)] = idx

    ns = NeighborSearch(atoms)
    return ns, atom_id_to_type

def voxelize_site_fast(ns, atom_id_to_type, chain_id, residue, mask_target: bool) -> np.ndarray:
    center, resolution, grid_radius = residue_center_and_resolution(residue)

    # radius must include the kernel spillover
    radius = grid_radius + KERNEL_RADIUS * resolution

    voxel_cf = np.zeros((len(ATOM_TYPES), GRID_SIZE, GRID_SIZE, GRID_SIZE), dtype=np.float32)

    nearby_atoms = ns.search(center, radius, level='A')  # atoms only

    for atom in nearby_atoms:
        if mask_target:
            parent_res = atom.get_parent()
            parent_chain = parent_res.get_parent()
            if parent_chain.id == chain_id and parent_res.id == residue.id:
                continue

        c = atom_id_to_type.get(id(atom), None)
        if c is None:
            continue

        # convert to grid index
        rel = atom.coord.astype(np.float32) - center
        if np.any(np.abs(rel) > grid_radius):
            continue

        idx_f = (rel + grid_radius) / resolution
        ix, iy, iz = np.round(idx_f).astype(int)

        if ix < 0 or ix >= GRID_SIZE or iy < 0 or iy >= GRID_SIZE or iz < 0 or iz >= GRID_SIZE:
            continue

        i_min = max(0, ix - KERNEL_RADIUS)
        j_min = max(0, iy - KERNEL_RADIUS)
        k_min = max(0, iz - KERNEL_RADIUS)

        i_max = min(GRID_SIZE, ix + KERNEL_RADIUS + 1)
        j_max = min(GRID_SIZE, iy + KERNEL_RADIUS + 1)
        k_max = min(GRID_SIZE, iz + KERNEL_RADIUS + 1)

        ki = KERNEL_RADIUS - (ix - i_min)
        kj = KERNEL_RADIUS - (iy - j_min)
        kk = KERNEL_RADIUS - (iz - k_min)

        voxel_cf[c, i_min:i_max, j_min:j_max, k_min:k_max] += GAUSSIAN_KERNEL[
            ki:ki + (i_max - i_min),
            kj:kj + (j_max - j_min),
            kk:kk + (k_max - k_min),
        ]

    vmax = float(voxel_cf.max())
    voxel_cf /= (vmax + 1e-8)

    voxel_cl = np.transpose(voxel_cf, (1, 2, 3, 0)).astype(np.float32)
    return voxel_cl

def safe_entropy(probs: np.ndarray) -> float:
    probs = probs.astype(np.float64)
    mask = probs > 0
    if not np.any(mask):
        return 0.0
    return float(-np.sum(probs[mask] * np.log(probs[mask])))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb_path", required=True, help="local .pdb/.cif path")
    ap.add_argument("--model", required=True, help="mutcompute_cnn_protein_split.keras")
    ap.add_argument("--out_csv", default="predictions_all_sites.csv")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--mask_target", type=int, default=0)
    args = ap.parse_args()

    set_tf_memory_growth()

    struct_path = Path(args.pdb_path)
    structure = load_structure(struct_path)

    chain_res_list = list(iter_standard_residues(structure))
    if len(chain_res_list) == 0:
        raise RuntimeError("No standard residues found.")

    print(f"Residues to score: {len(chain_res_list)}", flush=True)

    ns, atom_id_to_type = build_neighbor_search(structure)
    print("NeighborSearch built.", flush=True)

    voxels = []
    meta = []

    for idx, (chain_id, residue) in enumerate(tqdm(chain_res_list, desc="Voxelizing")):
        hetfield, resseq, icode = residue.id
        resname3 = residue.resname.upper()
        wtAA1 = AA3_TO_AA1.get(resname3, "")

        v = voxelize_site_fast(ns, atom_id_to_type, chain_id, residue, mask_target=bool(args.mask_target))
        voxels.append(v)

        meta.append({
            "row_index": idx,
            "chain_id": chain_id,
            "resseq": int(resseq),
            "icode": (icode.strip() if isinstance(icode, str) else ""),
            "wtAA3": resname3,
            "wtAA1": wtAA1,
        })

    X = np.stack(voxels, axis=0)

    model = tf.keras.models.load_model(args.model)
    P = model.predict(X, batch_size=args.batch_size, verbose=1)

    rows = []
    eps = 1e-8

    for i in range(P.shape[0]):
        probs = P[i].astype(np.float64)

        prob_by_aa1 = {}
        for j, aa3 in enumerate(AA3_ORDER):
            aa1 = AA3_TO_AA1[aa3]
            prob_by_aa1[aa1] = float(probs[j])

        q_list = np.array([prob_by_aa1[a] for a in AA1_ORDER], dtype=np.float64)

        entropy = safe_entropy(q_list)
        n_eff = float(math.exp(entropy))

        pred_idx = int(np.argmax(q_list))
        predAA1 = AA1_ORDER[pred_idx]
        pred_prob = float(q_list[pred_idx])

        wtAA1 = meta[i]["wtAA1"]
        wt_prob = float(prob_by_aa1.get(wtAA1, 0.0))

        avg_log_ratio = float(math.log((pred_prob + eps) / (wt_prob + eps)))

        row = dict(meta[i])
        row.update({
            "predAA1": predAA1,
            "pred_prob": pred_prob,
            "wt_prob": wt_prob,
            "avg_log_ratio": avg_log_ratio,
            "entropy": entropy,
            "n_eff": n_eff,
            "mask_target": int(bool(args.mask_target)),
        })

        for aa1 in AA1_ORDER:
            row[f"q_{aa1}"] = float(prob_by_aa1[aa1])

        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    print("Saved:", args.out_csv, flush=True)

if __name__ == "__main__":
    main()
