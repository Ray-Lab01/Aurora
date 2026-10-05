#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Export cluster entries: saves fingerprint arrays and SMILES with MW and cluster-specific quantile.
"""

import os
import argparse
import numpy as np
import pickle
from glob import glob
import datetime
from rdkit import Chem
from rdkit.Chem import Descriptors

# === Argument Parser ===
parser = argparse.ArgumentParser(description="Export FAISS clusters to disk with MW and cluster-specific quantiles.")
parser.add_argument("--smiles_dir", required=True,
                    help="Directory containing SMILES *.txt files")
parser.add_argument("--fingerprint_dir", required=True,
                    help="Directory containing fingerprint *.npy files")
parser.add_argument("--cluster_dir", required=True,
                    help="Directory containing cluster_to_entries.pkl and where output will be created")
args = parser.parse_args()

# === Directory Paths ===
fingerprint_dir = args.fingerprint_dir
cluster_dir = args.cluster_dir
output_dir = os.path.join(cluster_dir, "faiss_clusters_merged")

pkl_path = os.path.join(output_dir, "cluster_to_entries.pkl")
log_file = os.path.join(output_dir, "create_indices_global.log")

# === Ensure output dir exists ===
os.makedirs(output_dir, exist_ok=True)

# === Logger ===
def log(msg):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full_msg = f"[{timestamp}] {msg}"
    print(full_msg)
    with open(log_file, "a") as f:
        f.write(full_msg + "\n")

# === Load SMILES mapping ===
def load_zinc_to_smiles(smiles_dir):
    zinc_to_smiles = {}
    for txt_file in sorted(glob(os.path.join(smiles_dir, "*.txt"))):
        with open(txt_file, encoding="latin-1") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    smi, zid = parts
                    zinc_to_smiles[zid] = smi
    return zinc_to_smiles

log("[INFO] Loading SMILES data...")
zinc_to_smiles = load_zinc_to_smiles(args.smiles_dir)
log(f"[INFO] Loaded {len(zinc_to_smiles)} SMILES mappings.")

# === Load cluster assignment data ===
if not os.path.exists(pkl_path):
    raise FileNotFoundError(f"Missing: {pkl_path}")

log("[INFO] Loading cluster_to_entries.pkl...")
with open(pkl_path, 'rb') as f:
    cluster_to_entries = pickle.load(f)
log(f"[INFO] Loaded {len(cluster_to_entries)} clusters from pickle.")

# === Identify already processed clusters ===
existing = {
    int(fname[len("cluster_"):-len("_fps.npy")])
    for fname in os.listdir(output_dir)
    if fname.startswith("cluster_") and fname.endswith("_fps.npy")
}

log(f"[INFO] Starting export for {len(cluster_to_entries)} clusters (skipping {len(existing)} already done).")

# === Process Clusters ===
for cid in sorted(cluster_to_entries.keys(), reverse=True):
    if cid in existing:
        log(f"[SKIP] Cluster {cid} already processed.")
        continue

    log(f"[PROCESS] Cluster {cid} with {len(cluster_to_entries[cid])} entries.")
    entries = cluster_to_entries[cid]

    try:
        fps_map = {}
        for fps_file, idx, zid in entries:
            fps_map.setdefault(fps_file, []).append((idx, zid))

        fps_list = []
        zid_list = []
        smiles_list = []
        mw_list = []

        for fps_file, idx_zid_list in fps_map.items():
            local_fps_path = os.path.join(fingerprint_dir, os.path.basename(fps_file))
            arr = np.load(local_fps_path, mmap_mode='r')
            for idx, zid in idx_zid_list:
                smi = zinc_to_smiles.get(zid)
                if smi:  # skip missing SMILES exactly like original
                    fps_list.append(arr[idx])
                    zid_list.append(zid)
                    smiles_list.append(smi)
                    mol = Chem.MolFromSmiles(smi)
                    mw = Descriptors.MolWt(mol) if mol else 0.0
                    mw_list.append(mw)

        if not fps_list:
            log(f"[WARN] Cluster {cid} has no valid SMILES, skipping.")
            continue

        fps_array = np.vstack(fps_list).astype(np.float32)
        outbase = os.path.join(output_dir, f"cluster_{cid}")
        np.save(outbase + "_fps.npy", fps_array)

        # Keep _ids.txt as in original
        with open(outbase + "_ids.txt", "w") as f:
            f.write("\n".join(zid_list) + "\n")

        # --- Calculate cluster-specific deciles ---
        mw_array = np.array(mw_list)
        deciles = np.percentile(mw_array, np.arange(0, 101, 10))
        decile_list = np.searchsorted(deciles[1:], mw_array, side='right')

        # Write smiles_mw.txt with MW and decile
        smiles_file = outbase + "_smiles_mw.txt"
        with open(smiles_file, "w") as f:
            for smi, zid, mw, dec in zip(smiles_list, zid_list, mw_array, decile_list):
                f.write(f"{smi} {zid} {mw:.2f} {dec}\n")

        log(f"[OK] Cluster {cid}: {len(zid_list)} molecules written to {smiles_file}.")

    except Exception as e:
        log(f"[FAIL] Cluster {cid}: {e}")

log("[COMPLETE] All clusters processed (FAISS skipped).")
