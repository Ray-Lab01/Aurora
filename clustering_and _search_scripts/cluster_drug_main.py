#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FAISS KMeans clustering pipeline (end-to-end):
1. Sample fingerprints
2. Train KMeans centroids
3. Assign clusters in parallel
4. Compute intra-cluster distances
5. Compute inter-cluster distances
6. Generate cluster_to_entries.pkl
"""

import os
import argparse
import numpy as np
import faiss
from glob import glob
from multiprocessing import Pool, Lock, Manager
from datetime import datetime
import traceback
import pandas as pd
from collections import defaultdict
from tqdm import tqdm
import pickle

# === CLI Arguments ===
def get_args():
    parser = argparse.ArgumentParser(description="FAISS KMeans clustering pipeline")

    parser.add_argument("--input_dir", required=True, help="Directory with *_fps.npy and *_ids.csv")
    parser.add_argument("--output_dir", required=True, help="Directory for assignments and centroids")
    parser.add_argument("--smiles_dir", required=True, help="Directory with *_smiles.txt")
    parser.add_argument("--n_clusters", type=int, default=20, help="Number of clusters (k)")
    parser.add_argument("--sample_fraction", type=float, default=0.001, help="Fraction of fingerprints to sample")
    parser.add_argument("--num_processes", type=int, default=12, help="Number of parallel processes")
    parser.add_argument("--fp_dim", type=int, default=1024, help="Fingerprint dimension")

    return parser.parse_args()

# === Logger ===
class Logger:
    def __init__(self, log_file, lock=None):
        self.log_file = log_file
        self.lock = lock

    def log(self, msg):
        now = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
        full = f"{now} {msg}"
        if self.lock:
            with self.lock:
                print(full)
                with open(self.log_file, "a") as f:
                    f.write(full + "\n")
        else:
            print(full)
            with open(self.log_file, "a") as f:
                f.write(full + "\n")

# === Step 1: Sampling ===
def sample_fingerprints(npy_files, sample_fraction):
    samples = []
    for f in npy_files:
        try:
            fps = np.load(f, mmap_mode="r")
            n = fps.shape[0]
            if n < 2:
                continue
            idx = np.random.choice(n, max(1, int(n * sample_fraction)), replace=False)
            samples.append(fps[idx])
        except Exception as e:
            logger_main.log(f"[WARN] Sampling failed for {f}: {e}")
    return np.concatenate(samples).astype("float32")

# === Step 2: KMeans Training ===
def train_kmeans_cpu(X, k):
    d = X.shape[1]
    logger_main.log(f"[TRAINING] Starting KMeans with {k} clusters on CPU")
    kmeans = faiss.Kmeans(d=d, k=k, niter=25, verbose=True, gpu=False)
    kmeans.cp.min_points_per_centroid = 10
    kmeans.train(X)
    logger_main.log("[TRAINING] KMeans training complete")
    return kmeans.centroids

# === Globals for workers ===
lock = None
centroids = None
index = None

def init_worker(lock_, centroids_):
    """Initializer: gives each worker a shared lock + prebuilt FAISS index."""
    global lock, centroids, index
    lock = lock_
    centroids = centroids_
    faiss.omp_set_num_threads(1)
    d = centroids.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(centroids)

def search_in_chunks(fps, batch_size=50000):
    results = []
    for i in range(0, len(fps), batch_size):
        batch = fps[i:i+batch_size]
        _, assign = index.search(batch, 1)
        results.append(assign)
    return np.vstack(results)

# === Step 3: Assign Clusters ===
def assign_clusters(file):
    logger = Logger(log_path, lock)
    base = os.path.basename(file).replace("_fps.npy", "")

    try:
        logger.log(f"[START] Processing {base}")

        fps = np.load(file).astype("float32")
        if np.isnan(fps).any() or np.isinf(fps).any():
            logger.log(f"[SKIP] NaN/Inf in {base}")
            return

        id_file = os.path.join(input_dir, f"{base}_ids.csv")
        if not os.path.exists(id_file):
            logger.log(f"[SKIP] Missing ID file: {base}")
            return

        zinc_ids = np.loadtxt(id_file, dtype=str)
        if len(zinc_ids) != len(fps):
            logger.log(f"[WARN] Length mismatch: {base}")
            return

        assignments = search_in_chunks(fps)

        out_file = os.path.join(output_dir, f"{base}_assignments_k{n_clusters}.csv")
        with open(out_file, 'w') as f:
            f.write("ZINC_ID,Cluster\n")
            for zid, cluster in zip(zinc_ids, assignments.flatten()):
                f.write(f"{zid},{cluster}\n")

        logger.log(f"[OK] Assigned {base} ({len(zinc_ids)} molecules)")

    except Exception as e:
        logger.log(f"[FAIL] {base}: {e}")
        logger.log(traceback.format_exc())

# === Step 4A: Intra-cluster Distance ===
def compute_intra_distances(npy_files, centroids):
    logger_main.log("[STEP 4A] Starting intra-cluster distance calculation")
    intra_sum = defaultdict(float)
    intra_count = defaultdict(int)

    for file in tqdm(npy_files):
        base = os.path.basename(file).replace("_fps.npy", "")
        try:
            fps = np.load(file).astype("float32")
            df = pd.read_csv(os.path.join(output_dir, f"{base}_assignments_k{n_clusters}.csv"))
            assignments = df["Cluster"].values.astype(int)

            for vec, cid in zip(fps, assignments):
                dist = np.linalg.norm(vec - centroids[cid])
                intra_sum[cid] += dist
                intra_count[cid] += 1

        except Exception as e:
            logger_main.log(f"[WARN] Skipping intra calc for {base}: {e}")

    mean_intra = {
        cid: intra_sum[cid] / intra_count[cid]
        for cid in intra_sum
        if intra_count[cid] > 0
    }
    df_intra = pd.DataFrame.from_dict(mean_intra, orient="index", columns=["IntraClusterDistance"])
    df_intra.index.name = "Cluster"
    df_intra.to_csv(intra_path)
    logger_main.log(f"[DONE] Intra-cluster distances saved to: {intra_path}")

# === Step 4B: Inter-cluster Distance ===
def compute_inter_distances(centroids):
    logger_main.log("[STEP 4B] Starting inter-cluster distance calculation")
    d = centroids.shape[1]
    index_tmp = faiss.IndexFlatL2(d)
    index_tmp.add(centroids)
    _, D = index_tmp.search(centroids, k=11)
    mean_nn = np.mean(D[:, 1:], axis=1)
    df_inter = pd.DataFrame({
        "Cluster": np.arange(len(mean_nn)),
        "MeanNearestCentroidDist": mean_nn
    })
    df_inter.to_csv(inter_path, index=False)
    logger_main.log(f"[DONE] Inter-cluster distances saved to: {inter_path}")

# === Step 5: Create cluster_to_entries.pkl ===
def build_cluster_to_entries(assign_dir, fps_dir, smiles_dir, out_dir):
    log_file = os.path.join(out_dir, "create_indices_global.log")
    log_lock = Manager().Lock()

    def log(msg):
        full_msg = f"[LOG] {msg}"
        print(full_msg)
        with log_lock:
            with open(log_file, "a") as f:
                f.write(full_msg + "\n")

    zinc_to_smiles = {}
    for txt_file in sorted(glob(os.path.join(smiles_dir, "*.txt"))):
        with open(txt_file, encoding='utf-8', errors='replace') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    smi, zid = parts
                    zinc_to_smiles[zid] = smi
    log(f"[INFO] Loaded {len(zinc_to_smiles)} SMILES mappings.")

    cluster_to_entries = defaultdict(list)
    assignment_files = sorted(glob(os.path.join(assign_dir, f"*_assignments_k{n_clusters}.csv")))
    log(f"[INFO] Found {len(assignment_files)} assignment files.")

    for assign_file in tqdm(assignment_files, desc="Scanning assignments"):
        base = os.path.basename(assign_file).replace(f"_assignments_k{n_clusters}.csv", "")
        fps_file = os.path.join(fps_dir, f"{base}_fps.npy")
        id_file = os.path.join(fps_dir, f"{base}_ids.csv")

        if not os.path.exists(fps_file) or not os.path.exists(id_file):
            log(f"[WARN] Missing data for {base}, skipping.")
            continue

        with open(assign_file) as f:
            next(f)
            for idx, line in enumerate(f):
                zid, cluster = line.strip().split(",")
                cluster_to_entries[int(cluster)].append((fps_file, idx, zid))

    log(f"[INFO] Aggregated {len(cluster_to_entries)} clusters globally.")

    cluster_map_path = os.path.join(out_dir, "cluster_to_entries.pkl")
    with open(cluster_map_path, "wb") as fh:
        pickle.dump(dict(cluster_to_entries), fh)
    log(f"[DONE] Saved cluster_to_entries.pkl with {len(cluster_to_entries)} clusters.")

# === MAIN ===
if __name__ == "__main__":
    args = get_args()

    # Replace globals with CLI args
    input_dir  = args.input_dir
    output_dir = args.output_dir
    smiles_dir = args.smiles_dir
    n_clusters = args.n_clusters
    sample_fraction = args.sample_fraction
    num_processes = args.num_processes
    fp_dim = args.fp_dim

    os.makedirs(output_dir, exist_ok=True)

    centroid_path = os.path.join(output_dir, f"faiss_centroids_k{n_clusters}.npy")
    sample_path   = os.path.join(output_dir, "X_sample.npy")
    intra_path    = os.path.join(output_dir, "intra_cluster_distances.csv")
    inter_path    = os.path.join(output_dir, "inter_cluster_distances.csv")
    log_path      = os.path.join(output_dir, "cluster_assignment.log")

    merged_dir    = os.path.join(output_dir, "faiss_clusters_merged")
    os.makedirs(merged_dir, exist_ok=True)
    cluster_map_path = os.path.join(merged_dir, "cluster_to_entries.pkl")

    logger_main = Logger(log_path)

    logger_main.log(f"[INFO] FAISS KMeans Clustering (k={n_clusters}, CPU, threads={num_processes})")

    npy_files = sorted(glob(os.path.join(input_dir, "*_fps.npy")))
    logger_main.log(f"[INFO] Found {len(npy_files)} fingerprint files")

    # Step 1: Sampling
    logger_main.log("[STEP 1] Sampling fingerprints...")
    X_sample = sample_fingerprints(npy_files, sample_fraction)
    logger_main.log(f"[INFO] Sampled matrix shape: {X_sample.shape}")
    np.save(sample_path, X_sample)

    # Step 2: Training KMeans
    logger_main.log("[STEP 2] Training KMeans...")
    centroids = train_kmeans_cpu(X_sample, n_clusters)
    np.save(centroid_path, centroids)
    logger_main.log(f"[INFO] Saved centroids to: {centroid_path}")

    # Step 3: Assign Clusters
    logger_main.log("[STEP 3] Assigning clusters in parallel...")
    lock = Lock()
    with Pool(
        processes=num_processes,
        initializer=init_worker,
        initargs=(lock, centroids)
    ) as pool:
        pool.map(assign_clusters, npy_files)

    # Step 4: Distances
    compute_intra_distances(npy_files, centroids)
    compute_inter_distances(centroids)

    # Step 5: cluster_to_entries.pkl
    build_cluster_to_entries(output_dir, input_dir, smiles_dir, merged_dir)

    logger_main.log("\nAll tasks completed successfully.")
