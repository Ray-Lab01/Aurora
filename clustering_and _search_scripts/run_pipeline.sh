#!/bin/bash

# === CONFIGURATION ===
SMILES_DIR="/home/riddhis/chembl_data/smiles"              # Directory containing SMILES .txt files
FINGERPRINTS_DIR="./fingerprints_1024"
CLUSTERS_DIR="./clusters_MW_1024"

# === USER INPUT ===
NUM_PROCESSES=16  # e.g. 12
NUM_CLUSTERS=20    # e.g. 1000
SAMPLE_FRACTION=1.0
NUM_BITS=1024

if [ -z "$NUM_PROCESSES" ] || [ -z "$NUM_CLUSTERS" ]; then
  echo "Usage: ./run_pipeline.sh <num_processes> <num_clusters>"
  exit 1
fi

echo "Starting pipeline with:"
echo " - Processes: $NUM_PROCESSES"
echo " - Clusters:  $NUM_CLUSTERS"

# === STEP 1: Fingerprint Generation ===
echo "=== Step 1: Generating Fingerprints ==="
python3 FP_generation_main.py \
  --input_dir "$SMILES_DIR" \
  --output_dir "$FINGERPRINTS_DIR" \
  --nBits "$NUM_BITS"
  --num_processes "$NUM_PROCESSES"

# === STEP 2: Clustering + Pickle Generation ===
echo "=== Step 2: FAISS Clustering and PKL Creation ==="
python3 cluster_drug_main.py \
  --input_dir "$FINGERPRINTS_DIR"\
  --smiles_dir "$SMILES_DIR"\
  --output_dir "$CLUSTERS_DIR"\
  --sample_fraction "$SAMPLE_FRACTION"\
  --num_processes "$NUM_PROCESSES" \
  --n_clusters "$NUM_CLUSTERS"

# === STEP 3: Export Cluster Data ===
echo "=== Step 3: Exporting Cluster Data ==="
python3 create_cluster_MW.py \
  --smiles_dir "$SMILES_DIR"\
  --fingerprint_dir "$FINGERPRINTS_DIR"\
  --cluster_dir "$CLUSTERS_DIR"

  

echo "?? Pipeline completed successfully."
