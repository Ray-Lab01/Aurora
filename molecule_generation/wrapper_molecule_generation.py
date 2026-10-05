# -*- coding: utf-8 -*-
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from molecule_generation import morph_bidirectional

# Input and output paths
input_csv = "PPAR_gamma_ag_ant.csv"
output_dir = "PPAR_properties"
log_file = os.path.join(output_dir, "time_log_GPCR.csv")
os.makedirs(output_dir, exist_ok=True)

# Sanitize ligand names for safe file naming
def safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)

# Worker function to process one ligand pair
def process_pair(row: dict) -> tuple:
    lig1 = row["LIG1"].strip()
    lig2 = row["LIG2"].strip()
    smi1 = row["smiles1"].strip()
    smi2 = row["smiles2"].strip()

    output_csv = os.path.join(
        output_dir,
        f"{safe_name(lig1)}_{safe_name(lig2)}_exported.csv"
    )

    start_time = time.time()
    try:
        morph_bidirectional(smi1, smi2, csv_path=output_csv)
        status = "SUCCESS"
    except Exception as e:
        status = f"FAILED: {e}"
    elapsed = time.time() - start_time

    return (lig1, lig2, status, f"{elapsed:.2f}")

def main():
    # Read ligand pairs
    with open(input_csv, "r", newline="") as f:
        reader = csv.DictReader(f, delimiter=",")
        rows = list(reader)

    num_workers = 4
    print(f"Starting parallel processing with {num_workers} workers...")
    print(f"Found {len(rows)} ligand pairs to process.\n")

    results = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(process_pair, row) for row in rows]
        for future in as_completed(futures):
            lig1, lig2, status, elapsed = future.result()
            print(f"{lig1} vs {lig2}: {status} (time: {elapsed}s)")
            results.append((lig1, lig2, status, elapsed))

    # Write log file
    with open(log_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Ligand1", "Ligand2", "Status", "Time_sec"])
        writer.writerows(results)

    print(f"\nLog file written to {log_file}")

if __name__ == "__main__":
    main()
