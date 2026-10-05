import os
import time
import numpy as np
import psutil
import gc
import argparse
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from multiprocessing import Pool, cpu_count

# === Convert SMILES to fingerprint ===
def smiles_to_fp(smiles, nBits):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=nBits)
    arr = np.zeros((nBits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

# === Process a single file ===
def process_file(args):
    filename, input_dir, output_dir, nBits = args
    base_name = os.path.splitext(filename)[0]
    npy_out = os.path.join(output_dir, f"{base_name}_fps.npy")
    ids_out = os.path.join(output_dir, f"{base_name}_ids.csv")

    if os.path.exists(npy_out) and os.path.exists(ids_out):
        print(f"[SKIP] Already processed: {filename}")
        return

    filepath = os.path.join(input_dir, filename)
    fps = []
    valid_ids = []

    try:
        with open(filepath, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                smi = parts[0]
                zinc_id = parts[-1].replace('"', '')
                arr = smiles_to_fp(smi, nBits)
                if arr is not None:
                    fps.append(arr)
                    valid_ids.append(zinc_id)
    except Exception as e:
        print(f"[ERROR] Failed to read/process {filename}: {e}")
        return

    if fps:
        fp_array = np.array(fps, dtype=np.float32)
        np.save(npy_out, fp_array)

        try:
            with open(ids_out, 'w') as f_out:
                for zid in valid_ids:
                    f_out.write(f"{zid}\n")
            print(f"[OK] Processed {filename} -> {len(fps)} fingerprints")
        except Exception as e:
            print(f"[ERROR] Failed to write IDs for {filename}: {e}")
    else:
        print(f"[WARN] No valid fingerprints in {filename}")

    del fps, valid_ids
    if 'fp_array' in locals():
        del fp_array
    gc.collect()

# === Monitor RAM usage ===
def get_memory_usage():
    mem = psutil.virtual_memory()
    used_gb = (mem.total - mem.available) / (1024 ** 3)
    return f"{used_gb:.2f} GB used"

# === Main driver ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SMILES to Morgan Fingerprints")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing input .txt files")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save output fingerprint and ID files")
    parser.add_argument("--nBits", type=int, default=1024, help="Number of bits for fingerprint (default: 1024)")
    parser.add_argument("--num_processes", type=int, default=min(8, cpu_count()), help="Number of processes to use")

    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    nBits = args.nBits
    num_processes = args.num_processes

    os.makedirs(output_dir, exist_ok=True)

    start_time = time.time()
    print(f" Starting fingerprint generation using {num_processes} cores...")
    print(f" Input directory: {input_dir}")
    print(f" Output directory: {output_dir}")

    all_files = [f for f in os.listdir(input_dir) if f.endswith(".txt")]
    print(f" {len(all_files)} files found in total.\n")

    # Prepare args for each file
    file_args = [(f, input_dir, output_dir, nBits) for f in all_files]

    with Pool(processes=num_processes) as pool:
        pool.map(process_file, file_args)

    end_time = time.time()
    elapsed_min = (end_time - start_time) / 60
    print(f"\nAll fingerprint files written to: {output_dir}")
    print(f"Total time taken: {elapsed_min:.2f} minutes")
    print(f"Final RAM usage: {get_memory_usage()}")
