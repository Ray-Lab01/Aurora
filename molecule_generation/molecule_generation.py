from rdkit import RDLogger, Chem, DataStructs
from rdkit.Chem import RWMol, rdFMCS, SanitizeFlags, rdmolops
from rdkit.Chem.Draw import MolsToGridImage
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import Descriptors, Crippen, QED, rdMolDescriptors
from molvs import Standardizer
from IPython.display import display, Markdown
import sascorer
import os, urllib.request, csv, random
from itertools import combinations

BEAM_SIZE     = 20
EPSILON       = 0.15
RANK_CUTOFF   = 500
MAX_STEPS     = 100
SIM_THRESHOLD = 95.0
ALPHA = 1.5
BETA  = 4.0

CSV_PATH = r"X:\Projects\IP\Multiple_Iteration\explored_molecules.csv"
SOURCE = "N[S](=O)(=O)N[C@H]1CC[C@@]2([C@H]1CC(=C2c3ccccc3)CCCCCCCCCC(O)=O)C(=C)c4ccccc4"
TARGET = "CN(C)c1ccc(cc1)[C@H]2C[C@@]3(C)[C@@H](CC[C@@]3(O)C#CC(C)(C)C)[C@@H]4CCC5=CC(=O)CCC5=C24"

RDLogger.DisableLog('rdApp.*')
standardizer = Standardizer()

FPSCORES = os.path.join(Chem.RDConfig.RDDataDir, 'fpscores.pkl.gz')
if not os.path.exists(FPSCORES):
    urllib.request.urlretrieve(
        'https://github.com/rdkit/rdkit/raw/master/Contrib/SA_Score/fpscores.pkl.gz',
        FPSCORES
    )


# -------------------- BASIC UTILITIES --------------------

def compute_descriptors(mol):
    return {
        'logp': round(Crippen.MolLogP(mol), 4),
        'tpsa': round(rdMolDescriptors.CalcTPSA(mol), 4),
        'qed':  round(QED.qed(mol), 4),
        'mw':   round(Descriptors.MolWt(mol), 4)
    }


def get_fp(mol):
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)


def validate_smiles(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        raise ValueError(f"? Could not parse SMILES: '{smiles}'")
    mol = standardizer.standardize(mol)
    Chem.SanitizeMol(mol, SanitizeFlags.SANITIZE_ALL)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    return mol


def safe_sanitize(rwm: RWMol) -> bool:
    try:
        Chem.SanitizeMol(rwm, SanitizeFlags.SANITIZE_ALL)
        Chem.Kekulize(rwm, clearAromaticFlags=True)
        return True
    except:
        return False


def fingerprint_similarity(m1: Chem.Mol, m2: Chem.Mol) -> float:
    return DataStructs.TanimotoSimilarity(get_fp(m1), get_fp(m2)) * 100


# -------------------- CORE IDENTIFICATION --------------------

def seed_core_by_smarts(m1, m2, smarts_list):
    for sm in smarts_list:
        patt = Chem.MolFromSmarts(sm)
        if not patt:
            continue
        a1 = m1.GetSubstructMatch(patt)
        a2 = m2.GetSubstructMatch(patt)
        if a1 and a2:
            return {a2[i]: a1[i] for i in range(len(a1))}
    return {}


def try_murcko_core(m1, m2):
    s1 = MurckoScaffold.GetScaffoldForMol(m1)
    a1 = m1.GetSubstructMatch(s1)
    a2 = m2.GetSubstructMatch(s1)
    if not a1 or not a2 or len(a1) < 5:
        return {}
    rings = s1.GetRingInfo().AtomRings()
    if not any(len(r) in (5, 6) for r in rings):
        return {}
    return {a2[i]: a1[i] for i in range(len(a1))}


def strict_mcs(m1, m2):
    return rdFMCS.FindMCS(
        [m1, m2],
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrder,
        matchValences=True,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        matchChiralTag=False,
        timeout=500
    )


# -------------------- CORE TRANSFORMATION --------------------

def apply_prune(rwm, core_map, new_map, target):
    inv = {v: k for k, v in core_map.items()}
    inv.update({v: k for k, v in new_map.items()})
    for b in list(rwm.GetBonds()):
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ti, tj = inv.get(i), inv.get(j)
        if ti is not None and tj is not None and not target.GetBondBetweenAtoms(ti, tj):
            rwm.RemoveBond(i, j)
    keep = set(inv.keys())
    for idx in sorted(set(range(rwm.GetNumAtoms())) - keep, reverse=True):
        rwm.RemoveAtom(idx)
        for d in (core_map, new_map):
            for k, v in list(d.items()):
                if v > idx:
                    d[k] = v - 1
                elif v == idx:
                    del d[k]
    Chem.SanitizeMol(rwm, SanitizeFlags.SANITIZE_ALL)
    Chem.Kekulize(rwm, clearAromaticFlags=True)


def apply_add_atom(rwm: RWMol, symbol: str, neighbors: list, types: list) -> int:
    idx = rwm.AddAtom(Chem.Atom(symbol))
    for nb, bt in zip(neighbors, types):
        rwm.AddBond(idx, nb, bt)
    if not safe_sanitize(rwm):
        smi = Chem.MolToSmiles(Chem.Mol(rwm))
        raise RuntimeError(f"Invalid addition: '{symbol}', SMILES={smi}")
    return idx


def verify_core_invariance(rwm, core_ref, core_map):
    for tgt_idx, core_idx in core_map.items():
        if rwm.GetAtomWithIdx(core_idx).GetSymbol() != core_ref.GetAtomWithIdx(core_idx).GetSymbol():
            raise AssertionError(f"Core atom {core_idx} mutated")
    for i, j in combinations(core_map.values(), 2):
        b_ref = core_ref.GetBondBetweenAtoms(i, j)
        b_now = rwm.GetMol().GetBondBetweenAtoms(i, j)
        if (b_ref is None) ^ (b_now is None):
            raise AssertionError(f"Core bond {i}-{j} changed presence")
        if b_ref and b_now:
            if b_ref.GetIsAromatic() or b_now.GetIsAromatic():
                continue
            if b_ref.GetBondType() != b_now.GetBondType():
                continue


# -------------------- BEAM SEARCH --------------------

def beam_search(base, mol1, mol2, core_map, mapping_new, adj, core_ref,
                writer, seen, direction, path_id_start=1):

    fp_tgt = get_fp(mol2)
    fp_src = get_fp(mol1)
    stop_reason = 'none'
    next_path_id = path_id_start

    base_fp = get_fp(Chem.Mol(base))
    sim_t0  = DataStructs.TanimotoSimilarity(base_fp, fp_tgt) * 100
    sa0     = sascorer.calculateScore(base)
    comp0   = ALPHA * sim_t0 - BETA * sa0

    beam = [{
        'rwm':      base,
        'map':      mapping_new,
        'vis':      set(core_map.keys()),
        'score':    comp0,
        'path_id':  path_id_start
    }]

    for step in range(1, MAX_STEPS + 1):
        children = []

        for st in beam:
            parent_id  = st['path_id']
            first_child = True
            rwm, old_map, vis = st['rwm'], st['map'], st['vis']
            frontier = set().union(*(adj[i] - vis for i in vis))

            for tgt in frontier:
                cand = RWMol(rwm)
                neighs, types = [], []
                for nb in adj[tgt]:
                    idx = core_map.get(nb) or old_map.get(nb)
                    if idx is not None:
                        neighs.append(idx)
                        types.append(mol2.GetBondBetweenAtoms(tgt, nb).GetBondType())
                try:
                    new_idx = apply_add_atom(
                        cand, mol2.GetAtomWithIdx(tgt).GetSymbol(), neighs, types
                    )
                except:
                    continue

                if len(rdmolops.GetMolFrags(cand)) > 1:
                    continue

                verify_core_invariance(cand, core_ref, core_map)

                new_map = old_map.copy()
                new_map[tgt] = new_idx

                fp_c  = get_fp(Chem.Mol(cand))
                sim_s = DataStructs.TanimotoSimilarity(fp_c, fp_src) * 100
                sim_t = DataStructs.TanimotoSimilarity(fp_c, fp_tgt) * 100
                sa    = sascorer.calculateScore(cand)
                comp  = ALPHA * sim_t - BETA * sa

                smi = Chem.MolToSmiles(Chem.Mol(cand), canonical=True, isomericSmiles=True)

                pid = parent_id if first_child else next_path_id
                if not first_child:
                    next_path_id += 1
                first_child = False

                if smi not in seen:
                    seen.add(smi)
                    desc = compute_descriptors(Chem.Mol(cand))
                    writer.writerow({
                        'smiles':     smi,
                        'sa_score':   f"{sa:.4f}",
                        'sim_source': f"{sim_s:.2f}",
                        'sim_target': f"{sim_t:.2f}",
                        'comp_score': f"{comp:.2f}",
                        'logp':       desc['logp'],
                        'tpsa':       desc['tpsa'],
                        'qed':        desc['qed'],
                        'mw':         desc['mw'],
                        'path_id':    pid,
                        'direction':  direction,
                        'role':       'intermediate',
                        'method':     'beam'
                    })

                if sim_t >= SIM_THRESHOLD:
                    stop_reason = f"threshold {sim_t:.2f}%"
                    break

                children.append({
                    'rwm':     cand,
                    'map':     new_map,
                    'vis':     vis | {tgt},
                    'score':   comp,
                    'path_id': pid
                })

            if stop_reason.startswith('threshold'):
                break

        if stop_reason.startswith('threshold'):
            print(f"? Hit {sim_t:.2f}% similarity at step {step}; stopping beam search.")
            break

        if not children:
            stop_reason = 'exhausted'
            print("?? No more children; stopping beam search.")
            break

        children.sort(key=lambda x: x['score'], reverse=True)
        keep     = int((1 - EPSILON) * BEAM_SIZE)
        new_beam = children[:keep]
        pool     = children[:RANK_CUTOFF]
        extra    = BEAM_SIZE - len(new_beam)
        if extra > 0 and len(pool) > len(new_beam):
            new_beam += random.sample(pool[len(new_beam):], extra)
        beam = new_beam

        if step % 100 == 0:
            print(f"Step {step}: beam={len(beam)}, logged={len(seen)}")
    else:
        stop_reason = 'max_steps'
        print("?? MAX_STEPS reached; stopping beam search.")

    return stop_reason, next_path_id


# -------------------- BFS FALLBACK --------------------

def add_atoms_bfs(rwm, mol1, mol2, core_map, mapping_new,
                  visited, frontier, adj, writer, seen, direction):

    while frontier:
        tgt  = frontier.pop()
        atom = mol2.GetAtomWithIdx(tgt)

        neighs, bts = [], []
        for nb in adj[tgt]:
            idx = core_map.get(nb, mapping_new.get(nb))
            if idx is not None:
                neighs.append(idx)
                bts.append(mol2.GetBondBetweenAtoms(tgt, nb).GetBondType())

        cand = RWMol(rwm)
        try:
            new_idx = apply_add_atom(cand, atom.GetSymbol(), neighs, bts)
        except:
            continue

        mol_now = Chem.Mol(cand)
        sa      = sascorer.calculateScore(mol_now)
        sim_s   = fingerprint_similarity(mol_now, mol1)
        sim_t   = fingerprint_similarity(mol_now, mol2)
        comp    = ALPHA * sim_t - BETA * sa
        smi     = Chem.MolToSmiles(mol_now, canonical=True, isomericSmiles=True)

        if smi not in seen:
            seen.add(smi)
            desc = compute_descriptors(mol_now)
            writer.writerow({
                'smiles':     smi,
                'sa_score':   f"{sa:.4f}",
                'sim_source': f"{sim_s:.2f}",
                'sim_target': f"{sim_t:.2f}",
                'comp_score': f"{comp:.2f}",
                'logp':       desc['logp'],
                'tpsa':       desc['tpsa'],
                'qed':        desc['qed'],
                'mw':         desc['mw'],
                'path_id':    0,
                'direction':  direction,
                'role':       'intermediate',
                'method':     'bfs'
            })

        rwm = cand
        mapping_new[tgt] = new_idx
        visited.add(tgt)
        for nb in adj[tgt]:
            if nb not in visited:
                frontier.add(nb)

    return rwm


# -------------------- MAIN PIPELINE --------------------

def morph_direction(src_smi, tgt_smi, writer, seen, direction, path_id_start=1):

    mol1 = validate_smiles(src_smi)
    mol2 = validate_smiles(tgt_smi)

    display(Markdown(f"## Converting\n**{src_smi}** ? **{tgt_smi}**"))
    display(MolsToGridImage([mol1, mol2], legends=['Source', 'Target'],
                            molsPerRow=2, subImgSize=(200, 200)))
    display(Markdown(
        f"**SA(src):** {sascorer.calculateScore(mol1):.2f}   "
        f"**SA(tgt):** {sascorer.calculateScore(mol2):.2f}"
    ))

    # --- Log source ---
    sa_src = sascorer.calculateScore(mol1)
    sim_t  = fingerprint_similarity(mol1, mol2)
    comp   = ALPHA * sim_t - BETA * sa_src
    desc   = compute_descriptors(mol1)
    writer.writerow({
        'smiles':     src_smi,
        'sa_score':   f"{sa_src:.4f}",
        'sim_source': "100.00",
        'sim_target': f"{sim_t:.2f}",
        'comp_score': f"{comp:.2f}",
        'logp':       desc['logp'],
        'tpsa':       desc['tpsa'],
        'qed':        desc['qed'],
        'mw':         desc['mw'],
        'path_id':    0,
        'direction':  direction,
        'role':       'source',
        'method':     '-'
    })

    # --- Core detection ---
    core_map = seed_core_by_smarts(mol1, mol2, ['c1ccccc1', 'n1ccccc1', 'CCCCCC'])
    method   = 'SMARTS' if core_map else None

    if not core_map:
        core_map = try_murcko_core(mol1, mol2)
        method   = 'Murcko' if core_map else None

    if not core_map:
        mcs = strict_mcs(mol1, mol2)
        if mcs.canceled or mcs.numAtoms == 0:
            raise ValueError("? No core could be established.")
        core     = Chem.MolFromSmarts(mcs.smartsString)
        m1m      = mol1.GetSubstructMatch(core)
        m2m      = mol2.GetSubstructMatch(core)
        core_map = {m2m[i]: m1m[i] for i in range(len(m1m))}
        method   = 'Strict MCS'

    display(Markdown(f"**Core method:** {method}, **size:** {len(core_map)} atoms"))

    # --- Prune source to core ---
    base        = RWMol(mol1)
    mapping_new = {}
    apply_prune(base, core_map, mapping_new, mol2)

    display(Markdown("**Pruned to core**"))
    display(MolsToGridImage([Chem.Mol(base)], molsPerRow=1, subImgSize=(200, 200)))

    # --- Log core ---
    core_mol = Chem.Mol(base)
    core_smi = Chem.MolToSmiles(core_mol, canonical=True, isomericSmiles=True)
    sa_core  = sascorer.calculateScore(core_mol)
    sim_s    = fingerprint_similarity(core_mol, mol1)
    sim_t    = fingerprint_similarity(core_mol, mol2)
    comp     = ALPHA * sim_t - BETA * sa_core
    desc     = compute_descriptors(core_mol)
    writer.writerow({
        'smiles':     core_smi,
        'sa_score':   f"{sa_core:.4f}",
        'sim_source': f"{sim_s:.2f}",
        'sim_target': f"{sim_t:.2f}",
        'comp_score': f"{comp:.2f}",
        'logp':       desc['logp'],
        'tpsa':       desc['tpsa'],
        'qed':        desc['qed'],
        'mw':         desc['mw'],
        'path_id':    0,
        'direction':  direction,
        'role':       'core',
        'method':     '-'
    })

    core_ref = Chem.Mol(base)

    # --- Build adjacency graph of target ---
    adj = {a.GetIdx(): set() for a in mol2.GetAtoms()}
    for b in mol2.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[i].add(j)
        adj[j].add(i)

    # --- Beam search ---
    stop_reason, next_pid = beam_search(
        base, mol1, mol2, core_map, mapping_new.copy(), adj, core_ref,
        writer, seen, direction, path_id_start
    )

    # --- BFS fallback if beam didn't reach threshold ---
    if not stop_reason.startswith('threshold'):
        print("\nRunning BFS to collect every possible intermediate\n")
        visited  = set(core_map.keys())
        frontier = set().union(*(adj[i] - visited for i in visited))
        final_rwm = add_atoms_bfs(
            base, mol1, mol2, core_map, mapping_new, visited, frontier, adj,
            writer, seen, direction
        )
    else:
        print("? Similarity threshold met  skipping BFS.")
        final_rwm = base

    final_mol = Chem.Mol(final_rwm)

    display(Markdown("### Generated vs Target"))
    display(MolsToGridImage([final_mol, mol2],
                            legends=["Generated", "Target"],
                            molsPerRow=2, subImgSize=(400, 400)))
    display(Markdown(
        f"**Final SA:** {sascorer.calculateScore(final_mol):.2f}, "
        f"**Sim?Tgt:** {fingerprint_similarity(final_mol, mol2):.2f}%"
    ))

    verify_core_invariance(final_rwm, core_ref, core_map)
    print(f"\n Final SMILES: {Chem.MolToSmiles(final_mol, canonical=True, isomericSmiles=True)}")

    # --- Log target ---
    sa_tgt = sascorer.calculateScore(mol2)
    sim_s  = fingerprint_similarity(mol2, mol1)
    comp   = ALPHA * 100.0 - BETA * sa_tgt
    desc   = compute_descriptors(mol2)
    writer.writerow({
        'smiles':     tgt_smi,
        'sa_score':   f"{sa_tgt:.4f}",
        'sim_source': f"{sim_s:.2f}",
        'sim_target': "100.00",
        'comp_score': f"{comp:.2f}",
        'logp':       desc['logp'],
        'tpsa':       desc['tpsa'],
        'qed':        desc['qed'],
        'mw':         desc['mw'],
        'path_id':    0,
        'direction':  direction,
        'role':       'target',
        'method':     '-'
    })

    return stop_reason, next_pid


def morph_bidirectional(smi1, smi2, csv_path):
    seen = set()

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'smiles', 'sa_score', 'sim_source', 'sim_target', 'comp_score',
            'logp', 'tpsa', 'qed', 'mw',
            'path_id', 'direction', 'role', 'method'
        ])
        writer.writeheader()

        stop1, next_pid = morph_direction(smi1, smi2, writer, seen, "forward", path_id_start=1)
        stop2, _        = morph_direction(smi2, smi1, writer, seen, "reverse", path_id_start=next_pid)

    print(f"\n? All done. Logged {len(seen)} unique intermediates to:\n  {csv_path}")


if __name__ == "__main__":
    morph_bidirectional(SOURCE, TARGET, CSV_PATH)