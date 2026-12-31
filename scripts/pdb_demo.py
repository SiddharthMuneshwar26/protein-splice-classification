"""Parse a PDB structure file with Biopython and compute verifiable facts.

Deliberately modest in scope.  This project is sequence-based; this script
exists to show that structure files are not a black box -- what a PDB entry
contains, how to walk its hierarchy, and how to compute a geometric quantity
whose correctness can be checked against the published literature.

The entry used by default is **1UBQ** (human ubiquitin, 1.8 A X-ray), which is
small, famously well characterised, and has a documented secondary structure,
so every number this script prints can be checked.

Run::

    python scripts/pdb_demo.py              # default entry from config.yaml
    python scripts/pdb_demo.py --entry 4HHB # haemoglobin: 4 chains
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.config import ensure_dirs, load_config  # noqa: E402


def fetch_structure(entry_id: str, out_dir: Path):
    """Download (and cache) a PDB entry, then parse it.

    ``PDBList`` writes ``pdb<id>.ent`` into a lower-cased subdirectory; we hand
    it one directory and let it do so, then parse whatever file it produced.
    """
    from Bio.PDB import MMCIFParser, PDBList, PDBParser

    out_dir.mkdir(parents=True, exist_ok=True)
    pdbl = PDBList(verbose=False)

    path = None
    fmt = None
    try:
        path = pdbl.retrieve_pdb_file(entry_id, pdir=str(out_dir), file_format="pdb")
        if path and Path(path).exists():
            fmt = "pdb"
    except Exception:  # noqa: BLE001
        path = None

    if not path or not Path(path).exists():
        # Many newer/larger entries are no longer distributed as legacy PDB
        # files at all -- mmCIF is the current canonical format.
        path = pdbl.retrieve_pdb_file(entry_id, pdir=str(out_dir), file_format="mmCif")
        fmt = "mmcif"

    parser = PDBParser(QUIET=True) if fmt == "pdb" else MMCIFParser(QUIET=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = parser.get_structure(entry_id, path)
    return structure, Path(path), fmt


def describe(structure, entry_id: str) -> dict:
    """Walk structure -> model -> chain -> residue -> atom and summarise."""
    from Bio.PDB.Polypeptide import is_aa

    info: dict = {"entry_id": entry_id, "n_models": 0, "chains": {}}
    model = next(structure.get_models())
    info["n_models"] = len(list(structure.get_models()))

    total_atoms = 0
    total_residues = 0
    waters = 0
    hetero = 0

    for chain in model:
        aa_residues = []
        chain_waters = 0
        chain_het = 0
        chain_atoms = 0
        for residue in chain:
            het_flag = residue.id[0]
            chain_atoms += len(list(residue.get_atoms()))
            if het_flag == "W":
                chain_waters += 1
            elif het_flag != " ":
                chain_het += 1
            elif is_aa(residue, standard=True):
                aa_residues.append(residue)

        info["chains"][chain.id] = {
            "standard_amino_acids": len(aa_residues),
            "water_molecules": chain_waters,
            "other_hetero_residues": chain_het,
            "atoms": chain_atoms,
        }
        total_atoms += chain_atoms
        total_residues += len(aa_residues)
        waters += chain_waters
        hetero += chain_het

    info["total_standard_residues"] = total_residues
    info["total_atoms"] = total_atoms
    info["total_waters"] = waters
    info["total_hetero_residues"] = hetero
    return info


def residue_composition(structure) -> dict:
    """Count standard amino acids across the first model."""
    from Bio.PDB.Polypeptide import is_aa

    counts: dict[str, int] = {}
    model = next(structure.get_models())
    for residue in model.get_residues():
        if residue.id[0] == " " and is_aa(residue, standard=True):
            counts[residue.get_resname()] = counts.get(residue.get_resname(), 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def geometry_checks(structure) -> dict:
    """Two geometric quantities whose expected values are known.

    * Consecutive CA-CA distance. In a polypeptide this is ~3.8 A, set by the
      planarity of the peptide bond -- a near-universal constant. If the mean
      is not close to 3.8, something is wrong with the parse (or there is a
      chain break, which is itself worth detecting).
    * Radius of gyration, a standard compactness measure for a folded domain.
    """
    model = next(structure.get_models())

    ca_coords: list[np.ndarray] = []
    for chain in model:
        for residue in chain:
            if residue.id[0] == " " and "CA" in residue:
                ca_coords.append(residue["CA"].get_coord())
    ca = np.array(ca_coords, dtype=np.float64)

    dists = np.linalg.norm(ca[1:] - ca[:-1], axis=1) if len(ca) > 1 else np.array([])
    # A gap > 4.5 A between consecutive CAs indicates unmodelled residues.
    breaks = int((dists > 4.5).sum()) if len(dists) else 0
    contiguous = dists[dists <= 4.5] if len(dists) else dists

    all_coords = np.array([a.get_coord() for a in model.get_atoms()
                           if a.element != "H"], dtype=np.float64)
    centre = all_coords.mean(axis=0)
    rg = float(np.sqrt(((all_coords - centre) ** 2).sum(axis=1).mean()))

    return {
        "n_ca_atoms": int(len(ca)),
        "mean_consecutive_ca_distance_angstrom": float(contiguous.mean()) if len(contiguous) else None,
        "std_consecutive_ca_distance_angstrom": float(contiguous.std()) if len(contiguous) else None,
        "expected_ca_ca_distance_angstrom": 3.8,
        "chain_breaks_detected": breaks,
        "radius_of_gyration_angstrom": rg,
        "max_ca_ca_distance_angstrom": float(np.linalg.norm(
            ca[:, None, :] - ca[None, :, :], axis=-1).max()) if len(ca) > 1 else None,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Biopython PDB structure demo.")
    p.add_argument("--entry", default=None, help="PDB ID (default: from config.yaml)")
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    entry_id = (args.entry or cfg["pdb"]["entry_id"]).upper()
    out_dir = Path(cfg["paths"]["data_raw"]) / "pdb"

    print("=" * 74)
    print(f"PDB STRUCTURE DEMO -- entry {entry_id}")
    print("=" * 74)

    structure, path, fmt = fetch_structure(entry_id, out_dir)
    print(f"\nparsed {path.name} ({fmt})")

    info = describe(structure, entry_id)
    print(f"\nModels in file: {info['n_models']}"
          "   (X-ray entries have 1; NMR entries have many)")
    print(f"Chains: {len(info['chains'])}")
    for cid, c in info["chains"].items():
        print(f"  chain {cid}: {c['standard_amino_acids']} standard residues, "
              f"{c['atoms']} atoms, {c['water_molecules']} waters, "
              f"{c['other_hetero_residues']} other hetero-residues")
    print(f"\nTotals: {info['total_standard_residues']} residues, "
          f"{info['total_atoms']} atoms, {info['total_waters']} waters")

    comp = residue_composition(structure)
    print(f"\nResidue composition ({len(comp)} distinct amino acids), most common first:")
    items = list(comp.items())
    for i in range(0, min(len(items), 20), 5):
        print("  " + "   ".join(f"{k} {v:>3}" for k, v in items[i : i + 5]))

    geo = geometry_checks(structure)
    print(f"\nGeometry:")
    print(f"  CA atoms: {geo['n_ca_atoms']}")
    print(f"  mean consecutive CA-CA distance: "
          f"{geo['mean_consecutive_ca_distance_angstrom']:.3f} +/- "
          f"{geo['std_consecutive_ca_distance_angstrom']:.3f} A "
          f"(expected ~{geo['expected_ca_ca_distance_angstrom']} A)")
    print(f"  chain breaks detected (CA-CA > 4.5 A): {geo['chain_breaks_detected']}")
    print(f"  radius of gyration: {geo['radius_of_gyration_angstrom']:.2f} A")
    print(f"  longest CA-CA distance: {geo['max_ca_ca_distance_angstrom']:.2f} A")

    out = {"structure": info, "composition": comp, "geometry": geo,
           "source_file": path.name, "format": fmt}
    dest = Path(cfg["paths"]["reports"]) / f"pdb_{entry_id}.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nresults -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
