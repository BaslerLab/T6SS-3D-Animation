# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Download the 10 RCSB PDB mmCIF structures required to build coarse-grained molecular templates."""

import os
import urllib.request

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
PDB_DIR = os.environ.get("T6SS_PDB_DIR", os.path.join(DATA_DIR, "pdb"))

PDB_IDS = {
    "5mxn": "Extended Vibrio cholerae VipA/VipB sheath + Hcp tube (3.7 A cryo-EM)",
    "3j9g": "Contracted Vibrio cholerae VipA/VipB sheath (3.5 A cryo-EM)",
    "6ixh": "Enteroaggregative E. coli C5 TssJLM trans-envelope membrane complex",
    "6giy": "Enteroaggregative E. coli TssK6-TssF2-TssG1 baseplate wedge",
    "4mtk": "Pseudomonas aeruginosa VgrG1 trimeric puncturing spike",
    "4jiv": "Vibrio cholerae VCA0105 PAAR sharp tip complexed with gp5 beta-prism",
    "6dju": "Hexameric ClpB/ClpV AAA+ ATPase remodelase ring",
    "4uqx": "Vibrio cholerae ClpV N-terminal domain bound to VipB peptide",
    "6hs5": "Aeromonas hydrophila TssA dodecameric polymerization cap",
    "4ybb": "Escherichia coli 70S ribosome crystal structure (30S + 50S)",
}


def main():
    os.makedirs(PDB_DIR, exist_ok=True)
    print("RCSB PDB Usage Policy: https://www.rcsb.org/pages/usage-policy (CC0 1.0)")
    for pid, desc in PDB_IDS.items():
        fname = f"pdb_0000{pid.lower()}.cif.gz"
        dst = os.path.join(PDB_DIR, fname)
        if os.path.exists(dst) and os.path.getsize(dst) > 1000:
            print(f"[skip] {fname} already exists ({os.path.getsize(dst)} bytes)")
            continue
        url = f"https://files.rcsb.org/download/{pid.upper()}.cif.gz"
        print(f"[fetch] {url} -> {dst} ({desc})")
        urllib.request.urlretrieve(url, dst)
    print("DONE: All 10 mmCIF files ready in", PDB_DIR)


if __name__ == "__main__":
    main()
