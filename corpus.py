"""
VIP-Bio synthetic biomedical knowledge corpus.

Generates a deterministic corpus of fictional compound and protein knowledge
cards for a drug-discovery knowledge-base scenario. Each card is versioned (a
card can be revised), which is central to provenance: a receipt must pin not
just which source was used but which *version* of it.

No real compounds, proteins, or data are used. Everything is generated from a
fixed seed so the corpus (and therefore every experiment over it) is
reproducible byte-for-byte.

A "card" is the unit of retrieval and the unit of provenance. Each card has:
  doc_id      stable identifier (e.g. "BTX-4471")
  version     integer, bumped when the card is revised
  kind        "compound" | "protein"
  title       human-readable name
  text        the retrievable body (what the RAG embeds and retrieves)
  sha256      content hash of (doc_id, version, text) -> pinned in receipts
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, asdict

SEED = 20260216  # fixed: reproducible corpus

# --- controlled vocabularies for plausible, varied synthetic content ---
TARGETS = ["kinase BRK-1", "GPCR rho-7", "ion channel NaV-3", "protease CTS-B",
           "nuclear receptor NR4", "transporter SLC-22", "phosphatase PTP-9",
           "methyltransferase MT-5", "helicase HLC-2", "integrase ITG-4"]
MECHANISMS = ["competitive inhibition", "allosteric modulation", "covalent binding",
              "receptor agonism", "receptor antagonism", "enzyme induction",
              "channel blockade", "substrate mimicry", "degrader (PROTAC-like)",
              "partial agonism"]
TOX = ["hepatotoxicity at high dose", "mild QT prolongation", "no overt toxicity observed",
       "dose-limiting nephrotoxicity", "transient myelosuppression", "GI irritation",
       "reversible CNS depression", "photosensitivity", "cardiac off-target at >10 uM",
       "no genotoxic signal"]
INTERACTIONS = ["CYP3A4 substrate", "CYP2D6 inhibitor", "P-gp substrate",
                "UGT1A1 inhibitor", "OATP1B1 substrate", "no major CYP interaction",
                "induces CYP1A2", "plasma-protein-bound >95%"]
STAGES = ["hit", "lead", "lead-optimisation", "preclinical", "IND-enabling", "paused"]
PROTEIN_FN = ["signal transduction", "cell-cycle regulation", "ion homeostasis",
              "proteostasis", "transcriptional control", "membrane transport",
              "DNA repair", "metabolic regulation"]
PATHOLOGY = ["oncology (solid tumour)", "neurodegeneration", "inflammatory disease",
             "metabolic disorder", "rare genetic disease", "fibrosis"]


@dataclass
class Card:
    doc_id: str
    version: int
    kind: str
    title: str
    text: str

    def sha256(self) -> str:
        h = hashlib.sha256()
        h.update(self.doc_id.encode()); h.update(b"\x00")
        h.update(str(self.version).encode()); h.update(b"\x00")
        h.update(self.text.encode())
        return h.hexdigest()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sha256"] = self.sha256()
        return d


def _compound_card(rng: random.Random, idx: int, version: int) -> Card:
    cid = f"BTX-{4000 + idx}"
    target = rng.choice(TARGETS)
    mech = rng.choice(MECHANISMS)
    tox = rng.choice(TOX)
    inter = rng.sample(INTERACTIONS, k=2)
    stage = rng.choice(STAGES)
    potency = round(rng.uniform(0.5, 500), 1)
    text = (
        f"Compound {cid} is an internal small-molecule candidate. "
        f"Primary target: {target}. Proposed mechanism: {mech}. "
        f"Reported in vitro potency (IC50): {potency} nM. "
        f"Toxicology summary: {tox}. "
        f"ADME/interaction notes: {inter[0]}; {inter[1]}. "
        f"Current development stage: {stage}. "
        f"This record is maintained in the internal compound knowledge base."
    )
    title = f"Compound {cid}"
    return Card(doc_id=cid, version=version, kind="compound", title=title, text=text)


def _protein_card(rng: random.Random, idx: int, version: int) -> Card:
    pid = f"PRT-{700 + idx}"
    fn = rng.choice(PROTEIN_FN)
    path = rng.choice(PATHOLOGY)
    target_of = f"BTX-{4000 + rng.randint(0, 59)}"
    residues = rng.randint(180, 1200)
    text = (
        f"Protein {pid} is a fictional target protein of {residues} residues. "
        f"Primary function: {fn}. Associated pathology: {path}. "
        f"It is the stated primary target of internal candidate {target_of}. "
        f"Structural data and binding-site annotations are held in the internal "
        f"target knowledge base."
    )
    title = f"Protein {pid}"
    return Card(doc_id=pid, version=version, kind="protein", title=title, text=text)


def generate_corpus(n_compounds: int = 60, n_proteins: int = 20,
                    revised_fraction: float = 0.15) -> list[Card]:
    """Build the corpus. A fraction of cards are issued at version 2 to exercise
    version-aware provenance (the same doc_id can exist at different versions)."""
    rng = random.Random(SEED)
    cards: list[Card] = []
    for i in range(n_compounds):
        version = 2 if rng.random() < revised_fraction else 1
        # if revised, generate with a slightly different rng draw so text differs
        if version == 2:
            _ = rng.random()  # perturb stream
        cards.append(_compound_card(rng, i, version))
    for i in range(n_proteins):
        version = 2 if rng.random() < revised_fraction else 1
        if version == 2:
            _ = rng.random()
        cards.append(_protein_card(rng, i, version))
    return cards


def write_corpus(path: str = "corpus.jsonl", **kw) -> list[Card]:
    cards = generate_corpus(**kw)
    with open(path, "w") as f:
        for c in cards:
            f.write(json.dumps(c.to_dict()) + "\n")
    return cards


if __name__ == "__main__":
    cards = write_corpus()
    comp = sum(1 for c in cards if c.kind == "compound")
    prot = sum(1 for c in cards if c.kind == "protein")
    rev = sum(1 for c in cards if c.version == 2)
    print(f"corpus.jsonl: {len(cards)} cards ({comp} compounds, {prot} proteins, "
          f"{rev} at version 2)")
    print("\nExample compound card:")
    print(json.dumps(cards[0].to_dict(), indent=2)[:600])
    print("\nExample protein card:")
    print(json.dumps(next(c for c in cards if c.kind == 'protein').to_dict(), indent=2)[:500])
