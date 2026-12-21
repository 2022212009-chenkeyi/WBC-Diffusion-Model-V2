"""Minimal class map for the WBCAtt+ adaptation of CytoDiff training."""

SUBSET_NAMES = {
    "matek": [
        "Basophil",
        "Erythroblast",
        "Eosinophil",
        "Smudge cell",
        "Atypical Lymphocyte",
        "Typical Lymphocyte",
        "Metamyelocyte",
        "Monoblast",
        "Monocyte",
        "Myelocyte",
        "Myeloblast",
        "Band Neutrophil",
        "Segmented Neutrophil",
        "Promyelocyte Bilobed",
        "Promyelocyte",
    ]
}

TEMPLATES_SMALL = {}
TEMPLATES_WBC = {}
PROMPTS_BY_CLASS = {name: "" for name in SUBSET_NAMES["matek"]}
