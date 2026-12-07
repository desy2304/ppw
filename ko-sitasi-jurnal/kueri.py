
# =============================================================================
# kueri.py — Kueri pencarian SLR
# Topik: Unified Named Entity Recognition
#        as Word-Word Relation Classification
# =============================================================================

TAHUN_MULAI = 2021
TAHUN_AKHIR = 2026


# --- Query Boolean utama ---
QUERY_1 = (
    '("named entity recognition" OR "NER" OR "unified NER") '
    'AND '
    '("W2NER" OR "word-word relation" OR "word pair classification")'
)

QUERY_2 = (
    '("named entity recognition" OR "NER") '
    'AND '
    '("nested NER" OR "discontinuous NER") '
    'AND '
    '("deep learning" OR "neural network" OR "BERT" OR "Transformer")'
)

QUERY_BOOLEAN = f"({QUERY_1}) OR ({QUERY_2})"


# --- Scopus ---
SCOPUS = (
    f"TITLE-ABS-KEY({QUERY_BOOLEAN}) "
    'AND (DOCTYPE(ar) OR DOCTYPE(cp)) '
    'AND LANGUAGE(english)'
)


# --- Web of Science ---
WOS = f"TS=({QUERY_BOOLEAN})"


# --- ScienceDirect ---
SCIENCEDIRECT = [
    {
        "title": (
            '"named entity recognition" OR "NER" '
            'OR "unified NER"'
        ),
        "qs": (
            '"W2NER" OR "word-word relation" '
            'OR "word pair classification"'
        ),
    },
    {
        "title": (
            '"named entity recognition" OR "NER"'
        ),
        "qs": (
            '("nested NER" OR "discontinuous NER") '
            'AND '
            '("deep learning" OR "BERT" OR "Transformer")'
        ),
    },
]
