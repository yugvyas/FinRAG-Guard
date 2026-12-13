"""Finance-safe text utilities: normalisation, sentence splitting and tokenising.

Generic sentence splitters break "$1.2 billion", "Apple Inc. reported" and "the U.S. market"
into fragments, which wrecks both chunking and claim extraction. Everything in the project that
needs sentences or tokens goes through this module.
"""

from __future__ import annotations

import re
import unicodedata

# --------------------------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------------------------

_CHAR_MAP = str.maketrans(
    {
        "\u00a0": " ",  # no-break space
        "\u2007": " ",  # figure space
        "\u202f": " ",  # narrow no-break space
        "\u2009": " ",  # thin space
        "\u200b": "",  # zero-width space
        "\ufeff": "",  # byte-order mark
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2212": "-",  # minus sign
    }
)
_SPACES = re.compile(r"[ \t\r\f\v]+")
_SPACE_AROUND_NEWLINE = re.compile(r" *\n *")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """NFKC-normalise, map NBSPs/curly quotes/dashes to ASCII, collapse runs of whitespace.

    Single and double newlines are kept (they separate table rows and paragraphs); three or more
    collapse to two.
    """
    text = unicodedata.normalize("NFKC", text).translate(_CHAR_MAP)
    text = _SPACES.sub(" ", text)
    text = _SPACE_AROUND_NEWLINE.sub("\n", text)
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------------------------
# Sentence splitting
# --------------------------------------------------------------------------------------------

# Words that end in a period but don't end a sentence (compared lower-case, without the dot).
ABBREVIATIONS: frozenset[str] = frozenset(
    {
        # corporate
        "inc", "corp", "co", "ltd", "llc", "plc", "bros", "assn", "dept", "intl",
        # titles
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "hon",
        # references
        "no", "nos", "vol", "fig", "figs", "p", "pp", "sec", "art", "ch", "ex", "approx",
        "est", "ref", "vs", "cf", "al",
        # months
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    }
)  # fmt: skip

# A candidate boundary: sentence punctuation, optional closing quotes/brackets, optional trailing
# citation markers like " [1]" or "[2, 3]", then whitespace. A period inside "$1.2" never
# matches because it is followed by a digit, not whitespace.
_BOUNDARY = re.compile(
    r"""
    [.!?]                           # terminator
    ["')\]]*                        # closing quotes / brackets
    (?:\s*\[\d+(?:\s*,\s*\d+)*\])*  # citations that belong to this sentence
    \s+                             # the gap to the next sentence
    """,
    re.VERBOSE,
)
# The word right before a period, including dotted initialisms like "U.S" or "e.g".
_LAST_WORD = re.compile(r"([A-Za-z][A-Za-z.&]*)\.$")
# Dotted initialisms: "U.S", "e.g", "i.e", "N.A", "L.P".
_INITIALISM = re.compile(r"^(?:[A-Za-z]\.)+[A-Za-z]$")
# What may start the next sentence: a capital, digit, quote, bracket or currency sign.
_SENTENCE_START = re.compile(r"""["'(\[$€£]?[A-Z0-9]""")
_TABLE_ROW = re.compile(r"\S\s*\|\s*\S")


def _is_false_boundary(before: str, after: str) -> bool:
    """True if the punctuation ending ``before`` does not end a sentence."""
    if not _SENTENCE_START.match(after):
        return True  # next text starts lower-case, e.g. "approx. three times"
    stripped = before.rstrip("\"')]")
    if not stripped.endswith("."):
        return False  # "!" and "?" always end a sentence
    m = _LAST_WORD.search(stripped)
    if not m:
        return False
    word = m.group(1).rstrip(".")
    if word.lower() in ABBREVIATIONS:
        return True
    if _INITIALISM.match(word):
        return True  # "U.S.", "e.g.", "N.A."
    # A lone capital initial, as in "John A. Smith".
    return len(word) == 1 and word.isupper()


def _split_paragraph(paragraph: str) -> list[str]:
    sentences: list[str] = []
    start = 0
    for m in _BOUNDARY.finditer(paragraph):
        # Text up to and including the terminator, used for the abbreviation test.
        up_to_terminator = paragraph[start : m.start() + 1]
        if _is_false_boundary(up_to_terminator, paragraph[m.end() :]):
            continue
        # The sentence keeps its closing quotes and citation markers.
        sentences.append(paragraph[start : m.end()].strip())
        start = m.end()
    tail = paragraph[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def is_table_row(line: str) -> bool:
    """True for a pipe-separated table row such as 'Revenue | 391,035 | 383,285'."""
    return bool(_TABLE_ROW.search(line))


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking on decimals, 'Inc.', 'U.S.' and the like.

    Each pipe-separated table row is returned as its own "sentence". Prose lines that are only
    separated by single newlines are joined back into one paragraph first.
    """
    out: list[str] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            out.extend(_split_paragraph(" ".join(paragraph)))
            paragraph.clear()

    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            flush()
        elif is_table_row(line):
            flush()
            out.append(line)
        else:
            paragraph.append(line)
    flush()
    return out


# --------------------------------------------------------------------------------------------
# Tokenising
# --------------------------------------------------------------------------------------------

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from", "had",
        "has", "have", "he", "her", "his", "i", "if", "in", "into", "is", "it", "its", "of",
        "on", "or", "our", "over", "she", "so", "than", "that", "the", "their", "them",
        "then", "there", "these", "they", "this", "those", "to", "under", "up", "was", "we",
        "were", "what", "when", "where", "which", "while", "who", "will", "with", "would",
        "you", "your"
    }
)  # fmt: skip

# Numbers ("391,035", "1.2", "(1,234)" -> "1234") or words with inner &, ' or - ("md&a",
# "non-gaap", "company's").
_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?|[a-z]+(?:[&'\-][a-z]+)*")


_VOWEL = re.compile(r"[aeiouy]")
# Irregular past tenses common in filings, mapped to the stem of their base verb.
_IRREGULAR = {"grew": "grow", "grown": "grow", "rose": "ris", "risen": "ris", "fell": "fall",
              "fallen": "fall", "sold": "sell", "paid": "pay", "spent": "spend", "made": "mak",
              "bought": "buy", "held": "hold", "led": "lead", "took": "tak", "taken": "tak",
              "gave": "giv", "given": "giv", "began": "begin", "begun": "begin"}  # fmt: skip
_KEEP_S = ("ss", "us", "is")  # business, status, analysis
_NO_UNDOUBLE = set("lsz")  # "fall"+"ing" stays "fall"; "plann"+"ed" → "plan"


def stem(token: str) -> str:
    """Conservative suffix stripping so word variants share one search term.

    Not a linguistic stemmer: it only has to map variants to the *same* string, e.g.
    employ / employed / employee / employees → "employ", increase / increased / increases →
    "increas", company / companies → "company". Numbers and tokens of 3 or fewer characters
    ("aws", "gas", "q4") are returned unchanged.
    """
    if token in _IRREGULAR:
        return _IRREGULAR[token]
    if len(token) <= 3 or not token.isalpha():
        return token
    word = token
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(_KEEP_S):
        word = word[:-1]
    for suffix in ("ing", "ed"):
        base = word[: -len(suffix)]
        if word.endswith(suffix) and len(base) >= 3 and _VOWEL.search(base):
            word = base
            if len(word) > 3 and word[-1] == word[-2] and word[-1] not in _NO_UNDOUBLE:
                word = word[:-1]
            break
    if word.endswith("ee") and len(word) > 4:
        word = word[:-2]  # employee → employ, guarantee → guarant
    elif word.endswith("e") and len(word) > 3:
        word = word[:-1]  # increase → increas (matches increased → increas), rise → ris
    return word


def tokenize(text: str, *, drop_stopwords: bool = False, stem_words: bool = False) -> list[str]:
    """Lower-case tokens for BM25 and lexical overlap. Thousands separators are removed.

    ``stem_words`` applies :func:`stem` after stopword removal (used by the search index).
    """
    # Thousands separators go; so does a possessive "'s" ("apple's" matches "apple").
    tokens = [t.replace(",", "").removesuffix("'s") for t in _TOKEN.findall(text.lower())]
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stem_words:
        tokens = [stem(t) for t in tokens]
    return tokens


# Abbreviations analysts type but filings mostly spell out. Expanded in queries only.
FINANCE_ABBREVIATIONS: dict[str, str] = {
    "eps": "earnings per share",
    "r&d": "research and development",
    "sg&a": "selling, general and administrative",
    "capex": "capital expenditures",
    "opex": "operating expenses",
    "fcf": "free cash flow",
    "nii": "net interest income",
    "cogs": "cost of goods sold",
    "d&a": "depreciation and amortization",
    "yoy": "year over year",
}
# Whole-word, case-insensitive: "EPS" and "eps" match, "steps" and "R&D-related" don't.
_ABBREVIATION = re.compile(
    r"(?<![\w&])(" + "|".join(re.escape(k) for k in FINANCE_ABBREVIATIONS) + r")(?![\w&-])",
    re.IGNORECASE,
)


def expand_abbreviations(query: str) -> str:
    """Append the spelled-out form after each known abbreviation.

    >>> expand_abbreviations("Apple diluted EPS in FY24")
    'Apple diluted EPS (earnings per share) in FY24'
    """
    return _ABBREVIATION.sub(
        lambda m: f"{m.group(0)} ({FINANCE_ABBREVIATIONS[m.group(0).lower()]})", query
    )


_CITATION = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")


def extract_citations(sentence: str) -> tuple[str, list[int]]:
    """Strip ``[n]`` / ``[n, m]`` markers from a sentence and return them in order, de-duplicated.

    >>> extract_citations("Revenue rose 8% [1][3].")
    ('Revenue rose 8%.', [1, 3])
    """
    cited: list[int] = []
    for m in _CITATION.finditer(sentence):
        for n in m.group(1).split(","):
            value = int(n)
            if value not in cited:
                cited.append(value)
    cleaned = _CITATION.sub("", sentence).strip()
    return cleaned, cited
