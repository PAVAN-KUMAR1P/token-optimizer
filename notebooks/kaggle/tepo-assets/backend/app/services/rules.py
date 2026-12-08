"""Optimization rules for the Token-Efficient Prompt Optimizer.

This module defines *what* must survive compression and *which* safe edits may be
made before the model runs. It does not run any model and does not decide
acceptance; the rule validator (Phase 5) and acceptance engine (Phase 6) build on it.

Rule categories
---------------
A. Redundancy removal      pre_clean(): filler openings, wordy phrases, duplicate sentences
B. Grammar and clarity     left to the FLAN-T5 model; regex rewriting of grammar risks
                           changing meaning, so the validator checks the model output instead
C. Intent preservation     extract_requirements() / missing_requirements()
D. Constraint preservation extract_negations(), extract_conditions(), extract_restrictions()
E. Technical preservation  extract_numbers(), extract_technical_terms()
F. Format preservation     extract_formats(), extract_limits(), extract_style()
G. Token optimization      token_savings_ok()
Model safety               find_unsupported_characters()

Every check here is a heuristic. A check passing does not prove that meaning is
preserved; it only shows that one specific kind of loss was not detected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})

# A word: letters/digits/underscore, optionally joined by ' or - (don't, step-by-step).
_WORD_RE = re.compile(r"[A-Za-z0-9_]+(?:['\-][A-Za-z0-9_]+)*")

# Abbreviations that end with a dot but do not end a sentence.
_ABBREVIATIONS = ("e.g.", "i.e.", "vs.", "dr.", "mr.", "mrs.", "ms.", "approx.")


def normalize_text(text: str) -> str:
    """Replace curly quotes and collapse all whitespace to single spaces."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text).translate(_QUOTES)).strip()


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on . ! ? followed by a space, ignoring common abbreviations."""
    text = normalize_text(text)
    if not text:
        return []
    sentences, start = [], 0
    for m in re.finditer(r"[.!?]+(?=\s|$)", text):
        end = m.end()
        tail = text[start:end].lower()
        if tail.endswith(_ABBREVIATIONS):
            continue
        piece = text[start:end].strip()
        if piece:
            sentences.append(piece)
        start = end
    rest = text[start:].strip()
    if rest:
        sentences.append(rest)
    return sentences


def words(text: str) -> list[str]:
    """Lower-cased word tokens. Hyphenated words stay whole (step-by-step)."""
    return [w.lower() for w in _WORD_RE.findall(text.translate(_QUOTES))]


def stem(word: str) -> str:
    """Very small suffix stripper so that tip/tips and caching/cache compare equal.

    Deliberately crude: it only needs to make the same word in two prompts match.
    """
    w = word.lower().strip("'")
    if w.endswith("'s"):
        w = w[:-2]
    for suffix, min_len in (("ies", 5), ("ing", 6), ("ed", 5), ("es", 5), ("s", 4)):
        if w.endswith(suffix) and len(w) >= min_len and not w.endswith("ss"):
            w = w[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def _stems(text: str) -> set[str]:
    """Stems of every word, with hyphenated words also split into parts."""
    out: set[str] = set()
    for w in words(text):
        out.add(stem(w))
        if "-" in w:
            out.update(stem(p) for p in w.split("-") if p)
    return out


# ---------------------------------------------------------------------------
# Shared word lists
# ---------------------------------------------------------------------------

STOPWORDS = frozenset("""
a an the and or but nor so yet of to in on at by for from with into onto over about as
than then that this these those it its it's is are was were be been being am do does did
doing have has had having i me my mine we us our you your yours he she him her his they
them their there here what which who whom whose where why how all any both each few more
most other some such own same too very can could should would will shall may might must
also just really actually basically please kindly hi hello hey thanks thank make sure
want like need would like give keep let get one's if when whenever unless not no never
without don't doesn't didn't can't cannot won't avoid only always up out
because since while though although
dont doesnt didnt cant wont
""".split())

# Words that do not identify *what* a negation or condition is about.
_GENERIC_VERBS = frozenset(
    "use using used write writing include including add adding give make put have be do "
    "mention mentioning provide show say".split()
)
_INDEFINITES = frozenset("any anything anyone anybody something someone somebody".split())

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000}

# "one" used as a pronoun ("each one", "the one") is not a quantity.
_PRONOUN_ONE_BEFORE = frozenset("each this that which any the every no some another".split())


# ---------------------------------------------------------------------------
# A. Redundancy removal (applied before the model)
# ---------------------------------------------------------------------------

@dataclass
class CleanResult:
    text: str
    changes: list[str] = field(default_factory=list)


# Filler at the start of a sentence. Never removed when "not" follows ("Can you not ...").
_FILLER_OPENINGS = [
    (re.compile(r"^(?:hi|hello|hey)(?: there)?\s*[,!.]\s*", re.I), "greeting"),
    (re.compile(r"^(?:please|kindly)\s*,?\s+(?!not\b)", re.I), "politeness filler"),
    (re.compile(r"^(?:can|could|would|will) you(?: please)?\s+(?!not\b)", re.I), "question opener"),
    (re.compile(r"^i(?:'d| would) like you to\s+(?!not\b)", re.I), "'I would like you to'"),
    (re.compile(r"^i (?:want|need) you to\s+(?!not\b)", re.I), "'I want you to'"),
]

# Wordy phrase -> shorter phrase with the same meaning.
_WORDY_PHRASES = [
    (re.compile(r"\bin order to\b", re.I), "to"),
    (re.compile(r"\bdue to the fact that\b", re.I), "because"),
    (re.compile(r"\bin the event that\b", re.I), "if"),
    (re.compile(r"\bat this point in time\b", re.I), "now"),
    (re.compile(r"\beach and every\b", re.I), "every"),
    (re.compile(r"\bfirst and foremost\b", re.I), "first"),
    (re.compile(r"\bfor the purpose of\b", re.I), "for"),
    (re.compile(r"\b(?:basically|actually|literally),?\s+", re.I), ""),
]


def _capitalize_first(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def remove_filler_openings(sentence: str) -> tuple[str, list[str]]:
    """Strip greetings and polite openers from the start of one sentence."""
    changes = []
    changed = True
    while changed:  # "Hello, can you please ..." needs two passes
        changed = False
        for rx, label in _FILLER_OPENINGS:
            new = rx.sub("", sentence, count=1)
            if new != sentence and new.strip():
                if label == "question opener" and new.rstrip().endswith("?"):
                    new = new.rstrip()[:-1] + "."
                sentence, changed = _capitalize_first(new), True
                changes.append(f"removed {label}")
    return sentence, changes


def replace_wordy_phrases(text: str) -> tuple[str, list[str]]:
    """Replace known wordy phrases with shorter equivalents."""
    changes = []
    for rx, repl in _WORDY_PHRASES:
        new = rx.sub(repl, text)
        if new != text:
            changes.append(f"shortened '{rx.pattern}'")
            text = new
    return text, changes


def _sentence_key(sentence: str) -> str:
    return " ".join(words(sentence))


def remove_duplicate_sentences(sentences: list[str]) -> tuple[list[str], list[str]]:
    """Drop sentences whose words exactly repeat an earlier sentence."""
    seen, kept, changes = set(), [], []
    for s in sentences:
        key = _sentence_key(s)
        if key and key in seen:
            changes.append(f"removed duplicate sentence: {s!r}")
            continue
        seen.add(key)
        kept.append(s)
    return kept, changes


def pre_clean(text: str) -> CleanResult:
    """Apply the conservative redundancy rules. Meaning-bearing words are never removed.

    The validator later compares the *original* prompt with the final output, so any
    mistake made here is still caught.
    """
    text = normalize_text(text)
    if not text:
        return CleanResult("")
    changes: list[str] = []
    cleaned = []
    for s in split_sentences(text):
        s, c = remove_filler_openings(s)
        changes += c
        cleaned.append(s)
    cleaned, c = remove_duplicate_sentences(cleaned)
    changes += c
    out, c = replace_wordy_phrases(" ".join(cleaned))
    changes += c
    return CleanResult(normalize_text(out), changes)


# ---------------------------------------------------------------------------
# E. Numbers
# ---------------------------------------------------------------------------

_DIGIT_RE = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def _canonical_number(raw: str) -> str:
    value = raw.replace(",", "")
    if "." in value:
        value = value.rstrip("0").rstrip(".") or "0"
    return value


def _word_numbers(text: str) -> list[str]:
    """Convert runs of number words ("twenty-five", "two hundred") to digit strings."""
    tokens = re.findall(r"[a-z]+", text.lower().replace("-", " "))
    found, i = [], 0
    while i < len(tokens):
        t = tokens[i]
        if t in NUMBER_WORDS or (t in _SCALES and i > 0 and tokens[i - 1] == "a"):
            if t == "one" and i > 0 and tokens[i - 1] in _PRONOUN_ONE_BEFORE:
                i += 1
                continue
            total, current = 0, 0
            while i < len(tokens):
                tok = tokens[i]
                if tok in NUMBER_WORDS:
                    v = NUMBER_WORDS[tok]
                    tens_then_unit = current % 100 >= 20 and current % 10 == 0 and v < 10
                    after_scale = current > 0 and current % 100 == 0 and v < 100
                    if current and not (tens_then_unit or after_scale):
                        break  # "five six" is two numbers, not 11
                    current += v
                elif tok in _SCALES:
                    current = max(current, 1) * _SCALES[tok]
                    if _SCALES[tok] >= 1000:
                        total, current = total + current, 0
                elif (tok == "and" and i > 0 and tokens[i - 1] in _SCALES
                      and i + 1 < len(tokens) and tokens[i + 1] in NUMBER_WORDS):
                    pass  # "one hundred and five"
                else:
                    break
                i += 1
            found.append(str(total + current))
        else:
            i += 1
    return found


def extract_numbers(text: str) -> set[str]:
    """All quantities in the text as canonical digit strings ("five" and "5" both -> "5")."""
    text = normalize_text(text)
    return {_canonical_number(n) for n in _DIGIT_RE.findall(text)} | set(_word_numbers(text))


def missing_numbers(original: str, candidate: str) -> list[str]:
    return sorted(extract_numbers(original) - extract_numbers(candidate), key=_num_sort)


def added_numbers(original: str, candidate: str) -> list[str]:
    """Numbers that appear only in the candidate: a sign of invented content."""
    return sorted(extract_numbers(candidate) - extract_numbers(original), key=_num_sort)


def _num_sort(n: str) -> float:
    try:
        return float(n)
    except ValueError:
        return float("inf")


# ---------------------------------------------------------------------------
# F. Limits such as "under 250 words", "at least four rows", "between 50 and 70"
# ---------------------------------------------------------------------------

_LIMIT_CLASSES = {
    "max": ["no more than", "not more than", "no longer than", "at most", "up to", "maximum of",
            "a maximum of", "max", "maximum", "under", "less than", "fewer than", "below",
            "within", "not exceeding"],
    "min": ["at least", "no less than", "no fewer than", "minimum of", "a minimum of",
            "minimum", "more than", "over"],
    "exact": ["exactly", "precisely"],
}
_NUM_TOKEN = r"(?:\d[\d,]*(?:\.\d+)?|(?:" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")(?:-(?:" + "|".join(NUMBER_WORDS) + r"))?)"
# Longest qualifier first across all classes, so "no less than" is not read as "less than".
_LIMIT_RES = [
    (cls, re.compile(r"(?<![\w-])" + re.escape(q) + r"\s+(" + _NUM_TOKEN + r")\b", re.I))
    for cls, q in sorted(((c, q) for c, qs in _LIMIT_CLASSES.items() for q in qs),
                         key=lambda cq: -len(cq[1]))
]
_RANGE_RE = re.compile(r"\bbetween\s+(" + _NUM_TOKEN + r")\s+(?:and|to|-)\s+(" + _NUM_TOKEN + r")\b", re.I)


def _num_value(raw: str) -> str:
    vals = extract_numbers(raw)
    return next(iter(vals)) if vals else raw.lower()


def extract_limits(text: str) -> set[tuple[str, str]]:
    """Quantity limits as (kind, value) pairs, e.g. {("max", "250"), ("range", "50-70")}."""
    text = normalize_text(text)
    found: set[tuple[str, str]] = set()
    masked = text
    for m in _RANGE_RE.finditer(text):
        found.add(("range", f"{_num_value(m.group(1))}-{_num_value(m.group(2))}"))
        masked = masked.replace(m.group(0), " " * len(m.group(0)))
    for cls, rx in _LIMIT_RES:
        for m in rx.finditer(masked):
            found.add((cls, _num_value(m.group(1))))
            masked = masked[: m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
    return found


def missing_limits(original: str, candidate: str) -> list[str]:
    return sorted(f"{k} {v}" for k, v in extract_limits(original) - extract_limits(candidate))


# ---------------------------------------------------------------------------
# Phrase-group matching shared by formats and style words
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _phrase_re(phrase: str) -> re.Pattern:
    return re.compile(r"(?<![\w-])" + re.escape(phrase) + r"(?![\w-])")


@lru_cache(maxsize=None)
def _term_re(term: str) -> re.Pattern:
    return re.compile(r"(?<![\w+#.-])" + re.escape(term) + r"(?![\w+#-])")


def _match_groups(text: str, groups: dict[str, list[str]]) -> set[str]:
    """Return the names of groups whose phrases occur in text.

    Longest phrases are matched first and masked, so "beginner-friendly" is not also
    counted as "friendly".
    """
    low = " " + normalize_text(text).lower() + " "
    phrases = sorted(((p, g) for g, ps in groups.items() for p in ps), key=lambda x: -len(x[0]))
    found = set()
    for phrase, group in phrases:
        rx = _phrase_re(phrase)
        if rx.search(low):
            found.add(group)
            low = rx.sub(lambda m: " " * len(m.group(0)), low)
    return found


# ---------------------------------------------------------------------------
# F. Output formats
# ---------------------------------------------------------------------------

FORMAT_GROUPS: dict[str, list[str]] = {
    "json": ["json"],
    "csv": ["csv", "comma-separated", "comma separated"],
    "table": ["table", "tables", "tabular"],
    "bullet points": ["bullet points", "bullet point", "bullets", "bullet", "bulleted list", "bulleted"],
    "numbered list": ["numbered list", "numbered"],
    "list": ["as a list", "in a list", "a list of"],
    "code": ["code", "code block", "code snippet", "snippet"],
    "pseudocode": ["pseudocode", "pseudo-code"],
    "markdown": ["markdown"],
    "yaml": ["yaml"],
    "xml": ["xml"],
    "html": ["html"],
    "email": ["email", "e-mail"],
    "subject line": ["subject line"],
    "paragraph": ["paragraph", "paragraphs"],
    # "sentence" is deliberately not a format: "Translate the following sentence" is not a
    # structure request. Counts such as "two sentences" are covered by the number check.
    "heading": ["heading", "headings", "headers"],
    "step by step": ["step-by-step", "step by step", "each step", "steps"],
    "example": ["example", "examples", "worked example", "worked examples"],
    "summary": ["summary", "summarize", "summarise"],
}


def extract_formats(text: str) -> set[str]:
    """Output-format and structure requirements (JSON, table, bullet points, ...)."""
    return _match_groups(text, FORMAT_GROUPS)


def missing_formats(original: str, candidate: str) -> list[str]:
    return sorted(extract_formats(original) - extract_formats(candidate))


# ---------------------------------------------------------------------------
# F. Tone, style and audience words
# ---------------------------------------------------------------------------

STYLE_GROUPS: dict[str, list[str]] = {
    "beginner": ["beginner-friendly", "beginner friendly", "for beginners", "beginners",
                 "beginner", "novice", "newcomer", "non-technical"],
    "simple": ["simple", "simply", "simplified", "easy to understand", "plain language",
               "plain english", "easy"],
    "detailed": ["detailed", "in detail", "in-depth", "in depth", "thorough", "comprehensive"],
    "brief": ["brief", "briefly", "concise", "concisely", "short", "succinct"],
    "friendly": ["friendly", "warm"],
    "polite": ["polite", "politely", "courteous"],
    "formal": ["formal", "formally"],
    "informal": ["informal", "casual", "conversational"],
    "professional": ["professional", "professionally"],
    "neutral": ["neutral", "objective", "unbiased"],
    "humorous": ["funny", "humorous", "humourous", "witty"],
    "academic": ["academic", "scholarly"],
    "persuasive": ["persuasive", "convincing"],
}


def extract_style(text: str) -> set[str]:
    """Tone, style and audience requirements (beginner-friendly, polite, neutral, ...)."""
    return _match_groups(text, STYLE_GROUPS)


def missing_style(original: str, candidate: str) -> list[str]:
    return sorted(extract_style(original) - extract_style(candidate))


# ---------------------------------------------------------------------------
# E. Technical terms
# ---------------------------------------------------------------------------

# Single letters and everyday words (go, c, r, windows, spring) are left out on purpose:
# they would make ordinary prompts look technical.
TECH_LEXICON = frozenset("""
python java javascript typescript c++ c# golang rust kotlin swift ruby php scala matlab
perl bash powershell sql nosql mysql postgresql postgres sqlite mongodb redis html css
react angular vue node.js django flask fastapi pandas numpy pytorch tensorflow keras
scikit-learn sklearn docker kubernetes git github linux macos aws azure gcp api rest
graphql http https tcp udp ip dns url json xml yaml csv regex recursion recursive
iterative iteration array arrays algorithm algorithms tokenizer transformer overfitting
""".split()) | frozenset([
    "binary search", "linear search", "bubble sort", "merge sort", "quick sort", "quicksort",
    "linked list", "hash map", "hash table", "binary tree", "dynamic programming",
    "big o", "time complexity", "space complexity", "object-oriented", "machine learning",
    "deep learning", "neural network", "gradient descent", "learning rate",
    "confusion matrix", "true positives", "false positives", "true negatives",
    "false negatives", "linear regression", "logistic regression", "decision tree",
    "random forest", "fine-tuning", "pythagorean theorem", "ip address",
])

# Identifier-like tokens: ALLCAPS (DNS), snake_case, camelCase, dotted/slashed (node.js, N/A),
# letters mixed with digits (GPT-4, cl100k_base).
_IDENT_RE = re.compile(
    r"(?<![\w])(?:"
    r"[A-Z]{2,}[A-Za-z0-9]*(?:[/+#-][A-Za-z0-9]+)*"       # DNS, SQL, GPT-4
    r"|[A-Za-z]+/[A-Za-z]+"                                # N/A, TCP/IP
    r"|[a-z0-9]+_[a-z0-9_]+"                               # customer_id
    r"|[a-z]+[A-Z][A-Za-z0-9]*"                            # camelCase
    r"|[A-Za-z]+[0-9][A-Za-z0-9_]*"                        # cl100k_base, h264
    r"|[A-Za-z]+\.[A-Za-z]{2,}"                            # node.js
    r")(?![\w])"
)
_CAPITALIZED_RE = re.compile(r"(?<![\w'])[A-Z][a-z][A-Za-z]*(?![\w'])")


def _is_sentence_start(text: str, pos: int) -> bool:
    before = text[:pos].rstrip(" \"'(")
    return not before or before[-1] in ".!?:"


def extract_technical_terms(text: str) -> set[str]:
    """Programming languages, algorithms, identifiers and proper nouns (lower-cased).

    Capitalised words count as proper nouns only when they are not at a sentence start,
    so "Explain" is ignored but "in Python" and "15 March" are kept.
    """
    text = normalize_text(text)
    low = " " + text.lower() + " "
    terms = set()
    for term in TECH_LEXICON:
        if term in low and _term_re(term).search(low):  # cheap substring test first
            terms.add(term)
    for m in _IDENT_RE.finditer(text):
        terms.add(m.group(0).lower())
    for m in _CAPITALIZED_RE.finditer(text):
        if not _is_sentence_start(text, m.start()) and m.group(0) != "I":
            terms.add(m.group(0).lower())
    # drop single words already covered by a longer matched phrase
    phrases = [t for t in terms if " " in t]
    return {t for t in terms if " " in t or not any(t in p.split() for p in phrases)}


def _contains_term(text: str, term: str) -> bool:
    return _term_re(term).search(" " + normalize_text(text).lower() + " ") is not None


def missing_technical_terms(original: str, candidate: str) -> list[str]:
    return sorted(t for t in extract_technical_terms(original) if not _contains_term(candidate, t))


# ---------------------------------------------------------------------------
# D. Anchored constraints: negations, conditions, restrictions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AnchoredConstraint:
    """A cue word plus what it applies to, e.g. cue "do not", keywords ("recursion",)."""
    kind: str             # "negation" | "condition" | "restriction"
    group: str            # cue family, e.g. "prohibition", "if", "only"
    cue: str              # the cue as written
    strong: bool          # explicit form ("Do not") vs weak form (", not", "avoid")
    keywords: tuple[str, ...]
    source: str           # the clause the constraint came from

    def describe(self) -> str:
        return f"{self.kind}: '{self.cue} {' '.join(self.keywords)}' (from \"{self.source}\")"


# Explicit prohibitions. Bare "not" (", not formulas") and "avoid" are weak forms: the
# manual review found the model turning "Do not use formulas" into ", not formulas".
_STRONG_NEGATION_RE = re.compile(
    r"\b(?:(?:do|does|did|must|should|shall|will|would|can|could|may|is|are|was|were|need)\s+not"
    r"|not\s+to"
    r"|don't|doesn't|didn't|mustn't|shouldn't|won't|wouldn't|can't|cannot|couldn't|isn't|"
    r"aren't|needn't|never|without|nothing|none|neither"
    # informal spellings without the apostrophe ("dont use string reverse")
    r"|dont|doesnt|didnt|mustnt|shouldnt|wont|cant|isnt|arent"
    r"|no(?!\s+(?:more|less|longer|fewer|later|sooner)\s+than)(?!\s+one\b))\b",
    re.I,
)
_WEAK_NEGATION_RE = re.compile(r"\b(?:avoid(?:ing)?|not)\b", re.I)

_CONDITION_CUES = {
    "if": r"\bif\b|\bin case\b|(?:^|(?<=[,;.]\s))(?:when|whenever)\b",
    "unless": r"\bunless\b",
    "otherwise": r"\botherwise\b",
    "except": r"\bexcept\b|\bexcluding\b|\bother than\b|\bapart from\b",
}
# "only" followed by a number ("only one sentence") is a quantity, covered by number checks.
_RESTRICTION_CUES = {
    "only": r"\b(?:only|exclusively|solely)\b(?!\s+(?:\d|" + "|".join(NUMBER_WORDS) + r")\b)",
    "always": r"\balways\b",
}

_FALLBACK_SKIP = frozenset("i me my it its this that these those the a an any at all so very too".split())
_CLAUSE_END_RE = re.compile(
    r"[.;:!?,]|\b(?:and|but|then|because|since|although|though|while|unless|if|so that)\b", re.I)
_MAX_TARGET_WORDS = 8


def _keywords(clause: str) -> tuple[str, ...]:
    """Content words that identify what a cue applies to."""
    ws = [w for w in words(clause)][:_MAX_TARGET_WORDS]
    content = [w for w in ws if w not in STOPWORDS and w not in NUMBER_WORDS]
    specific = [w for w in content if w not in _GENERIC_VERBS and w not in _INDEFINITES]
    chosen = specific or [w for w in content if w not in _INDEFINITES] or content
    if not chosen:
        # "i dont like it": every word is a stopword, but losing it still flips the meaning,
        # so fall back to the plain words (minus pronouns and articles).
        chosen = [w for w in ws if w not in _FALLBACK_SKIP][:3]
    return tuple(dict.fromkeys(chosen))  # de-duplicate, keep order


def _target_after(text: str, end: int) -> str:
    rest = text[end:]
    m = _CLAUSE_END_RE.search(rest)
    return rest[: m.start()] if m else rest


def _negation_cues(text: str) -> list[tuple[int, int, str, bool]]:
    """(start, end, cue, strong) for every negation cue in text."""
    cues = [(m.start(), m.end(), m.group(0), True) for m in _STRONG_NEGATION_RE.finditer(text)]
    for m in _WEAK_NEGATION_RE.finditer(text):
        if not any(s <= m.start() < e for s, e, _, _ in cues):
            cues.append((m.start(), m.end(), m.group(0), False))
    return sorted(cues)


def extract_negations(text: str) -> list[AnchoredConstraint]:
    """Negative instructions such as "Do not use recursion" or "without external libraries"."""
    text = normalize_text(text)
    out = []
    for start, end, cue, strong in _negation_cues(text):
        target = _target_after(text, end)
        kws = _keywords(target)
        if kws:
            out.append(AnchoredConstraint("negation", "prohibition", cue.lower(), strong, kws,
                                          (cue + target).strip()))
    return out


def _extract_cued(text: str, kind: str, cues: dict[str, str]) -> list[AnchoredConstraint]:
    text = normalize_text(text)
    out = []
    for group, pattern in cues.items():
        for m in re.finditer(pattern, text, re.I):
            target = _target_after(text, m.end())
            kws = _keywords(target)
            if kws:
                out.append(AnchoredConstraint(kind, group, m.group(0).lower(), True, kws,
                                              (m.group(0) + target).strip()))
    return out


def extract_conditions(text: str) -> list[AnchoredConstraint]:
    """Conditional instructions such as "If a value is missing, write N/A"."""
    return _extract_cued(text, "condition", _CONDITION_CUES)


def extract_restrictions(text: str) -> list[AnchoredConstraint]:
    """Scope restrictions such as "Show only customer_id"."""
    return _extract_cued(text, "restriction", _RESTRICTION_CUES)


def _sentence_bounds(text: str, pos: int) -> tuple[int, int]:
    """Start and end offsets of the sentence containing character position pos."""
    start = 0
    for m in re.finditer(r"[.!?](?=\s|$)", text[:pos]):
        start = m.end()
    m = re.search(r"[.!?](?=\s|$)", text[pos:])
    return start, (pos + m.end()) if m else len(text)


def _keywords_near(text: str, cue_start: int, cue_end: int, keywords: tuple[str, ...],
                   before: int = 3, after: int = 10) -> bool:
    """True if the keywords occur near the cue: up to `before` words earlier in the same
    sentence, or after the cue up to the end of its clause.

    Staying inside the sentence stops "Use recursion. Do not use loops." from counting as
    a preserved "Do not use recursion"; stopping at the clause end stops "don't suggest
    wordpress because i like it" from counting as a preserved "dont like it".
    """
    s0, s1 = _sentence_bounds(text, cue_start)
    clause = _CLAUSE_END_RE.search(text, cue_end, s1)
    s1 = clause.start() if clause else s1
    pos = [(m.start() + s0, m.group(0).lower()) for m in _WORD_RE.finditer(text[s0:s1])]
    idx = next((i for i, (s, _) in enumerate(pos) if s >= cue_start), len(pos))
    window = pos[max(0, idx - before): idx + after + len(keywords)]
    stems = set()
    for _, w in window:
        stems.add(stem(w))
        stems.update(stem(p) for p in w.split("-") if p)
    hits = sum(stem(k) in stems for k in keywords)
    # Up to 2 keywords: all must be present. More: at least two thirds, so a harmless rewording
    # ("tries to withdraw" -> "withdraws") is not a loss. The cue itself is always required.
    needed = len(keywords) if len(keywords) <= 2 else -(-2 * len(keywords) // 3)
    return hits >= needed


def is_negation_preserved(constraint: AnchoredConstraint, candidate: str, strict: bool = True) -> bool:
    """A negation survives if the candidate has a negation cue near the same keywords.

    With strict=True, an explicit original ("Do not") must stay explicit; the weak forms
    ", not X" and "avoid X" do not count.
    """
    candidate = normalize_text(candidate)
    for start, end, _, strong in _negation_cues(candidate):
        if strict and constraint.strong and not strong:
            continue
        if _keywords_near(candidate, start, end, constraint.keywords):
            return True
    return False


def _is_cued_preserved(constraint: AnchoredConstraint, candidate: str, cues: dict[str, str]) -> bool:
    candidate = normalize_text(candidate)
    for m in re.finditer(cues[constraint.group], candidate, re.I):
        if _keywords_near(candidate, m.start(), m.end(), constraint.keywords):
            return True
    return False


def missing_negations(original: str, candidate: str, strict: bool = True) -> list[AnchoredConstraint]:
    return [c for c in extract_negations(original) if not is_negation_preserved(c, candidate, strict)]


def missing_conditions(original: str, candidate: str) -> list[AnchoredConstraint]:
    return [c for c in extract_conditions(original) if not _is_cued_preserved(c, candidate, _CONDITION_CUES)]


def missing_restrictions(original: str, candidate: str) -> list[AnchoredConstraint]:
    return [c for c in extract_restrictions(original) if not _is_cued_preserved(c, candidate, _RESTRICTION_CUES)]


# ---------------------------------------------------------------------------
# C. Intent and requirements: every instruction sentence must be represented
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Requirement:
    sentence: str
    keywords: tuple[str, ...]


def extract_requirements(text: str) -> list[Requirement]:
    """Treat each sentence as one requirement, described by its content words."""
    reqs = []
    for s in split_sentences(text):
        kws = tuple(dict.fromkeys(w for w in words(s) if w not in STOPWORDS and w not in NUMBER_WORDS))
        if kws:
            reqs.append(Requirement(s, kws))
    return reqs


def requirement_coverage(req: Requirement, candidate: str) -> float:
    """Fraction of the requirement's content words (by stem) found anywhere in the candidate."""
    cand = _stems(candidate)
    hits = 0
    for k in req.keywords:
        parts = [k] + ([p for p in k.split("-") if p and p not in STOPWORDS] if "-" in k else [])
        if any(stem(p) in cand for p in parts):
            hits += 1
    return hits / len(req.keywords)


def missing_requirements(original: str, candidate: str, min_coverage: float = 0.5) -> list[Requirement]:
    """Sentences of the original whose content is mostly absent from the candidate.

    min_coverage is a starting value, not a calibrated one; Phase 11 measures it.
    """
    return [r for r in extract_requirements(original) if requirement_coverage(r, candidate) < min_coverage]


# ---------------------------------------------------------------------------
# G. Token optimization
# ---------------------------------------------------------------------------

def token_savings_ok(original_tokens: int, optimized_tokens: int, min_tokens_saved: int = 1) -> bool:
    """Reject any output that saves fewer than min_tokens_saved tokens (or adds tokens)."""
    return original_tokens - optimized_tokens >= min_tokens_saved


# ---------------------------------------------------------------------------
# Model safety: characters the FLAN-T5 tokenizer cannot represent
# ---------------------------------------------------------------------------

# Measured on trained_prompt_optimizer/ (T5 SentencePiece): these characters are deleted
# on encode/decode. Newlines and tabs become spaces. Phase 3 re-checks with the live tokenizer.
T5_DROPPED_CHARS = frozenset("<\\^`{}~₹±×÷→")


def find_unsupported_characters(text: str) -> set[str]:
    """Characters the compression model would silently delete (code, JSON, maths, emoji)."""
    found = {c for c in text if c in T5_DROPPED_CHARS}
    found |= {c for c in text if ord(c) > 0xFFFF}  # emoji and other astral characters
    return found


def has_line_structure(text: str) -> bool:
    """True if the prompt uses line breaks (lists, code), which the model flattens."""
    return "\n" in text.strip()
