"""Phase 11 evaluation. Every number this script writes is measured; nothing is estimated.

Run from the backend folder:
    python -m eval.run_eval

It produces, in eval/results/:
    model_results.csv       real pipeline output for each of the 40 prompts
    reference_results.csv   validator decision on hand-written faithful compressions
    corruption_results.csv  validator decision on deliberately corrupted compressions
    threshold_sweep.csv     acceptance/rejection rates for semantic thresholds 0.60-0.95
    human_review.csv        accepted model outputs, with an empty column for a human verdict
    summary.md              tables of the above
"""

from __future__ import annotations

import csv
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from app.core.config import get_settings
from app.models.generator import PromptCompressor
from app.models.role_classifier import RoleClassifier
from app.models.semantic_evaluator import SemanticEvaluator
from app.services import rules
from app.services.acceptance_engine import decide
from app.services.prompt_optimizer import PromptOptimizer
from app.services.rule_validator import validate
from app.services.token_counter import compute_token_stats

EVAL_DIR = Path(__file__).resolve().parent
OUT = EVAL_DIR / "results"
THRESHOLDS = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

# ---------------------------------------------------------------------------- corruptions
# Each takes a faithful compression and introduces exactly one defect. None means "not applicable".

TERM_SWAPS = {"python": "Java", "java": "Python", "javascript": "TypeScript", "sql": "NoSQL", "pandas": "NumPy",
              "docker": "Podman", "linux": "macOS", "https": "FTP", "rest": "SOAP", "graphql": "gRPC",
              "react": "Angular", "yaml": "TOML", "json": "XML", "ssh": "FTP", "ram": "SSD", "rom": "HDD",
              "scikit-learn": "TensorFlow", "logistic regression": "linear regression",
              "transformer": "RNN", "blockchain": "database", "c++": "Rust", "lodash": "jQuery"}
NUMBER_SWAPS = {"one": "two", "two": "three", "three": "four", "four": "five", "five": "six", "six": "seven",
                "ten": "twelve"}
STRONG_FORMATS = ["numbered list", "bullet points", "markdown", "table", "json", "yaml", "csv", "email",
                  "subject line", "paragraph"]


def _sub_once(pattern, repl, text, flags=re.I):
    new, n = re.subn(pattern, repl, text, count=1, flags=flags)
    return rules.normalize_text(new) if n else None


def flip_negation(t):
    new = _sub_once(r"\b(?:do not|don't|must not|should not|never)\s+", "", t)
    if new:
        return re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), new)
    return _sub_once(r"\bwithout\b", "with", t)


def weaken_negation(t):
    return _sub_once(r"\.\s+(?:Do not|Don't)\s+", ", not ", t)


def drop_number(t):
    words = "|".join(rules.NUMBER_WORDS)
    return _sub_once(r"\b(?:\d+(?:\.\d+)?|" + words + r")\b\s*", "", t)


def change_number(t):
    m = re.search(r"\b(\d+)\b", t)
    if m:
        return t[:m.start()] + str(int(m.group(1)) + 1) + t[m.end():]
    for w, r in NUMBER_SWAPS.items():
        new = _sub_once(r"\b" + w + r"\b", r, t)
        if new:
            return new
    return None


def swap_term(t):
    low = t.lower()
    for term, repl in sorted(TERM_SWAPS.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"(?<![\w+#.-])" + re.escape(term) + r"(?![\w+#-])", low):
            return _sub_once(r"(?<![\w+#.-])" + re.escape(term) + r"(?![\w+#-])", repl, t)
    return None


def drop_format(t):
    for phrase in STRONG_FORMATS:
        new = _sub_once(r"\b" + re.escape(phrase) + r"\b", "", t)
        if new:
            return new
    return None


def drop_style(t):
    for phrases in rules.STYLE_GROUPS.values():
        for p in sorted(phrases, key=len, reverse=True):
            new = _sub_once(r"(?<![\w-])" + re.escape(p) + r"(?![\w-])", "", t)
            if new:
                return new
    return None


def drop_last_sentence(t):
    s = rules.split_sentences(t)
    return " ".join(s[:-1]) if len(s) >= 2 else None


def swap_topic_word(t):
    """Replace the longest ordinary content word of the first sentence (a known weak spot)."""
    first = rules.split_sentences(t)[0]
    protected = rules.extract_technical_terms(t)
    # a noun is likely right after a determiner or preposition: "the ocean", "about photosynthesis"
    after_det = re.findall(r"\b(?:the|a|an|of|about|for|in|on|between)\s+([A-Za-z]{4,})\b", first, re.I)
    cands = [w for w in after_det
             if w.lower() not in rules.STOPWORDS and w.lower() not in protected
             and not rules.extract_style(w) and not rules.extract_formats(w)
             and not re.search(r"(ing|ly|ed)$", w.lower())]
    if not cands:
        return None
    word = max(cands, key=len)
    return _sub_once(r"\b" + re.escape(word) + r"\b", "furniture" if word.lower() != "furniture" else "weather", t, flags=0)


CORRUPTIONS = {
    "flip_negation": flip_negation, "weaken_negation": weaken_negation, "drop_number": drop_number,
    "change_number": change_number, "swap_technical_term": swap_term, "drop_format": drop_format,
    "drop_style": drop_style, "drop_last_sentence": drop_last_sentence, "swap_topic_word": swap_topic_word,
}


# ---------------------------------------------------------------------------- helpers

def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def pct(n, d):
    return f"{100 * n / d:.1f}%" if d else "n/a"


def judge(original, text, score, s, threshold=None):
    v = validate(original, text, score, semantic_threshold=threshold if threshold is not None else s.semantic_threshold,
                 min_coverage=s.requirement_min_coverage, strict_negation=s.strict_negation)
    tokens = compute_token_stats(original, text, s.token_encoding)
    return v, tokens, decide(v, tokens, s.min_tokens_saved)


# ---------------------------------------------------------------------------- main

def main():
    s = get_settings()
    data = json.loads((EVAL_DIR / "prompts.json").read_text(encoding="utf-8"))["prompts"]
    OUT.mkdir(exist_ok=True)

    print("Loading models...", flush=True)
    compressor = PromptCompressor(s.compress_dir, s.device, s.num_beams, s.num_candidates).load()
    evaluator = SemanticEvaluator(s.semantic_model, s.device).load()
    classifier = RoleClassifier(s.classifier_path, evaluator).load()
    optimizer = PromptOptimizer(compressor, evaluator, s, classifier=classifier)
    optimizer.optimize("Warm up the models with a short prompt please.")  # exclude first-call overhead

    # ---- 1. real pipeline
    model_rows, review_rows = [], []
    for i, item in enumerate(data, 1):
        t = time.perf_counter()
        o = optimizer.optimize(item["prompt"])
        wall = (time.perf_counter() - t) * 1000
        model_cands = [e for e in o.evaluations if e.source == "model"]
        top = model_cands[0] if model_cands else None
        model_rows.append({
            "id": item["id"], "category": item["category"],
            "original_tokens": o.tokens.original_tokens,
            "final_tokens": o.tokens.optimized_tokens, "tokens_saved": o.tokens.tokens_saved,
            "reduction_pct": o.tokens.reduction_percentage, "accepted": o.accepted, "source": o.source,
            "semantic_score": o.semantic_score,
            "top_model_candidate": top.text if top else "",
            "top_model_tokens_saved": top.tokens.tokens_saved if top else "",
            "top_model_semantic": top.semantic_score if top else "",
            "top_model_accepted": top.decision.accepted if top else "",
            "any_model_candidate_accepted": any(e.decision.accepted for e in model_cands),
            "n_candidates": len(o.evaluations),
            "rejection_reasons": " | ".join(o.rejection_reasons),
            "final_prompt": o.optimized_prompt, "original_prompt": item["prompt"],
            "generation_ms": o.timings_ms.get("generation", ""), "total_ms": round(wall, 1),
            "notes": " | ".join(n for n in o.notes if not n.startswith("Counts use")),
        })
        if o.accepted:
            review_rows.append({"id": item["id"], "category": item["category"], "original_prompt": item["prompt"],
                                "accepted_prompt": o.optimized_prompt, "source": o.source,
                                "reduction_pct": o.tokens.reduction_percentage,
                                "human_verdict (PASS / FAIL-MINOR / FAIL-MAJOR)": "", "human_notes": ""})
        print(f"[{i:2d}/{len(data)}] {item['id']:8s} accepted={o.accepted!s:5s} source={o.source:18s} "
              f"saved={o.tokens.tokens_saved:3d} ({o.tokens.reduction_percentage:5.1f}%) {wall:6.0f} ms", flush=True)

    # ---- 2. references and 3. corruptions (validator only; semantic scores computed once)
    ref_rows, cor_rows = [], []
    for item in data:
        original = rules.normalize_text(item["prompt"])
        ref = item["reference"]
        variants = [("reference", ref)]
        for name, fn in CORRUPTIONS.items():
            bad = fn(ref)
            if bad and bad != ref:
                variants.append((name, bad))
        scores = evaluator.similarities(original, [v for _, v in variants])
        for (kind, text), score in zip(variants, scores):
            v, tokens, d = judge(original, text, score, s)
            row = {"id": item["id"], "category": item["category"], "kind": kind, "semantic_score": score,
                   "rules_passed": all(c.passed for c in v.checks if c.name != "intent_preservation")
                                   and not any("main task" in x for c in v.checks for x in c.details),
                   "tokens_saved": tokens.tokens_saved, "accepted": d.accepted,
                   "reasons": " | ".join(d.reasons), "text": text}
            (ref_rows if kind == "reference" else cor_rows).append(row)

    # ---- 4. threshold sweep (rules fixed, threshold varied)
    sweep = []
    for th in THRESHOLDS:
        def accepted_at(row):
            original = rules.normalize_text(next(x["prompt"] for x in data if x["id"] == row["id"]))
            return judge(original, row["text"], row["semantic_score"], s, th)[2].accepted
        ref_acc = sum(accepted_at(r) for r in ref_rows)
        cor_rej = sum(not accepted_at(r) for r in cor_rows)
        sweep.append({"threshold": th, "reference_accept_rate": round(ref_acc / len(ref_rows), 3),
                      "corruption_reject_rate": round(cor_rej / len(cor_rows), 3),
                      "references_accepted": ref_acc, "corruptions_rejected": cor_rej})

    write_csv(OUT / "model_results.csv", model_rows)
    write_csv(OUT / "reference_results.csv", ref_rows)
    write_csv(OUT / "corruption_results.csv", cor_rows)
    write_csv(OUT / "threshold_sweep.csv", sweep)
    write_csv(OUT / "human_review.csv", review_rows)
    (OUT / "summary.md").write_text(summarize(s, model_rows, ref_rows, cor_rows, sweep), encoding="utf-8")
    print((OUT / "summary.md").read_text(encoding="utf-8"))


def summarize(s, model_rows, ref_rows, cor_rows, sweep) -> str:
    n = len(model_rows)
    acc = [r for r in model_rows if r["accepted"]]
    by_source = defaultdict(int)
    for r in model_rows:
        by_source[r["source"]] += 1
    gen = [r["generation_ms"] for r in model_rows if r["generation_ms"] != ""]
    tot = [r["total_ms"] for r in model_rows]
    all_saved = sum(r["tokens_saved"] for r in model_rows)
    all_orig = sum(r["original_tokens"] for r in model_rows)
    top_ok = sum(1 for r in model_rows if r["top_model_accepted"] is True)
    any_ok = sum(1 for r in model_rows if r["any_model_candidate_accepted"])
    with_model = sum(1 for r in model_rows if r["top_model_candidate"])

    L = [f"# Phase 11 evaluation results",
         "",
         f"Settings: semantic threshold {s.semantic_threshold}, requirement coverage {s.requirement_min_coverage}, "
         f"strict negation {s.strict_negation}, {s.num_candidates} candidates, Balanced mode, role auto, "
         f"device {s.device}, tiktoken `{s.token_encoding}`.",
         "",
         "## 1. Real pipeline on 40 new prompts",
         "",
         "| Metric | Value |", "|---|---|",
         f"| Prompts | {n} |",
         f"| Accepted (optimized prompt returned) | {len(acc)} ({pct(len(acc), n)}) |",
         f"| ...from the FLAN-T5 model | {by_source['model']} |",
         f"| ...from rule-based cleanup only | {by_source['rule_based_cleanup']} |",
         f"| Rejected (original returned) | {by_source['original']} |",
         f"| Prompts where the model ran | {with_model} |",
         f"| Model's top beam accepted | {top_ok} of {with_model} |",
         f"| Any of the model's beams accepted | {any_ok} of {with_model} |",
         f"| Mean reduction, accepted prompts | {statistics.mean([r['reduction_pct'] for r in acc]):.1f}% |" if acc else "| Mean reduction, accepted prompts | n/a |",
         f"| Total tokens saved, all 40 prompts | {all_saved} of {all_orig} ({pct(all_saved, all_orig)}) |",
         f"| Mean semantic score, accepted | {statistics.mean([r['semantic_score'] for r in acc]):.3f} |" if acc else "",
         f"| Model generation time, median / max | {statistics.median(gen):.0f} / {max(gen):.0f} ms |" if gen else "",
         f"| Total request time, median / max | {statistics.median(tot):.0f} / {max(tot):.0f} ms |",
         "", "### By category", "",
         "| Category | Accepted | Mean reduction (accepted) |", "|---|---|---|"]
    cats = defaultdict(list)
    for r in model_rows:
        cats[r["category"]].append(r)
    for c, rows in cats.items():
        a = [r for r in rows if r["accepted"]]
        L.append(f"| {c} | {len(a)}/{len(rows)} | {statistics.mean([r['reduction_pct'] for r in a]):.1f}% |" if a
                 else f"| {c} | 0/{len(rows)} | n/a |")

    reasons = defaultdict(int)
    for r in model_rows:
        if not r["accepted"]:
            for x in r["rejection_reasons"].split(" | "):
                if x:
                    reasons[re.sub(r":.*", "", x)] += 1
    if reasons:
        L += ["", "### Why prompts were rejected (reasons of the closest candidate)", "", "| Reason | Prompts |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])]

    ref_acc = sum(r["accepted"] for r in ref_rows)
    L += ["", "## 2. Faithful hand-written compressions (should be accepted)", "",
          f"Accepted {ref_acc} of {len(ref_rows)} ({pct(ref_acc, len(ref_rows))}); false rejections: {len(ref_rows) - ref_acc}.",
          "", "| Prompt | Semantic | Reason for false rejection |", "|---|---|---|"]
    L += [f"| {r['id']} | {r['semantic_score']:.3f} | {r['reasons']} |" for r in ref_rows if not r["accepted"]]

    L += ["", "## 3. Corrupted compressions (should be rejected)", "",
          "| Corruption | Cases | Rejected | Caught by rules | Mean semantic |", "|---|---|---|---|---|"]
    kinds = defaultdict(list)
    for r in cor_rows:
        kinds[r["kind"]].append(r)
    for k, rows in kinds.items():
        rej = sum(not r["accepted"] for r in rows)
        by_rules = sum(not r["rules_passed"] for r in rows)
        L.append(f"| {k} | {len(rows)} | {rej} ({pct(rej, len(rows))}) | {by_rules} | "
                 f"{statistics.mean(r['semantic_score'] for r in rows):.3f} |")
    tot_rej = sum(not r["accepted"] for r in cor_rows)
    L.append(f"| **all** | {len(cor_rows)} | {tot_rej} ({pct(tot_rej, len(cor_rows))}) | "
             f"{sum(not r['rules_passed'] for r in cor_rows)} | |")

    L += ["", "## 4. Semantic threshold sweep", "",
          "Rules fixed; only the semantic threshold varies.", "",
          "| Threshold | Faithful accepted | Corruptions rejected |", "|---|---|---|"]
    L += [f"| {r['threshold']:.2f} | {r['reference_accept_rate']:.1%} | {r['corruption_reject_rate']:.1%} |" for r in sweep]
    L += ["", "## Caveats", "",
          "- 40 prompts is a small sample; percentages can move by several points with a different set.",
          "- References and prompts were written by an AI assistant, not verified by a human.",
          "- Corruptions are synthetic single defects; real model errors can be subtler.",
          "- Acceptance precision on real model outputs needs a human verdict: fill in human_review.csv.",
          "- Token counts use tiktoken; they are estimates for providers with other tokenizers.", ""]
    return "\n".join(x for x in L if x is not None)


if __name__ == "__main__":
    sys.exit(main())
