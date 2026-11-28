"""Build the deterministic training sweep for the AX Draft scale ablation."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

CODE = (
    "binary search on a rotated array", "merge overlapping intervals", "breadth-first traversal",
    "streaming newline-delimited JSON", "trie insertion and prefix search", "stable sorting by two keys",
    "an expiring key-value cache", "interval scheduling", "topological sorting with cycle reporting",
    "matching parentheses with escaped text", "finding shortest paths in an unweighted grid",
    "a priority queue with deterministic ties", "immutable queue snapshots", "deduplicating an event stream",
    "windowed median with lazy deletion", "sparse matrix coordinate conversion", "bounded retry with backoff",
    "a CSV writer with RFC-style quoting", "round-robin iterators", "reconstructing a binary tree",
    "grouping Unicode words", "robust parsing of decimal quantities", "searching a sorted stream",
    "a ring buffer with wraparound", "a paged result iterator", "time-zone-aware date comparison",
    "difference arrays for range updates", "collection equality without reordering", "a bounded worker pool",
    "using prepared SQL statements", "fallible integer conversion", "merging two ordered streams",
)
LANGUAGES = ("Python", "Rust", "TypeScript", "Go", "Java", "C++")
CODE_FORMS = (
    "Implement {} in {}. Give a short explanation followed by code and one edge-case test.",
    "Mentor a beginner implementing {} in {}. Show the invariant and a complete reusable function.",
    "Write a compact {} example in {}. State time and space complexity and demonstrate an empty input.",
    "A colleague has asked for {} in {}. Provide a minimal implementation and identify a subtle bug to test for.",
)
MATH_FORMS = (
    "Teach {} with a derivation and one numerical example.",
    "Write and solve a short word problem about {}. Show every algebraic step.",
    "Explain how to verify an answer involving {} without a calculator.",
    "Compare two approaches to {}. Illustrate one with small integers.",
)
MATH = (
    "conditional probability", "arithmetic progressions", "a geometric series", "Bayes' theorem",
    "completing the square", "integer modular inverses", "expected value", "ratios of similar triangles",
    "combinations without replacement", "linear interpolation", "interest compounding", "two-variable inequalities",
    "vector dot products", "the area of a trapezoid", "counts with inclusion-exclusion", "variance of a fair die",
    "maximum flow on a tiny graph", "unit conversions", "dividing a line segment", "Lagrange interpolation",
    "estimating a median", "finite differences", "the pigeonhole principle", "derivatives of products",
    "the chain rule", "integration by parts", "frequency tables", "z-scores", "matrix determinants",
    "symmetries of a hexagon", "a discrete Markov chain", "distance from a point to a line",
    "exponential decay", "mean absolute error", "rounding intervals", "simultaneous equations",
)
TOPICS = (
    "planting street trees", "training library volunteers", "planning a school play", "moving a rural bus stop",
    "recording interviews for an oral history project", "measuring soil moisture", "maintaining bike paths",
    "recataloging a museum exhibit", "explaining cloud formations", "recycling batteries responsibly",
    "drawing an architectural scale plan", "introducing species to a community garden", "learning to read maps",
    "testing an accessible public form", "running a public book club", "planning a hiking club meeting",
    "measuring river depth safely", "building community food gardens", "improving public wayfinding",
    "teaching basic keyboard shortcuts", "tracking seasonal energy use", "comparing printing techniques",
    "mentoring new pottery students", "scheduling sports trials", "local bird migration records",
    "designing library displays", "collecting receipts for a small club", "preparing an art workshop",
    "cataloging antique tools", "managing a makerspace booking system", "growing indoor herbs",
    "reading public transit schedules", "bridges in architectural history", "switching to paperless invoices",
    "preparing a radio documentary", "photographing museum objects", "writing plain-language signs",
    "organizing a community chess tournament", "reducing water waste", "running a public science demonstration",
    "editing a local newsletter", "coordinating a shared tool library", "describing a meteor shower",
    "showing how tides vary", "coaching a debate team", "designing a student observation notebook",
    "choosing district map colors", "maintaining stage props", "buying second-hand books",
    "using rain barrels in gardens", "preparing a theater rehearsal", "building a historical walking route",
    "monitoring street accessibility", "calibrating a digital scale", "teaching music practice routines",
    "setting up a neighborhood repair cafe", "planning a sailing lesson", "storing archival paper",
)
PROSE = (
    "Write a practical memo for a small organization about {}. Use clear responsibilities and examples.",
    "Draft a concise guide for a curious beginner on {}. Avoid jargon and include a common mistake.",
    "Write an accessible comparison of two approaches to {}. Discuss one trade-off for each.",
    "Create a short troubleshooting checklist for {}. Prioritize the easiest checks.",
    "Explain why {} can be hard. Give a brief concrete scenario and a possible improvement.",
    "Summarize a meeting about {} with three actionable takeaways and one open issue.",
)
def append_prompt(rows, tokenizer, domain, topic, form, text):
    rows.append({
        "id": f"scale-{domain}-{topic:02}-{form:02}",
        "input_ids": tokenizer.encode(text, add_special_tokens=False).ids,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rows = [json.loads(line) for line in args.source.read_text().splitlines()]
    if len(rows) != 166:
        parser.error("expected the published 166-prompt AX Draft control")
    for form_index, form in enumerate(CODE_FORMS):
        for topic_index, topic in enumerate(CODE):
            language = LANGUAGES[(topic_index + form_index) % len(LANGUAGES)]
            append_prompt(rows, tokenizer, "code", topic_index, form_index, form.format(topic, language))
    for domain, topics, forms in (("math", MATH, MATH_FORMS), ("prose", TOPICS, PROSE)):
        for form_index, form in enumerate(forms):
            for topic_index, topic in enumerate(topics):
                append_prompt(rows, tokenizer, domain, topic_index, form_index, form.format(topic))
    if len({row["id"] for row in rows}) != len(rows):
        parser.error("duplicate prompt ID")
    if len({tuple(row["input_ids"]) for row in rows}) != len(rows):
        parser.error("duplicate tokenized prompt")
    with args.output.open("x") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
