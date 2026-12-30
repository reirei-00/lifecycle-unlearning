"""Print the keyword counts that the paper reports.

Usage: python paper_numbers.py outputs/unlearning_combined_coded.csv

The numbers are in the appendix "Thematic Analysis and Temporal Trends in
Machine Unlearning". The human annotations are not part of this script.
"""

import csv
import sys
from collections import Counter

from thematic_coding import (
    AMBIGUOUS_NEEDLES_REQUIRE_CONTEXT,
    ML_CONTEXT_STRONG_HINTS,
    MU_ACTION_TERMS,
    THEMES,
    _title_key,
    normalize,
)

GROUPS = {
    "Privacy/Compliance/Legal": ("Privacy", "Regulations / Legal Compliance", "Copyright / IP"),
    "Safety/Security": ("Safety", "Backdoor/Poisoning Removal", "Attacks on Unlearning / Robustness"),
    "Model Editing/Patching": ("Model Editing / Patching",),
    "Governance/Accountability": ("Sociotechnical", "Epistemic Control"),
    "Fairness/Bias": ("Fairness / Bias",),
}
PRIVACY, GOVERNANCE = "Privacy/Compliance/Legal", "Governance/Accountability"
ANALYZED = {label for labels in GROUPS.values() for label in labels}
YEARS = range(2021, 2027)


def load(path):
    """Read the records about unlearning, remove duplicates, and keep 2021 to 2026."""
    csv.field_size_limit(10**8)
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["Is MU-related"] == "Yes"]
    unique = {}
    for r in rows:
        key = (_title_key(r["Title"]), r["Year"])
        if key not in unique or (r["DOI"] and not unique[key]["DOI"]):
            unique[key] = r
    kept = [r for r in unique.values() if int(r["Year"]) in YEARS]
    print(f"Records about unlearning: {len(rows)}, without duplicates: {len(unique)}, 2021 to 2026: {len(kept)}")
    return kept


def matches(record, with_keywords):
    """Return {label: matched keywords}, with the same rules as theme_scores()."""
    fields = [record["Title"], record["Abstract"]]
    if with_keywords:
        fields.append(f"{record['Author Keywords']} {record['Index Keywords']}")
    text = "\n".join(normalize(x) for x in fields)
    has_context = any(h in text for h in ML_CONTEXT_STRONG_HINTS)
    found = {}
    for rule in THEMES:
        if rule.name not in ANALYZED:
            continue
        if rule.name == "Model Editing / Patching" and not has_context:
            continue
        if rule.name == "Backdoor/Poisoning Removal" and not any(a in text for a in MU_ACTION_TERMS):
            continue
        hits = {n for n in rule.needles if n in text and (has_context or n not in AMBIGUOUS_NEEDLES_REQUIRE_CONTEXT)}
        if hits:
            found[rule.name] = hits
    return found


def count(found, group, removed=()):
    """Count the records that have a label of this group after some keywords are removed."""
    return sum(any(m.get(label, set()) - set(removed) for label in GROUPS[group]) for m in found)


def share(k, n):
    return f"{k:,}/{n:,} ({100 * k / n:.1f}%)"


def main():
    records = load(sys.argv[1])
    n = len(records)
    print("By source:", dict(Counter(r["Source"] for r in records)))
    print("By year:", dict(sorted(Counter(r["Year"] for r in records).items())))

    found = [matches(r, with_keywords=True) for r in records]
    print("\nTitle, abstract, and keywords")
    for g in GROUPS:
        print(f"  {g}: {share(count(found, g), n)}")
    union = sum(any(label in m for g in ("Safety/Security", "Fairness/Bias", GOVERNANCE) for label in GROUPS[g]) for m in found)
    print(f"  Safety, fairness, or governance: {share(union, n)}")

    print("\nShare per year (%)")
    for g in GROUPS:
        row = []
        for y in YEARS:
            year = [m for m, r in zip(found, records) if int(r["Year"]) == y]
            row.append(f"{100 * count(year, g) / len(year):.1f}")
        print(f"  {g}: {', '.join(row)}")

    found = [matches(r, with_keywords=False) for r in records]
    print("\nTitle and abstract only")
    for g in (PRIVACY, GOVERNANCE):
        needles = {x for rule in THEMES if rule.name in GROUPS[g] for x in rule.needles}
        one_removed = sorted((count(found, g, [x]), x) for x in needles)
        top = [x for _, x in one_removed[:2]]
        print(f"  {g}: {share(count(found, g), n)}")
        print(f"    one keyword removed: {100 * one_removed[0][0] / n:.1f} to {100 * one_removed[-1][0] / n:.1f}%")
        print(f"    without {top[0]!r} and {top[1]!r}: {share(count(found, g, top), n)}")
    weak = [m for m in found if len(m) == 1 and len(set().union(*m.values())) == 1]
    rest = [m for m in found if not (len(m) == 1 and len(set().union(*m.values())) == 1)]
    print(f"  Records with one label and one keyword: {len(weak)}. Without them:")
    for g in (PRIVACY, GOVERNANCE):
        print(f"    {g}: {share(count(rest, g), len(rest))}")


if __name__ == "__main__":
    main()
