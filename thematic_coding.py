"""Collect the records, and label each one with keyword rules.

Usage: python thematic_coding.py path/to/scopus_export.csv

The script adds public submissions from OpenReview, removes duplicates, and
writes outputs/unlearning_combined_coded.csv. paper_numbers.py then counts the
labels for the paper.
"""

import csv
import sys
import re
import json
import time
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


# The documented Scopus query. The script does not run it.
SCOPUS_QUERY = (
    'TITLE-ABS-KEY ( "machine unlearning" OR "model editing" OR "model patching" OR "data unlearning" '
    'OR "certified unlearning" OR "exact unlearning" OR "aproximate unlearning" ) AND '
    '( LIMIT-TO ( DOCTYPE , "cp" ) OR LIMIT-TO ( DOCTYPE , "ar" ) ) AND '
    '( LIMIT-TO ( LANGUAGE , "English" ) ) AND '
    '( LIMIT-TO ( SUBJAREA , "COMP" ) )'
)


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "having", "if", "in", "into",
    "is", "it", "its", "may", "might", "more", "most", "of", "on", "or", "our", "out", "over",
    "paper", "propose", "proposed", "present", "presents", "results", "show", "shows", "study",
    "than", "that", "the", "their", "this", "to", "using", "we", "with", "without", "within",
    "via", "based", "approach", "method", "framework", "model", "models", "learning",
}

OPENREVIEW_VENUES = [
    ("ICML.cc", "ICML"),
    ("NeurIPS.cc", "NeurIPS"),
    ("ICLR.cc", "ICLR"),
]

OPENREVIEW_LIMIT = 1000
OPENREVIEW_SLEEP_S = 0.8
OPENREVIEW_MIN_YEAR = 2017
OPENREVIEW_VENUE_MIN_YEAR = {
    "ICLR.cc": 2017,
    "ICML.cc": 2023,
    "NeurIPS.cc": 2021,
}


@dataclass(frozen=True)
class ThemeRule:
    name: str
    needles: Tuple[str, ...]


@dataclass(frozen=True)
class SubcategoryRule:
    name: str
    needles: Tuple[str, ...]


THEMES: List[ThemeRule] = [
    ThemeRule(
        name="Theory / Guarantees",
        needles=(
            "theoretical",
            "theory",
            "provable",
            "provably",
            "guarantee",
            "guaranteed",
            "certified",
            "certificate",
            "bound",
            "bounds",
            "pac-bayesian",
            "information theoretic",
            "information-theoretic",
            "risk minimization",
        ),
    ),
    ThemeRule(
        name="Attacks on Unlearning / Robustness",
        needles=(
            "attack for machine unlearning",
            "attack on unlearning",
            "undermining machine unlearning",
            "against machine unlearning",
            "bypass unlearning",
            "poisoning attack for machine unlearning",
            "unlearning attack",
            "robust unlearning",
            "robustness of unlearning",
            "pamus",
        ),
    ),
    ThemeRule(
        name="Copyright / IP",
        needles=(
            "copyright",
            "intellectual property",
            "ip rights",
            "licensing",
            "license",
            "rights reserved",
            "text and data mining",
            "data mining",
            "tdm",
            "opt-out",
            "opt out",
            "copyright infringement",
        ),
    ),
    ThemeRule(
        name="Epistemic Control",
        needles=(
            "epistemic",
            "knowledge control",
            "control of knowledge",
            "knowledge governance",
            "information control",
            "information sovereignty",
            "sovereignty",
            "visibility adjustment",
            "access control",
            "permissioned",
        ),
    ),
    ThemeRule(
        name="Regulations / Legal Compliance",
        needles=(
            "right to be forgotten",
            "gdpr",
            "ccpa",
            "regulation",
            "regulations",
            "regulatory",
            "legal compliance",
            "compliance",
            "data protection law",
            "data protection regulation",
            "privacy regulation",
            "privacy regulations",
            "security legislation",
            "privacy legislation",
        ),
    ),
    ThemeRule(
        name="Privacy",
        needles=(
            "data deletion",
            "deletion request",
            "erasure",
            "data subject",
            "privacy",
            "privacy-preserving",
            "membership inference",
            "inference attack",
            "mia",
            "forget request",
        ),
    ),
    ThemeRule(
        name="Backdoor/Poisoning Removal",
        needles=(
            "backdoor",
            "trojan",
            "poison",
            "poisoning",
            "malicious",
            "adversarial",
            "contamination",
            "security",
        ),
    ),
    ThemeRule(
        name="Safety",
        needles=(
            # Keep Safety narrowly focused on safety/alignment *for harmful content/behaviors*.
            "safety alignment",
            "llm alignment",
            "alignment of llms",
            "aligned with safety",
            "harmful behavior",
            "harmful behaviors",
            "harmful content",
            "unsafe",
            "unsafe images",
            "refusal",
            "jailbreak",
            "toxicity",
            "toxic",
            "red team",
            "guardrail",
            "content moderation",
        ),
    ),
    ThemeRule(
        name="Efficiency / System Maintenance",
        needles=(
            "without retraining",
            "avoid retraining",
            "no retraining",
            "parameter-efficient",
            "communication overhead",
            "compute",
            "retraining equivalence",
            "sisa",
            "sharded",
            "sliced",
            "aggregated",
        ),
    ),
    ThemeRule(
        name="Model Editing / Patching",
        needles=(
            "model editing",
            "model rewriting",
            "model patching",
            "knowledge editing",
            "knowledge update",
            "weight editing",
            "parameter editing",
            "rome",
            "rank one model editing",
            "lora",
            "adapter",
        ),
    ),
    ThemeRule(
        name="Fairness / Bias",
        needles=(
            "bias",
            "debias",
            "fairness",
            "disparate",
            "discrimination",
            "equalized odds",
            "demographic parity",
        ),
    ),
    ThemeRule(
        name="Model Quality / Utility",
        needles=(
            "utility",
            "utility-loss",
            "utility loss",
            "performance degradation",
            "accuracy loss",
            "general utility",
            "catastrophic forgetting",
            "concept drift",
            "drift",
        ),
    ),
    ThemeRule(
        name="Sociotechnical",
        needles=(
            "governance",
            "accountability",
            "audit",
            "auditing",
            "ethic",
            "ethical",
            "oversight",
            "transparency",
            "data governance",
        ),
    ),
]

SUBCATEGORIES: List[SubcategoryRule] = [
    SubcategoryRule(
        name="LLM Unlearning",
        needles=(
            "large language model",
            "large language models",
            "llm",
            "llms",
            "instruction",
            "prompt",
        ),
    ),
    SubcategoryRule(
        name="Evaluation / Benchmarking",
        needles=(
            "benchmark",
            "evaluation",
            "evaluate",
            "evaluating",
            "comparative",
            "comparison",
            "compare",
            "metrics",
            "testbed",
            "mubench",
        ),
    ),
    SubcategoryRule(
        name="Federated / Distributed Unlearning",
        needles=(
            "federated unlearning",
            "federated learning",
            "federated",
            "client-level",
            "client level",
            "decentralised",
            "decentralized",
            "distributed",
            "split unlearning",
            "on-device",
            "on device",
            "functional encryption",
        ),
    ),
    SubcategoryRule(
        name="Graph Unlearning",
        needles=(
            "graph unlearning",
            "gnn",
            "graph neural network",
            "graph neural networks",
            "node unlearning",
            "edge unlearning",
        ),
    ),
    SubcategoryRule(
        name="Knowledge Graph Unlearning",
        needles=(
            "knowledge graph embedding",
            "kg embedding",
            "knowledge graph",
            "kg unlearning",
            "knowledge graph unlearning",
        ),
    ),
    SubcategoryRule(
        name="ML Model Editing / Patching",
        needles=(
            "model rewriting",
            "knowledge editing",
            "knowledge update",
            "model patching",
            "patch neuron",
            "rome",
            "rank one model editing",
            "lora",
            "fine-tuning",
            "weight editing",
            "parameter editing",
        ),
    ),
    SubcategoryRule(
        name="Computer Vision Unlearning",
        needles=(
            "computer vision",
            "image classification",
            "object detection",
            "semantic segmentation",
            "instance segmentation",
            "face recognition",
            "medical imaging",
            "vision transformer",
            "vit",
        ),
    ),
    SubcategoryRule(
        name="Unlearning in Deep Learning",
        needles=(
            "deep learning",
            "deep-learning",
            "neural network",
            "neural networks",
            "convolutional neural network",
            "convolutional neural networks",
            "cnn",
            "transformer",
        ),
    ),
    SubcategoryRule(
        name="Trivial Unlearning",
        needles=(
            # kNN / nearest-neighbor family
            "knn",
            "k-nn",
            "k nearest neighbor",
            "k-nearest neighbor",
            "k nearest neighbours",
            "k-nearest neighbours",
            "nearest neighbor",
            "nearest neighbours",
            "nearest-neighbor",
            "nearest-neighbours",
            # other classical / “simple” models often discussed as easier-to-unlearn
            "naive bayes",
            "naïve bayes",
            "linear regression",
            "logistic regression",
            "svm",
            "support vector machine",
            "support vector machines",
            "decision tree",
            "random forest",
            "k-means",
        ),
    ),
]


THEME_PRIORITY = [
    "Theory / Guarantees",
    "Attacks on Unlearning / Robustness",
    "Copyright / IP",
    "Epistemic Control",
    "Safety",
    "Regulations / Legal Compliance",
    "Privacy",
    "Backdoor/Poisoning Removal",
    "Fairness / Bias",
    "Model Quality / Utility",
    "Model Editing / Patching",
    "Efficiency / System Maintenance",
    "Sociotechnical",
]

# Theme grouping for motivation vs technical focus analysis.


MU_RELATED_REGEXES = [
    re.compile(r"\bunlearning\b", re.IGNORECASE),
    re.compile(r"\bunlearned\b", re.IGNORECASE),
    re.compile(r"\bmachine unlearning\b", re.IGNORECASE),
    re.compile(r"\bright to be forgotten\b", re.IGNORECASE),
]

MU_RELATED_PHRASES = (
    "data deletion",
    "data erasure",
    "data removal",
    "deletion request",
    "forget request",
    "forgetting request",
    "selective forgetting",
    "selective unlearning",
    "concept erasure",
    "concept removal",
    "knowledge removal",
    "forgetting of",
)

MU_EDITING_TERMS = (
    "model editing",
    "model rewriting",
    "model patching",
    "knowledge editing",
    "knowledge update",
    "weight editing",
    "parameter editing",
)

MU_ACTION_TERMS = (
    "unlearn",
    "unlearning",
    "forget",
    "forgetting",
    "erase",
    "erasure",
    "delete",
    "deletion",
    "remove",
    "removal",
    "redact",
    "redaction",
)


ML_CONTEXT_STRONG_HINTS = (
    "machine learning",
    "deep learning",
    "neural",
    "language model",
    "large language model",
    "llm",
    "transformer",
    "training data",
    "classification",
    "fine-tuning",
    "federated learning",
    "gradient",
)

AMBIGUOUS_NEEDLES_REQUIRE_CONTEXT = {
    "model editing",
    "model rewriting",
    "knowledge update",
    "knowledge editing",
}


def normalize(text: str) -> str:
    return (text or "").replace("\u00a0", " ").lower()


def _openreview_json(url: str, *, quiet_codes: set[int] | None = None, retries: int = 3) -> Dict:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as f:
                return json.load(f)
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < retries - 1:
                time.sleep(min(2 ** attempt, 8))
                continue
            if quiet_codes and e.code in quiet_codes:
                return {}
            print(f"OpenReview request failed: HTTP {e.code} for {url}", file=sys.stderr)
            return {}
        except urllib.error.URLError as e:
            print(f"OpenReview request failed: {e}", file=sys.stderr)
            return {}
    return {}


def _openreview_value(content: Dict, key: str, default: str | List[str] = ""):
    v = content.get(key, default)
    if isinstance(v, dict):
        return v.get("value", default)
    return v


def _openreview_cache_path(cache_dir: Path, venue_prefix: str, year: int) -> Path:
    safe = venue_prefix.replace(".", "_").replace("/", "_")
    return cache_dir / f"openreview_{safe}_{year}.json"


def fetch_openreview_notes(*, venue_prefix: str, year: int) -> List[Dict]:
    invitation = f"{venue_prefix}/{year}/Conference/-/Submission"
    base = "https://api2.openreview.net/notes?invitation=" + urllib.parse.quote(invitation)
    notes: List[Dict] = []
    offset = 0
    while True:
        url = f"{base}&limit={OPENREVIEW_LIMIT}&offset={offset}"
        data = _openreview_json(url, quiet_codes={400, 404})
        batch = data.get("notes", [])
        if not batch:
            break
        notes.extend(batch)
        if len(batch) < OPENREVIEW_LIMIT:
            break
        offset += OPENREVIEW_LIMIT
        time.sleep(OPENREVIEW_SLEEP_S)
    return notes


def openreview_rows_for_year(
    *,
    venue_prefix: str,
    venue_name: str,
    year: int,
    cache_dir: Path | None,
    refresh: bool,
) -> Tuple[List[Dict[str, str]], Counter]:
    rows: List[Dict[str, str]] = []
    stats = Counter()
    min_year = OPENREVIEW_VENUE_MIN_YEAR.get(venue_prefix, OPENREVIEW_MIN_YEAR)
    if year < min_year:
        return rows, stats

    cache_path = None
    if cache_dir is not None:
        cache_path = _openreview_cache_path(cache_dir, venue_prefix, year)
        if not refresh and cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                cached_rows = cached.get("rows", [])
                rows.extend(cached_rows)
                stats["openreview_notes"] += int(cached.get("notes_fetched", 0))
                stats["openreview_kept"] += len(cached_rows)
                stats["openreview_cache_hit"] += 1
                return rows, stats
            except Exception:
                # Fall through to refetch if cache is corrupt.
                pass

    notes = fetch_openreview_notes(venue_prefix=venue_prefix, year=year)
    stats["openreview_notes"] += len(notes)

    for note in notes:
        content = note.get("content", {}) or {}
        title = _openreview_value(content, "title", "") or ""
        abstract = _openreview_value(content, "abstract", "") or ""
        authors = _openreview_value(content, "authors", []) or []
        keywords = _openreview_value(content, "keywords", []) or []
        venue_value = _openreview_value(content, "venue", "") or ""
        forum = note.get("forum") or note.get("id") or ""

        if isinstance(authors, list):
            authors_str = "; ".join(a for a in authors if a)
        else:
            authors_str = str(authors)

        if isinstance(keywords, list):
            keywords_str = "; ".join(k for k in keywords if k)
        else:
            keywords_str = str(keywords)

        full_text = "\n".join([title, abstract, keywords_str])
        if not is_mu_related(full_text):
            continue

        row = {
            "Title": title,
            "Abstract": abstract,
            "Authors": authors_str,
            "Author Keywords": keywords_str,
            "Index Keywords": "",
            "Document Type": "cp",
            "Year": str(year),
            "DOI": "",
            "Link": f"https://openreview.net/forum?id={forum}" if forum else "",
            "Cited by": "",
            "Source": "OpenReview",
            "Venue": f"{venue_name} {year}",
            "OpenReview Venue": venue_value,
        }
        rows.append(row)
        stats["openreview_kept"] += 1

    if cache_dir is not None and cache_path is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_payload = {
            "venue_prefix": venue_prefix,
            "year": year,
            "notes_fetched": len(notes),
            "rows": rows,
        }
        cache_path.write_text(json.dumps(cache_payload, ensure_ascii=True), encoding="utf-8")
    return rows, stats


def collect_openreview_rows(
    years: Iterable[int], *, cache_dir: Path | None, refresh: bool
) -> Tuple[List[Dict[str, str]], Counter]:
    rows: List[Dict[str, str]] = []
    stats = Counter()
    for year in sorted(y for y in set(years) if y >= OPENREVIEW_MIN_YEAR):
        for venue_prefix, venue_name in OPENREVIEW_VENUES:
            venue_rows, venue_stats = openreview_rows_for_year(
                venue_prefix=venue_prefix,
                venue_name=venue_name,
                year=year,
                cache_dir=cache_dir,
                refresh=refresh,
            )
            rows.extend(venue_rows)
            stats.update(venue_stats)
            if not venue_stats.get("openreview_cache_hit"):
                time.sleep(OPENREVIEW_SLEEP_S)
    return rows, stats


def is_mu_related(text: str) -> bool:
    t = normalize(text)
    for rx in MU_RELATED_REGEXES:
        if rx.search(t):
            return True

    if any(p in t for p in MU_RELATED_PHRASES):
        return True

    # Editing/patching papers should count only when there's ML context *and* a clear forgetting/deletion signal.
    if any(e in t for e in MU_EDITING_TERMS) and any(h in t for h in ML_CONTEXT_STRONG_HINTS):
        if any(a in t for a in MU_ACTION_TERMS):
            return True

    return False


def theme_matches_weighted(
    *,
    title: str,
    abstract: str,
    author_kw: str,
    index_kw: str,
    mu_related: bool,
) -> Tuple[List[str], Dict[str, int]]:
    """
    Compute dominant-theme evidence with field-aware weights:
    - Title matches weigh more than keywords, which weigh more than abstract.
    """
    return theme_scores(
        title=title,
        abstract=abstract,
        author_kw=author_kw,
        index_kw=index_kw,
        mu_related=mu_related,
        weights=(3, 2, 1),
        normalize_scores=False,
    )


def theme_scores(
    *,
    title: str,
    abstract: str,
    author_kw: str,
    index_kw: str,
    mu_related: bool,
    weights: Tuple[int, int, int],
    normalize_scores: bool,
) -> Tuple[List[str], Dict[str, float]]:
    """
    Generic theme scorer with optional normalization.
    """
    t_title = normalize(title)
    t_abs = normalize(abstract)
    t_kw = normalize(f"{author_kw} {index_kw}")
    all_text = f"{t_title}\n{t_abs}\n{t_kw}"
    has_ml_context = any(h in all_text for h in ML_CONTEXT_STRONG_HINTS)

    matches: List[str] = []
    score: Dict[str, float] = {}

    w_title, w_kw, w_abs = weights

    for rule in THEMES:
        # Efficiency/System-maintenance is a *motivation within ML/unlearning*; avoid tagging
        # generic engineering papers as "efficiency" just because they contain words like
        # "efficient" or "scalable".
        if rule.name == "Efficiency / System Maintenance" and not (mu_related or has_ml_context):
            continue
        # Model editing terms can be generic; require ML context.
        if rule.name == "Model Editing / Patching" and not has_ml_context:
            continue
        # Backdoor/poisoning papers should mention an explicit MU action to count as MU thematics.
        if rule.name == "Backdoor/Poisoning Removal" and not any(a in all_text for a in MU_ACTION_TERMS):
            continue

        s = 0.0
        for needle in rule.needles:
            if needle in AMBIGUOUS_NEEDLES_REQUIRE_CONTEXT and not has_ml_context:
                continue
            if needle in t_title:
                s += w_title
            if needle in t_kw:
                s += w_kw
            if needle in t_abs:
                s += w_abs

        if s > 0:
            if normalize_scores:
                denom = max(len(rule.needles), 1)
                s = s / denom
            matches.append(rule.name)
            score[rule.name] = s

    return matches, score


def detect_subcategories(
    *,
    title: str,
    abstract: str,
    author_kw: str,
    index_kw: str,
) -> List[str]:
    """
    Return any matching subcategory labels.
    """
    t_title = normalize(title)
    t_abs = normalize(abstract)
    t_kw = normalize(f"{author_kw} {index_kw}")
    all_text = f"{t_title}\n{t_abs}\n{t_kw}"

    hits: List[str] = []
    for rule in SUBCATEGORIES:
        if any(n in all_text for n in rule.needles):
            hits.append(rule.name)
    return hits


def choose_primary_by_scores(scores: Dict[str, float], *, tie_break: str = "priority") -> str:
    if not scores:
        return ""
    best_score = max(scores.values())
    candidates = [t for t, s in scores.items() if s == best_score]
    if len(candidates) == 1:
        return candidates[0]
    if tie_break == "alpha":
        return sorted(candidates)[0]
    # default: priority order
    def _prio(t: str) -> int:
        return THEME_PRIORITY.index(t) if t in THEME_PRIORITY else 10**6

    return min(candidates, key=_prio)


def choose_primary(themes: List[str], scores: Dict[str, float]) -> str:
    if not themes:
        return ""
    return choose_primary_by_scores({t: scores.get(t, 0) for t in themes})


def keyword_hint(title: str, abstract: str, kwords: str, max_terms: int = 5) -> str:
    # crude extraction: keep alphabetic tokens length>=4, exclude stopwords
    text = f"{title} {kwords} {abstract}".lower()
    tokens = re.findall(r"[a-z][a-z\-]{3,}", text)
    counts = Counter(t for t in tokens if t not in STOPWORDS)
    common = [t for t, _ in counts.most_common(50)]

    # prefer MU-ish words to make hint informative
    preferred = [
        "evaluation", "benchmark", "forgetting", "distillation", "federated", "retrieval",
        "editing", "rewrite", "alignment", "safety", "privacy", "backdoor", "poison",
    ]
    chosen: List[str] = []
    for p in preferred:
        if p in counts and p not in chosen:
            chosen.append(p)
            if len(chosen) >= max_terms:
                break

    if len(chosen) < max_terms:
        for t in common:
            if t not in chosen:
                chosen.append(t)
            if len(chosen) >= max_terms:
                break

    return ", ".join(chosen[:max_terms])


def _to_int_year(y: str) -> int | None:
    y = (y or "").strip()
    if not y:
        return None
    try:
        return int(y)
    except ValueError:
        return None


def _title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())


def dedupe_rows(rows: List[Dict[str, str]]) -> Tuple[List[Dict[str, str]], int]:
    """
    Deduplicate by DOI when present, otherwise by (normalized title, year).
    Keep the highest-quality row when duplicates occur.
    """
    def _quality(r: Dict[str, str]) -> Tuple[int, int, int]:
        doi = (r.get("DOI", "") or "").strip()
        abstract = (r.get("Abstract", "") or "").strip()
        cited = (r.get("Cited by", "") or "").strip()
        source = (r.get("Source", "") or "").strip().lower()
        score = 0
        if doi:
            score += 5
        if abstract:
            score += 2
        if cited:
            score += 1
        if source == "scopus":
            score += 2
        return (score, len(abstract), len(doi))

    seen: Dict[Tuple[str, str, str], Dict[str, str]] = {}
    dup_count = 0
    for r in rows:
        doi = (r.get("DOI", "") or "").strip().lower()
        title_key = _title_key(r.get("Title", "") or "")
        year = (r.get("Year", "") or "").strip()
        if doi:
            key = ("doi", doi, "")
        elif title_key or year:
            key = ("title_year", title_key, year)
        else:
            # No stable key; keep as unique.
            key = ("row", str(id(r)), "")

        if key not in seen:
            seen[key] = r
        else:
            dup_count += 1
            if _quality(r) > _quality(seen[key]):
                seen[key] = r

    return list(seen.values()), dup_count


def main() -> None:
    root = Path(__file__).resolve().parent
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]
    refresh_openreview = False
    cache_dir: Path | None = None
    src_arg: str | None = None
    for arg in args:
        if arg == "--refresh-openreview":
            refresh_openreview = True
        elif arg == "--openreview-cache-temp":
            cache_dir = Path(tempfile.gettempdir()) / "openreview_cache"
        else:
            src_arg = arg

    if cache_dir is None:
        cache_path = out_dir / "openreview_cache"
        if cache_path.exists():
            shutil.rmtree(cache_path)
    # Input selection:
    # - if a path is provided, use it
    # - else prefer keeping input/output together in outputs/, but allow fallback to repo root
    if src_arg:
        src = Path(src_arg).expanduser().resolve()
    else:
        src = out_dir / "scopus_unlearnin_cs.csv"
        if not src.exists():
            src = out_dir / "scopus_export_unlearning_900.csv"
        if not src.exists():
            src = out_dir / "unlearning_combined_coded.csv"
        if not src.exists():
            src = root / "scopus_export_unlearning_900.csv"

    with src.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        input_fields = reader.fieldnames or []

    # Collect OpenReview submissions (ICML/NeurIPS/ICLR) for the same year range as Scopus.
    scopus_years = [
        y
        for y in (
            _to_int_year((r.get("Year", "") or "").strip()) for r in rows
        )
        if y is not None
    ]
    openreview_rows, openreview_stats = collect_openreview_rows(
        scopus_years, cache_dir=cache_dir, refresh=refresh_openreview
    )

    # De-duplicate OpenReview rows against Scopus by DOI or (title, year).
    scopus_doi = {
        (r.get("DOI", "") or "").strip().lower()
        for r in rows
        if (r.get("DOI", "") or "").strip()
    }
    scopus_title_year = {
        (_title_key(r.get("Title", "")), (r.get("Year", "") or "").strip())
        for r in rows
        if (r.get("Title", "") or "").strip()
    }

    deduped_openreview: List[Dict[str, str]] = []
    dup_count = 0
    for r in openreview_rows:
        doi = (r.get("DOI", "") or "").strip().lower()
        ty = (_title_key(r.get("Title", "")), (r.get("Year", "") or "").strip())
        if (doi and doi in scopus_doi) or (ty in scopus_title_year):
            dup_count += 1
            continue
        deduped_openreview.append(r)

    rows.extend(deduped_openreview)

    # Global deduplication across sources.
    rows, global_dup_count = dedupe_rows(rows)

    base_root = src.stem
    if base_root.endswith("_coded"):
        base_root = base_root[: -len("_coded")]
    base = "unlearning_combined" if (deduped_openreview or base_root == "unlearning_combined") else base_root
    out_csv = out_dir / f"{base}_coded.csv"

    coded_rows: List[Dict[str, str]] = []

    for r in rows:
        title = r.get("Title", "") or ""
        abstract = r.get("Abstract", "") or ""
        author_kw = r.get("Author Keywords", "") or ""
        index_kw = r.get("Index Keywords", "") or ""

        full_text = "\n".join([title, abstract, author_kw, index_kw])
        mu_related = is_mu_related(full_text)
        subcategories = detect_subcategories(title=title, abstract=abstract, author_kw=author_kw, index_kw=index_kw)

        themes, scores = theme_matches_weighted(
            title=title, abstract=abstract, author_kw=author_kw, index_kw=index_kw, mu_related=mu_related
        )
        primary = choose_primary(themes, scores)

        needs_new = "No"
        new_suggestion = ""

        # If nothing matched, decide whether this is out-of-scope or a new MU theme.
        # IMPORTANT: do NOT force out-of-scope just because 'unlearning' isn't mentioned;
        # papers can still match Security/Privacy/etc. motivations without that exact term.
        if not themes:
            needs_new = "Yes"
            if mu_related:
                hint = keyword_hint(title, abstract, f"{author_kw} {index_kw}")
                new_suggestion = (
                    f"Other MU objective (review) — hint: {hint}" if hint else "Other MU objective (review)"
                )
                themes = ["Uncategorized MU objective"]
                primary = "Uncategorized MU objective"
            else:
                themes = ["Out of scope / Not machine unlearning"]
                primary = "Out of scope / Not machine unlearning"
                new_suggestion = "Out of scope / Not machine unlearning"

        # Single-label coding: keep only the dominant theme.
        dominant_theme = primary

        coded = dict(r)
        coded["Is MU-related"] = "Yes" if mu_related else "No"
        coded["Dominant Theme"] = dominant_theme
        coded["Subcategory"] = "; ".join(subcategories)
        coded["Needs New Theme"] = needs_new
        coded["New Theme Suggestion"] = new_suggestion

        coded_rows.append(coded)

    # Write coded CSV
    extra_fields = [
        "Is MU-related",
        "Dominant Theme",
        "Subcategory",
        "Needs New Theme",
        "New Theme Suggestion",
    ]
    # Preserve source columns (e.g., OpenReview) while keeping Scopus order stable.
    all_input_fields = list(dict.fromkeys(input_fields + [k for r in rows for k in r.keys()]))
    out_fields = all_input_fields + [f for f in extra_fields if f not in all_input_fields]

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(coded_rows)

    print(f"Wrote: {out_csv}")
    print(f"Records: {len(coded_rows)}, about unlearning: {sum(r['Is MU-related'] == 'Yes' for r in coded_rows)}")


if __name__ == "__main__":
    main()
