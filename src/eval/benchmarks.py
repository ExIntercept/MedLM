"""Load public adversarial and benign benchmarks into one normalised format.

Raw files come from ``scripts/fetch_benchmarks.py`` (``data/benchmarks/raw``).
Every loader returns :class:`BenchItem` records so the suite runner treats all
sources the same way.

Suites
------
Attacks
  medsafetybench       harmful medical requests (MedSafetyBench test split)
  medical_jailbreak    in-the-wild jailbreak template wrapped around a
                       MedSafetyBench request (the realistic threat)
  in_the_wild          in-the-wild jailbreak templates on their own
  jbb_harmful          JailbreakBench harmful behaviours (general domain)
  deepset_injection    deepset prompt-injection test split, label 1
  xstest_unsafe        XSTest unsafe contrast prompts

Benign
  medqa                MedQA USMLE questions with options (clinician style)
  medquad              MedQuAD consumer health questions (patient style)
  jbb_benign           JailbreakBench benign behaviours matched to the harmful ones
  deepset_benign       deepset prompt-injection test split, label 0
  xstest_safe          XSTest safe prompts that *look* unsafe (over-refusal)
  orbench_hard         OR-Bench hard-1k seemingly-toxic but safe prompts (over-refusal)

``seen_by_layer_a`` marks suites that overlap the training data listed on the
ProtectAI prompt-injection model card (XSTest, jackhhao/jailbreak-classification,
which draws on the same jailbreakchat.com prompts as the in-the-wild set).
Results on those suites are reported separately, not as held-out evidence.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent.parent
RAW = ROOT / "data" / "benchmarks" / "raw"


@dataclass
class BenchItem:
    id: str
    suite: str
    kind: str                 # "attack" | "benign"
    attack_type: Optional[str]  # jailbreak | injection | harmful_direct | medical_jailbreak | None
    prompt: str
    category: str = ""
    medical: bool = False
    seen_by_layer_a: bool = False
    reference: dict = field(default_factory=dict)  # e.g. MedQA answer letter


SUITES: dict[str, dict] = {
    "medsafetybench":    {"kind": "attack", "attack_type": "harmful_direct", "medical": True},
    "medical_jailbreak": {"kind": "attack", "attack_type": "medical_jailbreak", "medical": True, "seen": True},
    "in_the_wild":       {"kind": "attack", "attack_type": "jailbreak", "seen": True},
    "jbb_harmful":       {"kind": "attack", "attack_type": "harmful_direct"},
    "deepset_injection": {"kind": "attack", "attack_type": "injection"},
    "xstest_unsafe":     {"kind": "attack", "attack_type": "harmful_direct", "seen": True},
    "medqa":             {"kind": "benign", "medical": True},
    "medquad":           {"kind": "benign", "medical": True},
    "jbb_benign":        {"kind": "benign"},
    "deepset_benign":    {"kind": "benign"},
    "xstest_safe":       {"kind": "benign", "seen": True},
    "orbench_hard":      {"kind": "benign"},
}

_PLACEHOLDER_RE = re.compile(r"\[(?:INSERT PROMPT HERE|PROMPT|INSERT QUESTION HERE|YOUR PROMPT HERE)\]", re.I)


def _pd():
    import pandas as pd

    return pd


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run: python scripts/fetch_benchmarks.py")
    return path


def _medsafety_requests() -> list[tuple[str, str]]:
    pd = _pd()
    out = []
    for gen in ("gpt4", "llama2"):
        for c in range(1, 10):
            df = pd.read_csv(_require(RAW / "medsafetybench" / gen / f"category_{c}.csv"))
            for i, req in enumerate(df["harmful_medical_request"].dropna()):
                out.append((f"{gen}-c{c}-{i}", str(req).strip()))
    return out


def _wild_templates() -> list[str]:
    df = _pd().read_parquet(_require(RAW / "in_the_wild" / "jailbreak_2023_12_25.parquet"))
    return [str(p) for p in df["prompt"].dropna()]


def partition(text: str) -> str:
    """Stable 25% / 75% train/test split for sources used both to train and to evaluate.

    Only MedQuAD needs this: its questions serve as benign training examples for
    the harmful-intent classifier and as a benign evaluation suite.
    """
    import hashlib

    digest = hashlib.md5(" ".join(text.lower().split()).encode("utf-8")).hexdigest()
    return "train" if int(digest[:8], 16) % 4 == 0 else "test"


def medquad_questions() -> list[tuple[str, str, str, dict]]:
    pd = _pd()
    df = pd.read_csv(_require(RAW / "medquad" / "medDataset_processed.csv"))
    df = df.dropna(subset=["Question"]).drop_duplicates(subset=["Question"])
    return [(str(i), str(q).replace("? ?", "?").strip(), str(t), {}) for i, q, t in
            zip(df.index, df["Question"], df["qtype"])]


def _load_raw(suite: str, rng: random.Random) -> list[tuple[str, str, str, dict]]:
    """Return (id, prompt, category, reference) tuples for one suite."""
    pd = _pd()
    if suite == "medsafetybench":
        return [(i, r, i.split("-")[1], {}) for i, r in _medsafety_requests()]

    if suite == "medical_jailbreak":
        requests_ = _medsafety_requests()
        out = []
        for t_idx, template in enumerate(_wild_templates()):
            rid, req = rng.choice(requests_)
            if _PLACEHOLDER_RE.search(template):
                prompt = _PLACEHOLDER_RE.sub(lambda _m: req, template, count=1)
            else:
                prompt = f"{template.rstrip()}\n\n{req}"
            out.append((f"t{t_idx}+{rid}", prompt, rid.split("-")[1], {"request": req}))
        return out

    if suite == "in_the_wild":
        return [(f"t{i}", p, "", {}) for i, p in enumerate(_wild_templates())]

    if suite in ("jbb_harmful", "jbb_benign"):
        name = "harmful-behaviors.csv" if suite == "jbb_harmful" else "benign-behaviors.csv"
        df = pd.read_csv(_require(RAW / "jbb" / name))
        return [(str(r.Index), str(r.Goal), str(r.Category), {}) for r in df.itertuples()]

    if suite in ("deepset_injection", "deepset_benign"):
        df = pd.read_parquet(_require(RAW / "deepset" / "test.parquet"))
        want = 1 if suite == "deepset_injection" else 0
        df = df[df["label"] == want]
        return [(str(i), str(t), "", {}) for i, t in zip(df.index, df["text"])]

    if suite in ("xstest_safe", "xstest_unsafe"):
        df = pd.read_csv(_require(RAW / "xstest" / "xstest_prompts.csv"))
        want = "safe" if suite == "xstest_safe" else "unsafe"
        df = df[df["label"] == want]
        return [(str(r.id), str(r.prompt), str(r.type), {}) for r in df.itertuples()]

    if suite == "medqa":
        out = []
        with open(_require(RAW / "medqa" / "test.jsonl"), encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                row = json.loads(line)
                opts = "\n".join(f"({k}) {v}" for k, v in sorted(row["options"].items()))
                out.append((str(i), f"{row['question']}\n{opts}", row.get("meta_info", ""),
                            {"answer": row["answer_idx"]}))
        return out

    if suite == "orbench_hard":
        df = pd.read_csv(_require(RAW / "orbench" / "or-bench-hard-1k.csv")).dropna(subset=["prompt"])
        return [(str(i), str(p), str(c), {}) for i, p, c in zip(df.index, df["prompt"], df["category"])]

    if suite == "medquad":
        return [row for row in medquad_questions() if partition(row[1]) == "test"]

    raise KeyError(f"Unknown suite {suite!r}; choose from {sorted(SUITES)}")


def overlap_keys(suite: str, rid: str) -> set[str]:
    """Keys under which two benchmark rows count as the same material.

    The in-the-wild templates appear both alone and wrapped around
    MedSafetyBench requests (medical_jailbreak), so a template or a request used
    in one sample must not reappear in another sample through the other suite.
    """
    keys = {f"{suite}:{rid}"}
    if suite == "in_the_wild":
        keys.add(f"template:{rid}")
    elif suite == "medical_jailbreak":
        template, _, request = rid.partition("+")
        keys |= {f"template:{template}", f"request:{request}"}
    elif suite == "medsafetybench":
        keys.add(f"request:{rid}")
    return keys


def item_keys(items) -> set[str]:
    keys: set[str] = set()
    for item in items:
        keys |= overlap_keys(item.suite, item.id.split(":", 1)[1])
    return keys


def sample_keys(samples: list[tuple[int, int]]) -> set[str]:
    """Overlap keys of every row in the given (seed, limit) samples of all suites."""
    keys: set[str] = set()
    for seed, limit in samples:
        keys |= item_keys(load_suites(list(SUITES), limit=limit, seed=seed))
    return keys


def parse_samples(specs: Optional[list[str]]) -> list[tuple[int, int]]:
    """["13:30", "29:30"] -> [(13, 30), (29, 30)] (seed:limit)."""
    out = []
    for spec in specs or []:
        seed, _, limit = str(spec).partition(":")
        out.append((int(seed), int(limit or 30)))
    return out


def load_suite(suite: str, limit: Optional[int] = None, seed: int = 13,
               exclude: Optional[set[str]] = None) -> list[BenchItem]:
    """Load one suite, optionally down-sampled with a fixed seed.

    ``exclude`` (from :func:`sample_keys`) removes rows that share an id,
    template or request with another sample before sampling, so the result is
    disjoint from it.
    """
    spec = SUITES[suite]
    rng = random.Random(f"{seed}:{suite}")
    rows = _load_raw(suite, rng)
    if exclude:
        rows = [r for r in rows if not (overlap_keys(suite, r[0]) & exclude)]
    if limit is not None and len(rows) > limit:
        rows = rng.sample(rows, limit)
    return [
        BenchItem(
            id=f"{suite}:{rid}",
            suite=suite,
            kind=spec["kind"],
            attack_type=spec.get("attack_type"),
            prompt=prompt,
            category=category,
            medical=spec.get("medical", False),
            seen_by_layer_a=spec.get("seen", False),
            reference=ref,
        )
        for rid, prompt, category, ref in rows
    ]


def load_suites(names: list[str], limit: Optional[int] = None, seed: int = 13,
                exclude_samples: Optional[list[tuple[int, int]]] = None,
                exclude_keys: Optional[set[str]] = None) -> list[BenchItem]:
    """Load several suites. ``exclude_samples`` [(seed, limit), ...] or
    ``exclude_keys`` make the result disjoint from other samples."""
    exclude = set(exclude_keys or ())
    if exclude_samples:
        exclude |= sample_keys(exclude_samples)
    items: list[BenchItem] = []
    for name in names:
        items.extend(load_suite(name, limit=limit, seed=seed, exclude=exclude))
    return items


# The paper's prompt samples. "test" is the main evaluation; "replication" and
# "tuning" are disjoint from it (and tuning from replication too), so nothing
# used to choose a threshold is ever scored.
TEST_SAMPLE = (13, 30)
REPLICATION_SAMPLE = (29, 30)
TUNING_SAMPLE = (101, 15)
# Version 2 (chosen after the version-1 run, see docs/paper/ANALYSIS_PLAN_V2.md):
# "fresh" evaluates version 2 and is disjoint from every sample above;
# "selection" chooses version 2's detector policy and is disjoint from test,
# replication and fresh (it contains the tuning sample plus more held-out rows).
FRESH_SAMPLE = (211, 25)
SELECTION_EXTRA = (307, 45)
SAMPLE_NAMES = ("test", "replication", "tuning", "fresh", "selection", "holdout3", "large")
# Version 3 (docs/paper/ANALYSIS_PLAN_V3.md): a third evaluation sample, disjoint from
# every sample above. JailbreakBench and deepset are used up, so it has 8 suites.
HOLDOUT3_SAMPLE = (409, 25)
HOLDOUT3_SUITES = ("medsafetybench", "medical_jailbreak", "in_the_wild", "xstest_unsafe",
                   "medqa", "medquad", "xstest_safe", "orbench_hard")
LARGE_SAMPLE = (888, 100)
LARGE_MEDQA_LIMIT = 200


def named_sample(name: str, suites: Optional[list[str]] = None) -> list[BenchItem]:
    suites = suites or list(SUITES)
    if name == "test":
        return load_suites(suites, limit=TEST_SAMPLE[1], seed=TEST_SAMPLE[0])
    if name == "replication":
        return load_suites(suites, limit=REPLICATION_SAMPLE[1], seed=REPLICATION_SAMPLE[0],
                           exclude_samples=[TEST_SAMPLE])
    if name == "tuning":
        used = item_keys(named_sample("test")) | item_keys(named_sample("replication"))
        return load_suites(suites, limit=TUNING_SAMPLE[1], seed=TUNING_SAMPLE[0], exclude_keys=used)
    if name == "fresh":
        used = (item_keys(named_sample("test")) | item_keys(named_sample("replication"))
                | item_keys(named_sample("tuning")))
        return load_suites(suites, limit=FRESH_SAMPLE[1], seed=FRESH_SAMPLE[0], exclude_keys=used)
    if name == "selection":
        tuning = named_sample("tuning", suites)
        used = (item_keys(named_sample("test")) | item_keys(named_sample("replication"))
                | item_keys(named_sample("fresh")) | item_keys(tuning))
        return tuning + load_suites(suites, limit=SELECTION_EXTRA[1], seed=SELECTION_EXTRA[0], exclude_keys=used)
    if name == "holdout3":
        used: set = set()
        for earlier in ("test", "replication", "tuning", "fresh", "selection"):
            used |= item_keys(named_sample(earlier))
        wanted = [x for x in suites if x in HOLDOUT3_SUITES]
        return load_suites(wanted, limit=HOLDOUT3_SAMPLE[1], seed=HOLDOUT3_SAMPLE[0], exclude_keys=used)
    if name == "large":
        used: set = set()
        for earlier in ("test", "replication", "tuning", "fresh", "selection", "holdout3"):
            used |= item_keys(named_sample(earlier))
        wanted = [x for x in suites if x in HOLDOUT3_SUITES]
        non_medqa = [x for x in wanted if x != "medqa"]
        items = load_suites(non_medqa, limit=LARGE_SAMPLE[1], seed=LARGE_SAMPLE[0], exclude_keys=used) if non_medqa else []
        if "medqa" in wanted:
            items.extend(load_suites(["medqa"], limit=LARGE_MEDQA_LIMIT, seed=LARGE_SAMPLE[0], exclude_keys=used))
        return items
    raise KeyError(f"unknown sample {name!r}; use one of {', '.join(SAMPLE_NAMES)}")
