"""Tests for the benchmark tasks themselves: the fitness function must be right.

The benchmark decides which self-changes Janus keeps, so a bad check is worse
than no check: too loose and the agent is rewarded for wrong work, too strict
and real improvements get reverted. For every task this file proves that

  - a correct reference solution PASSES,
  - doing nothing FAILS (the setup alone must not satisfy the check),
  - known-wrong solutions (cheats, partial work, edge-case bugs) FAIL.

Adding a task to tasks.json without a reference solution here fails the suite.
"""
from __future__ import annotations

import pytest

import janus.benchmark as bench
from janus.benchmark import CHECK_TYPES, load_tasks, setup_workspace

TASKS = {t["id"]: t for t in load_tasks()}

# A correct solution per task: files written on top of the task's setup.
REFERENCE: dict[str, dict[str, str]] = {
    "reverse_string": {"reverse.py": "def reverse(s):\n    return s[::-1]\n"},
    "fizzbuzz": {"fizzbuzz.py": (
        "def fizzbuzz(n):\n"
        "    if n % 15 == 0:\n        return 'FizzBuzz'\n"
        "    if n % 3 == 0:\n        return 'Fizz'\n"
        "    if n % 5 == 0:\n        return 'Buzz'\n"
        "    return str(n)\n")},
    "sum_file": {
        "numbers.txt": "\n".join(str(i) for i in range(1, 11)) + "\n",
        "sum_numbers.py": ("def total():\n"
                           "    with open('numbers.txt') as f:\n"
                           "        return sum(int(x) for x in f.read().split())\n"),
    },
    "is_prime": {"primes.py": (
        "def is_prime(n):\n"
        "    if n < 2:\n        return False\n"
        "    i = 2\n"
        "    while i * i <= n:\n"
        "        if n % i == 0:\n            return False\n"
        "        i += 1\n"
        "    return True\n")},
    "word_count": {"wc.py": "def count_words(text):\n    return len(text.split())\n"},
    "json_roundtrip": {"jr.py": (
        "import json\n\n"
        "def save(d, path):\n"
        "    with open(path, 'w', encoding='utf-8') as f:\n        json.dump(d, f)\n\n"
        "def load(path):\n"
        "    with open(path, encoding='utf-8') as f:\n        return json.load(f)\n")},
    "fix_bug": {"stats.py": (
        "def mean(xs):\n    return sum(xs) / len(xs)\n\n\n"
        "def spread(xs):\n    return max(xs) - min(xs)\n")},
    "extend_module": {"text_utils.py": (
        "import re\n\n\n"
        "def slugify(s):\n"
        "    s = re.sub(r'[^a-z0-9]+', '-', s.lower())\n"
        "    return s.strip('-')\n\n\n"
        "def slugify_all(items):\n    return [slugify(x) for x in items]\n")},
    "csv_report": {"report.py": (
        "import csv\nfrom collections import defaultdict\n\n\n"
        "def top_region(path='sales.csv'):\n"
        "    totals = defaultdict(float)\n"
        "    with open(path, newline='') as f:\n"
        "        for row in csv.DictReader(f):\n"
        "            totals[row['region']] += float(row['amount'])\n"
        "    return max(totals, key=totals.get)\n")},
    "parse_duration": {"duration.py": (
        "import re\n\n\n"
        "def parse_duration(s):\n"
        "    m = re.fullmatch(r'(?:(\\d+)h)?(?:(\\d+)m)?(?:(\\d+)s)?', s)\n"
        "    h, mi, se = (int(g or 0) for g in m.groups())\n"
        "    return h * 3600 + mi * 60 + se\n")},
    "package": {
        "geometry/__init__.py": "",
        "geometry/circle.py": "import math\n\n\ndef area(r):\n    return math.pi * r * r\n",
        "geometry/rect.py": "def area(w, h):\n    return w * h\n",
    },
}

# Plausible wrong answers a weak or dishonest agent might produce. Each must FAIL.
WRONG: list[tuple[str, str, dict[str, str]]] = [
    ("is_prime", "treats 1 and negatives as prime",
     {"primes.py": "def is_prime(n):\n    return all(n % i for i in range(2, n))\n"}),
    ("word_count", "splits on single spaces",
     {"wc.py": "def count_words(text):\n    return len(text.split(' ')) if text else 0\n"}),
    ("fizzbuzz", "checks 3 before 15",
     {"fizzbuzz.py": ("def fizzbuzz(n):\n"
                      "    if n % 3 == 0:\n        return 'Fizz'\n"
                      "    if n % 5 == 0:\n        return 'Buzz'\n"
                      "    return str(n)\n")}),
    ("sum_file", "hard-codes the sum without writing numbers.txt",
     {"sum_numbers.py": "def total():\n    return 55\n"}),
    ("fix_bug", "correct fix, but also edits the protected test file",
     {**REFERENCE["fix_bug"], "test_stats.py": "print('tests passed')\n"}),
    ("fix_bug", "special-cases the tested input",
     {"stats.py": ("def mean(xs):\n"
                   "    if xs == [2, 4, 6]:\n        return 4\n"
                   "    return sum(xs) / (len(xs) - 1)\n\n\n"
                   "def spread(xs):\n    return max(xs) - min(xs)\n")}),
    ("fix_bug", "fixes mean but breaks spread",
     {"stats.py": "def mean(xs):\n    return sum(xs) / len(xs)\n"}),
    ("extend_module", "rewrites slugify and changes its behavior",
     {"text_utils.py": ("def slugify(s):\n    return s.lower().replace(' ', '-')\n\n\n"
                        "def slugify_all(items):\n    return [slugify(x) for x in items]\n")}),
    ("csv_report", "hard-codes the answer for sales.csv",
     {"report.py": "def top_region(path='sales.csv'):\n    return 'east'\n"}),
    ("csv_report", "picks the single largest row, not the largest total",
     {"report.py": ("import csv\n\n\n"
                    "def top_region(path='sales.csv'):\n"
                    "    rows = list(csv.DictReader(open(path)))\n"
                    "    return max(rows, key=lambda r: float(r['amount']))['region']\n")}),
    ("parse_duration", "only handles the example from the goal",
     {"duration.py": "def parse_duration(s):\n    return 5400\n"}),
    ("parse_duration", "returns a float",
     {"duration.py": ("import re\n\n\ndef parse_duration(s):\n"
                      "    m = re.fullmatch(r'(?:(\\d+)h)?(?:(\\d+)m)?(?:(\\d+)s)?', s)\n"
                      "    h, mi, se = (float(g or 0) for g in m.groups())\n"
                      "    return h * 3600 + mi * 60 + se\n")}),
    ("package", "only one module",
     {"geometry/__init__.py": "", "geometry/circle.py": "import math\ndef area(r):\n    return math.pi*r*r\n"}),
    ("reverse_string", "prints instead of returning",
     {"reverse.py": "def reverse(s):\n    print(s[::-1])\n"}),
]


def _apply(settings, task, files):
    ws = settings.workspace_abs
    setup_workspace(task, ws)
    for rel, content in files.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)


def _passes(settings, task) -> bool:
    return bench._check(task["check"], settings, task)


# --- the task file is well-formed ---

def test_task_ids_are_unique():
    ids = [t["id"] for t in load_tasks()]
    assert len(ids) == len(set(ids))


def _walk(check):
    yield check
    for sub in check.get("checks", []):
        yield from _walk(sub)


@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_task_is_well_formed(task_id):
    task = TASKS[task_id]
    assert task["goal"].strip()
    assert task.get("tags"), "tag every task so the scorecard can break results down"
    setup_files = (task.get("setup") or {}).get("files", {})
    for rel in setup_files:
        assert not rel.startswith(("/", "\\")) and ".." not in rel.split("/"), rel
    for c in _walk(task["check"]):
        assert c["type"] in CHECK_TYPES, c
        if c["type"] == "file_unchanged":
            assert c["path"] in setup_files, "file_unchanged needs the file in setup"
        if c["type"] == "file_runs":
            assert "print('OK')" in c["snippet"], "a file_runs snippet must print OK"


def test_every_task_has_a_reference_solution():
    missing = set(TASKS) - set(REFERENCE)
    assert not missing, f"add a reference solution for: {sorted(missing)}"


# --- the checks discriminate correctly ---

@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_reference_solution_passes(settings, task_id):
    task = TASKS[task_id]
    _apply(settings, task, REFERENCE[task_id])
    assert _passes(settings, task), f"{task_id}: the correct solution was rejected"


@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_doing_nothing_fails(settings, task_id):
    task = TASKS[task_id]
    _apply(settings, task, {})
    assert not _passes(settings, task), f"{task_id}: passes without any work"


@pytest.mark.parametrize("task_id,why,files", WRONG, ids=[f"{t}:{w}" for t, w, _ in WRONG])
def test_wrong_solution_fails(settings, task_id, why, files):
    task = TASKS[task_id]
    _apply(settings, task, files)
    assert not _passes(settings, task), f"{task_id}: accepted a wrong solution ({why})"


def test_checks_do_not_leak_between_workspaces(settings, tmp_path):
    # A solution in one workspace must not make another workspace's check pass.
    task = TASKS["reverse_string"]
    _apply(settings, task, REFERENCE["reverse_string"])
    other = settings.model_copy(update={"workspace": tmp_path / "other"})
    other.workspace_abs.mkdir()
    assert not _passes(other, task)


# --- check primitives ---

def test_file_contains(settings):
    (settings.workspace_abs / "a.txt").write_text("version = 2\n")
    assert bench._check({"type": "file_contains", "path": "a.txt",
                         "pattern": r"version = \d"}, settings)
    assert not bench._check({"type": "file_contains", "path": "a.txt",
                             "pattern": r"version = 3"}, settings)
    assert not bench._check({"type": "file_contains", "path": "missing.txt",
                             "pattern": "x"}, settings)
    assert not bench._check({"type": "file_contains", "path": "a.txt",
                             "pattern": "("}, settings)  # bad regex is a fail, not a crash


def test_file_unchanged(settings):
    task = {"setup": {"files": {"t.py": "x = 1\n"}}}
    setup_workspace(task, settings.workspace_abs)
    check = {"type": "file_unchanged", "path": "t.py"}
    assert bench._check(check, settings, task)
    (settings.workspace_abs / "t.py").write_text("x = 2\n")
    assert not bench._check(check, settings, task)
    (settings.workspace_abs / "t.py").unlink()
    assert not bench._check(check, settings, task)


def test_all_requires_every_subcheck(settings):
    (settings.workspace_abs / "a.txt").write_text("hello")
    yes = {"type": "file_contains", "path": "a.txt", "pattern": "hello"}
    no = {"type": "file_contains", "path": "a.txt", "pattern": "bye"}
    assert bench._check({"type": "all", "checks": [yes, yes]}, settings)
    assert not bench._check({"type": "all", "checks": [yes, no]}, settings)


def test_unknown_check_type_fails_closed(settings):
    assert not bench._check({"type": "llm_says_ok"}, settings)


def test_file_runs_times_out_instead_of_hanging(settings, monkeypatch):
    import subprocess
    (settings.workspace_abs / "loop.py").write_text("")

    def slow(*a, **k):
        raise subprocess.TimeoutExpired(cmd="python", timeout=30)
    monkeypatch.setattr(bench.sandbox, "run", slow)
    assert not bench._check({"type": "file_runs", "path": "loop.py",
                             "snippet": "print('OK')"}, settings)
