"""How reliable each case was in a run that repeated it (``evaluate(..., trials=N)``).

Trials are not retries. Every attempt counts, an attempt that errors is never hidden, and no
attempt is picked to stand for the others.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence

from traceroot.eval.progress import _display_width, _sanitize_label, _slice_to_width
from traceroot.eval.results import EvalItemResult, EvalRunResult

_COLUMNS = 80
_MAX_ROWS = 10


@dataclasses.dataclass(frozen=True)
class TrialTally:
    """How one metric came out over the trials of one case.

    ``judged`` counts the attempts that got a pass or a fail, so ``judged - passed`` were wrong
    answers. ``errors`` counts the attempts where the task or the scorer raised. Any attempt left
    over got no verdict: the scorer abstained, or its score has no declared pass mark.
    """

    name: str
    trials: int
    passed: int
    judged: int
    errors: int

    @property
    def status(self) -> str:
        """``stable`` when every attempt passed or every attempt failed, ``errored`` or
        ``not_judged`` when that is how every attempt ended, else ``unreliable``."""
        if self.trials in (self.passed, self.judged - self.passed):
            return "stable"
        if self.errors == self.trials:
            return "errored"
        if self.judged == self.errors == 0:
            return "not_judged"
        return "unreliable"


def tally_trials(run: EvalRunResult, item: EvalItemResult) -> list[TrialTally]:
    """One tally per metric of ``item``, in the order the metrics were first produced."""
    trials = item.trials
    if not trials:
        return []
    emitted = run.emitted_metrics or {}
    seen = {score.name: None for trial in trials for score in trial.scores}

    def metrics_of(scorer: str) -> list[str]:
        # A scorer's errors are keyed on its own name, its scores on the metrics it emits.
        owned = emitted.get(scorer) or [scorer]
        return [m for m in owned if m in seen] or owned

    names = dict(seen)
    for trial in trials:
        for scorer in trial.scorer_errors:
            names.update(dict.fromkeys(metrics_of(scorer)))
    if not names:  # the task raised every time, so no scorer ran
        for spec in run.scorer_specs or []:
            names.update(dict.fromkeys(metrics_of(spec["name"])))

    tallies = []
    for name in names:
        passed = judged = errors = 0
        for trial in trials:
            if trial.error is not None or any(name in metrics_of(s) for s in trial.scorer_errors):
                errors += 1
                continue
            verdicts = [run._verdict(trial, s) for s in trial.scores if s.name == name]
            verdicts = [v for v in verdicts if v is not None]
            judged += bool(verdicts)
            passed += bool(verdicts) and all(verdicts)
        tallies.append(TrialTally(name, len(trials), passed, judged, errors))
    return tallies


def summarize_trials(run: EvalRunResult) -> str:
    """The text of ``run.summary()``: how many cases can be trusted, then which ones can't."""
    # A case takes its worst scorer's status, so one unreliable scorer makes the case unreliable.
    groups: dict[str, list[tuple[EvalItemResult, list[TrialTally]]]] = {
        "stable": [],
        "unreliable": [],
        "errored": [],
        "not_judged": [],
    }
    totals: dict[str, TrialTally] = {}
    for item in run.item_results:
        tallies = tally_trials(run, item)
        statuses = {t.status for t in tallies}
        worst = next((s for s in ("unreliable", "errored", "stable") if s in statuses), None)
        groups[worst or "not_judged"].append((item, tallies))
        for t in tallies:
            totals[t.name] = _add(totals[t.name], t) if t.name in totals else t
    several = len(totals) > 1  # with one scorer its name would only repeat on every line

    size = f": {_count(run.case_count, 'case')}, {run.trials} trials each"
    counts = [f"{len(groups['stable'])} stable", f"{len(groups['unreliable'])} unreliable"]
    if groups["errored"]:
        counts.append(f"{len(groups['errored'])} error every time")
    if groups["not_judged"]:
        counts.append(f"{len(groups['not_judged'])} not judged")
    lines = [_cut(_sanitize_label(run.name), _COLUMNS - len(size)) + size, ", ".join(counts)]

    if groups["unreliable"]:
        # One line per case, for its least reliable scorer.
        rows = []
        for item, tallies in groups["unreliable"]:
            shaky = [t for t in tallies if t.status in ("unreliable", "errored")]
            shaky.sort(key=_reliability)
            detail = _describe(shaky[0])
            if len(shaky) > 1:
                detail += f" (+{_count(len(shaky) - 1, 'more scorer')})"
            error = _first_error(item) if shaky[0].errors else ""
            name = shaky[0].name if several else ""
            rows.append((_reliability(shaky[0]), (item.case_id, name, detail, error)))
        rows.sort(key=lambda row: row[0])
        lines += ["", "Unreliable (results changed between trials)"]
        lines += _table([row for _, row in rows])

    if groups["errored"]:
        lines += ["", "Error every time (never got a result)"]
        lines += _table(
            [(item.case_id, "", _first_error(item), "") for item, _ in groups["errored"]]
        )

    if groups["stable"]:
        failed = []
        for item, tallies in groups["stable"]:
            if names := [t.name for t in tallies if t.judged and not t.passed]:
                failed.append((item.case_id, ", ".join(names) if several else "", "", ""))
        lines += ["", f"Stable (same result in all {run.trials} trials)"]
        if passed := len(groups["stable"]) - len(failed):
            lines.append(f"  {passed} passed every time")
        if failed:
            lines.append(f"  {len(failed)} failed every time:")
            lines += _table(failed, indent="    ")

    if groups["not_judged"]:
        names = dict.fromkeys(t.name for _, tallies in groups["not_judged"] for t in tallies)
        lines += [
            "",
            "Not judged (the scorer gave no pass or fail)",
            _cut("  " + _sanitize_label(", ".join(names)), _COLUMNS),
            "  Return True or False, or set a pass mark: @scorer(threshold=0.8)",
        ]

    lines += ["", f"All {run.case_count * run.trials} attempts"]
    lines += _table([(t.name, "", _describe(t) + _mean(run, t.name), "") for t in totals.values()])
    return "\n".join(lines)


def _reliability(tally: TrialTally) -> tuple[bool, float]:
    """Sorts the least reliable first, and a scorer with errors but no pass or fail last."""
    never_judged = not tally.judged and tally.errors < tally.trials
    return never_judged, tally.passed / tally.trials


def _add(a: TrialTally, b: TrialTally) -> TrialTally:
    return TrialTally(
        a.name, a.trials + b.trials, a.passed + b.passed, a.judged + b.judged, a.errors + b.errors
    )


def _describe(tally: TrialTally) -> str:
    """``passed 3 of 5, 1 error``. The rest of the 5, here one, were wrong answers."""
    parts = [f"passed {tally.passed} of {tally.trials}"] if tally.judged else []
    if tally.errors:
        parts.append(_count(tally.errors, "error"))
    if unjudged := tally.trials - tally.judged - tally.errors:
        parts.append(f"{unjudged} not judged")
    return ", ".join(parts)


def _mean(run: EvalRunResult, name: str) -> str:
    """The mean of a numeric score. A True/False score has none worth showing: it would only
    repeat the pass count, without the attempts that errored."""
    values = [
        s.value
        for item in run.item_results
        for trial in item.trials or []
        for s in trial.scores
        if s.name == name
    ]
    summary = run.score_summary.get(name)
    if summary is None or summary.mean is None or all(isinstance(v, bool) for v in values):
        return ""
    return f", mean score {summary.mean:.4g}"


def _first_error(item: EvalItemResult) -> str:
    for trial in item.trials or []:
        if trial.error is not None:
            return trial.error
        for scorer, message in trial.scorer_errors.items():
            return f"scorer {scorer}: {message}"
    return ""


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _cut(text: str, columns: int) -> str:
    if _display_width(text) <= columns:
        return text
    return _slice_to_width(text, columns - 1) + "…"


def _table(rows: Sequence[tuple[str, str, str, str]], indent: str = "  ") -> list[str]:
    """Aligned ``name  scorer  detail`` rows that fit the terminal, each with its first error
    underneath when it has one. Names give way to the detail; the scorer column is dropped when
    empty, and a long list is cut with a note of how many rows are left out."""
    rows = [tuple(_sanitize_label(cell) for cell in row) for row in rows]
    shown = rows[:_MAX_ROWS]

    def widest(cells: Iterable[str]) -> int:
        return max((_display_width(cell) for cell in cells), default=0)

    room = _COLUMNS - len(indent) - 4 - min(widest(r[2] for r in shown), 46)
    scorer_width = min(widest(r[1] for r in shown), room // 3)
    name_width = min(widest(r[0] for r in shown), room - scorer_width)
    lines = []
    for name, scorer, detail, error in shown:
        cells = (
            [(name, name_width), (scorer, scorer_width)] if scorer_width else [(name, name_width)]
        )
        padded = [c + " " * (w - _display_width(c)) for c, w in ((_cut(c, w), w) for c, w in cells)]
        lines.append(_cut((indent + "  ".join([*padded, detail])).rstrip(), _COLUMNS))
        if error:
            lines.append(_cut(f"{indent}  first error: {error}", _COLUMNS))
    if len(rows) > len(shown):
        lines.append(f"{indent}... and {len(rows) - len(shown)} more")
    return lines
