"""How reliable each case was in a run that repeated it (``evaluate(..., trials=N)``).

Trials are not retries. Every attempt counts, an attempt that errors is never hidden, and no
attempt is picked to stand for the others.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from traceroot.eval.results import EvalItemResult, EvalRunResult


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
