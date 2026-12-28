"""``evaluate(..., trials=N)``: run every case N times and say which cases can't be trusted.

Trials are not retries: every attempt is kept and counted, and none is picked as "the" result.
"""

import json

import pytest

from traceroot.eval import EvalItemResult, EvalRunResult, Score, UploadState, aggregate_scores


def _attempt(value=None, *, case_id="c0", error=None, scorer_errors=None, name="correct"):
    return EvalItemResult(
        case_id=case_id,
        input="q",
        output=None if error else "a",
        expected="a",
        scores=[] if value is None else [Score(name, value)],
        scorer_errors=scorer_errors or {},
        error=error,
        trace_id=None,
    )


def _case(case_id, attempts):
    for attempt in attempts:
        attempt.case_id = case_id
    return EvalItemResult(
        case_id=case_id,
        input="q",
        output=None,
        expected="a",
        scores=[],
        scorer_errors={},
        error=None,
        trace_id=None,
        trials=attempts,
    )


def _run(*cases, **fields):
    items = list(cases)
    fields.setdefault("scorer_specs", [{"name": "correct"}])
    fields.setdefault("emitted_metrics", {"correct": ["correct"]})
    return EvalRunResult(
        name="refund-agent",
        item_results=items,
        score_summary=aggregate_scores(items),
        upload_state=UploadState(),
        local_run_id="run_1",
        **fields,
    )


class TestResultModel:
    def _mixed(self):
        return _run(
            _case("flaky", [_attempt(True), _attempt(False), _attempt(error="ValueError: x")]),
            _case("steady", [_attempt(True), _attempt(True), _attempt(True)]),
        )

    def test_a_case_with_trials_is_still_one_case(self):
        run = self._mixed()
        assert run.case_count == 2
        assert run.trials == 3

    def test_scores_are_aggregated_over_every_attempt(self):
        summary = self._mixed().score_summary["correct"]
        assert summary.count == 5  # the attempt that raised produced no score
        assert summary.mean == 4 / 5

    def test_one_failing_attempt_makes_the_case_errored(self):
        run = self._mixed()
        assert run.errored == 1
        assert run.not_scored == 1
        assert [it.case_id for it in run.errors()] == ["flaky"]

    def test_error_counts_cover_every_attempt(self):
        run = _run(
            _case("a", [_attempt(error="E: x"), _attempt(error="E: x")]),
            _case("b", [_attempt(scorer_errors={"correct": "E: y"}), _attempt(True)]),
        )
        assert run.task_error_count == 2
        assert run.scorer_error_count == 1
        assert run.errored == 2

    def test_a_run_without_trials_reports_one(self):
        assert _run(_attempt(True)).trials == 1


class TestTallies:
    def _tally(self, *attempts, **fields):
        run = _run(_case("c", list(attempts)), **fields)
        return run.trial_tallies(run.item_results[0])

    @pytest.mark.parametrize(
        ("values", "passed", "status"),
        [
            ((True, True, True), 3, "stable"),
            ((False, False, False), 0, "stable"),
            ((True, False, True), 2, "unreliable"),
        ],
    )
    def test_passes_and_status(self, values, passed, status):
        [tally] = self._tally(*(_attempt(v) for v in values))
        assert (tally.name, tally.trials) == ("correct", 3)
        assert (tally.passed, tally.judged, tally.errors) == (passed, 3, 0)
        assert tally.status == status

    def test_an_error_is_not_a_pass_and_not_a_wrong_answer(self):
        [tally] = self._tally(_attempt(True), _attempt(True), _attempt(error="E: x"))
        assert (tally.passed, tally.judged, tally.errors) == (2, 2, 1)
        assert tally.status == "unreliable"

    def test_an_error_in_every_attempt(self):
        [tally] = self._tally(_attempt(error="E: x"), _attempt(error="E: x"))
        assert (tally.name, tally.judged, tally.errors) == ("correct", 0, 2)
        assert tally.status == "errored"

    def test_a_number_without_a_threshold_is_not_judged(self):
        [tally] = self._tally(_attempt(0.2), _attempt(0.9))
        assert (tally.passed, tally.judged, tally.errors) == (0, 0, 0)
        assert tally.status == "not_judged"

    def test_a_number_is_judged_by_the_declared_threshold_and_direction(self):
        specs = [{"name": "correct", "threshold": 0.5, "direction": "lower_is_better"}]
        [tally] = self._tally(_attempt(0.2), _attempt(0.9), scorer_specs=specs)
        assert (tally.passed, tally.judged) == (1, 2)

    def test_scorers_are_tallied_separately(self):
        def both(a, b):
            attempt = _attempt()
            attempt.scores = [Score("correct", a), Score("polite", b)]
            return attempt

        correct, polite = self._tally(both(True, True), both(False, True))
        assert (correct.name, correct.status) == ("correct", "unreliable")
        assert (polite.name, polite.status) == ("polite", "stable")

    def test_a_scorers_error_counts_against_the_metric_it_emits(self):
        # The scorer is called `grade` but emits `quality`; its error is keyed on `grade`.
        [tally] = self._tally(
            _attempt(True, name="quality"),
            _attempt(scorer_errors={"grade": "E: x"}),
            scorer_specs=[{"name": "grade"}],
            emitted_metrics={"grade": ["quality"]},
        )
        assert (tally.name, tally.passed, tally.judged, tally.errors) == ("quality", 1, 1, 1)

    def test_a_run_without_trials_has_no_tallies(self):
        run = _run(_attempt(True))
        assert run.trial_tallies(run.item_results[0]) == []


class TestSaveLoadUpload:
    def _saved(self, tmp_path, run):
        path = tmp_path / "run.json"
        run.save(str(path))
        return path

    def test_every_attempt_survives_a_round_trip(self, tmp_path):
        run = _run(_case("c", [_attempt(True), _attempt(False), _attempt(error="E: x")]))
        loaded = EvalRunResult.load(str(self._saved(tmp_path, run)))
        assert loaded.to_dict() == run.to_dict()
        assert loaded.trials == 3
        [item] = loaded.item_results
        assert [t.error for t in item.trials] == [None, None, "E: x"]
        assert loaded.trial_tallies(item) == run.trial_tallies(run.item_results[0])

    def test_a_run_without_trials_writes_no_trials_key(self, tmp_path):
        text = self._saved(tmp_path, _run(_attempt(True))).read_text()
        assert "trials" not in json.loads(text)
        assert "trials" not in json.loads(text)["item_results"][0]

    @pytest.mark.parametrize("reload", [False, True])
    def test_upload_is_refused_before_the_transport_is_touched(self, tmp_path, reload):
        class Untouchable:
            def __getattr__(self, name):
                raise AssertionError(f"upload() reached transport.{name}")

        run = _run(_case("c", [_attempt(True), _attempt(False)]))
        if reload:
            run = EvalRunResult.load(str(self._saved(tmp_path, run)))
        with pytest.raises(ValueError, match=r"2 trials per case.*can't be uploaded"):
            run.upload(Untouchable())
