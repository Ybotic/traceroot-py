"""``evaluate(..., trials=N)``: run every case N times and say which cases can't be trusted.

Trials are not retries: every attempt is kept and counted, and none is picked as "the" result.
"""

import asyncio
import json
import urllib.request

import pytest

import traceroot.eval.engine as engine
import traceroot.eval.platform as platform
import traceroot.eval.usage as _usage
from traceroot.eval import (
    Dataset,
    EvalItemResult,
    EvalRunResult,
    Evaluation,
    FakeTransport,
    Score,
    UploadState,
    aggregate_scores,
    evaluate,
    evaluate_async,
)
from traceroot.eval.progress import _display_width
from traceroot.eval.runner import Emitter, run_suite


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

    def test_a_scorer_that_always_errors_is_named_by_the_metric_it_emits_elsewhere(self):
        [tally] = self._tally(
            _attempt(scorer_errors={"grade": "E: x"}),
            _attempt(scorer_errors={"grade": "E: x"}),
            emitted_metrics={"grade": ["quality"]},
        )
        assert (tally.name, tally.errors, tally.status) == ("quality", 2, "errored")

    def test_an_attempt_passes_only_if_every_verdict_on_the_metric_does(self):
        attempt = _attempt()
        attempt.scores = [Score("correct", True), Score("correct", False)]
        [tally] = self._tally(attempt, _attempt(True))
        assert (tally.passed, tally.judged) == (1, 2)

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


def _scripted(*verdicts):
    """A task that is right or wrong in the given order (an exception instance is raised)."""
    remaining = iter(verdicts)

    def task(x):
        verdict = next(remaining)
        if isinstance(verdict, Exception):
            raise verdict
        return "right" if verdict else "wrong"

    return task


def correct(ctx):
    return ctx.output == "right"


def _evaluate(task, *, cases=1, scorers=(correct,), **options):
    options = {"local": True, "progress": False, "max_concurrency": 1, **options}
    data = [{"id": f"c{i}", "input": i} for i in range(cases)]
    return evaluate(name="t", dataset=data, task=task, scorers=list(scorers), **options)


class TestRunningTrials:
    def test_every_trial_runs_the_task_and_the_scorers_again(self):
        calls = {"task": 0, "scorer": 0}

        def task(x):
            calls["task"] += 1
            return calls["task"]

        def counting(ctx):
            calls["scorer"] += 1
            return True

        run = _evaluate(task, cases=2, scorers=[counting], trials=3)
        assert calls == {"task": 6, "scorer": 6}
        assert [it.case_id for it in run.item_results] == ["c0", "c1"]
        assert [[t.output for t in it.trials] for it in run.item_results] == [[1, 2, 3], [4, 5, 6]]

    def test_a_task_that_changes_its_input_does_not_affect_the_next_trial(self):
        data = [{"input": {"messages": ["hi"]}}]

        def agent(x):
            x["messages"].append("reply")
            return len(x["messages"])

        run = evaluate(name="t", dataset=data, task=agent, scorers=[correct], local=True, trials=3)
        assert [t.output for t in run.item_results[0].trials] == [2, 2, 2]
        assert data == [{"input": {"messages": ["hi"]}}]

    def test_no_attempt_stands_for_the_case(self):
        [item] = _evaluate(_scripted(False, True), trials=2).item_results
        assert (item.output, item.scores, item.error) == (None, [], None)
        assert [t.scores[0].value for t in item.trials] == [False, True]

    def test_the_dataset_still_counts_cases(self):
        run = _evaluate(_scripted(*[True] * 6), cases=2, trials=3)
        assert run.case_count == run.dataset.case_count == 2
        assert run.score_summary["correct"].count == 6

    def test_one_trial_is_the_same_as_not_asking(self):
        def shape(run):
            d = run.to_dict()
            for key in ("local_run_id", "metadata"):
                d.pop(key)
            for item in d["item_results"]:
                item.pop("duration_ms")
            return d, run.summary()

        asked = _evaluate(_scripted(True, False), cases=2, trials=1)
        plain = _evaluate(_scripted(True, False), cases=2)
        assert shape(asked) == shape(plain)
        assert asked.item_results[0].trials is None

    def test_an_error_stays_in_its_own_attempt(self):
        run = _evaluate(_scripted(True, ValueError("boom"), False), trials=3)
        [item] = run.item_results
        assert [t.error for t in item.trials] == [None, "ValueError: boom", None]
        [tally] = run.trial_tallies(item)
        assert (tally.passed, tally.judged, tally.errors) == (1, 2, 1)

    async def test_async(self):
        async def task(x):
            await asyncio.sleep(0)
            return "right"

        run = await evaluate_async(
            name="t", dataset=[{"input": 1}], task=task, scorers=[correct], local=True, trials=4
        )
        assert len(run.item_results[0].trials) == 4

    def test_the_reusable_evaluation_takes_trials_too(self):
        evaluation = Evaluation(
            name="t",
            dataset=[{"input": 1}],
            task=lambda x: "right",
            scorers=[correct],
            local=True,
            trials=2,
        )
        assert evaluation.run().trials == 2
        assert evaluation.run(trials=3).trials == 3

    async def test_max_concurrency_covers_all_trials_together(self):
        state = {"now": 0, "peak": 0}

        async def task(x):
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
            await asyncio.sleep(0.01)
            state["now"] -= 1

        await evaluate_async(
            name="t",
            dataset=[{"input": i} for i in range(3)],
            task=task,
            scorers=[correct],
            local=True,
            max_concurrency=4,
            trials=5,
        )
        assert state["peak"] == 4

    async def test_timeout_applies_to_each_trial(self):
        delays = iter([0, 0, 5, 0])

        async def task(x):
            await asyncio.sleep(next(delays))
            return "right"

        # Four trials in a row, each well inside the limit except the third.
        run = await evaluate_async(
            name="t",
            dataset=[{"input": 1}],
            task=task,
            scorers=[correct],
            local=True,
            max_concurrency=1,
            timeout=0.2,
            trials=4,
        )
        errors = [t.error for t in run.item_results[0].trials]
        assert errors == [None, None, "TimeoutError: case exceeded 0.2s", None]

    async def test_cancelling_stops_the_trials_not_yet_run(self):
        started = []

        async def task(x):
            started.append(x)
            await asyncio.sleep(30)

        running = asyncio.ensure_future(
            evaluate_async(
                name="t",
                dataset=[{"input": 1}],
                task=task,
                scorers=[correct],
                local=True,
                max_concurrency=2,
                trials=10,
            )
        )
        while len(started) < 2:
            await asyncio.sleep(0.01)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert len(started) == 2

    def test_usage_is_summed_over_the_trials(self, monkeypatch):
        bucket = {**_usage.empty_bucket(), "llm_calls": 1}
        monkeypatch.setattr(_usage, "start_capture", lambda local: True)
        monkeypatch.setattr(
            _usage.CaseUsage, "take", lambda self: {"task": bucket, "scorers": bucket}
        )
        run = _evaluate(_scripted(*[True] * 6), cases=2, trials=3)
        assert [it.usage["task"]["llm_calls"] for it in run.item_results] == [3, 3]
        assert run.usage["task"]["llm_calls"] == 6

    def test_the_progress_bar_counts_trials(self, capsys):
        _evaluate(_scripted(*[True] * 6), cases=2, trials=3, progress=True)
        err = capsys.readouterr().err
        assert "2 cases x 3 trials" in err
        assert "6/6" in err


class TestRefusals:
    """Refused before a task runs, a dataset is published or anything is sent."""

    @pytest.fixture(autouse=True)
    def _nothing_leaves(self, monkeypatch):
        def boom(*_a, **_k):
            raise AssertionError("a refused run must not reach the platform")

        monkeypatch.setattr(urllib.request, "urlopen", boom)
        monkeypatch.setattr(engine, "_auto_transport", boom)
        monkeypatch.setattr(engine, "_auto_publish", boom)
        monkeypatch.setattr(platform, "_resolve_credentials", lambda a, b: ("k", "https://h"))

    def _never(self, x):
        raise AssertionError("a refused run must not run the task")

    @pytest.mark.parametrize("trials", [True, False, 2.0, "5", None])
    def test_trials_must_be_an_integer(self, trials):
        with pytest.raises(TypeError, match="'trials' must be a whole number"):
            _evaluate(self._never, trials=trials)

    @pytest.mark.parametrize("trials", [0, -1])
    def test_trials_must_be_at_least_one(self, trials):
        with pytest.raises(ValueError, match="'trials' must be 1 or more"):
            _evaluate(self._never, trials=trials)

    def test_a_reported_run_is_refused_before_it_publishes(self):
        dataset = Dataset("d")
        dataset.add(input=1)
        with pytest.raises(ValueError, match="trials=5 needs local=True"):
            evaluate(name="t", dataset=dataset, task=self._never, scorers=[correct], trials=5)
        assert dataset.dataset_version_id is None

    def test_an_explicit_transport_is_refused_untouched(self):
        transport = FakeTransport()
        with pytest.raises(ValueError, match="trials=2 needs local=True"):
            _evaluate(self._never, trials=2, local=False, transport=transport)
        assert transport.calls == []

    async def test_the_async_form_refuses_too(self):
        with pytest.raises(ValueError, match="trials=2 needs local=True"):
            await evaluate_async(
                name="t", dataset=[{"input": 1}], task=self._never, scorers=[correct], trials=2
            )

    def test_the_cli_runner_fails_clearly_and_writes_no_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TRACEROOT_ENABLED", "false")  # the runner sets it; undo that after
        # The runner writes one result per case, so it would save files with the scores missing.
        module = tmp_path / "flaky_eval.py"
        module.write_text(
            "from traceroot.eval import Evaluation\n"
            "def task(x): raise SystemExit('the task ran')\n"
            "def correct(ctx): return True\n"
            "e = Evaluation(name='t', dataset=[{'input': 1}], task=task, scorers=[correct],"
            " local=True, trials=5)\n"
        )
        lines = []
        out_dir = tmp_path / "runs"
        with pytest.raises(ValueError, match="trials=5 isn't supported by the traceroot CLI"):
            run_suite([str(module)], {"out_dir": str(out_dir)}, Emitter(lines.append))
        assert not out_dir.exists()


def _cases(outcomes):
    """A run of ``{case id: attempts}``, where True / False / "error" / a number is an attempt."""
    return _run(
        *(
            _case(cid, [_attempt(error="E: x") if o == "error" else _attempt(o) for o in attempts])
            for cid, attempts in outcomes.items()
        )
    )


class TestSummary:
    def test_the_whole_report(self):
        run = _cases(
            {
                "always-right": (True, True, True),
                "sometimes": (True, False, True),
                "always-wrong": (False, False, False),
                "rarely": (False, True, False),
            }
        )
        assert run.summary() == (
            "refund-agent: 4 cases, 3 trials each\n"
            "2 stable, 2 unreliable\n"
            "\n"
            "Unreliable (results changed between trials)\n"
            "  rarely     passed 1 of 3\n"
            "  sometimes  passed 2 of 3\n"
            "\n"
            "Stable (same result in all 3 trials)\n"
            "  1 passed every time\n"
            "  1 failed every time:\n"
            "    always-wrong\n"
            "\n"
            "All 12 attempts\n"
            "  correct  passed 6 of 12"
        )

    def test_errors_are_shown_apart_from_wrong_answers(self):
        text = _cases({"crashy": (True, "error", False), "broken": ("error",) * 3}).summary()
        assert "0 stable, 1 unreliable, 1 error every time" in text
        assert "  crashy  passed 1 of 3, 1 error\n" in text
        assert "    first error: E: x\n" in text
        assert "Error every time (never got a result)\n  broken  E: x\n" in text
        assert "correct  passed 1 of 6, 4 errors" in text

    def test_no_verdict_is_said_and_explained(self):
        text = _cases({"a": (0.25, 0.75)}).summary()
        assert "0 stable, 0 unreliable, 1 not judged" in text
        assert "threshold=" in text
        assert "correct  2 not judged, mean score 0.5" in text
        assert "passed" not in text

    def test_a_scorer_is_named_when_there_are_several(self):
        attempts = [_attempt(), _attempt()]
        attempts[0].scores = [Score("correct", True), Score("polite", True)]
        attempts[1].scores = [Score("correct", True), Score("polite", False)]
        run = _run(_case("a", attempts), scorer_specs=[{"name": "correct"}, {"name": "polite"}])
        assert "0 stable, 1 unreliable" in run.summary()
        assert "  a  polite  passed 1 of 2\n" in run.summary()

    def test_a_case_takes_one_line_naming_its_least_reliable_scorer(self):
        attempts = [_attempt() for _ in range(3)]
        for attempt, a, b, c in zip(
            attempts, (True, True, False), (True, False, False), (0.1, 0.2, 0.3)
        ):
            attempt.scores = [Score("correct", a), Score("polite", b), Score("length", c)]
        crash = _attempt(error="E: x")
        run = _run(_case("a", [*attempts, crash]), scorer_specs=[{"name": "correct"}])
        assert "  a  polite  passed 1 of 4, 1 error (+2 more scorers)\n" in run.summary()

    def test_a_case_that_always_fails_two_scorers_is_listed_once(self):
        attempts = [_attempt(), _attempt()]
        for attempt in attempts:
            attempt.scores = [Score("correct", False), Score("polite", False)]
        text = _run(_case("a", attempts)).summary()
        assert "  1 failed every time:\n    a  correct, polite\n" in text

    def test_long_lists_are_cut_and_say_how_many_more(self):
        text = _cases({f"case-{i:02}": (True, False) for i in range(14)}).summary()
        assert "case-09" in text and "case-10" not in text
        assert "  ... and 4 more\n" in text

    def test_no_line_is_wider_than_80_columns(self):
        name = "a-very-long-case-name-" * 6
        attempts = [_attempt(), _attempt(), _attempt(scorer_errors={"polite": "E: " + "x" * 200})]
        attempts[0].scores = [Score("correct", True), Score("polite" * 20, 0.123456789)]
        attempts[1].scores = [Score("correct", False), Score("polite" * 20, 1)]
        broken = [_attempt(error="ValueError: " + "long\nmessage " * 30) for _ in range(3)]
        specs = [{"name": "correct"}, {"name": "polite" * 20}]
        run = _run(
            _case(name, attempts),
            _case("宽" * 60, broken),
            _case("wrong" * 40, [_attempt(False), _attempt(False), _attempt(False)]),
            scorer_specs=specs,
        )
        run.name = "run" * 50
        lines = run.summary().splitlines()
        assert max(_display_width(line) for line in lines) <= 80
        assert any("…" in line for line in lines)

    def test_a_long_scorer_name_leaves_room_for_the_case(self):
        attempts = [_attempt(), _attempt()]
        for attempt, verdict in zip(attempts, (True, False)):
            attempt.scores = [Score("s" * 100, verdict), Score("polite", True)]
        text = _run(_case("refund-late-return", attempts)).summary()
        assert "  refund-late-return  sss" in text

    def test_the_summary_has_no_colour_codes_even_from_a_case_name(self):
        run = _cases({"\x1b[31mred": (True, False)})
        run.name = "\x1b[31mrun\n"
        assert "\x1b" not in run.summary()
        assert run.summary().startswith("[31mrun: 1 case, 2 trials each\n")

    def test_one_case_is_not_plural(self):
        assert _cases({"a": (True, True)}).summary().startswith("refund-agent: 1 case, 2 trials")

    def test_a_run_without_trials_keeps_its_summary(self):
        assert _run(_attempt(True)).summary() == (
            "EvalRunResult(name='refund-agent', cases=1, errored=0, not_scored=1, task_errors=0, "
            "upload=uploaded)\n  correct: mean=1 pass=1/1 count=1"
        )

    def test_a_loaded_run_prints_the_same_report(self, tmp_path):
        run = _evaluate(_scripted(True, False, True, True), cases=2, trials=2)
        run.save(str(tmp_path / "run.json"))
        assert EvalRunResult.load(str(tmp_path / "run.json")).summary() == run.summary()
