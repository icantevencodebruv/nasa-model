from abx.eval.compare import compare_runs
from abx.eval.types import (
    EvalRunArtifacts,
    GeneralEvalResult,
    GeneralSampleResult,
    GeneralTaskMetrics,
    NicheAggregateMetrics,
    NicheEvalResult,
    NicheSampleResult,
)
from abx.utils.cost import TokenUsage


def make_artifacts(correct: bool) -> EvalRunArtifacts:
    general_samples = [
        GeneralSampleResult(
            id="q1",
            task="arc_easy",
            question="Question",
            choices=["A", "B", "C", "D"],
            gold_index=1,
            predicted_index=1 if correct else 0,
            prediction_text="B",
            correct=correct,
            latency=0.5,
            usage=TokenUsage(prompt_tokens=5, completion_tokens=1),
        )
    ]
    general_metrics = [
        GeneralTaskMetrics(
            task="arc_easy",
            accuracy=float(correct),
            total=1,
            avg_latency=0.5,
            avg_prompt_tokens=5.0,
            avg_completion_tokens=1.0,
        )
    ]
    niche_samples = [
        NicheSampleResult(
            id="n1",
            question="Q",
            reference="A",
            prediction="A" if correct else "B",
            em=float(correct),
            f1=float(correct),
            latency=0.6,
            usage=TokenUsage(prompt_tokens=4, completion_tokens=1),
            retrieval_chunks=[],
        )
    ]
    niche_metrics = NicheAggregateMetrics(
        em=float(correct),
        f1=float(correct),
        avg_latency=0.6,
        avg_prompt_tokens=4.0,
        avg_completion_tokens=1.0,
    )
    return EvalRunArtifacts(
        decode_params={"temperature": 0.1},
        general=GeneralEvalResult(task_metrics=general_metrics, samples=general_samples),
        niche=NicheEvalResult(metrics=niche_metrics, samples=niche_samples),
    )


def test_compare_runs_improves_metrics() -> None:
    base = make_artifacts(correct=False)
    tuned = make_artifacts(correct=True)
    summary = compare_runs(base, tuned, seed=42)
    arc = summary.general["arc_easy"]
    assert arc.delta >= 0
    assert summary.niche["em"].delta >= 0
