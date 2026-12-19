"""Command-line interface for the bubble-sheet grader.

Examples:
    python main.py grade data/mock/sheets --key data/mock/answer_key.json --out output
    python main.py evaluate output --truth data/mock/ground_truth.json --key data/mock/answer_key.json
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import cv2
import typer

from grader.analytics import AnswerKey, item_analysis, write_gradebook_csv, write_json
from grader.annotate import annotate_graded, annotate_review
from grader.bubbles import DetectionConfig
from grader.pipeline import GradedSheet, grade_image, list_sheet_images
from grader.rectify import RectificationError

app = typer.Typer(add_completion=False, help="Automated bubble-sheet exam grader.")


@app.command()
def grade(
    sheets_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Folder of scanned sheets."),
    key: Path = typer.Option(..., "--key", "-k", exists=True, dir_okay=False, help="Answer key JSON."),
    out: Path = typer.Option(Path("output"), "--out", "-o", help="Output folder."),
    samples: Optional[Path] = typer.Option(
        None, "--samples", help="Also save graded_sample.png and flagged_sample.png here."
    ),
    fill_threshold: float = typer.Option(0.75, help="Fill ratio for a bubble to count as marked."),
    partial_threshold: float = typer.Option(0.20, help="Fill ratio for a partial/faint mark."),
) -> None:
    """Grade every sheet in SHEETS_DIR and export a CSV gradebook + JSON item analysis."""
    answer_key = AnswerKey.load(key)
    config = DetectionConfig(fill_threshold=fill_threshold, partial_threshold=partial_threshold)
    images = list_sheet_images(sheets_dir)
    if not images:
        typer.echo(f"No sheet images found in {sheets_dir}", err=True)
        raise typer.Exit(code=1)

    annotated_dir, review_dir = out / "annotated", out / "review"
    for d in (annotated_dir, review_dir):
        d.mkdir(parents=True, exist_ok=True)

    graded: list[GradedSheet] = []
    manifest: list[dict] = []
    for path in images:
        try:
            sheet = grade_image(path, answer_key, config=config)
        except (RectificationError, FileNotFoundError) as exc:
            # Unreadable sheet: route the original to review instead of guessing.
            shutil.copy2(path, review_dir / path.name)
            manifest.append({"student_id": path.stem, "file": path.name, "error": str(exc)})
            typer.echo(f"  [REVIEW] {path.name}: {exc}")
            continue
        graded.append(sheet)
        r = sheet.result
        cv2.imwrite(str(annotated_dir / f"{r.student_id}_graded.png"),
                    annotate_graded(sheet.rectified.image, sheet.reading, r, answer_key))
        if r.needs_review:
            review_path = review_dir / f"{r.student_id}_review.png"
            cv2.imwrite(str(review_path), annotate_review(sheet.rectified.image, sheet.reading, r))
            manifest.append({
                "student_id": r.student_id,
                "file": path.name,
                "provisional_score": r.score,
                "flagged_questions": {str(q): reason for q, reason in r.review_reasons.items()},
                "annotated": review_path.name,
            })
        tag = "REVIEW" if r.needs_review else "ok"
        typer.echo(f"  [{tag:>6}] {r.student_id}: {r.score}/{r.max_score}"
                   + (f"  flagged Q{','.join(map(str, r.flagged_questions))}" if r.needs_review else ""))

    results = [g.result for g in graded]
    report = item_analysis(results, answer_key)
    report["summary"]["unreadable_sheets"] = sum(1 for m in manifest if "error" in m)
    write_gradebook_csv(results, out / "gradebook.csv")
    write_json(report, out / "item_analysis.json")
    write_json(manifest, review_dir / "review_manifest.json")
    write_json(
        {g.result.student_id: {"responses": g.result.responses, "statuses": g.result.statuses,
                               "detection_rate": round(g.reading.detection_rate, 4)} for g in graded},
        out / "responses.json",
    )

    if samples is not None and graded:
        _export_samples(graded, answer_key, samples)

    s = report["summary"]
    typer.echo(
        f"\nGraded {len(results)} sheet(s): mean {s['mean_score']}/{s['questions']} "
        f"({s['mean_percent']}%), KR-20 {s['kr20_reliability']}, "
        f"{s['sheets_needing_review']} sheet(s) / {s['questions_flagged_total']} question(s) flagged."
    )
    typer.echo(f"Gradebook:      {out / 'gradebook.csv'}")
    typer.echo(f"Item analysis:  {out / 'item_analysis.json'}")
    typer.echo(f"Manual review:  {review_dir}")


def _export_samples(graded: list[GradedSheet], key: AnswerKey, folder: Path) -> None:
    """Save one representative graded sheet and the most-flagged review sheet."""
    folder.mkdir(parents=True, exist_ok=True)
    clean = [g for g in graded if not g.result.needs_review]
    pick = min(clean or graded, key=lambda g: abs(g.result.percent - 70))  # a mix of right & wrong
    cv2.imwrite(str(folder / "graded_sample.png"),
                annotate_graded(pick.rectified.image, pick.reading, pick.result, key))
    flagged = [g for g in graded if g.result.needs_review]
    if flagged:
        worst = max(flagged, key=lambda g: len(g.result.flagged_questions))
        cv2.imwrite(str(folder / "flagged_sample.png"),
                    annotate_review(worst.rectified.image, worst.reading, worst.result))


@app.command()
def evaluate(
    out: Path = typer.Argument(Path("output"), exists=True, file_okay=False, help="Output folder of `grade`."),
    truth: Path = typer.Option(..., "--truth", "-t", exists=True, dir_okay=False, help="Ground-truth JSON."),
    key: Path = typer.Option(..., "--key", "-k", exists=True, dir_okay=False, help="Answer key JSON."),
    report: Optional[Path] = typer.Option(None, "--report", help="Where to write the evaluation JSON."),
) -> None:
    """Measure grading accuracy against the generator's ground truth."""
    detected = json.loads((out / "responses.json").read_text(encoding="utf-8"))
    expected = json.loads(truth.read_text(encoding="utf-8"))
    metrics = evaluate_against_truth(detected, expected, AnswerKey.load(key))
    write_json(metrics, report or out / "evaluation.json")
    typer.echo(json.dumps(metrics, indent=2))


def evaluate_against_truth(detected: dict, expected: dict, key: AnswerKey) -> dict:
    """Compare detected responses with ground truth.

    A question decision is correct when an unambiguous question is read as the
    intended response, or when an intentionally ambiguous question is flagged.
    """
    total = correct = tp = fp = fn = exact_scores = 0
    for sid, truth in expected.items():
        flags = set(truth["expected_flags"])
        got = detected.get(sid)
        if got is None:
            total += len(truth["responses"])
            fn += len(flags)
            continue
        true_score = det_score = 0
        for i, (t_resp, d_resp, d_status) in enumerate(
            zip(truth["responses"], got["responses"], got["statuses"]), start=1
        ):
            total += 1
            is_flagged = d_status in ("multiple", "ambiguous")
            should_flag = i in flags
            tp += is_flagged and should_flag
            fp += is_flagged and not should_flag
            fn += should_flag and not is_flagged
            correct += (is_flagged if should_flag else (not is_flagged and d_resp == t_resp))
            if not should_flag:
                true_score += t_resp == key.answers[i - 1]
            if not is_flagged:
                det_score += d_resp == key.answers[i - 1]
        exact_scores += true_score == det_score
    n = len(expected)
    return {
        "sheets": n,
        "sheets_graded": sum(1 for s in expected if s in detected),
        "question_decisions": total,
        "decision_accuracy": round(correct / total, 4) if total else None,
        "flag_true_positives": tp,
        "flag_false_positives": fp,
        "flag_false_negatives": fn,
        "flag_precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "flag_recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "exact_score_match_rate": round(exact_scores / n, 4) if n else None,
    }


if __name__ == "__main__":
    app()
