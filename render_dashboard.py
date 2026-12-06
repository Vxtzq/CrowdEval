#!/usr/bin/env python3
"""Render an offline CrowdEval dashboard from saved evaluation results."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from string import Template

from summarize_results import TASKS as MILESTONE_METRICS


ASSETS = Path(__file__).with_name("assets") / "dashboard"
TASK_NAMES = {
    "arc_easy": "ARC-Easy",
    "hellaswag": "HellaSwag",
    "lambada_openai": "LAMBADA OpenAI",
    "mmlu": "MMLU",
    "piqa": "PIQA",
    "winogrande": "WinoGrande",
    "gsm8k": "GSM8K",
    "gpqa_main_zeroshot": "GPQA",
}
METRICS = {
    **{task: (metric,) for task, metric in MILESTONE_METRICS.items()},
    "gsm8k": ("exact_match,flexible-extract", "exact_match,strict-match"),
    "gpqa_main_zeroshot": ("acc,none", "acc_norm,none"),
}
QROZE_RELEASE = "qroze.crowdgpt.release/1"
MILESTONE_CODE_REVISION = "ebf5e1acff6c799079d7517272afa30ee854b80c"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fraction(value):
    return value if type(value) in (int, float) and 0 <= value <= 1 else None


def native_scores(payload, historical):
    scores = {}
    for task, preferred in METRICS.items():
        result = payload["results"].get(task, {})
        for key in preferred:
            metric, filter_name = key.split(",")
            value = fraction(result.get(key, result.get(metric) if filter_name == "none" else None))
            if value is not None:
                break
        else:
            continue

        shots = payload.get("num_fewshot_override")
        if shots is None:
            shots = (payload.get("n-shot") or {}).get(task)
        if shots is None:
            shots = (payload.get("task_configs") or {}).get(task, {}).get("num_fewshot")
        if shots is None and historical:
            shots = 5 if task == "mmlu" else 0
        counts = result.get("sample_count") or {}
        n = counts.get(key, result.get("sample_len"))
        stderr = fraction(result.get(f"{metric}_stderr,{filter_name}", result.get(f"{metric}_stderr")))
        version = (payload.get("versions") or {}).get(task)
        scores[task] = dict(value=value, metric=metric, filter=filter_name, shots=shots, n=n,
                            stderr=stderr, version=version, references=[])
    return scores


def native_datasets(root):
    groups = defaultdict(list)
    for directory, label in ((root, "Milestones"), (root / "json", "Checkpoint runs"),
                             (root / "hard_json", "Hard benchmarks")):
        for path in sorted(directory.glob("step_*.json")):
            payload = read_json(path)
            step = payload.get("step")
            if type(step) is not int or step < 0 or not isinstance(payload.get("results"), dict):
                raise ValueError(f"{path}: expected a training step and benchmark results")
            checkpoint = payload.get("checkpoint") or {}
            revision = checkpoint.get("revision")
            model = payload.get("model") or "Crowd-v1"
            code = checkpoint.get("model_code_revision")
            historical = model == "Vxtzq/Crowd-v1" and MILESTONE_CODE_REVISION in (code, revision)
            # The bundled step-360 file predates the explicit code revision field.
            if historical and code is None:
                code = MILESTONE_CODE_REVISION
            scores = native_scores(payload, historical)
            if not scores:
                continue
            limit = payload.get("limit", "unknown")
            scope = {"unknown": "Split coverage unrecorded", None: "Full splits"}.get(limit)
            scope = scope or f"Limit {limit} per task"
            harness = payload.get("harness_version")
            # Step 360 also omits the harness version. Its saved task versions
            # still match the other original milestones.
            harness_group = None if historical and harness in (None, "0.4.13") else harness
            settings = (label, model, scope, payload.get("model_kind"), harness_group, code)
            groups[settings].append(dict(x=step, label=f"Step {step:,}", revision=revision,
                                         source=path.relative_to(root).as_posix(),
                                         harness=f"lm-eval {harness}" if harness else None, scores=scores))

    datasets = []
    for (label, model, scope, kind, harness, code), runs in groups.items():
        setup = " · ".join(part for part in (scope, kind, f"model code {code[:8]}" if code else None) if part)
        description = f"{label} · {model} · {setup}"
        if harness:
            description += f" · lm-eval {harness}"
        datasets.append(dict(label=description, model=model, setup=setup,
                             axis="step", runs=sorted(runs, key=lambda run: run["x"])))
    return datasets


def archived_datasets(root):
    groups = defaultdict(list)
    for path in sorted((root / "comparisons").glob("*.json")):
        release = read_json(path)
        if release.get("schema") != QROZE_RELEASE:
            raise ValueError(f"{path}: expected a published Qroze comparison")
        comparison = release["comparison"]
        models = {model["id"]: model for model in comparison["models"]}
        subject, = (model for model in models.values() if model["role"] == "subject")
        scores = {}
        for board in comparison["boards"]:
            task = board["benchmark"]
            if task not in TASK_NAMES or not board["headline"] or board["group"]:
                continue
            if board["scale"] != "fraction" or not board["higher_is_better"]:
                continue
            row = next((row for row in board["rows"] if row["model"] == subject["id"]), None)
            if row is None or fraction(row["value"]) is None or not row["n"] or row["n_of"] not in (None, row["n"]):
                continue
            references = [dict(model=models[ref["model"]]["name"], revision=ref["revision"],
                               value=ref["value"], stderr=ref["stderr"])
                          for ref in board["rows"] if ref["role"] == "reference"
                          and ref["n"] == row["n"] and ref["n_of"] in (None, ref["n"])
                          and fraction(ref["value"]) is not None]
            scores[task] = dict(value=row["value"], metric=board["metric"], filter=board["filter"],
                                shots=board["shots"], n=row["n"], stderr=row["stderr"], references=references)
        if not scores:
            continue
        harness = comparison["harness"]
        settings = (subject["name"], comparison["label"],
                    harness["name"], harness["version"], harness["commit"])
        at = comparison.get("checkpoint_at") or comparison["evaluated_at"]
        day = datetime.fromtimestamp(at, timezone.utc).date().isoformat()
        citation = f'https://qroze.com/crowdgpt/runs/{comparison["id"]}'
        groups[settings].append(dict(x=at, label=day, revision=subject["revision"],
                                     source=path.relative_to(root).as_posix(), citation=citation,
                                     notes=release["reproduction"]["method"], scores=scores))

    datasets = []
    for (model, label, harness, version, commit), runs in groups.items():
        runner = " ".join(part for part in (harness, version, commit[:8] if commit else None) if part)
        setup = " · ".join(part for part in (label, runner) if part)
        datasets.append(dict(label=f"Qroze independent evaluation · {model} · {label}", model=model,
                             setup=setup, axis="date", runs=sorted(runs, key=lambda run: run["x"])))
    return datasets


def training_log(path):
    log = read_json(path)
    revision = log["source_commit"]
    updated = datetime.fromisoformat(log["updated_at"].replace("Z", "+00:00"))
    if not re.fullmatch(r"[a-f0-9]{40}", revision) or updated.tzinfo is None:
        raise ValueError(f"{path}: expected a pinned training log with a UTC timestamp")
    rounds = []
    for at, number, loss, count in sorted(log["rounds"], key=lambda row: row[0]):
        if not (type(at) is int and 0 <= at <= updated.timestamp()
                and type(number) is int and number >= 0
                and type(loss) in (int, float) and math.isfinite(loss) and loss >= 0
                and type(count) is int and count >= 0):
            raise ValueError(f"{path}: invalid training round")
        rounds.append(dict(x=at, label=f"Round {number:,}", loss=loss, tokens=count))
    if not rounds:
        raise ValueError(f"{path}: training log has no rounds")
    return dict(rounds=rounds, updated=updated.astimezone(timezone.utc).isoformat(),
                source=f"https://huggingface.co/Vxtzq/Crowd-v1.5/blob/{revision}/loss_history.json")


def render(root, training=None):
    datasets = native_datasets(root) + archived_datasets(root)
    if not datasets:
        raise ValueError(f"{root}: no supported benchmark results found")
    report = dict(datasets=datasets, tasks=TASK_NAMES, training=training_log(training) if training else None)
    # A literal '<' could close the JSON script element regardless of JSON quoting.
    data = json.dumps(report, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return Template((ASSETS / "report.html").read_text(encoding="utf-8")).substitute(
        data=data, css=(ASSETS / "report.css").read_text(encoding="utf-8"),
        js=(ASSETS / "report.js").read_text(encoding="utf-8"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", nargs="?", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, help="HTML path (default: RESULTS_DIR/dashboard.html)")
    parser.add_argument("--training-log", type=Path, help="Override RESULTS_DIR/training.json")
    args = parser.parse_args()
    output = args.output or args.results_dir / "dashboard.html"
    training = args.training_log or args.results_dir / "training.json"
    try:
        html = render(args.results_dir, training if args.training_log or training.is_file() else None)
        output.write_text(html, encoding="utf-8")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
