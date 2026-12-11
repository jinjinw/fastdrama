from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from shortdrama_pipeline.app.workflow import FrontendWorkflowError, run_frontend_workflow
from shortdrama_pipeline.planning.planner import story_plan_json_schema_hint


DEFAULT_CONFIG = Path(
    "configs/h3-pdd8-sol.json"
)


def _add_workflow_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("request", help="User request text.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=None, help="Output directory. Only the repository’s outputs directory is supported.")
    parser.add_argument("--run-id", default=None, help="Optional deterministic run directory name.")
    parser.add_argument("--shot-count", type=int, default=None)
    parser.add_argument(
        "--strict-shot-count",
        action="store_true",
        help="Forbid the planner from increasing shot count to preserve story clarity.",
    )
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("--print-manifest", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the same planning and production workflow as the ShortDrama frontend."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Plan and generate through the frontend job/DAG workflow.",
    )
    _add_workflow_arguments(run_parser)
    run_parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Clear generated media before generation; normally unnecessary for a new run.",
    )

    plan_parser = subparsers.add_parser(
        "plan",
        help="Generate a frontend-compatible editable plan without media production.",
    )
    _add_workflow_arguments(plan_parser)

    schema_parser = subparsers.add_parser("schema", help="Print the expected planner JSON shape.")
    schema_parser.add_argument("--indent", type=int, default=2)
    return parser


def _progress(event: dict[str, Any]) -> None:
    stage = str(event.get("stage") or "").strip()
    message = str(event.get("message") or event.get("type") or "").strip()
    prefix = f"[{stage}] " if stage else ""
    if message:
        print(f"{prefix}{message}", flush=True)


def _final_video_path(result: dict[str, Any]) -> str:
    run = result.get("run") if isinstance(result.get("run"), dict) else {}
    final_video = run.get("final_video")
    if isinstance(final_video, dict):
        return str(final_video.get("path") or "")
    return str(final_video or "")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "schema":
        print(json.dumps(story_plan_json_schema_hint(), ensure_ascii=False, indent=args.indent))
        return
    if args.shot_count is not None and args.shot_count < 1:
        parser.error("--shot-count must be at least 1")
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")

    try:
        result = run_frontend_workflow(
            args.request,
            config=args.config,
            output_root=args.output,
            run_id=args.run_id,
            shot_count=args.shot_count,
            strict_shot_count=args.strict_shot_count,
            plan_only=args.command == "plan",
            force_regenerate=bool(getattr(args, "force_regenerate", False)),
            poll_seconds=args.poll_seconds,
            progress=_progress,
        )
    except (FrontendWorkflowError, FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")

    print(f"run_id: {result['run_id']}")
    print(f"run_dir: {result['run_dir']}")
    draft = result.get("planning_draft")
    if draft:
        print(f"planning_draft: {draft['message']}")
        print(f"draft_path: {Path(result['run_dir']) / 'artifacts/planning_progress.json'}")
    else:
        final_video = _final_video_path(result)
        if final_video:
            print(f"final_video: {final_video}")
    if args.print_manifest:
        print(json.dumps(result.get("manifest") or {}, ensure_ascii=False, indent=2))
    if draft and args.command == "run":
        parser.exit(1, "Production did not start. The planning draft was saved.\n")


if __name__ == "__main__":
    main()
