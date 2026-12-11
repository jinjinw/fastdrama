"""Agent adapters for the same production services used by frontend controls."""
from __future__ import annotations

import base64
import json
import mimetypes
from typing import Any

from shortdrama_pipeline.agent.production_tools import PRODUCTION_TOOL_NAMES


class AgentProductionService:
    def __init__(self, application: Any) -> None:
        self.application = application

    @staticmethod
    def _series_overview(value: dict[str, Any]) -> dict[str, Any]:
        return {key: value[key] for key in ("series_id", "title", "premise") if key in value} | {
            "episodes": [{key: row[key] for key in ("run_id", "number", "title") if key in row} for row in value.get("episodes", [])],
            "assets": [{"asset_id": row["asset_id"], "kind": row["kind"], "name": row["name"],
                        "revision": row.get("revision", row["versions"][-1]["revision"]),
                        "available_versions": [version["revision"] for version in row["versions"]],
                        "has_voice": bool(row["versions"][-1].get("voice"))} for row in value.get("assets", [])]}

    def resolve_series(self, args: dict[str, Any], context: dict[str, Any], *,
                       register_source: bool = False) -> str:
        app = self.application
        series_id = str(args.get("series_id") or "").strip()
        source = str(args.get("source_run_id") or "").strip()
        if series_id and source:
            raise ValueError("series_id 和 source_run_id 只需提供一个")
        if series_id:
            app._series_service.store.load(series_id)
            return series_id
        source = source or str(context.get("run_id") or "")
        if not source or app._existing_run_id(source) != source:
            raise ValueError("请指定要续拍或共享素材的已有项目，或用 list_series 选择剧集")
        meta = app._series_public_episode(source)
        if meta:
            return meta["series_id"]
        if not register_source:
            raise ValueError("当前项目尚未登记为系列；可用 create_series 或 create_series_episode 自动登记")
        return app._create_series({"source_run_id": source})["series"]["series_id"]

    def _result(self, tool: str, data: Any, *, run_id: str = "", max_chars: int = 12000,
                message: str = "", **metadata: Any) -> dict[str, Any]:
        data = self.application._redact_trace_value(data)
        text = json.dumps(data, ensure_ascii=False, default=str)
        if len(text) > max_chars:
            text = json.dumps({"truncated": True, "preview": text[:max_chars],
                               "hint": "缩小到具体资产或镜头，或用 read_file 读取所需字段。"}, ensure_ascii=False)
        outcome = {"content": (message + "\n" if message else "") + text,
                   "action": {"tool": tool, **metadata}}
        if run_id:
            outcome.update(run_id=run_id)
            outcome["action"]["run_id"] = run_id
        return outcome

    def execute(self, tool: str, args: dict[str, Any], body: dict[str, Any],
                context: dict[str, Any]) -> dict[str, Any] | None:
        if tool not in PRODUCTION_TOOL_NAMES:
            return None
        app = self.application
        if tool == "list_configs":
            return self._result(tool, {"default": app.DEFAULT_CONFIG, "configs": app._list_configs()})
        if tool == "create_series":
            source = str(args.get("source_run_id") or "").strip()
            if source and app._existing_run_id(source) != source:
                raise ValueError("source_run_id 对应的项目不存在")
            result = app._create_series({key: args[key] for key in ("source_run_id", "title", "premise") if key in args})
            value = result["series"]
            return self._result(tool, self._series_overview(value), run_id=source, series_id=value["series_id"],
                                message="系列已就绪，已有项目和素材会保留。")
        if tool == "get_series":
            identity = self.resolve_series(args, context)
            value = app._series_payload(identity)["series"]
            if args.get("asset_id"):
                asset = next((row for row in value["assets"] if row["asset_id"] == args["asset_id"]), None)
                if asset is None:
                    raise ValueError("该剧集没有指定的共享素材")
                value = {key: asset[key] for key in ("asset_id", "kind", "name", "image", "voice", "revision") if key in asset}
                value["definition"] = asset["versions"][-1]["definition"]
            else:
                value = self._series_overview(value)
            return self._result(tool, value, series_id=identity)

        run_id = app._agent_required_run_id(context)
        if tool == "publish_series_assets":
            identity = self.resolve_series(args, context, register_source=True)
            result = app._publish_series_assets(identity, {"run_id": run_id,
                                                "update_existing": bool(args.get("update_existing", False)),
                                                **({"summary": args["summary"]} if "summary" in args else {})})
            return self._result(tool, self._series_overview(result["series"]), run_id=run_id, series_id=identity,
                                message="共享素材已发布；已创建分集仍使用各自锁定的素材版本。")
        if tool == "inspect_project":
            return self._inspect(args, run_id)
        if tool == "select_final_version":
            app._select_final_version(run_id, {"version_id": args["version_id"]})
            return self._result(tool, {"version_id": args["version_id"]}, run_id=run_id,
                                message="已切换当前发布的成片版本。")
        if tool == "set_project_config":
            if app._active_project_jobs(run_id):
                raise ValueError("当前项目仍在生成，请等待任务结束或按用户要求停止后再切换配置")
            result = app._update_run_config(run_id, {"config": args["config"]})
            body["config"] = args["config"]
            return self._result(tool, result, run_id=run_id, message="已切换本项目配置，未启动或覆盖生成。")
        payload = app._agent_runtime_body(body)
        if tool == "duplicate_project":
            result = app._start_duplicate_run_job(run_id, {"name": str(args.get("name") or "")})
            return app._agent_job_outcome(tool, result, app._agent_job_message("项目复制已开始，原项目保持不变。", result))
        if tool == "replace_asset":
            path = app._workspace_path(args["path"])
            if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                raise ValueError("请指定工作区内已有的 PNG、JPEG 或 WebP 图片")
            if path.stat().st_size > 20_000_000:
                raise ValueError("替换图片不能超过 20 MB")
            mime = mimetypes.guess_type(path.name)[0] or "image/png"
            payload.update(kind=args["kind"], id=args["id"],
                           data_url=f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii"),
                           note="Replaced by the agent with a user-selected workspace image.")
            result = app._replace_asset(run_id, payload)
            return self._result(tool, {"asset": result.get("asset")}, run_id=run_id,
                                message="图片已替换，原图保留在历史版本中；下游视频尚未重生成。")
        if tool == "restore_image_attempt":
            result = app._restore_image_attempt_version(run_id, {"stage": args["kind"], "id": args["id"], "attempt": args["attempt"]})
            return self._result(tool, {"restored": result.get("restored")}, run_id=run_id,
                                message="图片历史版本已恢复，未重生成视频。")
        if tool == "regenerate_intro_beat":
            payload.update({key: args[key] for key in ("beat_id", "target", "version_id") if key in args})
            result = app._start_intro_beat_job(run_id, payload)
            return app._agent_job_outcome(tool, result, app._agent_job_message("已开始生成片头候选版本，当前版本不会被替换。", result))
        if tool == "update_intro_beat_version":
            if app._active_project_jobs(run_id):
                raise ValueError("请等待当前项目任务结束，再切换或删除片头版本")
            if args["action"] == "delete" and args.get("confirm_delete") is not True:
                raise ValueError("删除候选版本需要用户明确要求；已有明确要求时设置 confirm_delete=true")
            payload.update({key: args[key] for key in ("beat_id", "version_id", "action")})
            result = app._update_intro_beat_version(run_id, payload)
            summary = {key: result[key] for key in ("accepted", "deleted", "requires_final_rebuild") if key in result}
            return self._result(tool, summary, run_id=run_id,
                                message="已选用该版本，请用 compose_final_video 更新成片。" if result.get("requires_final_rebuild") else "候选版本操作已完成。")
        raise ValueError(f"unimplemented production tool: {tool}")

    def _inspect(self, args: dict[str, Any], run_id: str) -> dict[str, Any]:
        app = self.application
        run_dir = app._run_dir(run_id)
        section = args["section"]
        if section in {"plan", "dialogue"}:
            result = app.read_json(run_dir / "plan.json")
            if section == "dialogue":
                result = {"title": result.get("title"), "characters": [
                    {"id": row["id"], "name": row["name"]} for row in result.get("subjects", [])],
                    "shots": [{key: row[key] for key in ("id", "description", "dialogues", "narration") if key in row}
                              for row in result.get("shots", [])]}
            elif args.get("id"):
                groups = {"subject": "subjects", "prop": "props", "scene": "scenes", "storyboard": "shots"}
                kinds = [groups[args["kind"]]] if args.get("kind") in groups else list(groups.values())
                result = {kind: [row for row in result.get(kind, []) if row.get("id") == args["id"]] for kind in kinds}
            else:
                result = {key: result[key] for key in ("title", "summary") if key in result} | {
                    kind: [{key: row[key] for key in ("id", "name", "title", "duration_seconds", "scene_id") if key in row}
                           for row in result.get(kind, [])] for kind in ("subjects", "props", "scenes", "shots")}
        elif section == "config":
            result = app._runtime_config_payload(run_dir)
        elif section == "intro":
            intro = app._run_payload(run_id).get("intro", {})
            result = {key: intro[key] for key in ("cover_title", "narration") if key in intro}
            result["beats"] = [{key: row[key] for key in ("id", "kind", "description", "duration_seconds") if key in row}
                               for row in intro.get("beats", []) if not args.get("id") or row.get("id") == args["id"]]
            result["beat_versions"] = {identity: [{key: row[key] for key in (
                "version_id", "beat_id", "target", "is_current", "created_at") if key in row} for row in versions]
                for identity, versions in intro.get("beat_versions", {}).items()
                if not args.get("id") or identity == args["id"]}
        elif section == "image_attempts":
            result = app._run_image_attempts_payload(run_id)
            result = {"summary": result.get("summary", {}), "groups": [
                row for row in result.get("groups", [])
                if (not args.get("kind") or row.get("stage") == args["kind"])
                and (not args.get("id") or row.get("id") == args["id"])]}
        elif section == "image_impact":
            result = app._image_change_impact(run_id, args["kind"], args["id"])
        elif section == "final_versions":
            result = app._final_versions_payload(run_dir)
        elif section == "timing":
            result = {"timings": app._run_timings_payload(run_dir), "reports": [
                app._media_record(path, "report") for name in ("profile_gantt.svg", "profile_gantt.png")
                if (path := run_dir / "reports" / name).is_file()]}
        elif section == "trace":
            result = app._run_trace_payload(run_id)
        else:
            raise ValueError("未知的项目检查内容")
        limit = app._bounded_int(args.get("max_chars"), default=12000, min_value=1000, max_value=40000)
        return self._result("inspect_project", result, run_id=run_id, max_chars=limit, section=section)
