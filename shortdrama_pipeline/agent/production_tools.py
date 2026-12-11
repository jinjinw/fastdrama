"""User-facing production controls shared with the frontend's service layer."""
from __future__ import annotations

from typing import Any


def _tool(name: str, description: str, properties: dict[str, Any],
          required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"name": name, "description": description, "parameters": list(properties),
            "input_schema": {"type": "object", "properties": properties,
                             "required": list(required), "additionalProperties": False}}


RUN = {"type": "string", "description": "Existing run_id; omit to use the selected project."}
SERIES = {"type": "string", "description": "Real series_id from context or list_series; omit for the selected project's series."}
KIND = {"type": "string", "enum": ["subject", "prop", "scene", "storyboard", "cover"]}
ID = {"type": "string", "description": "Real asset, shot or intro beat ID from project records."}
CONFIG = {"type": "string", "description": "Exact configuration path returned by list_configs."}
BEAT = {"type": "string", "description": "Real intro beat ID from inspect_project(section='intro')."}
VERSION = {"type": "string", "description": "Existing candidate version_id from intro records; never invent it."}


PRODUCTION_TOOL_DEFINITIONS = [
    _tool("create_series",
          "Create a series. Supply source_run_id to register an existing project as its first episode and publish its "
          "available character images, voice references, props and scenes. Names default to that project. "
          "Repeated registration reuses its existing series. Omit source_run_id only for an empty series, which requires title.",
          {"source_run_id": {"type": "string", "description": "Existing project to register as episode one; omit only for an empty series."},
           "title": {"type": "string", "maxLength": 200},
           "premise": {"type": "string", "maxLength": 4000}}),
    _tool("get_series", "Read a series overview and shared asset IDs. Supply asset_id for one asset's current definition and image/audio references.",
          {"series_id": SERIES, "asset_id": {"type": "string", "description": "Optional real shared asset_id from the series overview."}}),
    _tool("publish_series_assets",
          "Publish a project's available assets to its shared series library. Register the selected project automatically "
          "if it is not yet in a series. Existing shared versions stay unchanged unless update_existing is explicitly requested.",
          {"run_id": RUN, "series_id": SERIES, "update_existing": {"type": "boolean", "default": False},
           "summary": {"type": "string", "description": "Optional episode recap requested by the user; omit to keep the plan's summary."}}),
    _tool("list_configs", "List selectable production configurations and their exact paths. Never read credentials.", {}),
    _tool("inspect_project",
          "Read a project overview (plan), complete screenplay (dialogue), configuration, intro candidates, image attempts, final video versions, image replacement impact, timing or call trace. "
          "For a full plan record supply its kind and id; for one intro beat supply id. Reads are bounded and credentials are redacted.",
          {"run_id": RUN, "section": {"type": "string", "enum": ["plan", "dialogue", "config", "intro", "image_attempts", "image_impact", "final_versions", "timing", "trace"]},
           "kind": KIND, "id": ID,
           "max_chars": {"type": "integer", "minimum": 1000, "maximum": 40000, "default": 12000}},
          ("section",)),
    _tool("set_project_config", "Select an existing project's production configuration at the user's request. Does not start generation.",
          {"run_id": RUN, "config": CONFIG}, ("config",)),
    _tool("duplicate_project",
          "Copy an existing project with its completed outputs into a separate project, only when the user requests a copy. "
          "Do not use for a fresh production or a new episode. Copying runs as a background job.",
          {"run_id": RUN, "name": {"type": "string", "description": "Optional name for the copy."}}),
    _tool("replace_asset",
          "Replace one image using a workspace image explicitly supplied or selected by the user. Search candidates need "
          "user approval first. The existing image is preserved in attempt history. Does not regenerate downstream video.",
          {"run_id": RUN, "kind": KIND, "id": ID,
           "path": {"type": "string", "description": "Workspace-relative path to the selected image, not a URL or base64 string."}},
          ("kind", "id", "path")),
    _tool("restore_image_attempt",
          "Restore a user-selected previous image attempt as current. Inspect image_attempts first for a real attempt number. "
          "This changes the current image, not the planned story.",
          {"run_id": RUN, "kind": KIND, "id": ID, "attempt": {"type": "integer", "minimum": 1}},
          ("kind", "id", "attempt")),
    _tool("select_final_version",
          "Switch the published video to an existing full-film version explicitly selected by the user. Use inspect_project(section='final_versions') for IDs or 'latest' for the most recent generation.",
          {"run_id": RUN, "version_id": {"type": "string"}}, ("version_id",)),
    _tool("regenerate_intro_beat",
          "Generate a new candidate for one intro keyframe or video without replacing the accepted version. "
          "A video needs the accepted keyframe, or the selected candidate's keyframe when version_id is supplied. "
          "Use inspect_project(section='intro') to find beat IDs; use update_intro_beat_version to select the result.",
          {"run_id": RUN, "beat_id": BEAT, "target": {"type": "string", "enum": ["keyframe", "video"]},
           "version_id": VERSION, "config": CONFIG}, ("beat_id", "target")),
    _tool("update_intro_beat_version",
          "Accept or delete a specific intro candidate at the user's request. Accepting marks final assembly as needing "
          "rebuild. Delete is allowed only for an explicitly requested candidate deletion; never delete to recover a failed task.",
          {"run_id": RUN, "beat_id": BEAT, "version_id": VERSION,
           "action": {"type": "string", "enum": ["accept", "delete"]},
           "confirm_delete": {"type": "boolean", "default": False,
                              "description": "True only when the user explicitly requested this deletion, including in the original goal of a continuation; never for automatic cleanup."}},
          ("beat_id", "version_id", "action")),
]

PRODUCTION_TOOL_NAMES = frozenset(tool["name"] for tool in PRODUCTION_TOOL_DEFINITIONS)
