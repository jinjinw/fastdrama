"""Request paths and response fields for the supported hosted video APIs."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VideoAPI:
    endpoint: str
    api_key_env: str
    submit_path: str = "contents/generations/tasks"
    status_path: str = "contents/generations/tasks"
    submit_object: str = ""
    id_field: str = "id"
    status_object: str = ""
    status_field: str = "status"
    result_object: str = "content"
    video_field: str = "video_url"
    first_frame_ratio: str = "adaptive"


VIDEO_APIS = {
    "ark-video": VideoAPI("https://ark.cn-beijing.volces.com/api/v3", "ARK_API_KEY"),
    "minimax-video": VideoAPI(
        "https://api.minimax.io/v2", "MINIMAX_API_KEY",
        submit_path="video_generation", status_path="query/video_generation",
        id_field="task_id", status_object="task", video_field="url",
    ),
    "magi-video": VideoAPI(
        "https://api.sand.ai/compatible/ark/api/v3", "SAND_API_KEY",
        first_frame_ratio="16:9",
    ),
    "happywan-video": VideoAPI(
        "", "DASHSCOPE_API_KEY",
        submit_path="services/aigc/video-generation/video-synthesis",
        status_path="tasks", submit_object="output", id_field="task_id",
        status_object="output", status_field="task_status", result_object="",
    ),
}
