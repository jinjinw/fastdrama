# `h3-pdd8-sol.json` 参数手册

本页逐字段解释默认的 `h3-pdd8-sol.json`。查看[配置列表](PROFILES.md)或[云端 API 接入指南](../docs/providers.md)。

这份配置描述的是一条完整短剧流水线：远程模型负责策划和图片，本地
MiniMax-H3 Ref2VA 负责带原声的视频生成，FFmpeg 负责字幕、拼接和混音。
H3 使用 PDD 8-NFE LoRA、SOL 稀疏注意力和一个跨 8 GPU 的 worker。

JSON 中 `${NAME:-value}` 表示：优先读取环境变量 `NAME`，未设置时使用
`value`。路径相对仓库根目录解析。带有 `enabled: false` 的功能，其余参数会
保留但本次运行不生效。

## `pipeline`

- `storyboard_clip_streaming`：分镜图一旦通过检查就立即进入视频队列，不等全部分镜图完成。

## `output`

- `root`：所有项目产物的根目录。
- `overwrite`：目标文件存在时是否允许覆盖。
- `reuse_existing_assets`：恢复同一项目时是否复用已经生成的人物、道具、场景等素材；新项目不受影响。

## `llm`

为 Agent、策划和 H3 提示词编译器提供共享的模型连接。

- `endpoint`：完整的 API 地址。也可以提供带 API 版本的 `base_url`，由配置根据协议补上接口路径。
- `api_style`：`responses`、`messages`（Chat Completions）或 `anthropic`（Claude Messages）。
- `model`：服务上的模型 ID。
- `api_key_env`：存放密钥的环境变量名。

在 `agent`、`planner` 或 `i2v.context_ir` 内可以覆盖这些设置。

## `agent`

这是浏览器聊天 Agent，不是剧本策划器本身。

- `provider`：Agent 使用的协议适配器；`openai-tools` 表示兼容工具调用的远程模型。
- `max_tokens`：Agent 每次模型输出上限。
- `stream`：逐步展示 Agent 的公开回复，默认开启；兼容服务不支持流式请求时可设为 `false`。检索期间会先展示已查到的阶段资料，完成后折叠保留；不显示内部推理或工具参数。
- `temperature`：采样温度。
- `timeout_seconds`：单次请求超时。
- `tool_choice`：工具选择策略；`auto` 由模型决定。
- `max_tool_passes`、`max_turns`：保留的兼容字段，当前工具循环不据此限制调用次数；模型返回答复、提交后台任务或用户停止时结束本轮。

## `planner`

负责故事、台词、shot 划分以及画布/DAG 数据。

- `provider`：负责执行策划调用的适配器。
- 策划采用场景剧本先行：简短完整故事 → 连贯场景剧本 → 编译生产资产。剧本一次写出整场动作和自然对白，同时列出必要人物，不另调用模型扩写人物小传。发布配置中，每个 shot 最多一个说话人，换人接话自动拆为下一段；同一个角色可以连续说多句，听者仍可同框表演。同场共用场景资产与站位规划，打包保留台词原文、说话人和顺序，不为限制镜数压短对白。每段最多15秒、一个连续摄影机镜头，允许有依据的平滑运镜；禁止段内切镜、正反打和突然重构图。
- `screenplay_planning_mode`：随附配置使用 `scene_first`。正常写作只需故事、剧本两次调用；需求核对、匿名对白检查、生产编译和封面标题属于后续步骤，不包含在这两次中。原始故事和剧本分别保存在 `artifacts/planning/story_core.json`、`artifacts/planning/story_complete_script.json`；可供生产使用的连续剧本保存在 `artifacts/scene_screenplay.json`。
- 剧本按自然语速无损组合成不超过 15 秒的 H3 单镜头片段。现有对白检查失败时，只修受影响的局部，再按时长打包；不要求每句新信息，也不因词语相同而直接删台词。
- `canvas_compiler_model`：把已锁定剧本编译成生产计划的文本模型。默认使用策划模型，也可以指定同一 API 上的另一个模型。
- `canvas_compiler_reasoning_effort`：生产编译阶段的推理强度。
- `canvas_compiler_max_tokens`：生产编译每次局部调用允许的最大输出长度，不随全片 shot 数增长。
- 生产编译先登记并固定人物、道具、场景及场景落点，再按连续场景段组织 shot 批次。独立场景段并发补充首帧、站位和物件状态；同一连续场景段内按顺序传递已验证的状态。台词与动作保持只读，结果按原 shot 顺序合并，不累积旧模型回复。
- `canvas_compiler_shot_batch_size`：每批编译的最大 shot 数，默认 4；遇到新场景会提前结束当前批次。成功结果保存在 `artifacts/planning/production_compiler/`，相同输入续跑时可复用。
- `dialogue_structural_rewrite_attempts`：对白结构不成立时允许整段改写的次数。
- `dialogue_local_repair_attempts`：仅修局部台词的附加次数；`0` 避免抽卡式反复修补。
- `dialogue_allow_production_quality_warnings`：存在非致命对白警告时是否仍可进入制作。
- `dialogue_story_quality_gate`：是否用额外质量门阻止故事进入生产。
- `dialogue_story_review_mode`：默认 `acceptance`，只用匿名对白检查故事是否听得懂、接话是否自然及有无无效重复。失败最多局部修复一轮，并重新盲审；通过的对白进入生产编译后不重复审查。
- `dialogue_naturalness_review_enabled`：是否额外调用模型审查口语自然度。
- `screenplay_model`、`screenplay_reasoning_effort`：故事结构与对白意图阶段使用的模型和推理强度。
- `screenplay_stage_attempts`：剧本阶段的总尝试次数，默认 3，最多 3 次（首次加两次重试）；失败只重试当前阶段。
- `screenplay_dialogue_realization`：原 `atomic` 流程的独立口语润色步骤；随附配置默认关闭，`scene_first` 不运行这一步。整场对白已直接写终稿，只有盲审失败时才进入既有的一轮局部修复。
- `screenplay_dialogue_realization_model`、`screenplay_dialogue_realization_reasoning_effort`、`screenplay_dialogue_realization_max_tokens`：上述独立润色步骤的模型、推理强度和输出上限；关闭时不生效。
- `dialogue_realization_parallelism`：并行处理连续剧情 beat 的最大请求数，默认 4；每个请求只接收稳定故事摘要、人物小传、当前 beat 与相邻只读边界。
- `dialogue_realization_chunk_attempts`：单个 beat 台词 patch 的总尝试次数，默认 3，最多 3 次；失败只重试该 beat。
- `canvas_compiler_attempts`：资产登记和各 shot 批次分别允许的总尝试次数，默认 3，最多 3 次；失败只重做当前阶段，不重新生成完成的资产或批次。旧参数 `canvas_draft_retry_attempts` 仍兼容。
- `dialogue_director_model`：负责台词设计的模型。
- `dialogue_story_review_model`：负责“只看台词能否看懂故事”的审查模型。
- `dialogue_director_max_tokens`、`dialogue_director_reasoning_effort`：台词设计调用的输出上限和推理强度。
- `dialogue_story_review_max_tokens`、`dialogue_story_review_timeout_seconds`：台词审查输出上限和超时。
- `stream`：是否用流式 API；这里关闭，等待完整 JSON。
- `response_format_json`：要求模型返回可解析 JSON。
- `shot_count`：固定模式下的目标 shot 数；自动模式下只是兼容字段。
- `shot_count_mode`：`auto` 让故事复杂度决定 shot 数。
- `shot_count_min`、`shot_count_max`：自动 shot 数的上下限。
- `base_shot_count`：估算故事规模时使用的基准 shot 数。
- `max_tokens`：策划主请求的输出预算。
- `max_tokens_cap`：动态扩展时绝不能超过的总输出上限。
- `reasoning_effort`：策划主请求的推理强度。
- `incremental_canvas_planning`：先生成粗画布，再分批补全 shot，减少首批分镜等待。
- `canvas_enrichment_shot_batch_size`：每个细化请求处理几个 shot。
- `canvas_enrichment_parallel_workers`：独立细化任务的最大并发数，包括参考板描述和互不依赖的场景段；连续场景段内的批次仍按顺序承接。
- `canvas_enrichment_attempts`：每个画布细化批次的总尝试次数，默认 3 次，即首次尝试加两次重试。
- `max_retries`：策划主请求额外重试次数；`0` 表示不抽卡。
- `temperature`：策划采样温度。
- `timeout_seconds`：策划单次请求超时。
- `target_aspect_ratio`：策划和构图默认画幅。
- `native_dialogue`：策划必须为 H3 原声对白准备说话人和台词约束。
- `default_output_language`：用户未指定时的默认成片语言。

## `image`

负责人物、道具、场景、封面和分镜图。

- `provider`：图片 API 协议适配器。
- `endpoint`、`api_key_env`、`model`：图片 API 地址、密钥变量名和模型名。
- `temperature`、`max_tokens`：图片请求中提示词/文本响应的采样温度和上限。
- `extension`：保存格式。
- `max_retries`：网络或服务错误后的额外重试次数。
- `rate_limit_sleep_seconds`：遇到限流后的等待时间。
- `request_interval_seconds`：同一执行器连续请求的最小间隔。
- `timeout_seconds`：单张图请求超时。

## `parallel`

- `subjects_workers`：人物参考图最大并发。
- `props_workers`：道具参考图最大并发。
- `scenes_workers`：场景参考图最大并发。
- `storyboards_workers`：分镜图最大并发。
- `storyboard_qa_workers`：分镜图检查最大并发。
- `clips_workers`：流水线侧允许同时准备/提交的视频 clip 数；实际 GPU 并发还受 H3 worker 数限制。

## `reference_selector`

决定每个 shot 送给 H3 哪些参考图。

- `enabled`：启用自动参考图选择。
- `max_images`：一个 shot 最多选择多少张参考图。
- `priority`：超过上限时按人物、场景、道具、连续性参考的顺序保留。
- `include_previous_storyboard`：策划明确需要连续性时，允许加入上一 shot 分镜；不是强制所有 shot 串行。
- `subject_identity_view`：人物身份默认使用整合后的转面板。
- `one_view_per_entity`：同一个人物/道具最多选一个整合视图，防止参考图过多。

## `asset_reference_views`

- `enabled`：是否为素材额外生成多个独立视角。
- `subject_views`、`prop_views`：需要生成的人物、道具视角列表；当前关闭且为空。

## `evaluation`

这是图片/分镜图 QA，不负责生成图片。

- `enabled`：启用基本文件和语义检查。
- `image_retry_attempts`：图片不合格后的重试次数，最多 2 次；普通修图和身份修图共用预算，耗尽后默认选择最佳候选并保留质检警告，不额外重画。
- 文件检查只验证存在、非空和可解码；分辨率或画面是否适合当前任务由 LLM 判断。
- `semantic_enabled`：启用多模态模型语义检查。
- `semantic_api_key_env`、`semantic_endpoint`、`semantic_model`：视觉检查的密钥变量名、地址和模型。
- `semantic_max_tokens`、`semantic_timeout_seconds`、`semantic_max_retries`、`semantic_temperature`：单次视觉检查的输出预算、超时、API 重试和温度。
- `semantic_reasoning_effort`：主图像检查的推理强度；所附配置设为 `low`，为完整 JSON 留出输出预算。使用不支持此参数的视觉服务时设为空字符串，程序不会发送此字段。
- `semantic_response_format_json`：要求检查结果为 JSON。
- `semantic_fail_on_error`：图片质量质检服务未返回有效结论时是否停止。默认 `false`：保留接口错误及“质检未完成”记录，以警告继续使用可正常读取的图片，不冒充质检通过。设为 `true` 则停止；已有明确不合格结论、文件损坏或图片生成服务拒绝生成不受此兜底影响。
- 检查项由 LLM 根据故事背景、当前图片的用途和相关参考资料制定，不使用固定评分表。清单在查看候选图之前生成，同一目标的图片修改沿用原清单；用户改变要求时重新制定。
- 质检 LLM 逐项记录可见证据，决定通过、提示、修改或报告输入矛盾。质检回复格式出错时，最多对同一张图重查两次，不因此重画图片；仍无有效结论时保留诊断，再按 `semantic_fail_on_error` 决定是否带警告继续。
- `fail_on_exhausted_retries`：图片重试耗尽后是否终止，默认 `false`。从本轮已生成、可解码且已有质检结论的候选中，根据 LLM 清单的阻断项数、警告项数依次选择问题最少的一张；保留其未通过的检查及质量警告，不伪造检查通过。最后一次 API 调用失败时也可恢复之前的候选。不增加模型调用或绘图次数；没有可用图片或输入要求互相矛盾时仍会停止。设为 `true` 可恢复严格停止模式。
- 质检已返回、但只有未核实项而没有确认的错误时，默认保留 `unverified` 结论并带质量警告继续，不为不可指定修改的问题重复画图。图片须可正常读取；开启 `fail_on_exhausted_retries` 或 `semantic_fail_on_error` 则停止。这不覆盖确认画错、输入矛盾或损坏文件。
- `semantic_image_max_side`：送给视觉模型前，最长边最多缩放到多少像素。
- `semantic_image_format`：视觉检查输入图片格式。
- `semantic_image_jpeg_quality`：当输入格式为 JPEG 时的质量；PNG 模式下基本不生效。

## `tts`

主 TTS 总开关 `enabled` 为 `false`，因此这段主要保存可选外部配音方案；H3
shot 默认使用原生语音。片头和 `dialogue_audio_reference` 有各自的调用路径。

- `provider`、`base_url`、`api_key_env`：语音 provider、API 根地址和密钥变量名。
- `extension`：语音文件格式。
- `voice_id_env`、`voice_id`：默认音色 ID 的环境变量和兜底值。
- `auto_assign_character_voices`：自动为角色分配稳定音色。
- `auto_design_character_voices`：没有合适音色时按人物小传设计角色音色。
- `auto_design_narrator_voice`：自动设计旁白音色。
- `auto_fetch_character_voices`：允许读取账号已有音色。
- `character_voice_ids_env`：外部传入“角色→音色 ID”映射的环境变量。
- `voice_design_model_id`：音色设计模型。
- `voice_design_auto_generate_text`：自动生成音色设计试听文本。
- `voice_design_should_enhance`：启用音色设计增强。
- `voice_design_guidance_scale`：音色设计服从描述的强度。
- `voice_design_reuse_saved_voices`：复用已保存的同角色音色。
- `voice_design_fallback_to_voice_pool`：默认先生成定制音色；确认创建/编辑额度耗尽时，由 LLM 从现有音色库选择最接近角色语言、性别和年龄的音色，并固定角色绑定。记录兜底原因，不因匹配不完美中断。网络、鉴权或其他接口错误不会触发此兜底；语音合成额度耗尽仍会报错。`voice_ids` 中明确指定的角色音色始终优先。
- `narrator_speakers`：哪些说话人名称被识别为旁白。
- `model_id`、`language_code`、`output_format`：合成模型、语言和输出编码。
- `text_prefix`：添加到普通 TTS 文本前的表演提示。
- `use_narration_delivery_tags`：旁白是否使用情绪/语气标签。
- `speech_only`：要求仅输出人声，不附加音效。
- `seed`：支持时用于稳定音色结果的随机种子。
- `voice_settings.stability`：音色稳定度；越高变化越小。
- `voice_settings.similarity_boost`：与目标音色的相似度权重。
- `voice_settings.style`：表演风格强度。
- `voice_settings.use_speaker_boost`：增强说话人身份特征。
- `voice_settings.speed`：语速倍率。
- `apply_text_normalization`：规范数字、缩写等朗读形式。
- `synthesize_subtitles`：是否根据字幕另合成一条配音。
- `full_video_voiceover`：是否为整条成片制作外部旁白。
- `full_video_tts_chunked`：长文本是否分块合成。
- `full_video_tts_chunk_chars`：每块最大字符数。
- `full_video_tts_chunk_crossfade_seconds`：语音块之间交叉淡化长度。
- `full_video_dialogue_voiceover`：是否用外部 TTS 重配所有对白。
- `full_video_skip_text_prefix`：整片配音是否跳过 `text_prefix`。
- `full_video_audio_speed`：整片外部配音速度倍率。
- `full_video_segment_pause_seconds`、`full_video_dialogue_pause_seconds`、`full_video_shot_pause_seconds`、`full_video_intro_pause_seconds`：不同边界插入的停顿。
- `full_video_tail_padding_seconds`：整片配音尾部留白。
- `timeout_seconds`：TTS 请求超时。
- `enabled`：主 TTS 功能总开关；当前关闭。
- `continuous_voiceover`：是否把旁白作为跨 shot 连续音轨。
- `dialogue_performance.*`：外部对白配音专用的稳定度、相似度、风格、速度和 speaker boost；仅相关功能启用时生效。

## `i2v`

负责分镜图到 H3 视频、H3 原声对白、字幕及 clip 后处理。

### 输出和时长

- `provider`：本地 MiniMax-H3 provider。
- `extension`、`width`、`height`、`fps`：clip 格式、分辨率和帧率。
- `min_duration_seconds`、`max_duration_seconds`：动态估算的时长边界。
- `chars_per_second`：按台词字符估算视频长度时的基准语速。
- `padding_seconds`：估算后附加的安全余量。
- `audio_lead_in_seconds`、`audio_tail_silence_seconds`：音轨开头和结尾的留白目标。
- `seconds`：没有动态时长结果时的默认秒数。
- `fixed_seconds`：是否强制所有 shot 使用 `seconds`；关闭时根据台词动态决定。
- `dialogue_duration_policy.enabled`：启用离散时长策略，以减少动态图形编译种类。
- `dialogue_duration_policy.min_seconds`、`max_seconds`：策略允许的最短和最长时长。
- `dialogue_duration_policy.shape_palette_seconds`：允许选择的离散时长集合。
- `english_words_per_second`、`chinese_chars_per_second`：英文单词/中文字符语速估计。
- `punctuation_pause_seconds`：标点增加的停顿。
- `expressive_safety_factor`：为表演和停顿预留的乘数。
- `minimum_line_seconds`：每句台词最短预算。
- `round_up_seconds`：最终时长向上取整粒度。

### 字幕和静帧运动

- `subtitle_mode`：`burn` 表示字幕烧进视频像素。
- `subtitle_bilingual`：启用双语字幕。
- `subtitle_language`：第二字幕语言。
- `subtitle_english_font_scale`：英文字幕相对主字幕的字号比例。
- `subtitle_background`：是否画字幕底色框。
- `subtitle_short_video_style`：使用短视频字幕排版。
- `subtitle_outline`、`subtitle_shadow`：字幕描边和阴影强度。
- `font_name`、`font_file`、`font_size`、`margin_v`：字体名称、文件、字号和底部边距。
- `motion_zoom`：静帧兜底运动的最大缩放比例。
- `motion_render_mode`：静帧运动渲染算法。
- `motion_oversample`：先高分辨率运动再缩小的倍率，减少抖动。
- `motion_easing`：运动缓动曲线。
- `motion_style`：`auto` 自动选平移/缩放方式。
- `stable_motion_only`：是否只允许最稳定的一种运动。
- `stable_motion_style`：稳定模式使用的运动。
- `motion_styles`：自动模式候选运动列表。
- `subtitle_switch_lines`：双语/多句字幕是否按台词时序切换。
- `outline`：兼容旧字幕路径的描边宽度。

### CPU、传输和服务

- `parallel_workers`：CPU clip 任务并发；`auto` 根据运行环境决定。
- `ffmpeg_threads`：单个 FFmpeg 任务线程数。
- `srun.enabled`：CPU 媒体工作是否通过 Slurm 提交。
- `srun.account`、`partition`、`cpus_per_task`、`mem`、`time`：CPU job 的账号、分区、核数、内存和时限。
- `srun.persistent_pool`：复用常驻 CPU worker，避免每个 shot 都重新排队。
- `srun.pool_workers`：常驻 CPU worker 数。
- `srun.pool_startup_timeout_seconds`：等待 CPU pool 启动的最长时间。
- `srun.retry_attempts`、`retry_sleep_seconds`：CPU 任务的总尝试次数（最多 3 次，含资源池尝试）和重试间隔；耗尽后不再转到本机额外执行。
- `transport`：与 H3 worker 通信方式；`filesystem_pool` 使用共享目录队列。
- `require_live_slurm_workers`：没有活着的 GPU worker 时立即报错，而不是静默等待。
- `filesystem_worker_retries`：文件队列任务失败后的 worker 级重试次数。
- `filesystem_max_inflight_per_worker`：每个 GPU worker 同时接收的任务数。
- `model`、`model_path`：H3 模型标识和权重路径。
- `service_dir`：默认 worker 的文件队列目录。
- `service_dirs`：显式 worker 队列目录列表。
- `service_dir_globs`：用 glob 发现附加 worker；当前为空。
- `endpoint_env`：HTTP transport 模式读取服务地址的环境变量。
- `server_info_path`：服务端信息文件位置。
- `ffmpeg_binary`：FFmpeg 路径；空值表示从环境/PATH 自动解析。

### H3 对白和参考

- `native_audio`：保留 H3 生成的原生声音。
- `native_dialogue`：让 H3 直接生成对白，不用后配 TTS 替换。
- `single_speaker_segments.enabled`：可选的 shot 内部分段功能，默认关闭。正常流程在策划打包时就生成独立的单说话人 shot，不需要启用此功能。
- `single_speaker_segments.continuation`：使用 `last_frame`，让后段从前段末帧继续，保持人物站位与道具状态。片段合并后仍是原来的一个 shot；生成次数和实际总时长可能增加，字幕按合并后的实际时间轴对齐。
  若镜头包含明确换位，但没有说明换位发生在哪段对白之间，需要先在策划中拆清动作；系统不会把同一次换位重复执行到每个片段中。
- `require_spoken_line_every_shot`：策划阶段要求每个 shot 有台词；当前为真。
- `max_spoken_lines_per_shot`：可选的台词条数限制；0表示不限制同一说话人的台词条数，仍须满足每段最多15秒的容量。换人接话另外拆段，不通过缩短台词来凑镜数。
- `include_reference_images`：是否把普通素材参考图直接附加给 H3；关闭后仍保留首帧和必要身份/音频参考。
- `max_reference_images`：开启普通参考图时的数量上限。
- `max_audio_references`：单次 H3 请求最多音色参考数。发布配置统一设为1，策划按此限制打包，当前片段只绑定唯一说话人的音频；其他可见人物仍保留图像身份参考。
- `audio_reference_transfer`：从参考音频迁移哪些属性；这里只迁移音色。
- `dialogue_pace`：写入 H3 prompt 的整体对白节奏。
- `num_inference_steps`：scheduler sigma 点数量；PDD8 使用 9 个点完成 8 次 transformer evaluation。
- `flow_shift`：视频流匹配采样的 shift 参数。
- `audio_flow_shift`：音频分支的 flow shift。

### `context_ir`

把 shot 结构编译成符合 H3 规则的最终 prompt。

- `mode`：`gpt` 表示用模型编译，而非纯规则模板。
- `enabled`：启用 Context-IR。
- `parallel_workers`：多个 shot prompt 的并发数。
- `required`：编译失败时是否阻止提交 H3。
- `max_tokens`、`reasoning_effort`：输出预算和推理强度。
- `max_examples`：prompt 中最多携带多少个官方示例。
- `validation_attempts`：结构校验的总尝试次数，最多 3 次，含首次尝试。
- `prefetch_handoff_timeout_seconds`：预生成 prompt 交给视频队列的等待上限。
- `api_base_env`：兼容另一服务模式时读取 API base 的环境变量。
- `public_media_base_url_env`、`public_media_token_env`：模型需要访问媒体 URL 时读取的公开基址和 token 变量。
- `ratio`：输出视频画幅提示。
- `request_timeout_seconds`、`max_retries`：编译请求超时和额外重试数。
- `fallback_model`、`fallback_request_timeout_seconds`、`fallback_max_retries`：主编译模型失败时的后备模型及超时/重试。
- `generation_timeout_seconds`、`poll_interval_seconds`：异步编译模式的总等待上限和轮询间隔。

### 音色参考、外部替音和对白 QA

- `dialogue_audio_reference.enabled`：为角色生成/获取短音频，作为 H3 音色参考。
- `provider`：音色参考来源。
- `mode`：按角色绑定音色。
- `multi_speaker_policy`：一个 shot 出现多名说话人时的处理策略。
- `allow_inline_speech_tags`：试听文本允许包含情绪标签。
- `sample_text.en`、`sample_text.zh`：没有角色专用试听文本时的默认样例。
- `voice_settings.*`：音色参考的稳定度、相似度、表演强度、语速和 speaker boost。
- `dialogue_audio_override.enabled`：是否用外部 TTS 替换/混入 H3 对白；当前关闭。
- `dialogue_audio_override.provider`、`replace_native_audio`：替音 provider 及是否完全替换原声。
- `offscreen_strategy`：画外音需要替音时的策略。
- `preserve_native_ambience`、`native_audio_gain`：替音时是否保留 H3 环境声及其音量。
- `sample_rate`、`audio_bitrate`：替音输出规格。
- `max_tempo`：为匹配画面允许的最大变速。
- `extend_video_to_fit`、`max_extension_seconds`：语音太长时是否延长画面及最大延长量。
- `ffmpeg_threads`、`srun.*`：替音媒体任务线程数和 Slurm CPU 资源。
- `dialogue_quality_assurance.enabled`：用语音识别核对 H3 是否真的说出了目标台词。
- `provider`、`api_key_env`、`model_id`：语音识别服务配置。
- `max_retries`：严重错词/漏词后的最大重生成次数。
- `max_soft_retries`：轻微问题的重生成次数；`0` 避免质量抽卡。
- `retry_severely_flat_audio`：仅因声音平淡是否重生成；关闭以节省时间。
- `fail_on_exhausted_retries`：默认 `false`；对白检查重试耗尽后，从本轮已有、可解码的原声视频中优先选择对白完整、漏词和额外词较少的一版。视频、实际 prompt、转写与字幕时间戳一起恢复；保留未通过项及质量警告，不标成质检全通过。没有可用视频时仍停止；设为 `true` 可启用严格停止模式。
- `language_code`：可选的 ASR 语言代码；默认沿用策划中的对白语言，不再对已知中文对白自动猜语言。同音转写差异由模型复核，不改动剧本台词或 H3 原声。
- `timeout_seconds`：识别请求超时。
- `minimum_lra_lu`：用于提示音频动态过平的响度范围阈值。
- `subtitle_lead_padding_seconds`、`subtitle_tail_padding_seconds`：识别时间戳转字幕时前后扩边。
- `dialogue_lead_in_seconds`：台词开始前目标留白。
- `enforce_dialogue_quiet_lead`：是否强制处理开头杂音；当前关闭。
- `dialogue_quiet_lead_pre_roll_seconds`、`dialogue_quiet_lead_fade_seconds`：强制安静开头时的预留和淡入。
- `dialogue_tail_silence_seconds`、`native_audio_tail_padding_seconds`：对白/原声音轨尾部留白。
- `dialogue_line_gap_seconds`：同一 shot 多句对白间隔。

### 队列与后处理

- `prompt_suffix`：追加到每个 H3 prompt 的全局文本；当前为空。
- `poll_interval_seconds`：文件队列结果轮询间隔。
- `worker_startup_timeout_seconds`：GPU worker 启动总等待时间。
- `request_timeout_seconds`：提交单个任务的请求超时。
- `download_timeout_seconds`：获取结果文件的超时。
- `generation_timeout_seconds`：单个视频生成的总超时。
- `reuse_existing_clips`：同项目恢复时是否复用旧 clip；关闭确保视频重新生成。
- `max_parallel_workers`：实际 H3 视频 worker 并发上限；这里为一个 8-GPU worker。
- `prompt_prepare_workers`：H3 prompt 准备并发。
- `postprocess_workers`：字幕和 MP4 后处理并发。
- `short_edge`：送入 H3 的参考图目标短边；运行环境又明确设为 1024。

### `optimization`

这一段既记录优化方案，也被 launcher/验证逻辑读取。

- `source`、`method`、`profile`：优化来源说明、算法和运行 profile 名称。
- `base_model`、`lora`：基础模型和 PDD8 LoRA 路径。
- `pdd_grid_steps`、`pdd_block_size`：PDD 训练/采样网格与分块参数。
- `transformer_evaluations`：真正执行 transformer 的次数，PDD8 为 8。
- `scheduler_sigma_points`：调度器 sigma 点数，为 9。
- `lora_rank`、`lora_alpha`：LoRA rank 和缩放系数。
- `runtime`：推理栈说明。
- `gpus_per_worker`、`workers`：每个 worker 8 卡，共 1 个 worker。
- `fsdp_inference`：是否使用 FSDP 推理。
- `tp_size`：tensor parallel 大小；这里为 1。
- `ulysses_degree`：序列并行度；这里跨 8 卡。
- `encoder_parallel`：编码器并行策略。
- `text_attention_backend`：文本分支 attention 实现。
- `model_offload`：是否把模型卸载到 CPU。
- `sol_attention_backend`：SOL 稀疏 attention kernel。
- `sol_tau`：SOL 稀疏筛选阈值参数。
- `threshold_type`：稀疏阈值计算方式。
- `dense_steps`：强制 dense attention 的采样步数。
- `dense_layers`：保留 dense attention 的层数。
- `sink_mode`：reference token 是否作为 attention sink；`none` 不强制所有 token attend 它们。
- `cache`：attention/cache 策略；当前不启用额外 cache。
- `correctness_gate`：启动时检查优化组合是否属于已验证配置。
- `torch_compile`：是否启用 PyTorch compile。
- `token_reorder`：是否为稀疏 kernel 重排 token。

## `intro`

负责封面、片头关键帧、片头 H3 片段、旁白和字幕。

- `enabled`：启用片头。
- `width`、`height`、`fps`：片头规格。
- `max_keyframes`：片头最多使用的关键帧数。
- `keyframe_seconds`、`keyframe_max_seconds`：每张关键帧目标/最大展示时长。
- `cover_min_seconds`、`cover_target_seconds`：封面最短和目标展示时长。
- `cover_fit_mode`：封面适配画布方式；`contain` 保留完整画面。
- `cover_fallback_enabled`：专用封面失败时是否退回现有图片。
- `padding_seconds`、`audio_lead_in_seconds`、`audio_tail_silence_seconds`：片头总余量和旁白前后留白。
- `cover_reference_count`：绘制封面时请求的参考图数量。
- `narration_template`：片头旁白模板；只读 hook，不朗读标题。
- `narration_summary_max_chars`、`narration_hook_max_chars`：摘要和 hook 字符上限。
- `srun.*`：片头 CPU 合成的账号、分区、核数、内存、时限和提交重试。
- `ffmpeg_binary`：片头 FFmpeg 路径；空值自动解析。
- `mode`：动态关键帧序列转视频模式。
- `dynamic_beat_count`：片头计划的节拍/画面节点数。
- `dynamic_min_generation_seconds`：动态片头最短生成长度。
- `animated_title_card`：标题卡是否带动画。
- `dynamic_duration_seconds`、`dynamic_max_duration_seconds`、`dynamic_min_display_seconds`：动态片头目标、上限和单画面最短展示。
- `keyframe_parallel_workers`：片头关键帧并发数。
- `match_narration_duration`：让片头视觉时长匹配旁白。
- `title_card_seconds`：标题卡总时长。
- `title_card_motion_seconds`：标题卡运动段长度。
- `title_card_freeze_tail_seconds`：文字完整出现后的静止保留时间。
- `transition_duration_seconds`：片头内部转场长度。
- `transition_types`：片头可选转场类型。
- `narration_audio_enabled`：生成片头旁白音频。
- `narration_audio_tags_enabled`：旁白是否加入显式语气标签。
- `voice_speed`：片头旁白语速。
- `fit_audio_to_visual_duration`：必要时轻微调整旁白速度以匹配画面。
- `max_audio_fit_speed`：允许的最大旁白加速倍数。
- `speaker`、`language`：片头旁白角色和语言。
- `subtitle_mode`、`subtitle_background`、`font_name`、`font_file`、`font_size`、`margin_v`、`outline`：片头字幕渲染参数。
- `subtitle_max_cues`、`subtitle_max_page_seconds`：片头字幕最大段数和每页最长展示时间。
- `cover_subject_reference_count`、`cover_storyboard_reference_count`、`cover_max_reference_count`：封面的人物参考、分镜参考和总参考上限。GPT Image 配置默认保留两张完整人物参考及一张剧情分镜，总上限为 3；Qwen 配置使用剧情底图并补充缺失人物身份参考，总上限为 2。
- `preserve_native_audio_under_narration`：旁白下是否保留 H3 片头原声。
- `native_audio_preroll_mute_seconds`：原声开头静音长度，避免咳嗽/吸气。
- `native_audio_sidechain_ducking`：旁白出现时是否压低原声。

## `joiner`

- `provider`：使用 FFmpeg 合成。
- `mode`：`hard_cut` 表示 shot 之间画面硬切。
- `normalize_first_clip_for_hard_cut`：先把片头/第一段规格归一化，保证硬切可拼接。
- `extension`：成片格式。
- `transition.enabled`：允许策划标记的特殊转场；普通连接仍遵循 `hard_cut`。
- `transition.model_selected`：转场类型由策划结果选择。
- `transition.duration_seconds`、`types`、`fps`：转场长度、候选类型和帧率。
- `audio_transition.curve1`、`curve2`：交叉淡化两侧曲线。
- `audio_transition.edge_fade_seconds`、`edge_fade_curve`：硬切边界的短音频淡入淡出，避免爆音。
- `audio_normalization.enabled`、`method`：启用 loudnorm 响度归一化。
- `target_i`、`target_lra`、`target_tp`：目标综合响度、响度范围和真峰值。
- `normalize_non_dialogue`：无对白 shot 是否也做同样响度归一化。
- `non_dialogue_gain`：无对白 shot 的环境声增益，防止突然过响。
- `final_limiter`、`limiter_limit`：最终限幅器及峰值上限。
- `srun.*`：最终合成 CPU job 资源与重试设置。
- `width`、`height`：最终画面规格。
- `ffmpeg_binary`：FFmpeg 路径；空值自动解析。
- `transition_batch_size`：树形转场/拼接每批处理的片段数。
- `ffmpeg_threads`、`filter_threads`、`filter_complex_threads`：编码器、普通滤镜和复杂滤镜线程数。

## `background_music`

- `enabled`：启用 BGM。
- `provider`、`base_url`、`api_key_env`、`model_id`：音乐生成服务配置。
- `output_format`：音乐编码规格。
- `force_instrumental`：禁止歌词和人声。
- `generation_padding_seconds`：生成长度相对成片多留的余量。
- `min_music_length_ms`、`max_music_length_ms`：单次音乐长度边界。
- `volume`：对白段的 BGM 基础增益。
- `non_dialogue_boost_db`：已知无对白片段的 BGM 提升量，默认 8 dB；设为 0 可关闭动态音量。缺少可靠时间线时沿用基础增益。
- `volume_ramp_seconds`：动态音量切换的平滑时间，默认 0.4 秒；相邻无对白片段连续处理，不逐镜反复起落。此设置只调整 BGM，不改变视频原声。
- `generated_volume_hint`：生成结果在预处理阶段的建议增益。
- `fallback_to_library`：在线生成失败时是否改用本地曲库；当前关闭。
- `timeout_seconds`：音乐生成超时。
- `library_index`：本地曲库索引。
- `fade_in_seconds`、`fade_out_seconds`：BGM 首尾淡化。
- `normalize_music_loudness`：混音前统一音乐响度。
- `music_target_lufs`、`music_target_lra`、`music_true_peak_db`：音乐响度目标。
- `audio_bitrate`：音乐/混音输出码率。
- `fail_on_error`：BGM 失败是否让项目失败。
- `srun.*`：音乐处理 CPU job 资源。
- `sectional_generation_enabled`：按剧情幕/段生成多段音乐。
- `sectional_chunk_seconds`：每段音乐目标长度。
- `sectional_crossfade_seconds`：音乐段之间交叉淡化长度。
- `sectional_act_directions`：各剧情阶段的配乐指导。
- `prompt_template`：音乐生成 prompt 模板，占位符由标题、情绪、节奏、能量和用户请求填充。

## `usage`

- `pricing`：按模型列出的 token/图片计价元数据，只用于用量报告，不影响生成。
- 每个模型下的 `input_per_1m_usd`、`cached_input_per_1m_usd`、`output_per_1m_usd`：每百万输入、缓存输入和输出 token 价格。
- 图片模型下的 `input_text_image_per_1m_usd`、`text_and_thinking_output_per_1m_usd`、`image_output_per_1m_usd`：图文输入、文本/思考输出及图片输出计价。

## `ui`

- `hidden`：是否从前端配置列表隐藏。
- `name`：前端显示名称。
- `description`：前端简短说明。

## `runtime`

负责自动启动 H3 GPU 服务。

- `auto_start_workers`：开始项目时自动确保 GPU worker 已启动。
- `worker_launcher`：启动 H3 worker 的脚本。
- `partition`、`qos`：GPU Slurm 分区和 QoS。
- `nodes`：使用节点数。
- `gpus`：总 GPU 数。
- `gpus_per_worker`：一个 H3 worker 占用的 GPU 数。
- `workers`：H3 worker 数量。
- `distributed_worker`：一个 worker 是否跨节点运行。
- `tasks_per_node`：每个节点的进程数。
- `gpus_per_task`：每个进程绑定的 GPU 数。
- `time_limit`：GPU job 时限。
- `environment`：传给 worker launcher 的环境变量：
  - `MINIMAX_H3_SOL_SERVICE_ROOT`：共享文件队列根目录。
  - `H3_SOL_PROFILE`：SOL profile 名称。
  - `H3_ALLOW_EXPERIMENTAL_TOPOLOGY`：允许非默认拓扑。
  - `H3_EXPERIMENTAL_NUM_GPUS`：实验拓扑总 GPU 数。
  - `H3_EXPERIMENTAL_ULYSSES_DEGREE`：Ulysses 序列并行度。
  - `H3_ENCODER_PARALLEL`：encoder 并行策略。
  - `H3_REF2VA_REFERENCE_RESIZE_MODE`：参考图按短边缩放。
  - `H3_REF2VA_TARGET_SHORT_EDGE`：模型实际看到的参考图目标短边 1024。
  - `H3_REF2VA_ALLOW_UPSCALE`：小图是否允许放大到目标短边。
  - `SOL_ATTN_STRICT`：SOL kernel 不可用时立即失败，不静默退回另一实现。
  - `TORCH_CUDA_ARCH_LIST`：编译 CUDA 扩展的目标架构。
  - `H3_PDD8_CHECKPOINT`：PDD8 LoRA checkpoint。
  - `H3_TEXT_ATTENTION_BACKEND`：文本 attention 后端。

## 最影响结果的参数

- 速度：`num_inference_steps`、`optimization.*`、`runtime.gpus/workers`、离散时长集合和 shot 数。
- 视频质量：基础模型、LoRA、参考图选择、`short_edge`、SOL 正确性配置和 H3 prompt。
- 故事质量：shot 自动范围、策划/台词模型和相关 prompt skill。
- 端到端吞吐：素材/分镜并发、`storyboard_clip_streaming`、`context_ir.parallel_workers`、`postprocess_workers`。
- 音色与对白：`dialogue_audio_reference`、H3 原声开关、每 shot 说话人数和对白 QA。
- 最终听感：`joiner.audio_normalization`、无对白环境声增益和 BGM 音量。
