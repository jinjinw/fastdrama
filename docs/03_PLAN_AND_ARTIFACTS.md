# 策划数据与产物

## StoryPlan

`plan.json` 的主要层级：

- `request`：用户原始需求。
- `title/summary/highlights`：标题、梗概、卖点。
- `art_style`：画风、视觉前缀、负面约束和比例。
- `subjects`：角色身份、外观锚点、参考图和 `voice_profile`。
- `props/scenes`：跨镜头复用道具与场景。
- `intro`：片头 hook、旁白、闪回 beats、封面与标题方向。
- `shots`：按时间排列的完整生产单元。

一个 `Shot` 同时包含：可见事件、构图、镜头、角色/道具 ID、对白、双语文本、情绪表演、时长、图片 prompt、视频 prompt、音乐提示和转场。H3 的对白不是最终拼接时才写，而是在这里确定。

`DialogueLine` 中：

- `speaker` 决定角色身份和参考音色。
- `text/text_en` 决定原生对白与双语字幕。
- `intent` 说明这句话如何推进剧情。
- `performance_tags/performance` 描述情绪起点、转折、落点、语速、停顿和动作。

## 每个 run 的目录

```text
outputs/<run_id>/
  request.txt                 用户请求
  plan.json                   唯一生产事实源
  manifest.json               当前完整生产清单
  usage.json                  API 用量
  planning/                   分步策划中间 JSON
  artifacts/                  前端派生视图与 checklist
  assets/
    subjects/ props/ scenes/  身份参考图
    voices/                   角色音色参考音频
    intro/                    片头参考素材
  storyboard/                 每个 shot 的关键帧
  audio/                      TTS/QA/字幕辅助音频
  clips/                      H3 原始及处理后片段
  intro/                      片头专用关键帧和生成片段
  final/                      无 BGM 与有 BGM 成片
  reports/                    profile_gantt.svg、profile_gantt.png 和 profile.json
  jobs/                       后台任务持久化快照
```

图片、音频和视频旁边通常有 sidecar：

- `*.prompt.txt`：实际送给模型的最终 prompt。
- `*.json`：provider、references、seed、时长、QA 和性能指标。
- `*.job.json`：H3 文件队列请求与响应状态。

## artifacts 不是第二份策划

`run_artifacts.py` 每次读取 `plan.json` 和磁盘文件，生成：

- `story.json`
- `subjects.json`
- `props.json`
- `scenes.json`
- `shots.json`
- `checklist.json`
- `asset_policy.json`
- `production_graph.json`

这些文件用于前端快速展示 complete/stale/missing 状态。修改故事应改 `plan.json`，随后重新 sync；不要直接把 artifacts 当权威源。

`production_graph.json` 进一步记录节点依赖、逐镜检查结果、运行指标和过期原因。成片生成后，计时工具读取任务事件与时间记录，在 `reports/` 下生成甘特图和明细。

## stale 的含义

系统根据策划中与产物相关的字段和参考文件判断是否过期。例如，更换角色图会影响使用该图的分镜，修改片头文案会影响片头和组装后的成片。继续生成时复用有效产物，重做受影响的部分。使用 `force_regenerate` 可以重新生成。
