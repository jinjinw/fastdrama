# MiniMax-H3 运行时

## 进程与文件队列

Web 进程不加载 H3。一个常驻 GPU worker 通过共享目录接收任务：

```text
worker_00/
  worker.json
  requests/<request_id>.json
  responses/<request_id>.json
```

Provider 原子写入 request；worker 生成原生音视频 MP4 后原子写入 response。
模型只加载一次，后续 shot 复用同一个服务。视频编码和字幕等 CPU 后处理可以与
下一次 GPU 推理重叠。

## 正式拓扑

五个公开 profile 的 H3 拓扑一致：

- 两个 Slurm 节点，每个节点使用 4 张 GPU；
- 总计 8 张 GPU；
- 一个跨节点的 H3 worker；
- 每节点 4 个 rank，共 8 个 rank；
- TP1、Ulysses8；
- 每个 worker 同时执行一个 H3 推理请求。

所有镜头在同一个 8 GPU worker 上依次进行 H3 推理。生成指令、图片准备、
质量检查和 CPU 后处理可以与当前镜头的推理重叠。

## 自动启动

五个随附配置都设置 `runtime.auto_start_workers=true`。在生成完整视频时，默认会
并行启动 worker 预热和参考素材准备。提交镜头前会确认 worker 就绪。
`inference/runtime.py` 负责以下操作。

1. 根据 `service_dirs` 和 `service_dir_globs` 查找 worker；
2. 读取 `worker.json`；
3. 用 Slurm job ID 验证服务仍存活，排除 stale 状态；
4. worker 不足时通过文件锁只提交一次 launcher；
5. 等待 `worker_00` ready 后开始提交 shot。

在配置中设置 `runtime.prewarm_workers=false` 可将启动检查延后到需要推理时。
设置 `SHORTDRAMA_AUTO_START_H3=0` 可禁用自动申请。使用随附的 launcher 前，
请接受模型许可并设置 `MINIMAX_H3_AUTHORIZED=1`。

## 五个 profile 的差异

| Profile | H3 采样 | 注意力与去噪缓存 | 图片来源 |
|---|---|---|---|
| `h3-base.json` | Base，50 次 transformer evaluation | Dense，无去噪缓存 | 兼容 Images API |
| `h3-base-sol.json` | Base，50 次 transformer evaluation | SOL，前段 dense，FirstBlock cache | 兼容 Images API |
| `h3-pdd8.json` | PDD8 LoRA，8 次 transformer evaluation | Dense，无 SOL | 兼容 Images API |
| `h3-pdd8-sol.json` | PDD8 LoRA，8 次 transformer evaluation | SOL no-sink，无去噪缓存 | 兼容 Images API |
| `h3-pdd8-sol-qwen-image.json` | 与 PDD8 + SOL 相同 | SOL no-sink，无去噪缓存 | 本地 Qwen Image 2.1 |

PDD8 配置包含 9 个 scheduler sigma point，但只进行 8 次 transformer
evaluation。图片 provider 不改变 H3 的 GPU 拓扑。

## Prompt 与参考输入

每个 shot 的 H3 输入包含：

- Picture 1：该 shot 的 storyboard 首帧；
- 必要的说话人身份约束和角色音色参考；
- Audio references：只迁移角色 timbre，不复制样例原句；
- `<d>` 对白块：说话人、Audio 编号和完整台词；
- 视觉动作、镜头、表演、环境音及禁止额外人声的约束。

正式配置设置 `include_reference_images=false`，不会把普通人物、场景和道具参考
图全部重复送入 H3。分镜图自身在生成阶段已经使用了相关资产参考。

实际 H3 输入保存在 clip 旁的 `*.prompt.txt`；前端读取同一文件展示，避免展示
内容和模型实际输入不一致。

## 容器、代码和模型

Slurm launcher 使用 Pyxis/Enroot 的 SquashFS 容器。容器只提供 GPU 运行环境；
H3 权重、PDD8 LoRA、SOL Engine、Python 环境和本仓库通过共享文件系统挂载。
参照[安装指南](setup.md#5-prepare-the-gpu-container-and-worker-python)准备容器和环境变量。
