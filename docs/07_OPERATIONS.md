# 启动、排错与维护

## API 环境文件

按[安装指南](setup.md#2-configure-api-providers)填写项目根目录的 `api.env`。启动时，
显式导出的环境变量优先于 `api.env`，`api.env` 优先于 `.env`。修改后重启 Web 服务。

## 启动前端

使用 `scripts/launchers/launch_shortdrama_web.sh` 启动。默认监听
`127.0.0.1:18761`，日志为 `logs/shortdrama_web_18761.log`。
如需切换端口，在启动时设置 `PORT`，并同步修改浏览器地址和 SSH 隧道。
H3 启动日志在 `logs/h3_pool_*.log`，各 rank 的日志在对应 worker 的服务目录。

## Cloudflare

Cloudflare tunnel 只代理 Web 端口，不参与 GPU worker 通信。若返回 HTML 导致前端报 `Unexpected token '<'`，优先检查 tunnel 是否指向正确端口、Web 进程是否存活、token cookie 是否有效。

## 常用检查

```bash
.venv/bin/python scripts/validation/smoke_test.py
squeue --me
find outputs/minimax_h3_*_service -name worker.json -print
tail -n 100 logs/shortdrama_web_18761.log
```

## 典型故障

- **Agent 请求失败**：搜索任务显示的 `debug_id`，并检查 endpoint、key 环境变量、模型权限和网络。
- **卡在 H3 worker 未就绪**：检查 `squeue`、pool launcher log、模型路径和授权变量。
- **worker.json 显示 ready 但不工作**：新 runtime 会用 Slurm job ID 排除 stale 文件；不要只凭 JSON 判断。
- **字幕不同步**：查看 clip QA/transcript sidecar，确认字幕使用生成后的对齐时间而不是估算时长。
- **角色不一致**：检查 shot 的 reference manifest 和实际 H3 prompt，通常是参考过多、选错 speaker/subject 或 storyboard 本身已漂移。
- **最终拼接失败**：查看对应 job event 和 CPU Slurm 输出，确认 ffmpeg、字体和磁盘空间。
