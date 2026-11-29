# 创作 CLI 与 Coding Agent 功能测试

`danmo-*` 创作命令是不经过 HTTP 服务器的同步客户端：注册表和权重解析走 `danmo-resolve`，请求映射走 `danmo_engine::engine_request`，实际执行走同一个 `Engine::execute`。CLI 没有第二套模型实现。

## 1. 命令与 REST 对照

| CLI | 对应 REST 路由 | 任务类型 |
|---|---|---|
| `danmo-generate` | `POST /api/images/generations` | `image.generation` |
| `danmo-edit` | `POST /api/images/edits` | `image.edit` |
| `danmo-audio-generate` | `POST /api/audios/generations` | `audio.generation` |
| `danmo-audio-edit` | `POST /api/audios/edits` | `audio.edit` |
| `danmo-video-generate` | `POST /api/videos/generations` | `video.generation` |
| `danmo-video-edit` | `POST /api/videos/edits` | `video.edit` |

CLI 同步等待结果，不进入 HTTP 队列，也不把生成物写入图库资产表。HTTP 的 `priority`、队列取消和资产 ID 不属于 CLI 执行模型。

## 2. 构建与前置条件

在仓库根目录构建一次，后续直接运行二进制，避免 Coding Agent 每次都等待 Cargo：

```bash
# macOS / Metal
cargo build --manifest-path native/Cargo.toml -p danmo-cli --features mlx-metal

# Linux / CUDA
cargo build --manifest-path native/Cargo.toml -p danmo-cli --features mlx-cuda

BIN=native/target/debug
"$BIN/danmo-generate" --help
```

真实生成前必须已经在当前工作区安装相应模型。工作区解析顺序为 `--workspace`、`DANQING_WORKSPACE`、当前目录；注册表解析顺序为 `--registry`、`DANQING_REGISTRY`、工作区配置、仓库 `default_config/models_registry.json`。

模型或 action 尚未实现时应失败，不得把失败解释为生成成功。各模型能力以注册表和迁移矩阵为准。

## 3. 直接复用 REST 请求体

六个命令都支持：

```text
--request-json '{"model":"...","prompt":"..."}'
--request-file request.json
--request-file -              # 从 stdin 读取
```

请求体字段与对应 REST 路由一致。`--request-json` 和 `--request-file` 互斥，值必须是 JSON object。`--model`、 `--prompt` 等显式 CLI 参数会覆盖请求体同名字段，便于 Agent 固定一个请求模板后只改少量变量。

```bash
"$BIN/danmo-generate" \
  --request-json '{"model":"z-image-turbo","prompt":"a red apple","size":"512x512","steps":4,"guidance":1,"seed":1,"n":1}' \
  --output out/cli-image.png --json

"$BIN/danmo-edit" \
  --request-json '{"model":"flux2-klein-4b","operation":"rewrite","source_asset_id":"out/cli-image.png","prompt":"make the apple green","source_fidelity":0.35,"seed":1,"n":1}' \
  --output out/cli-edit.png --json

cat request.json | "$BIN/danmo-video-generate" \
  --request-file - --output out/cli-video.mp4 --json
```

与 REST 的输入差异只有媒体引用方式：图像/视频 CLI 的 `source_asset_id`、`reference_asset_ids`、`structural_guide.asset_id`、`media_references[].asset_id` 等字段填**绝对路径或工作区相对文件路径**，不填图库资产 ID；音频编辑使用 `source_audio` 文件路径，而不是图库 `source_asset_id`。`asset:` 和 base64 媒体输入会显式失败。`--output` 是 CLI 独立参数，不放进 REST 请求体。

复杂字段不需要拆成几十个命令行参数。例如视频 `media_references`、图像 `structural_guide`、音频 `audio_code_indices` / `timbre_latents` / `source_latents` 都直接放在 JSON 中。

## 4. Agent 输出契约

- 默认模式：成功后 stdout 每行一个生成物路径。
- `--json`：成功后 stdout 只输出一个 JSON object，包含 `status: "succeeded"`、`task_id`、`kind`、`model`、`output_paths`、尺寸/时长相关字段和 `timings`。
- 失败：退出码为 `1`。指定 `--json` 时 stderr 最后一行是 `{"status":"failed","error":"..."}`；未指定时错误前缀为 `[cli] error:`。
- 进度和日志始终写 stderr，不与 stdout 的生成结果混写。
- `--dry-run`：只打印规范化后的请求 JSON，不解析权重、不运行推理、不写生成物；即使不加 `--json` 也输出 JSON。

`--dry-run` 会读取注册表、补齐模型卡默认值和随机 seed、默认关闭 preview，并调用共享的 typed request 映射。因此它适合验证 JSON schema、CLI 字段覆盖和 action 映射，**不能证明模型已安装或真实推理可用**。

多结果任务使用 `--output` 作为第一个结果路径，后续结果使用 `name-1.ext`、`name-2.ext`；LRC 等 sidecar 写在对应主结果旁边。Agent 应以 JSON 的 `output_paths` 为准，不要自行猜文件名。

## 5. 推荐功能测试顺序

### 5.1 无权重契约测试

先验证六个命令的 `--help`，再运行 dry-run。下面命令不需要源文件真实存在，因为不会进入模型执行：

```bash
"$BIN/danmo-generate" --request-json \
  '{"model":"z-image-turbo","prompt":"apple","seed":1,"n":1}' \
  --output out/dry.png --dry-run

"$BIN/danmo-edit" --request-json \
  '{"model":"flux2-klein-4b","operation":"rewrite","source_asset_id":"fixtures/source.png","prompt":"green","seed":1,"n":1}' \
  --output out/dry-edit.png --dry-run

"$BIN/danmo-audio-generate" --request-json \
  '{"model":"ace-step-1.5","prompt":"lofi","duration":5,"seed":1,"n":1}' \
  --output out/dry.wav --dry-run

"$BIN/danmo-audio-edit" --request-json \
  '{"model":"ace-step-1.5","task":"repaint","source_audio":"fixtures/source.wav","prompt":"lofi","region_start_sec":1,"region_end_sec":2,"seed":1,"n":1}' \
  --output out/dry-edit.wav --dry-run

"$BIN/danmo-video-generate" --request-json \
  '{"model":"ltx-2.5-distilled","prompt":"a rotating cube","num_frames":25,"fps":24,"seed":1}' \
  --output out/dry.mp4 --dry-run

"$BIN/danmo-video-edit" --request-json \
  '{"model":"ltx-2.5-distilled","source_asset_id":"fixtures/first.png","prompt":"the cube rotates","num_frames":25,"fps":24,"seed":1}' \
  --output out/dry-edit.mp4 --dry-run
```

每个命令都应退出 `0`，stdout 的 `status` 为 `dry_run`，且 `request` 保留输入字段。显式参数覆盖也要单独验证：

```bash
"$BIN/danmo-generate" \
  --request-json '{"model":"z-image-turbo","prompt":"old","seed":1}' \
  --prompt "new" --seed 7 --output out/dry.png --dry-run
```

预期最终 `request.prompt == "new"`、`request.seed == 7`。

### 5.2 失败路径测试

```bash
"$BIN/danmo-generate" --request-json '[]' --output out/invalid.png --json
```

预期退出码非零，错误说明请求必须是 object。再用未知模型、缺失源文件和未实现 action 分别验证 fail-loud；这些失败不得留下被当成成功结果的输出文件。

### 5.3 真实推理 smoke

仅在模型已安装且机器资源足够时运行。固定小尺寸、少步数、`n: 1` 和 seed，去掉 `--dry-run`，保留 `--json`：

```bash
"$BIN/danmo-generate" \
  --request-json '{"model":"z-image-turbo","prompt":"a red apple on a white table","size":"512x512","steps":4,"guidance":1,"seed":1,"n":1}' \
  --output out/agent-smoke.png --json
```

Agent 至少断言：退出码为 `0`、JSON `status == "succeeded"`、`output_paths` 非空、每个路径存在且文件大小大于零。编辑、音频和视频按同一方式验证；图像/视频内容还应做视觉检查，音频应确认可解码及预期时长。dry-run 成功不能代替这些断言。

## 6. 常用专用参数

所有命令的完整参数以各自 `--help` 为准。通用参数为 `--workspace`、`--registry`、`--output`、`--request-json`、`--request-file`、`--dry-run`、`--json`。

- 图像：`--size`、`--steps`、`--guidance`、`--seed`、`--n`、`--lora`；生成支持 `--controlnet` / `--control-image`，编辑支持 `--mask-image` / `--reference-image`。
- 音频：`--duration`、`--lyrics-file`、`--vocal-language`、`--audio-format`；编辑支持 `--task`、`--region-start-sec`、`--region-end-sec`、`--track` 等。
- 视频：`--size`、`--num-frames`、`--fps`、`--steps`、`--guidance`、`--seed`；参考媒体通过 REST-shaped JSON 的 `media_references` 传入。

`--lora` 可重复，值为文件路径、用户 LoRA ID 或注册表卡片，可追加 `:weight`（0–2，默认 1.0）。若请求体已经有 `adapters`，只有显式提供至少一个 `--lora` 时才覆盖它。
