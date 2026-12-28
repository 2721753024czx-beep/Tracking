# 生成式监控验收场景

| 场景 | 核对点 |
| --- | --- |
| `chain` 小区大厅、连廊与出口 | A→B→C，最后出现 C，共同时轴 14 秒 |
| `fork` 商场中庭与扶梯交汇区 | A 触边排查 B、C，两路在 6–10 秒看到同一人，最后出现 C，11 秒 |
| `terminal` 工业园门厅与车棚口 | A→B，B 左侧触边无出向邻居，最后出现 B，10 秒。C 不进入排查 |
| `lookalike` 写字楼前台与楼梯口 | A 同时排查 B、C，C 只有相似衣着的干扰者。人工排除后最后出现 B，9 秒 |
| `gap` 学校教工区 | A 出画后 117 秒 B 才出现，随后到 C，最后出现 C，130 秒。查找结束时间覆盖 134 秒 |

每路录像时长口径为约 10 秒（Gemini Omni 实产约 10.03 秒；`pack` 按 `ffprobe` 实测时长写入 `cameras.json`）。分支使用同一交汇区的重叠视野。长间隔由机位录像起始时间表达。运行下列命令生成含机位名称、邻接、人物、方向、共同时间和期望结果的 JSON。时间是计划值，真实可见区间以成片独立标注为准。

```sh
python3 3.1/dataset/workflow.py chain plan
```

## 三层文档

1. 先读场景设计，确定布局、机位、邻接和剧情。每份设计的时间表由 `scenes.py` 直接读取，作为计划 GT 与打包配置的来源。
2. 按手工提示词逐项在网页生成、下载和验片。修改设计后，使用 `python3 数据集生成研究/workflow.py <场景> prompts` 重生成对应提示词文档。
3. 使用 ego 浏览器自动化时，运行 `ego` 命令生成带本机绝对路径与操作边界的 `local/Ego-<场景>.md`（保留 `chrome` 命令作兼容）。

| 场景 | 设计 | 手工提示词 |
| --- | --- | --- |
| 单链路 | [chain](场景/chain.md) | [chain](提示词/chain.md) |
| 重叠分支 | [fork](场景/fork.md) | [fork](提示词/fork.md) |
| 触边终点 | [terminal](场景/terminal.md) | [terminal](提示词/terminal.md) |
| 相似衣着 | [lookalike](场景/lookalike.md) | [lookalike](提示词/lookalike.md) |
| 长间隔 | [gap](场景/gap.md) | [gap](提示词/gap.md) |

## 复杂场景：两层商场人员走失（12 路）

- 审阅总览：[商场走失/审阅总览.md](商场走失/审阅总览.md)
- 完整场景设计：[商场走失/场景设计.md](商场走失/场景设计.md)（2 层商场平面、12 路摄像头参数与跨楼层邻接、走失剧情、期望 GT）
- 机器可读配置与建模脚本：[scenes.py](商场走失/scenes.py)、[build_mall_blender.py](商场走失/build_mall_blender.py)、[draw_floorplan.py](商场走失/draw_floorplan.py)
- 画面说明与视频提示词：[画面说明.md](商场走失/画面说明.md)、[视频提示词.md](商场走失/视频提示词.md)（Blender 工程、俯视总图、12 路渲染图与写实首帧均保留本地 `商场走失/local/`，待审阅确认后再生成视频）

## ego 浏览器自动生成与续跑

在仓库根目录生成执行说明：

```sh
python3 数据集生成研究/workflow.py chain ego
```

执行流程（仅通过 `ego-browser nodejs` 操作已登录网页，不使用桌面截图控制）：

1. **确认 Profile 与登录态**：调用 `await profiles()` 列出可用配置，分别在已登录 ChatGPT 与 Gemini 的 Profile 中用 `createTaskSpace(name, { profileId })` 建立任务空间。
2. **ChatGPT 生图（参考图与空场首帧）**：每张图先点「新聊天」，再点「添加文件等内容 → 创建图像」并提交对应提示词；等待停止按钮消失且当前会话可见图像（`main img` 且 `getBoundingClientRect().width > 50`）加载完成后，用 `page.fetch(img.src, { saveAs })` 直接保存原图，并目视检查是否满足人物一致性或空场构图要求。
3. **Gemini 生成视频**：每段视频先点「New chat」，在「Upload & tools」选择「Create video」（默认 16:9 Landscape），通过「Upload files」一次上传该路首帧与人物参考图，等待上传进度条消失后提交提示词；等待 `<video>` 出现且停止按钮消失后，读取 `video.src`，在临时标签页使用 `waitForEvent("download")` 配合 `goto(videoSrc)` 保存 MP4 并关闭临时标签页。
4. **抽帧验片与重试**：用 `ffmpeg` 按 0.5–1 秒步长导出接触表目视核对背景锁定、人物一致性和入出画触边。不合格时保留原件，新建聊天并附提示词文档中的重试补充句重新生成（单项最多重试 2 次）。
5. **权限与安全边界**：遇到登录、验证码、浏览器原生权限弹窗（如通知权限）、付费、升级或额度提示立即停手交由用户处理，不通过 CDP 修改浏览器权限；全部完成后执行 `task.finish({ keep: [] })`。

素材下载到 `local/downloads/chain/` 后（视频按 `<cam_id>_<机位名>_<角色>.mp4` 命名，如 `a_A区-大厅A01_目标.mp4`、`b_北区-车棚口P02_目标终点.mp4`、`c_南区-通道P03_空场无人.mp4`），按实际路径、服务与生成时间登记并打包：

```sh
research="$PWD/数据集生成研究"
downloads="$research/local/downloads/chain"
python3 "$research/workflow.py" chain collect a reference "$downloads/reference.png" --service ChatGPT --generated-at 2026-01-01T08:00:00+08:00
python3 "$research/workflow.py" chain collect a frame "$downloads/a-frame.png" --service ChatGPT --generated-at 2026-01-01T08:01:00+08:00
python3 "$research/workflow.py" chain collect a video "$downloads/a_A区-大厅A01_目标.mp4" --service Gemini --generated-at 2026-01-01T08:03:00+08:00
python3 "$research/workflow.py" chain plan
python3 "$research/workflow.py" chain pack
sh 3.1/run.sh --data "$research/local/runs/chain/tracking"
```

`plan` 的 `pending` 用于续跑。`pack` 解码三段录像后，写入可供 3.1 直接加载的 `cameras.json` 与录像。工作区、下载原件、提示词登记、GT 与本机路径版执行说明都在研究目录的 `local/`。

## 查找与 GT 对照

1. 对照 `local/runs/chain/gt-planned.json` 逐路检查成片。将实际人物出入画、触边方向、遮挡和画质偏差登记到同路径的 `gt-observed.json`，沿用事件字段并注明依据。需要时间水印时，在派生副本按录像开始时间加播放时间渲染。
2. 打开 http://127.0.0.1:8731，在 A 路框选实际人物，从录像开始查询至共同时间 16 秒（若 Gemini 实产 10 秒视频导致 C 路实际出画延后，可扩至 18 秒复核；起点为 2026-01-01 00:00:00 UTC，北京时间为 08:00:00）。
3. 核对排查队列是否依次触发 A→B→C，是否出现意外重叠分支，C 是否为最后出现。计划触边分别在共同时间约 5、9、14 秒。记录实际触发时刻及邻居、未命中的机位、最后一次检出与实际可见末帧的差值。分别报告成片相对计划的偏差和搜索相对成片的偏差。

## 验证记录

3.0 的 S01 制作记录在本地 `3.0/数据/合成双摄/AI图片与视频制作/`，保留 Gemini 首帧组和 Codex 首帧组。旧片可见灯光变化、凭空生成门框和后段人物残留，且独立视频的片内秒数缺少共同时钟。本方案用独立机位起始时间、共享人物参考、固定空场底图与成片复核控制这些变量。

已完成全部 5 场（`chain`、`fork`、`terminal`、`lookalike`、`gap`）端到端实测（ego 浏览器自动生成 → `workflow.py` 登记与 `pack` → 独立观察 GT → 3.1 隔离实例检索对照，原片与截帧留本地 `local/`）：

- **Gemini Ultra vs Pro 质量对比（`chain` B 路同附件同提示词）**：两者均产出 1280×720@24fps、10.03 秒 H.264 视频；人物一致性、监控真实感与右缘越栏杆出画行为差别不大，但 Ultra 提供 10 秒/15 秒时长选择与更高的视频日额度（单日连续生成 11 段未触限；Pro 实测单日 6 段后「Create video」置灰禁用）。另 Ultra 在 `4 Carbon` 模式下偶发文本模型拒答，使用默认多模态档 `4 Neon` 稳定触发视频生成。
- **单步耗时与额度**：ChatGPT Plus 生成 5 场全部参考图与首帧（实生成 17 张含 `fork/c-frame` 镜像翻转重试 1 次，其余 4 场复用 `chain` 同提示词 `reference.png`），单张 22.8–117.3 秒（中位约 32 秒），用量面板由「5 小时 82% / 每周 45%」降至「5 小时 58% / 每周 41%」；Gemini 实产 15 段合格视频单段 75.4–261.2 秒（`4 Neon` 约 85–123 秒）。
- **5 场 3.1 对照汇总**（均取各场 A 路 3.5 秒人物裁图起查，阈值 0.55，单场热查 1.5–3.1 秒）：
  | 场景 | 检出与 ReID 分数 | 触发与分支核对 | 最后出现（3.1 / 观察 GT） | 主要偏差归因 |
  | --- | --- | --- | --- | --- |
  | `chain` | A 0.805、B 0.685、C 0.612 | A(5.75s)→B(8.75s)→C，无重叠分支 | C 16.00s（`[0,18]` 为 17.25s / 17.25s） | 生成时长 10s 致 C 出画晚于计划 14s |
  | `fork` | A 0.873、B 0.827、C 0.834 | A(5.00s)→`[B, C]` 并行重叠分支 | B 12.25s / B 12.25s | B 路成片步速较慢，实际最晚出画为 B（计划为 C） |
  | `terminal` | A 0.740；A 起查未触发 B（B 独立起查 0.809→无邻居） | C 未进入检索（符合） | A 4.75s / B 10.25s（B 起查 10.25s） | A 路右缘灌木遮挡致 ByteTrack 4.75s 断跟，未达 97% 触边阈值 |
  | `lookalike` | A 0.701、B 0.702、干扰 C 0.648 | A(4.50s)→`[B, C]`；排除 C 后收敛为 `[A]→[B]` | 排除前 C 11.00s，排除后 B 9.75s / B 9.75s | 符合预期：相似衣着干扰者进入排查，人工排除后最后出现回到 B |
  | `gap` | A 0.962、B 0.638、C 0.704 | A(5.50s)→116.5s 空档→B(126.25s)→C | C 130.75s / C 130.75s | 与观察 GT 末帧差 0.00s；B 末帧与 C 首帧同为 126.25s 被时间轴归入同组 |

文档自查覆盖五场各三路的机位名称、录像起始、邻接、人物、出入时刻和方向，并核对分支重叠、干扰者身份、末次出现和 117 秒空档。五份手工提示词已逐份与命令输出比较，场景、提示词仅用虚构设定和相对路径，允许公开；带本机路径的说明及素材保留在 `local/`。
