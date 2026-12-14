# 生成式监控验收场景

| 场景 | 核对点 |
| --- | --- |
| `chain` 小区大厅、连廊与出口 | A→B→C，最后出现 C，共同时轴 14 秒 |
| `fork` 商场中庭与扶梯交汇区 | A 触边排查 B、C，两路在 6–10 秒看到同一人，最后出现 C，11 秒 |
| `terminal` 工业园门厅与车棚口 | A→B，B 左侧触边无出向邻居，最后出现 B，10 秒。C 不进入排查 |
| `lookalike` 写字楼前台与楼梯口 | A 同时排查 B、C，C 只有相似衣着的干扰者。人工排除后最后出现 B，9 秒 |
| `gap` 学校教工区 | A 出画后 117 秒 B 才出现，随后到 C，最后出现 C，130 秒。查找结束时间覆盖 132 秒 |

每路时长规划为 8 秒。分支使用同一交汇区的重叠视野。长间隔由机位录像起始时间表达。运行下列命令生成含机位名称、邻接、人物、方向、共同时间和期望结果的 JSON。时间是计划值，真实可见区间以成片独立标注为准。

```sh
python3 3.1/dataset/workflow.py chain plan
```

## 三层文档

1. 先读场景设计，确定布局、机位、邻接和剧情。每份设计的时间表由 `scenes.py` 直接读取，作为计划 GT 与打包配置的来源。
2. 按手工提示词逐项在网页生成、下载和验片。修改设计后，使用 `python3 数据集生成研究/workflow.py <场景> prompts` 重生成对应提示词文档。
3. 需要桌面 Codex 时，再运行 `chrome` 命令。它读取第 2 层文档，替换为本机绝对路径，并加上操作边界与清单要求。

| 场景 | 设计 | 手工提示词 |
| --- | --- | --- |
| 单链路 | [chain](场景/chain.md) | [chain](提示词/chain.md) |
| 重叠分支 | [fork](场景/fork.md) | [fork](提示词/fork.md) |
| 触边终点 | [terminal](场景/terminal.md) | [terminal](提示词/terminal.md) |
| 相似衣着 | [lookalike](场景/lookalike.md) | [lookalike](提示词/lookalike.md) |
| 长间隔 | [gap](场景/gap.md) | [gap](提示词/gap.md) |

## 桌面 Codex 生成和续跑

在仓库根目录运行：

```sh
python3 数据集生成研究/workflow.py chain chrome
```

将生成的 `local/Chrome-chain.md` 全文粘贴到 Codex 桌面应用的新会话。说明包含七步完整提示词、附件、下载路径和中止条件。Chrome 网页素材保存到 `local/downloads/chain/`。桌面会话交回素材清单后，按实际路径和生成时间登记。第一条示例登记参考图，后两条登记 A 路，B、C 路替换机位、路径与时间各执行一次。

```sh
research="$PWD/数据集生成研究"
downloads="$research/local/downloads/chain"
python3 "$research/workflow.py" chain collect a reference "$downloads/reference.png" --service ChatGPT --generated-at 2026-01-01T08:00:00+08:00
python3 "$research/workflow.py" chain collect a frame "$downloads/a-frame.png" --service ChatGPT --generated-at 2026-01-01T08:01:00+08:00
python3 "$research/workflow.py" chain collect a video "$downloads/a-video.mp4" --service Gemini --generated-at 2026-01-01T08:03:00+08:00
python3 "$research/workflow.py" chain plan
python3 "$research/workflow.py" chain pack
sh 3.1/run.sh --data "$research/local/runs/chain/tracking"
```

`plan` 的 `pending` 用于续跑。`pack` 解码三段录像后，写入可供 3.1 直接加载的 `cameras.json` 与录像。工作区、下载原件、提示词登记、GT 与本机路径版执行说明都在研究目录的 `local/`。

## 查找与 GT 对照

1. 对照 `local/runs/chain/gt-planned.json` 逐路检查成片。将实际人物出入画、触边方向、遮挡和画质偏差登记到同路径的 `gt-observed.json`，沿用事件字段并注明依据。需要时间水印时，在派生副本按录像开始时间加播放时间渲染。
2. 打开 http://127.0.0.1:8731，在 A 路框选实际人物，从录像开始查询至共同时间 16 秒（起点为 2026-01-01 00:00:00 UTC，北京时间为 08:00:00）。
3. 核对排查队列是否依次触发 A→B→C，是否出现意外重叠分支，C 是否为最后出现。计划触边分别在共同时间约 5、9、14 秒。记录实际触发时刻及邻居、未命中的机位、最后一次检出与实际可见末帧的差值。分别报告成片相对计划的偏差和搜索相对成片的偏差。

## 验证记录

3.0 的 S01 制作记录在本地 `3.0/数据/合成双摄/AI图片与视频制作/`，保留 Gemini 首帧组和 Codex 首帧组。旧片可见灯光变化、凭空生成门框和后段人物残留，且独立视频的片内秒数缺少共同时钟。本方案用独立机位起始时间、共享人物参考、固定空场底图与成片复核控制这些变量。

已用历史生成视频验证三路解码、配置打包及 3.1 加载。新素材由桌面 Codex 的 @Chrome 会话生成。单场耗时、账号每日额度、人物一致性、监控真实感、失败率和 3.1 检索对照均待实测。五场首轮需要 6 张人物参考、15 张首帧和 15 段视频。扩展用时按实测单项耗时乘以这些数量，再加入下载、验片、标注和重试时间。配额以恢复连接后该账号页面所示为准。

文档自查覆盖五场各三路的机位名称、录像起始、邻接、人物、出入时刻和方向，并核对分支重叠、干扰者身份、末次出现和 117 秒空档。五份手工提示词已逐份与命令输出比较，桌面 chain 说明的提示词与手工版逐行一致。场景、提示词仅用虚构设定和相对路径，允许公开；带本机路径的说明及素材保留在 `local/`。
