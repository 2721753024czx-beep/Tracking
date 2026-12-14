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

## Chrome 生成与续跑

在 Codex 的 Computer Use 会话使用 `cua.getState()` 找用户 Chrome。通过 `cua.getTab(tabId, {browser: "chrome"})` 操作已有标签，或用 `cua.createBrowserTab("chrome", "https://gemini.google.com/", {sessionName: "🎬 监控素材"})` 打开 Gemini。每次操作后读取当前页面，以可见控件为准。出现登录、验证、付费或额度提示时停止。此流程由 Codex 会话操作网页，Python 命令负责本地队列和打包。

1. 先生成一张虚构人物参考图并登记。随后按各机位的提示词生成空场首帧。生成视频时在 Gemini 附上该机位空场首帧和共用人物图。相似衣着场景为干扰者单独生成参考图。
2. 每项完成后用网页下载控件保存，并立即登记。示例中的生成时间应填写实际时间。重复运行 `plan` 查看 `pending`，按剩余项续跑。
3. 全片按连续时间抽查人物身份、出入方向、触边前仍可检出的帧、背景漂移及衣服和背包变化。需要监控时间水印时，另存带水印的派生副本，按机位录像起始时间加播放时间后期绘制，避免生成文字漂移。保留下载原件。
4. 成片与计划不一致时另记 `gt-observed.json`，沿用计划事件字段并标明人工复核依据。记录每轮失败原因和提交、完成时间。验收时据成片标注对照搜索输出，同时报告计划偏差。

```sh
python3 3.1/dataset/workflow.py chain collect a reference /path/to/reference.png --service ChatGPT --generated-at 2026-01-01T08:00:00+08:00
python3 3.1/dataset/workflow.py chain collect a frame /path/to/a.png --service ChatGPT --generated-at 2026-01-01T08:01:00+08:00
python3 3.1/dataset/workflow.py chain collect a video /path/to/a.mp4 --service Gemini --generated-at 2026-01-01T08:03:00+08:00
python3 3.1/dataset/workflow.py chain pack
sh 3.1/run.sh --data 3.1/workspace/generated/chain/tracking
```

`pack` 通过 FFmpeg 解码检查后写出 3.1 可直接加载的独立工作区。录像、提示词登记、计划和复核 GT 都在本地工作区。查询从 A 路开始，选择 A 路实际目标裁图，按工作台时间显示核对每次触边、排查队列、重叠分支和最后出现。

## 验证记录

3.0 的 S01 制作记录在本地 `3.0/数据/合成双摄/AI图片与视频制作/`，保留 Gemini 首帧组和 Codex 首帧组。旧片可见灯光变化、凭空生成门框和后段人物残留，且独立视频的片内秒数缺少共同时钟。本方案用独立机位起始时间、共享人物参考、固定空场底图与成片复核控制这些变量。

本次 Chrome 桥接清点和创建标签均返回 `native pipe closed before response`。网页生成次数为 0。单场耗时、账号每日额度、人物一致性、监控真实感、失败率和 3.1 检索对照均待实测。五场首轮需要 6 张人物参考、15 张首帧和 15 段视频。扩展用时按实测单项耗时乘以这些数量，再加入下载、验片、标注和重试时间。配额以恢复连接后该账号页面所示为准。
