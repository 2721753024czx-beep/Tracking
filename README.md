# Tracking

源码仓库：[2721753024czx-beep/Tracking](https://github.com/2721753024czx-beep/Tracking)。

一个在本机运行的多摄像头录像检索与人工核对原型。用照片或监控画面框选人物，在已处理的录像中查找候选片段，再查看原帧、采样轨迹和时间信息，保存人工判断并导出证据。

当前侧重 macOS／Apple Silicon 的 CPU 实践流程。项目仍处于实验阶段，尚无完整独立身份真值支持的总体准确率或稳定部署结论。

## 版本与回滚

改进前的源码已保存在 [v3.0.0-baseline](https://github.com/2721753024czx-beep/Tracking/tree/v3.0.0-baseline)，对应提交 `14d61c01178dae9a09024cdcf7b914c268e986ae`。要在独立目录查看或运行旧代码，在项目根目录执行：

```sh
git fetch origin tag v3.0.0-baseline
git worktree add --detach ../Tracking-baseline v3.0.0-baseline
```

这个标签保留源码。使用旧版运行实验时，先按下文准备依赖与模型，并为旧版指定独立的数据目录。录像、模型与工作区数据的恢复需要各自的本地备份。

## 能做什么

| 功能 | 当前行为 |
|---|---|
| 素材接入 | 导入本地录像，或将 RTSP／HTTP 流录成本地文件；支持双路实时预览与录制 |
| 商场录像时间登记 | 用清单按文件指纹预检和批量登记历史录像，区分已核验的首帧时间与时间未知 |
| 人物检索 | 照片与监控起点两个入口，可限定机位、方向及参考图；返回相似片段供核对 |
| 本路跟踪证据 | 默认约 3 fps 采样，YOLOv8n 检测人物，ByteTrack 根据运动与框关联本路轨迹 |
| 外观检索 | OSNet x0.25 提取归一化外观向量，以余弦相似度排序；OSNet 不参与当前 ByteTrack 的本路关联代价 |
| 目标回放 | 按已保存采样点叠框、慢放、点选人物、显示未检出与重新检出；支持短历史轨迹 |
| 人工核对与导出 | 保存确认／排除／待核对，纠正片段，导出报告、冻结评估输入和可迁移证据包 |

回放展示已有检测结果，播放时不会重新运行跟踪模型。约 3 fps 的采样回放不代表原视频每一帧都完成识别，也不是选定目标后逐帧推理的单目标跟踪器（SOT）。不同片段或镜头不会因本路 ID 相同就自动合并身份。

相似度分数不是身份概率。代表帧裁切、遮挡、相似衣着、检测遗漏和轨迹断段都会影响结果；业务人工判断也不能直接替代独立效果真值。没有共同时间依据时，跨镜头先后关系保持未知。

## 安装与启动

推荐先使用 Python 3.12 和 CPU，接近当前 macOS 开发环境。需要 `ffmpeg`／`ffprobe`；使用 Homebrew 的 Mac 可安装：

```sh
brew install python@3.12 ffmpeg
```

工具来源见 [Python 3.12](https://formulae.brew.sh/formula/python@3.12)和 [FFmpeg](https://formulae.brew.sh/formula/ffmpeg)。获取源码并安装：

```sh
git clone https://github.com/2721753024czx-beep/Tracking.git
cd Tracking
cd 3.0/app
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python tools/prepare_models.py
.venv/bin/python tools/prepare_models.py --check
```

模型准备工具从上游下载 YOLOv8n 与 OSNet x0.25 MSMT17 `combineall` 权重到本地 `models/`，并检查固定版本的 SHA256。`--check` 仅做本地校验；首次下载需要网络。模型不随 Git 仓库提交；OSNet 来源与数据条件见 [DATASETS.md](3.0/文档/开源/DATASETS.md)。

保持当前目录，启动独立工作区：

```sh
.venv/bin/python -m tracking3.server \
  --data data --port 8765 \
  --weights models/yolov8n.pt \
  --reid-osnet models/osnet_x0_25_msmt17.pth \
  --reid-device cpu --device cpu
```

浏览器打开 <http://127.0.0.1:8765/>。导入自己有权使用的录像、处理素材，再通过照片或监控画面创建查询。双路预览与录制入口为 <http://127.0.0.1:8765/live.html>，设备账号密码仅在本机页面输入。默认只监听本机回环地址；此处未配置远程访问或托管。

双路页面中的局域网地址和主／子码流路径是示例；请展开各机位的“取流地址”，填写实际设备支持的 RTSP 地址。浏览器显示的是后端转换的预览，录制文件保存在所选工作区的 `captures/`。

保留启动终端；退出时按 `Control+C`。关闭网页不会停止服务，单独打开网址也不会启动服务。再次使用相同 `--data` 会继续原工作区；公开仓库不含开发者的既有任务或录像。

## 商场历史录像的时间对齐

把监控平台导出的片段放到当前工作区的 `uploads/`，用 `/api/nvr-import` 预检后登记。已核验的片段可以带实际首帧时刻、校正量和误差参与跨镜头时序判断。时间未知的片段仍可参与人物检索。清单示例、现场校时及交叉验证步骤见[商场录像时间对齐与验收](3.0/文档/开源/商场录像时间对齐与验收.md)。

## 固定时间网格采样实验

在独立工作区登记待处理录像后，可向 `POST /api/index` 提交以下 JSON。

```json
{"media_id":"<新工作区中的素材 ID>","sample_fps":6,"sampling_policy":"fixed-grid-v1"}
```

模式按录像的时间戳，在固定间隔的采样时刻选择到达该时刻的第一张真实帧。源录像有时间缺口时，一个源帧最多采样一次。新素材使用现有默认设置，除非明确选择实验模式。素材已有采样时，恢复处理会沿用保存的采样率和策略，网页的恢复按钮也使用该配置。换策略时用独立工作区重新索引，同一个文件的已保存采样可用于对照。

## 多帧外观排序实验

从 `3.0/app/` 读取已索引的工作区和已有 OSNet 查询，比较单张代表图与多帧外观在同一批候选上的排名：

```sh
.venv/bin/python tools/compare_track_appearance.py \
  --data data --task '<已有任务 ID>' --output /tmp/tracking-appearance-comparison.json
```

使用索引时对应的 OSNet 权重，必要时通过 `--osnet` 指定。工具从已记录的采样点选取最多五张人物图，优先选择不碰到画面边缘且覆盖片段不同时间的图，再对外观向量取均值并归一化。JSON 包含两种排名、分数、参与计算的采样时间和沿用原分数的情况。请指定新输出文件。实验以只读方式打开工作区，网页继续使用原有排序。

加上 `--compare-gallery` 可得到第三种排名。它复用同一批采样和向量，分别计算每帧和查询的余弦相似度，取最高两个分数的均值。少于两帧的候选沿用基线分数。报告增加 `gallery_rank`、`gallery_score` 和 `gallery_policy`。这项对照可用来检查不同外观视角带来的收益和误候选变化。

## 开发验证

从 `3.0/app/` 执行 Python 测试；浏览器逻辑测试另需 Node.js：

```sh
.venv/bin/python -m unittest discover -s tests -v
node --test tests/test_candidate_browser.cjs
```

部分测试会创建临时本地 HTTP 服务，需要允许本机监听。测试通过用于核对实现行为，不等于真实人物检索准确率通过。合成流程示例见 [DATASETS.md](3.0/文档/开源/DATASETS.md)。

GitHub Actions 运行公开文件审计、Python 语法与编译检查（涵盖 `3.0`、`3.1` 与 `4.0/app/tracking_core/`）、同步工具与模型准备工具离线测试、`3.1` 核心搜索单测与前端语法检查、`tracking_core` 纯 NumPy 单测，以及浏览器逻辑测试。完整应用测试在安装上述依赖后本地执行；CI 不下载模型或运行真实人物录像。

## 源码导航

| 位置 | 内容 |
|---|---|
| [tracking3](3.0/app/tracking3/) | 3.0 本地服务、索引、检索、时间信息、人工判断与证据导出 |
| [static](3.0/app/static/) | 3.0 浏览器工作台、双路预览及目标回放界面 |
| [tools](3.0/app/tools/) | 素材处理、合成示例、校时、评估与导出 CLI |
| [tests](3.0/app/tests/) | 3.0 Python 与浏览器逻辑测试 |
| [3.1](3.1/) | Stitch V3 四屏六路由查找工作台、纯算法索引-查询解耦（`index_store.py`）、OSNet CPU ORT 适配器、安全并发加固与反馈重排 |
| [tracking_core](4.0/app/tracking_core/) | 零重依赖纯 NumPy 共享算法核（几何、外观门控跟踪、`k3-max` 表征、C1 低分补回、P3.3 无状态反馈重排、软时空模块） |
| [更新记录](CHANGELOG.md) | 公开版本的功能与边界变化 |
| [GitHub 同步约定](3.0/文档/开源/GITHUB_SYNC.md) | 公开范围和每次更新后的同步流程 |
| [数据集与模型分发](3.0/文档/开源/DATASETS.md) | 数据许可、合成示例、大文件与模型准备原则 |
| [首次发布验证](3.0/文档/开源/VALIDATION.md) | 实际检查结果、公开副本与验证边界 |
| [检测、跟踪与ReID的连接](3.0/文档/开源/检测跟踪与ReID如何连接.md) | 从人体框到本路轨迹、人物裁图及跨镜头候选排序 |

本仓库不是完整实验磁盘备份。自采视频、人物截图、运行数据库、会话记忆、模型二进制和历史实验目录均不随源码发布。

## 许可证

项目代码采用 **AGPL-3.0-or-later**，见 [LICENSE](LICENSE)。随附的 OSNet 架构代码保留作者的 [MIT 许可声明](3.0/app/tracking3/vendor/OSNET-LICENSE.txt)，上游为 [deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid)。模型权重与数据集各自的许可和使用条件需单独遵循。

## Tracking 3.1 查找工作台

3.1 提供独立的深色指挥台风格录像查找工作台、双层摄像头拓扑管理、边缘/遮挡触发邻路检索与人工分支审核。安装 3.0 的 Python 环境与权重后，从仓库根目录运行 `sh 3.1/run.sh --detector /path/to/yolov8n.pt`，打开 http://127.0.0.1:8731。[使用方法、API 契约与能力边界](3.1/README.md)

- **前端 V3 重构、减半瘦身与 Stitch V3 四屏验收**：
  - 保持「查找工作台」「摄像头管理」双入口，提供整段并集时长默认查询窗（基于录像实测时长 `media_duration_s`，支持整段/自定义切换）、单人参考图裁图弹层（上传照片或录像抽帧框选，横宽比 `>= 1.25` 的 4:3/宽图双视图默认框选左半区并提示）、两级时间轴（总览进度带 + 服务端 `nodes` 分组，区分触边、遮挡推断菱形与无候选断轴区间）、分段核对抽屉与 12 路双层有向拓扑编辑器。
  - 前端三件套（`3.1/static/{index.html,style.css,app.js}`）由 **7,712 行**瘦身至 **3,534 行（-54.18%）**，`app.js` 实现 **0 `innerHTML`** 安全 DOM 渲染；通过 `1440×960` 真实浏览器四屏验收，0 P0 / 0 P1、0 控制台/页面错误。
  - Stitch V3 四屏审阅稿（`v31-01-search-workbench-v3`、`v31-02-ref-crop-modal-v3`、`v31-03-clip-inspect-v3`、`v31-04-mall-topology-v3`）导出 HTML/PNG 保留于本地 `3.1/prototype/`，不随公开仓库提交。
- **纯算法索引-查询解耦、流式防 OOM 与核心算法升级（`index_store.py` + `tracking_core` + OSNet CPU ORT）**：
  - 共享算法核 [4.0/app/tracking_core/](4.0/app/tracking_core/) 仅依赖 Python 标准库与 NumPy，作为 `3.1` 与本地 `4.0` 的单一算法真源；配套单测 [4.0/app/tests/test_tracking_core.py](4.0/app/tests/test_tracking_core.py) 本地全量 17/17 通过，公开克隆下自动运行 10 项纯核测试（7 项私有对照用例自动跳过）。
  - 新增 [3.1/index_store.py](3.1/index_store.py)，实现硬件无关的 Pass 1–5 建库与 Pass 6 查询解耦：逐帧解码、YOLOv8n 检测、ByteTrack 跟踪、OSNet ORT 特征提取与 `k3-max` 原型构建一次固化为查询无关的 `IndexRun`，按真实文件指纹与管线版本缓存至内存 LRU 及工作区 `.index_cache/`（原子落盘、manifest 校验与 singleflight 防并发重算，自动跳过 `ephemeral_rtsp` 临时流）；热查询阶段仅执行内存矩阵匹配、低分补回与片段聚合。实测商场 12 路算法层热查降至 **8.1–8.3 ms（>1,050x 提速）**，浏览器端到端查询由冷扫 **10.32 s** 降至热查 **102.8 ms（100.43x 提速）**；纯 CPU 首次冷扫仍受限于全片解码与模型推理耗时，完整百倍提速需录像入库后预建索引或命中既有缓存。
  - 特征提取与采样池全面改为流式批处理与有界样本池（防 OOM），9,600 框压测 `tracemalloc` 峰值内存 **29.35 MB**。
  - `3.1` 保持原有 6 个 HTTP API 路由与 Stitch V3 四屏交互不变，接入 `OSNetORTAdapter`（复用 `3.0/app/tracking3/vendor/osnet.py`，`batch=32`，stretch 双线性 RGB；CPU ONNX Runtime 优先，按架构与权重 SHA 原子缓存 `.onnx` 且不修改原 `.pth`，缺 `onnxruntime` 或导出失败自动回退 PyTorch CPU，绝不静默降级 HSV）；`Vision` 提供可选 `motion_gating` 开关（默认关闭）。
  - 真实扫描以约 4 fps 抽帧执行 `YOLOv8n` 检测与 `tracking_core` 管线：`AppearanceTracker`（高/低置信门限 `0.25/0.15`，二阶段 `IoU >= 0.25`、`cos >= 0.58`）→ `k3-max` 质量加权原型 → `C1` 低分补回 → 补回后统一按时间升序计算起止区间、离散框、触边状态机与最多 4 张高分 BGR 采样图；同机位同帧并存的多人分配独立 `person_slot` 并入 `merge_clips` 与 `infer_occluded_exits`，既隔离相似衣着并行候选、防止并存路人吞掉边缘遮挡触发，又保留单人断段重现的自动合并与伪遮挡撤销。
  - `GET /api/job/<id>` 完整视图新增可选 `?rerank=feedback`（非法值返回 `400 INVALID_INPUT`），按请求浅拷贝片段防并发污染，保持 `clips`/`nodes`/`last` 时间序不变，附加 `rerank_mode`、`feedback_active`、`pending_order`、`appearance_score`、`feedback_delta`，构建正反馈时自动剔除起点 `seed`（`entry_mode="photo"` 除外），无状态可 100% 撤销回退；前端仅在右栏 `queuePanel` 状态筛选下方增加 1 行默认关闭的「反馈重排」开关（切任务复位、联动 `expected_revision`/409 刷新，关闭或撤回后精确还原默认序）。
- **后端解耦 `3.0` 与全量安全/并发加固（`3.1/server.py`）**：
  - `server.py` 彻底解耦 `3.0` 运行时模块依赖，内建静态资源与 HTTP Range 分段视频播放响应，并对损坏配置执行隔离备份（`*.corrupt-*.bak`）。
  - 落地全量安全与并发防护（A-02..A-18）：本地 Host 与跨站请求拦截、图片解压炸弹防护（0.019 ms 快速拒绝超大像素图）、RTSP 地址白名单（仅放行本机回环与 RFC1918 私网无凭据地址、拦截公网与带凭据地址）、后台任务超时/取消与孤儿临时文件清理。
  - `GET/POST /api/cameras` 引入 `ETag` 与 `If-Match` 并发冲突保护（失配返回 `409 CAMERAS_CONFLICT`），按需返回派生字段 `media_duration_s` 与 `source_kind`，并拒绝单机位同时配置本地 MP4 与 RTSP 流；`POST /api/upload` 校验真实可解码 MP4 并返回实测时长。
  - `POST /api/search` 支持可选 `entry_mode`（`photo`/`camera`/`video_crop`）与 `replace_active`（取消并替换活跃任务）；`GET /api/job/<id>` 支持 `?view=summary` 轻量轮询，提供精确 `coverage`（`queued`/`scanning`/`scanned`/`outside_window`/`missing`/`failed`）与 `progress`（`active_camera_id`/`scanned_count`/`queued_count`）及 `last_ids` / `last_confirmed_ids` / `last_pending_ids`；`POST /api/review` 强制校验整数 `expected_revision`（缺失返回 `428 REVISION_REQUIRED`，陈旧返回 `409 REVISION_CONFLICT`）。
  - 3.1 单元测试覆盖纯算法索引缓存/失效/并发、流式防 OOM、核心算法与 `person_slot` 隔离、P3.3 反馈重排、服务安全与契约回归，共 **45 项（45/45 全部通过）**（`PYTHONPATH=3.1:3.0/app 3.0/app/.venv/bin/python -m unittest discover -s 3.1/tests -v`）。
  - **边界**：复杂贴身遮挡或相似衣着并行候选仍需人工核对与排除；纯 CPU 冷扫耗时仍受首次解码与推理限制，热查提速依赖入库预建索引或命中缓存；3.1 任务状态、搜索结果与审核当前保留在服务内存中，服务重启后不持久化。

[3.1 生成式监控场景](数据集生成研究/README.md)提供五套 3 路基础验收场景（已完成端到端生成与 3.1 对照），以及一套[两层商场 12 路儿童走失场景](数据集生成研究/商场走失/审阅总览.md)（36 m × 28 m 两层建筑与 12 路侧拍规划、Blender 建模与 3D→2D 射线投影/全高零碰撞核验脚本、精确小数 GT、提示词及独立工作区打包工具 [`pack_mall.py`](数据集生成研究/商场走失/pack_mall.py)）：

```sh
python3 数据集生成研究/商场走失/pack_mall.py --cameras M02/03/04/05/08 --videos-dir 数据集生成研究/商场走失/local/videos --data <独立3.1目录>
```

- **当前验证边界**：商场场景 12 路离线 Blender 本地验证、5 场生成式监控对照与融合后 V3 真机 Chromium 端到端验收已完成（全部 `.blend` 工程、俯视总图、渲染图、写实首帧、参考图与录像均**保留于本地 `local/`，未上传视频与图片**）：
  - **商场 12 路监控裁图跨镜（`M01`/`M02` 起点 × `M02`/`M03` 裁图 × `0.55`/`0.65` 双阈值，8 组）**：12 路无桥接拓扑 **100% 贯通**（含跨楼层、`M08` 石柱遮挡接力、76.5s 盲区接力、空场 `M06`/`M11` 零误报、`M05` 干扰路始终居末位，排除干扰后收敛至 `M12` 终点）；接入 OSNet CPU ORT 与 `tracking_core` 后较融合前检索耗时降低 **12.6%–15.5%**（`M01 0.65`：`10.386s → 8.779s`；`M02 0.55`：`9.153s → 7.855s`；`M02 0.65`：`9.024s → 7.885s`），OSNet ORT 与 PyTorch 余弦 `>= 0.9999`。
  - **5 场生成式监控对照**：监控裁图口径 `0.65` 阈值下 `chain`/`fork`/`terminal`/`lookalike`/`gap` 五场 5/5 贯通且空场与干扰零误报。
  - **真机 Chromium 浏览器验收（`1440×960`）**：在隔离端口验证双入口切换、单人裁图弹层、整段查询窗、两级时间轴与遮挡推断、同页精查、带 `expected_revision` / 409 的人工审核、反馈重排开关（默认关闭、起点 seed 剔除、跨镜确认重排、关闭/撤回精确还原与重载复位）、`ETag`/`If-Match` 拓扑保存以及冷扫 `10.32 s →` 热查 `102.8 ms`（100.43x）实测，0 P0 / 0 P1、0 控制台/页面错误。
  - **独立 2D 写实参考图跨域边界**：独立 2D 写实参考图对 3D Blender 角色存在约 `0.18–0.28` 跨域分差（`0.55` 单人裁图贯通至 `M09` / 原图至 `M10`，`0.65` 从 `M02` 贯通至 `M04`）。
  - **未覆盖边界**：当前尚未完成原生 Windows / Linux 物理机实测、真实双摄 150 秒校时实拍、真实复杂商场实景泛化与 32 路规模性能验证；3.1 搜索任务与审核状态暂存内存、未做重启持久化。
- **分阶段导入约束**：`pack_mall.py` 读取规划并经 `ffmpeg` 全片解码与 `ffprobe` 实测时长校验后，向独立 3.1 `--data` 目录写出扁平 UUID 邻接 `cameras.json`（北京时间 `UTC+08:00`）与 `<media.hex>.mp4`，支持 12 路全量及 `--cameras`、`--merge` 分阶段导入并拒绝覆盖旧数据。子集默认仅保留已导入机位间的直接规划邻接：五路验证（`M02/03/04/05/08`）默认不能从 `M04` 跨过缺失的 `M07` 触发 `M08`，`M08` 需独立起查验证遮挡，禁止用跳点桥接代替跨层或全链路实测。

3.1 完整交互规格与原型基线文档位于 `3.1/prototype/`：[能力清单](3.1/prototype/能力清单.md)、[数据集盘点](3.1/prototype/数据集盘点.md)、[交互规格](3.1/prototype/交互规格.md)（导出 HTML/PNG 预览文件保留本地，不随仓库公开）。
