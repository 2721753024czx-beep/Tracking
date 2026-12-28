# Tracking 3.1 跨摄像头查找工作台

在同一个页面创建查找任务、查看录像、核对目标采样和分支。摄像头及有向邻接在「摄像头管理」单独维护，保存后重启仍有效。工作台采用深色指挥台双入口布局（「查找工作台」「摄像头管理」），支持 12 路双层有向拓扑视图与整段并集查询窗口。

## 启动

先按 [3.0 环境说明](../3.0/app/README.md) 安装 Python 环境与权重，再从仓库根目录运行：

```sh
sh 3.1/run.sh --detector /path/to/yolov8n.pt
```

打开 http://127.0.0.1:8731。默认使用 3.0 的虚拟环境和 OSNet 权重。可通过环境变量 `TRACKING_PYTHON` 选择已有环境，通过 `--reid` 指定权重，通过 `--data` 指定独立运行目录。RTSP 采集需要 FFmpeg。

## 使用流程

1. **摄像头管理与双层拓扑**：在「摄像头管理」中维护各路机位名称、录像实际起始日期时间（精确到秒）、单份本地 H.264 MP4（或折叠区无凭据 RTSP 转发地址及采集秒数，两者互斥）与出向邻接。上方拓扑区支持按楼层分组展示有向边，右侧面板编辑当前选中机位并基于 `ETag` / `If-Match` 保存配置。
2. **创建查找与单人参考裁图**：选择起点摄像头后，通过单人参考图裁图弹层上传照片或在当前录像画面抽帧框选；当上传横宽比 `>= 1.25` 的 4:3/宽图双视图参考图时，默认框选左半区单人范围并给出轻提示（可自由调整或勾选整图）。查询时窗默认按已配置录像的实测时长并集设置（支持「整段」与「自定义」切换），日期时间按当前浏览器时区解释。
3. **两级时间轴与人工核对**：上带展示全时窗比例总览，下带按服务端 `nodes` 分组展示同机位片段、并发分支、遮挡推断（琥珀空心菱形）与无有效候选的断轴区间。点击片段进入带跟踪框与边缘提示的录像播放器，从排查队列核对相似度并执行「确认 / 排除 / 撤回」，审核请求携带 `expected_revision` 防并发覆盖，排除后自动重算最后出现时刻。

## HTTP API 契约（6 路由）

服务仅监听本机回环地址，所有错误返回结构化 JSON（含 `code`、`error` 等字段）：

| 路由 | 作用与核心契约字段 |
|---|---|
| `GET /api/cameras` | 返回当前机位配置，附加只读派生字段 `media_duration_s`、`source_kind`（`file` / `rtsp` / `none`），响应头带 `ETag` 与 `Cache-Control: no-store` |
| `POST /api/cameras` | 原子保存机位配置；支持 `If-Match` 乐观锁（失配返回 `409 CAMERAS_CONFLICT`），拒绝单机位同时配置本地 MP4 与 RTSP 流（`422 SOURCE_CONFLICT`） |
| `POST /api/upload` | 流式上传并校验真实可解码 MP4（非法或空壳文件返回 `422` 并自动清理临时文件），返回 `{media, media_duration_s}` |
| `POST /api/search` | 接收 `{camera, start, end, threshold, image}` 及可选 `entry_mode`（`photo` / `camera` / `video_crop`，控制反馈重排是否保留起点确认样本）、`replace_active`（布尔值，默认 `false`，为 `true` 时安全取消并替换活跃任务）启动后台查找任务，返回 `{id}`；已有任务运行且未设 `replace_active` 返回 `409 JOB_BUSY`，RTSP 实时源拒绝已结束历史时段 |
| `GET /api/job/<id>` | 返回任务完整状态：`id`、`status`、`revision`、`query`、`progress`（`active_camera_id`/`scanned_count`/`queued_count`）、`coverage`（逐机位 `state`/`from_s`/`to_s`）、`logs`、`clips`、`reviews`、`nodes`、`last`、`last_ids`、`last_confirmed_ids`、`last_pending_ids`、`rerank_mode`、`feedback_active`、`pending_order`；支持 `?view=summary` 轻量轮询与 `?rerank=feedback` 无状态反馈重排（非法值返回 `400 INVALID_INPUT`） |
| `POST /api/review` | 接收 `{job, clip, decision, expected_revision}` 保存 `confirmed`/`excluded`/`pending`；缺少整数 `expected_revision` 返回 `428 REVISION_REQUIRED`，版本陈旧返回 `409 REVISION_CONFLICT`，成功返回 `{ok, job, clip, decision, revision}` |

## V3 四屏原型索引

Stitch 项目（`projects/5946345698292506362`）中的 V3 四屏审阅稿本地导出路径如下（HTML/PNG 预览文件保留本地，不随公开仓库提交）：

| 序号 | 屏名 | 本地导出文件（仅本地留存） |
|---|---|---|
| 01 | 查找工作台 · 全程与分支 | `3.1/prototype/v31-01-search-workbench-v3.{html,png}` |
| 02 | 选择单人参考 · 创建查找 | `3.1/prototype/v31-02-ref-crop-modal-v3.{html,png}` |
| 03 | 片段核对 · 遮挡接力 | `3.1/prototype/v31-03-clip-inspect-v3.{html,png}` |
| 04 | 摄像头管理 · 双层拓扑 | `3.1/prototype/v31-04-mall-topology-v3.{html,png}` |

完整能力清单、数据集盘点与交互规格见 `3.1/prototype/` 下的 [能力清单](prototype/能力清单.md)、[数据集盘点](prototype/数据集盘点.md)、[交互规格](prototype/交互规格.md)。

## 索引缓存与核心模块（`index_store.py`）

- **Pass 1–5 / Pass 6 索引-查询解耦**：`3.1/index_store.py`（`MediaFingerprint`、`IndexRun`、`IndexStore`、`KeyedLocks`）将查询无关的视频抽帧解码、YOLOv8n 检测、ByteTrack 跟踪、OSNet ORT 特征提取与 `k3-max` 原型构建固化为 `IndexRun`，缓存于内存 LRU 及工作区 `.index_cache/`（按文件真实路径/大小/mtime/inode/首尾 SHA256 与管线版本校验，原子落盘并经 manifest 校验，损坏自动清理，并自动绕过 `ephemeral_rtsp/` 临时流）；查询阶段仅执行内存矩阵匹配、低分补回与片段聚合。
- **可选运动门控（`motion_gating`）**：`Vision(..., motion_gating=False)` 提供可选的静态背景帧运动门控开关，默认关闭以保持召回基线一致；开关状态纳入管线版本哈希，切换后自动隔离缓存。
- **流式防 OOM 与安全加固**：特征提取与采样池采用流式批处理与有界样本池（9,600 框压测 `tracemalloc` 峰值 29.35 MB）；`server.py` 已解耦 `3.0` 运行时模块依赖并内建 HTTP Range 响应，提供图片解压炸弹防护（0.019 ms 快速拦截）、本地 Host/跨站校验及 RTSP 回环/私网白名单（拦截公网与带凭据地址）。

## 能力边界

- 3.1 有独立本机服务与工作区，服务端已解耦 `3.0` 运行时依赖；外观编码器复用 `3.0/app/tracking3/vendor/osnet.py` 与 Torchreid OSNet x0.25 MSMT17 权重（CPU ONNX Runtime 优先，缺省自动回退 PyTorch CPU），以 YOLOv8 人体检测、ByteTrack 和 OSNet 余弦相似度执行查找。4.0 是平行的算法评估版本。
- 搜索约每秒采样四帧。目标从画面内部进入任一侧 3% 边缘带时，排队处理配置中的出向邻居；若目标在靠近边缘区域（12% 以内且未向内折返）或处于外侧 30% 区域朝边缘运动（预计 2.5 秒内出画）时跟踪中断，且之后在本路不再出现（排除录像或查询窗末尾仍可见与画面中央短暂遮挡），也视为离开视野并按末帧时刻触发出向邻居。按触发时刻起查邻路，采用最小堆调度并按已查区间跳过重复扫描，不会自动扩全场。同机位同录像中间隔不超过 2.5 秒的片段合并展示，并在重扫撤销伪遮挡时同步剪枝下游无效分支。不同机位严格时间重叠（`start < end`）的片段在时间轴上并行显示，首尾相接（一路结束时刻等于另一路开始时刻）按先后两个节点展示。最后出现取未排除片段的最晚检测时刻，身份由人工核对。
- 界面中的特征来自实际目标裁图，按采样时刻显示。分支显示基于实际搜索结果，工作台没有预置演示轨迹。搜索状态、结果与审核暂保留在服务内存中，服务重启后不持久化。
- RTSP 使用无凭据的转发地址。配置实时源后，轮到该路时才采集一段有限时长的录像。采集延迟会影响跨镜头时间对应，历史回溯宜用已校时录像。配置和运行数据默认写入本地 `workspace/`，人物验收证据留在本地 `evidence/`。

## 测试与验证

从仓库根目录运行 Python 编译检查、前端语法检查与 45 项 Python 单元测试（覆盖索引缓存/失效/并发、流式防 OOM、算法回归、`person_slot` 隔离、P3.3 反馈重排、服务安全与契约一致性）：

```sh
python3 -m compileall -q 3.1
node --check 3.1/static/app.js
PYTHONPATH=3.1:3.0/app 3.0/app/.venv/bin/python -m unittest discover -s 3.1/tests -v
```

### 已完成验证

- **自动化回归**：45/45 Python 单元测试全绿，`compileall` 与 `node --check` 通过；前端三件套由 7,712 行瘦身至 3,534 行（-54.18%，0 `innerHTML`）。
- **冷热查询与内存实测**：商场 12 路离线工作区实测中，算法层热查降至 8.1–8.3 ms（>1,050x），浏览器端到端由冷扫 10.32 s 降至热查 102.8 ms（100.43x）；流式特征与采样池在 9,600 框压测下 `tracemalloc` 峰值内存 29.35 MB；图片解压炸弹防护 0.019 ms 拦截。
- **商场 12 路离线合成与桌面端浏览器验收（`1440×960`）**：12 路无桥接拓扑监控裁图跨镜 100% 贯通（含跨楼层、`M08` 石柱遮挡接力与 76.5s 盲区接力），并在本地真实浏览器端到端验证双入口切换、单人裁图弹层、整段时窗查询、两级时间轴、带 `expected_revision` 的人工审核重算、默认关闭的反馈重排开关及 `ETag`/`If-Match` 拓扑保存（0 P0 / 0 P1、0 控制台/页面错误）。
- **未覆盖边界**：纯 CPU 首次冷扫仍受全片解码与模型推理耗时限制，热查提速依赖入库预建索引或命中缓存；离线合成与受控三路验证不等同真实复杂商场泛化；真实实拍跨镜头分支效果、真实 RTSP 采集、32 路规模性能及任务重启持久化仍待后续验证。

[生成式监控场景](../数据集生成研究/README.md)提供五套基础场景与两层商场 12 路场景规划及本地工作区打包命令。
