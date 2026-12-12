# NB3 Live2D Studio — 通用 Nano Banana 3 自动拆件流水线、实时工作台与 Cubism 4 / VTube Studio 导出器

基于 **Nano Banana 3 (`gemini-nano-banana-3`)** 原画风锁定像素隔离重绘、**纯品红 `#FF00FF` 数学反混色抠像**、**自动地标微件与三段关节手臂拆分**、零官方 SDK 自研 **WebGL2 通用变形器树（Deformer Tree + Keyforms）** 渲染引擎，以及纯前端/Node **Live2D Cubism 4.0 / 4.2 `.moc3` 二进制编译器** 构建的 Live2D 自动拆件与实时编辑工作台。

上传**任意一张角色正面图或动态立绘**，即可先预览保留原画风的正面规范化图，再自动拆分为 **40–49 个像素级对齐的 RGBA Live2D 部件**，实时驱动低延迟摄像头面捕、麦克风/音频口型同步、10 套表情、8 套 60fps 贝塞尔动作与 **AI 手持道具切换**，并一键导出可直接导入 **VTube Studio** 与 **Live2DViewerEX** 的 Cubism 4.0 / 4.2 工程包或分层 `.psd`。

---

## 快速开始

### 1. 环境准备

- **Node.js** `>= 18`（前端构建与本地零依赖后端）
- **Python 3** + `Pillow`、`numpy`、`scipy`（抠像、地标检测、关节切分与 AI 手持道具差分保护）
- **Nano Banana 3 API Key**（仅执行「自动拆件」「正面化预览」「AI 手持道具」时需要；预览、面捕、口型同步、编辑与导出内置模型无需 Key）

```bash
npm install
```

复制 `.env.example` 为根目录 `.env` 并填入你的 Key（`.env` 已在 `.gitignore` 中，切勿提交到仓库）：

```env
NB3_API_KEY=your-nb3-api-key
NB3_API_URL=https://nano-banana-pro-studio-2.ai.studio/api/v1/image
NB3_MODEL=gemini-nano-banana-3
```

> 也可以不配置 `.env`，在网页端「自动拆件」页面临时填入 Key（仅保存在当前会话 `sessionStorage`）。

### 2. 启动工作台（推荐）

```bash
npm run studio
```

该命令会同时启动：
- **本地后端** `server/index.mjs`（默认端口 `8787`）：负责正面化预览、自动拆件任务编排、SSE 进度推送、AI 手持道具 2-Pass 生成、模型文件实时托管、`rig.json` 原子保存与 ZIP 打包；
- **前端开发服** Vite（默认端口 `5173`）。

打开 `http://localhost:5173` 即可使用：
1. **实时舞台与交互**：切换内置或已拆件模型，在左侧使用 10 套表情预设、8 套 60fps 精选动作、AI 手持道具切换（如握游戏手柄、举麦克风、捧奶茶杯）、AIUEO 口型测试、实时音频/麦克风对口型与拆件爆炸展开；在顶部开启 **摄像头面捕（GPU Worker + 120Hz 插值）**；
2. **上传立绘自动拆件**：点击顶部「自动拆件」，拖入角色图（PNG / JPG / WebP），可先点击 **「先预览正面化」**（支持补充画风保持说明并左右对比原图）满意后再启动拆件流水线；
3. **可视化精修与导出**：在右侧检查器微调参数、图层 `zIndex`、正片叠底/滤色着色、13 组 Physics3 物理、变形器树与逐顶点笔刷并原子落盘保存；点击顶部 **「导出模型」** 直接导出 **Cubism 4.0 / 4.2 ZIP（VTube Studio / Live2DViewerEX 开箱即用）** 或 **分层 PSD**。

### 3. 命令行自动拆件（支持断点续传）

```bash
node scripts/auto_decompose.mjs \
  --input path/to/your_front_character.png \
  --out-dir ./output/my_char \
  --name "My Character" \
  --already-front
```

- 输入图已是标准正面站姿时传 `--already-front`；若为动态斜视角立绘，省略该参数以自动按原画风规范化为对称正面 A-pose。
- 原始隔离层保留在 `<out-dir>/raw/`，若中途触发限流（内置 `4 req/min` 节流与 `429` 退避），重跑原命令会自动跳过已完成层继续执行。

---

## 核心功能一览

### 1. 原画风锁定正面化与通用自动拆件（Stage 1 + Stage 2）
- **原画风严格锁定正面化预览**（`POST /api/frontalize-preview`）：去除硬编码赛璐璐平涂风格，强制继承输入立绘原笔触、线稿粗细、质感与上色风格；支持先生成正面化预览对比并填写画风补充说明后再拆件。
- **正交品红抠像背景 (`#FF00FF`)**：仅在 5px 边界带内反解 $C_{\text{obs}} = \alpha C_{\text{fg}} + (1-\alpha)(255,0,255)$，去溢色同时保护内部粉紫色服饰与发尾渐变。
- **零硬编码坐标自动地标与三段关节拆分**（[`scripts/universal_process_rig.py`](./scripts/universal_process_rig.py)）：自动定位人脸中轴、左右虹膜、主/次高光、无噪点眼白 Stencil 蒙版与上下睫毛；自动判定兽耳/发饰存在性与前后层级（无兽耳角色不再误拆）；将双臂切分为上臂、前臂与手部三段 FK 关节。

### 2. 零 SDK WebGL2 引擎与通用变形器树（Stage 3）
- **Cubism 风格通用变形器树**（[`src/types/deformerTree.ts`](./src/types/deformerTree.ts)、[`src/engine/deformerEvaluator.ts`](./src/engine/deformerEvaluator.ts)）：
  - 支持任意嵌套 `RotationDeformer`、`WarpDeformer`（4×4 三次贝塞尔与双线性曲面）、`ArtMeshNode`（动态 `drawOrderOffset`、Multiply/Screen 着色）与 **Glue 接缝胶水绑定**；
  - 支持 **4-Corners 四角合成** 与通用 N 维参数 Keyform 多线性插值，引擎层零硬编码部件 ID；
  - 升级后的后发三次贝塞尔物理（`D_back_hair_phys`）锁定发顶、中段与发梢自然摆动不贴身。
- **硬件蒙版与二次元细节叠加**：WebGL2 Stencil 物理闭合眼睑、眼白裁剪虹膜/高光/星芒、口腔内壁裁剪牙齿/舌头、动态刘海额头投影、动态 `ParamCheek` 腮红以及半透明透眉/透睫毛。
- **13 组校准 Physics3 物理**（[`src/engine/physics.ts`](./src/engine/physics.ts)）：5 周期 `CubismBreath`、3 阶段 `CubismEyeBlink`，以及 13 组耦合多段摆锤（前刘海、侧发中段/发梢、后发中段/发梢、兽耳点头弹性、尾巴中段/尾尖、耳环、腰包挂件、相机惯性、眨眼/视线驱动果冻眼高光与上睫毛微颤）。

### 3. 实时摄像头面捕与音频对口型
- **低延迟 MediaPipe GPU 面捕**（[`src/engine/webcamFaceTracker.ts`](./src/engine/webcamFaceTracker.ts)、[`src/engine/webcamFaceWorker.ts`](./src/engine/webcamFaceWorker.ts)）：
  - 独立 Web Worker + `requestVideoFrameCallback` 即时送帧 + 192×192 降采样 + 120Hz 渲染插值桥接，自带低延迟 / 均衡 / 平滑滤波档位、镜像切换、一键归零校准与「仅头部 / 全表情」模式；
  - 离线托管 MediaPipe WASM 与 `face_landmarker.task` 于 `public/mediapipe/`（Apache 2.0）。
- **零分配实时 Web Audio 对口型**（[`src/engine/lipSync.ts`](./src/engine/lipSync.ts)）：支持麦克风实时采集与本地音频文件播放，基于共振峰分类自动驱动 A/I/U/E/O 口型参数与波形可视化。
- **自动让位保护**：触发预设表情、播放动作或测试 AIUEO 口型时，面捕与音频对口型自动暂时让位，避免抢参数抖动。

### 4. VTuber 表情/动作库与 AI 手持道具切换
- **10 套 VTuber 表情预设 + 8 套 60fps 贝塞尔动作**（[`src/types/live2d.ts`](./src/types/live2d.ts)、[`src/engine/vtb2401Motions.ts`](./src/engine/vtb2401Motions.ts)）：
  - 表情：默认待机、脸红害羞、俏皮 Wink、星芒心动、眯眼甜笑、呆呆眼、委屈哭哭、生气鼓腮、震惊失色、黑脸阴沉；
  - 动作：瞌睡打盹、俏皮 Wink、震惊颤抖、气呼呼鼓腮、点头赞同、摇头否定、害羞脸红、开心摇摆；支持单播、自定义串联队列、循环与导入外部 `.motion3.json`。
- **AI 手持道具切换（Nano Banana 3）**（[`src/components/HandSwapPanel.tsx`](./src/components/HandSwapPanel.tsx)、[`scripts/generate_hand_swap.mjs`](./scripts/generate_hand_swap.mjs)）：
  - 内置快捷预设（`握游戏手柄`、`举麦克风`、`捧奶茶杯`）与自定义 Prompt，支持 `换左手 / 换右手 / 换双手`；
  - 采用 **2-Pass 原位绘制 + 领口差分保护**：Pass 1 在完整干净正面图上原位画手与道具（锁定高胸口/下巴位置，手柄自动约束为按键朝向角色、镜头看到背面与顶部 L/R 肩键的游玩视角），Pass 2 同坐标隔离并结合 Python 边界连通差分剔除外套翻领/抽绳/背带残留；
  - WebGL2 增量热加载单个纹理零闪烁，一键切换显示（自动隐藏对应侧默认手臂）并支持二次确认删除。

### 5. 原生 Cubism 4.0 / 4.2 `.moc3` 与分层 `.psd` 导出（VTube Studio / Live2DViewerEX）
- **自研 Cubism 4.0 / 4.2 `.moc3` 编译器**（[`src/export/moc3Writer.ts`](./src/export/moc3Writer.ts)、[`src/export/cubismBundleExporter.ts`](./src/export/cubismBundleExporter.ts)、[`src/export/cubismJsonCompilers.ts`](./src/export/cubismJsonCompilers.ts)）：
  - 全自动 MaxRects 2D 贴图集装箱打包（[`src/export/textureAtlas.ts`](./src/export/textureAtlas.ts)），完整导出部件网格、嵌套 Warp/Rotation 变形器、Glue 接缝、4.2 Multiply/Screen 着色、WebGL 同款细节叠加层（刘海额影、动态腮红、半透明透眉/透睫毛）、**13 组 60fps `.physics3.json`**、`.exp3.json`、`.motion3.json` 与 `.model3.json`；
  - 自动遵守用户在右侧「图层」面板中编辑的层级顺序、显隐与着色设置；
  - 已生成的 **AI 手持道具** 自动追加 `ParamHideArmL` / `ParamHideArmR` / `ParamHandSwap1..N` 参数并生成对应 `expressions/hand_swap_*.exp3.json`，导入 VTube Studio 后可直接绑定快捷键一键切换；
  - 默认不写入写死映射的 `.vtube.json`，让 VTube Studio 首次加载时走原生「自动设置（Auto-Setup）」一键完成面捕/眨眼/呼吸绑定。
- **分层 `.psd` 导出**（[`src/export/psdExporter.ts`](./src/export/psdExporter.ts)）：按当前图层顺序、分组文件夹、透明度、显隐状态与剪贴蒙版导出标准 8-bit RGBA `.psd`，便于导入 Photoshop 或 Live2D Cubism Editor 二次精修。

---

## 内置实测示例模型

仓库内置两套不同画风、瞳色与配饰结构的模型，可在顶部下拉框直接切换：

| 模型 | 部件数 | 变形器数 | 特点 |
|---|---:|---:|---|
| **Mint Kemono**（`public/model`） | 49 | 47 | 薄荷绿兽耳尾巴、外搭夹克、相机与腰包挂件、三段关节手臂 |
| **Monochrome Katana**（`public/models/katana_girl`） | 46 | 43 | 黑白发紫瞳、水手服内搭、前置发饰、无兽耳（通用流水线零手调生成） |

### 视觉验收对照

| Mint Kemono 部件重组与表情/物理对比 | 眼部与口部微件 4× 放大检视 |
|---|---|
| ![Mint Kemono Assembly](./assets/verify/verify_assembly.png) | ![Mint Kemono Micro Parts](./assets/verify/verify_micro_parts.png) |

![Monochrome Katana Universal Verification](./assets/verify/verify_katana_girl.png)

---

## 本地后端 API（[`server/index.mjs`](./server/index.mjs)）

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/health` | 检查服务状态与 `NB3_API_KEY` 是否已在环境变量 / `.env` 中就绪 |
| `GET` | `/api/models` | 列出内置示例与用户自动拆件模型（在线时统一经 `/files/rig.json` 直读磁盘） |
| `POST` | `/api/frontalize-preview` | 快速执行 Stage-1 原画风锁定正面化预览 |
| `POST` | `/api/decompose` | 上传立绘（或已批准的正面化预览）并异步启动 NB3 自动拆件流水线 |
| `GET` | `/api/jobs/:id/events` | SSE 实时推送拆件阶段进度与日志 |
| `POST` | `/api/models/:id/hand-swap` | 调用 Nano Banana 3（2-Pass）绘制并注册 AI 手持道具图层 |
| `DELETE` | `/api/models/:id/hand-swap/:partId` | 删除已生成的 `hand_swap_*` 道具图层及对应变形器与 PNG |
| `GET` | `/api/models/:id/files/*` | 直接托管模型 `rig.json`、`parts/*.png` 与原图（规避 Vite 静态缓存延迟） |
| `PUT` | `/api/models/:id/deformer-tree` | 校验并原子写回更新后的 `deformerTree` 与同步后的 `parts[].zIndex`（自动生成 `.bak`） |
| `DELETE` | `/api/models/:id` | 删除用户自动拆件模型及 `.jobs/<id>`（内置模型返回 `403`） |
| `GET` | `/api/models/:id/zip` | 打包下载该模型原始 RGBA 部件与 `rig.json` |

---

## 开发、构建与测试

```bash
# 仅启动前端 / 仅启动后端
npm run dev
npm run server

# TypeScript 类型检查 + 生产构建
npm run build

# 运行单元测试套件
npx tsx tests/cubismExport.test.ts
npx tsx tests/live2dCompleteness.test.ts
npx tsx tests/lipSync.test.ts
npx tsx tests/webcamFaceTracker.test.ts
./node_modules/.bin/esbuild tests/deformerEvaluator.test.ts --bundle --platform=node --format=esm | node --input-type=module
./node_modules/.bin/esbuild tests/deformerOps.test.ts --bundle --platform=node --format=esm | node --input-type=module
```

---

## 目录结构

```text
.
├── scripts/
│   ├── nb3_client.mjs               # Nano Banana 3 API 客户端（txt2img/img2img/erase、429 退避）
│   ├── auto_decompose.mjs           # 通用角色自动拆件编排（原画风锁定正面化 + 防放大校验 + 断点续传）
│   ├── generate_hand_swap.mjs       # AI 手持道具 2-Pass 原位绘制、领口差分保护与 rig.json 原子更新
│   ├── universal_process_rig.py     # 零硬编码反混色抠像、自动地标拆分与 3 段手臂关节切分
│   └── compile_deformer_tree.mjs    # 离线将自动绑定 DeformerTree 烘焙写入 rig.json
├── server/
│   └── index.mjs                    # 零第三方依赖本地 HTTP + SSE 拆件、手持道具生成与磁盘持久化后端
├── src/
│   ├── engine/
│   │   ├── webglRenderer.ts         # 零 SDK WebGL2 渲染器（Stencil 蒙版、增量热加载、动态层级与着色）
│   │   ├── deformerEvaluator.ts     # 通用 Deformer Tree + 多维 Keyform + Glue 接缝求值
│   │   ├── autoRigCompiler.ts       # 通用角色 rig.json -> DeformerTree 自动编译器
│   │   ├── bezierWarp.ts            # 4×4 三次贝塞尔 FFD 与路径变形工具
│   │   ├── physics.ts               # 13 组 Physics3 多段摆锤物理、CubismBreath 与 CubismEyeBlink
│   │   ├── motionPlayer.ts          # 时间轴动作播放器
│   │   ├── vtb2401Motions.ts        # 8 套 60fps 商用校准贝塞尔曲线动作
│   │   ├── motion3Parser.ts         # Live2D Cubism .motion3.json 解析器
│   │   ├── webcamFaceTracker.ts     # MediaPipe GPU 面捕调度、低延迟滤波与 120Hz 插值桥接
│   │   ├── webcamFaceWorker.ts      # 面捕 Web Worker（192×192 离屏推理）
│   │   └── lipSync.ts               # 零分配 Web Audio 实时共振峰对口型引擎
│   ├── export/
│   │   ├── moc3Writer.ts            # Cubism 4.0 / 4.2 .moc3 二进制编译器（含视觉叠加层与道具热键参数）
│   │   ├── cubismJsonCompilers.ts   # .model3.json / 13 组 .physics3.json / .exp3.json / .motion3.json 编译器
│   │   ├── cubismBundleExporter.ts  # Cubism 4 ZIP 与分层 PSD 端到端打包导出器
│   │   ├── textureAtlas.ts          # MaxRects 2D 贴图集装箱与 Cubism UV 映射
│   │   └── psdExporter.ts           # 8-bit RGBA 分层 .psd 生成器
│   ├── components/
│   │   ├── Live2DStage.tsx          # WebGL2 舞台与变形器/顶点笔刷交互叠加层
│   │   ├── MotionPanel.tsx          # 动作触发、串联队列与 .motion3.json 导入面板
│   │   ├── HandSwapPanel.tsx        # AI 手持道具生成、一键切换与二次确认删除面板
│   │   ├── LipSyncPanel.tsx         # 麦克风/音频对口型控制与实时波形面板
│   │   ├── WebcamTrackerOverlay.tsx # 摄像头面捕状态、校准、滤波与预览浮窗
│   │   ├── ExportMenu.tsx           # Cubism 4.0 / 4.2 ZIP 与分层 PSD 导出菜单
│   │   ├── DeformerPanel.tsx        # 变形器树 CRUD、Keyform 编辑、4-Corners、Glue 与笔刷面板
│   │   ├── LayersPanel.tsx          # 图层 DrawOrder 拖拽重排、着色与精确 zIndex 编辑器
│   │   ├── AutoDecomposeView.tsx    # 正面化预览对比与自动拆件任务界面
│   │   ├── PartsStripView.tsx       # 拆件图鉴检视页
│   │   ├── ModelSelector.tsx        # Swiss 风格模型切换与删除下拉框
│   │   └── KeyformXYPad.tsx         # 二维 Keyform XY 交互面板
│   └── App.tsx                      # 工作台主界面（三栏布局、Undo/Redo 与持久化状态管理）
├── tests/                           # Cubism 导出、完整性、对口型、面捕、变形器求值与编辑单元测试
├── public/
│   ├── mediapipe/                   # 本地托管 MediaPipe FaceLandmarker WASM 与任务权重（Apache 2.0）
│   ├── model/                       # 内置示例模型 1：Mint Kemono（49 部件 + rig.json）
│   └── models/katana_girl/          # 内置示例模型 2：Monochrome Katana（46 部件 + rig.json）
└── assets/verify/                   # 自动拆件视觉对比验收图
```
