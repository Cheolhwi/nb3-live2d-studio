# NB3 Live2D Studio — 通用 Nano Banana 3 自动拆件流水线 & 零 SDK WebGL2 工作台

基于 **Nano Banana 3 (`gemini-nano-banana-3`)** 通用角色无关像素锁定隔离重绘、**纯品红 `#FF00FF` 数学反混色抠像**、**自动地标微件与三段关节手臂拆分**，以及零官方 SDK 自研 **WebGL2 通用变形器树（Deformer Tree + Keyforms）** 渲染引擎构建的 Live2D 自动拆件程序与实时编辑工作台。

上传**任意一张角色正面图（或动态立绘）**，即可自动调用 Nano Banana 3 拆分为 **40–49 个像素级对齐的 RGBA Live2D 部件**，自动生成带 `deformerTree` 的 `rig.json` 并热加载至 WebGL2 画布，支持实时表情/动作驱动、变形器与顶点笔刷编辑、图层层级调整、本地持久化保存以及一键打包下载 ZIP。

---

## 快速开始

### 1. 环境准备

- **Node.js** `>= 18`（前端构建与本地零依赖后端）
- **Python 3** + `Pillow`、`numpy`、`scipy`（Stage 2 抠像、地标检测与关节切分脚本）
- **Nano Banana 3 API Key**（仅执行“自动拆件”时需要；预览与编辑内置模型无需 Key）

```bash
npm install
```

推荐在项目根目录创建 `.env`（已加入 `.gitignore`，切勿提交）：

```env
NB3_API_KEY=your-nb3-api-key
```

> 也可以不配置 `.env`，在网页端「自动拆件」页面手动临时填入 Key。

### 2. 启动工作台（推荐）

```bash
npm run studio
```

该命令会同时启动：
- **本地后端** `server/index.mjs`（默认端口 `8787`）：负责自动拆件任务编排、SSE 进度推送、模型文件托管、`rig.json` 原子保存与 ZIP 打包；
- **前端开发服** Vite（默认端口 `5173`）。

打开 `http://localhost:5173` 即可使用：
1. **实时预览与互动**：在顶部模型选择器切换内置或已拆件模型，在左侧触发 8 套表情、AIUEO 口型、10 套动作或拆件爆炸展开；
2. **上传立绘自动拆件**：点击顶部「自动拆件」，拖入任意角色图（PNG / JPG / WebP），填写角色名后启动异步流水线，完成后自动热加载进舞台；
3. **可视化精修与保存**：在右侧检查器调整参数、图层 `zIndex`、Physics3 物理、变形器层级 / Keyform 形态或单 ArtMesh 顶点笔刷，点击保存即可原子写回本地 `rig.json`。

### 3. 命令行自动拆件（支持断点续传）

```bash
node scripts/auto_decompose.mjs \
  --input path/to/your_front_character.png \
  --out-dir ./output/my_char \
  --name "My Character" \
  --already-front
```

- 输入图已是标准正面站姿时传 `--already-front`；若为动态斜视角立绘，省略该参数以自动规范化为对称正面 A-pose。
- 原始隔离层保留在 `<out-dir>/raw/`，若中途触发 API 限流（内置 `4 req/min` 节流与 `429` 退避），重跑原命令会自动跳过已完成层继续执行。

---

## 核心功能一览

### 1. 通用自动拆件与三段关节手臂（Stage 1 + Stage 2）
- **正交品红抠像背景 (`#FF00FF`)**：特征值 `min(R, B) - G = 255`，与白色服饰、浅粉、薄荷绿、深棕描边正交，仅在 5px 边界带内反解 $C_{\text{obs}} = \alpha C_{\text{fg}} + (1-\alpha)(255,0,255)$，去溢色同时保护内部粉紫色区域。
- **16 组通用解剖隔离层**：涵盖 `face_base`、`body_inner`（颈部延伸与内搭补全）、`outerwear`、`arms_sleeves`、`back_hair`、`hair_bangs`、`hair_sides`、`headgear`、`ears_human`、`accessories_back/front`、`features_neutral`、`eyes_iris_only`、`expr_alt`、`mouth_pout`、`eyes_starry`，内置前景占比防放大校验与自动重试。
- **零硬编码坐标自动地标拆件**（[`scripts/universal_process_rig.py`](./scripts/universal_process_rig.py)）：自动定位人脸中轴、左右虹膜、主/次高光、无噪点眼白 Stencil 蒙版与上下睫毛；自动判定头饰前后层级（兽耳后置、刘海发夹前置）；自动跳过角色不存在的可选层。
- **通用三段 FK 关节手臂切分**：将双臂自动切分为 `arm_{R,L}_upper`（上臂）、`arm_{R,L}_forearm`（前臂）、`hand_{R,L}`（手部）与 `hand_{R,L}_open`（摊手），支持连贯抬手与前臂屈伸。

### 2. 零 SDK WebGL2 引擎与通用变形器树（Stage 3）
- **Cubism 风格通用变形器树**（[`src/types/deformerTree.ts`](./src/types/deformerTree.ts)、[`src/engine/deformerEvaluator.ts`](./src/engine/deformerEvaluator.ts)）：
  - 支持任意深度嵌套的 `RotationDeformer`（旋转/平移/缩放）、`WarpDeformer`（4×4 三次贝塞尔与双线性曲面）和 `ArtMeshNode`（动态 `drawOrderOffset`）；
  - 通用 N 维参数 Keyform 多线性插值，引擎层零硬编码部件 ID；
  - [`src/engine/autoRigCompiler.ts`](./src/engine/autoRigCompiler.ts) 与 [`scripts/compile_deformer_tree.mjs`](./scripts/compile_deformer_tree.mjs) 可将角色 `rig.json` 自动编译烘焙为完整 `deformerTree`。
- **物理闭合眼睑与硬件蒙版**：WebGL2 Stencil 眼睑物理闭合（无睁闭切换重影）、眼白裁剪虹膜/高光/星芒、口腔内壁裁剪牙齿/舌头、颈部裁剪下颌影，以及二次元透眉、透眼与动态刘海额头投影。
- **Cubism 规范呼吸、眨眼与 Physics3 物理**（[`src/engine/physics.ts`](./src/engine/physics.ts)）：5 周期 `CubismBreath`、3 阶段 `CubismEyeBlink`，以及 11 组耦合多段摆锤物理（刘海、侧发、后发、兽耳/头饰、尾巴、耳环、挂件、相机、果冻眼高光与睫毛微颤）。

### 3. 时间轴动作引擎与 `.motion3.json` 导入
- 内置 **10 套时间轴动作**（[`src/engine/motionPlayer.ts`](./src/engine/motionPlayer.ts)）：点头赞同、摇头否定、挥手打招呼、礼貌鞠躬、开心蹦跳、害羞躲闪、震惊后仰、好奇张望、犯困打哈欠、元气应援。
- 支持单次触发、**自定义串联播放队列**、一键连播演示与循环开关。
- 支持直接导入标准 Live2D Cubism **`.motion3.json`** 动作文件（[`src/engine/motion3Parser.ts`](./src/engine/motion3Parser.ts)）。

### 4. Swiss 极简工作台与可视化精修工具
- **左侧面板**：角色主色板采样（点击复制色值）、8 套表情预设、AIUEO 口型测试、动作触发与队列、拆件爆炸展开。
- **右侧检查器（4 个标签页）**：
  - **参数**：按头部 / 眼部 / 眉毛 / 口型 / 身体 / 物理分组的方形滑块微调与单项重置；
  - **图层**（[`src/components/LayersPanel.tsx`](./src/components/LayersPanel.tsx)）：按 `zIndex` 排序的部件列表，支持拖拽换序、`↑`/`↓` 微调、直接输入精确 `z` 值、悬停预览、撤销/重做与重置，保存时同步写回 `rig.json` 的 `parts[].zIndex` 与 `deformerTree.artMeshes[].baseDrawOrder`；
  - **物理**：Physics3 开关、风力/重力/惯性参数调节；
  - **变形器**（[`src/components/DeformerPanel.tsx`](./src/components/DeformerPanel.tsx)）：变形器节点新建/删除、拖拽重挂父节点（带环检测）、参数绑定增删、画布直拖编辑 Keyform 顶点/旋转形态、单 ArtMesh 逐顶点笔刷雕刻（`push` / `smooth` / `erase`）、60 步 Undo/Redo（`Cmd/Ctrl+Z`）以及本地磁盘持久化保存（自动生成 `.bak` 备份）。
- **模型管理**：自定义 Swiss 风格下拉选择器（[`src/components/ModelSelector.tsx`](./src/components/ModelSelector.tsx)），支持在下拉栏内二次确认删除用户自动拆件模型（内置示例模型受后端保护不可删除）。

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
| `GET` | `/api/models` | 列出内置示例与用户自动拆件模型 |
| `POST` | `/api/decompose` | 上传正面图（Data URL）并异步启动 NB3 自动拆件流水线 |
| `GET` | `/api/jobs/:id/events` | SSE 实时推送拆件阶段进度与日志 |
| `GET` | `/api/models/:id/files/*` | 直接托管模型 `rig.json`、`parts/*.png` 与原图（规避 Vite 静态清单缓存延迟） |
| `PUT` | `/api/models/:id/deformer-tree` | 校验并原子写回更新后的 `deformerTree` 与同步后的 `parts[].zIndex`（写入 `.bak` 备份） |
| `DELETE` | `/api/models/:id` | 删除用户自动拆件模型及 `.jobs/<id>`（内置模型返回 `403`） |
| `GET` | `/api/models/:id/zip` | 打包下载该模型全部 RGBA 部件与 `rig.json` |

---

## 开发、构建与测试

```bash
# 仅启动前端 / 仅启动后端
npm run dev
npm run server

# TypeScript 类型检查 + 生产构建
npm run build

# 为内置或指定模型重新编译烘焙 deformerTree 到 rig.json
node scripts/compile_deformer_tree.mjs

# 运行变形器树求值与编辑操作单元测试
./node_modules/.bin/esbuild tests/deformerEvaluator.test.ts --bundle --platform=node --format=esm | node --input-type=module
./node_modules/.bin/esbuild tests/deformerOps.test.ts --bundle --platform=node --format=esm | node --input-type=module
```

---

## 目录结构

```text
.
├── scripts/
│   ├── nb3_client.mjs               # Nano Banana 3 API 客户端（txt2img/img2img/erase、429 退避）
│   ├── auto_decompose.mjs           # 通用角色 3 阶段自动拆件编排（防放大校验 + 断点续传）
│   ├── universal_process_rig.py     # 零硬编码反混色抠像、自动地标拆分与 3 段手臂关节切分
│   ├── compile_deformer_tree.mjs    # 离线将自动绑定 DeformerTree 烘焙写入 rig.json
│   ├── add_raised_arms.mjs          # 手臂补画辅助脚本
│   ├── generate_all_parts.mjs       # Mint Kemono 角色定制生成脚本
│   └── process_rig.py               # Mint Kemono 早期定制处理脚本
├── server/
│   └── index.mjs                    # 零第三方依赖本地 HTTP + SSE 拆件、磁盘持久化与 ZIP 后端
├── src/
│   ├── engine/
│   │   ├── webglRenderer.ts         # 零 SDK WebGL2 渲染器（Stencil 眼睑/口腔/颈影 + 动态层级）
│   │   ├── deformerEvaluator.ts     # 通用 Deformer Tree + 多维 Keyform 求值与逆雅可比拖拽映射
│   │   ├── autoRigCompiler.ts       # 通用角色 rig.json -> DeformerTree 自动编译器
│   │   ├── bezierWarp.ts            # 4×4 三次贝塞尔 FFD 与路径变形工具
│   │   ├── physics.ts               # Physics3 多段摆锤物理、CubismBreath 与 CubismEyeBlink
│   │   ├── motionPlayer.ts          # 时间轴动作播放器与 10 套内置动作
│   │   └── motion3Parser.ts         # Live2D Cubism .motion3.json 解析器
│   ├── components/
│   │   ├── Live2DStage.tsx          # WebGL2 舞台与变形器/顶点笔刷交互叠加层
│   │   ├── MotionPanel.tsx          # 动作触发、串联队列与 .motion3.json 导入面板
│   │   ├── DeformerPanel.tsx        # 变形器树 CRUD、Keyform 编辑、笔刷与落盘保存面板
│   │   ├── LayersPanel.tsx          # 图层 DrawOrder 拖拽重排与精确 zIndex 编辑器
│   │   ├── AutoDecomposeView.tsx    # 网页端上传立绘自动拆件界面
│   │   ├── PartsStripView.tsx       # 拆件图鉴检视页
│   │   ├── ModelSelector.tsx        # Swiss 风格模型切换与删除下拉框
│   │   ├── SwissSelect.tsx          # Swiss 风格统一自定义下拉组件
│   │   └── SwissSlider.tsx          # 方形黑色滑块组件
│   ├── types/
│   │   ├── live2d.ts                # 参数、表情、动作、物理与 RigManifest 类型定义
│   │   └── deformerTree.ts          # 通用变形器树与 Keyform Schema
│   ├── utils/
│   │   ├── deformerOps.ts           # 变形器树增删改、环检测重挂、笔刷雕刻与 DrawOrder 工具
│   │   ├── keyformHelpers.ts        # Keyform 组合枚举与就近匹配辅助函数
│   │   └── palette.ts               # 角色立绘主色板采样
│   └── App.tsx                      # 工作台主界面（三栏布局、Undo/Redo 与保存状态管理）
├── tests/
│   ├── deformerEvaluator.test.ts    # 变形器树求值与数学精度回归测试
│   └── deformerOps.test.ts          # 变形器 CRUD、重挂、笔刷与 DrawOrder 单元测试
├── public/
│   ├── model/                       # 内置示例模型 1：Mint Kemono（49 部件 + rig.json）
│   └── models/katana_girl/          # 内置示例模型 2：Monochrome Katana（46 部件 + rig.json）
└── assets/
    ├── reference_input.jpg          # 示例输入立绘
    ├── samples/                     # 验证用测试立绘
    └── verify/                      # 自动拆件视觉对比验收图
```
