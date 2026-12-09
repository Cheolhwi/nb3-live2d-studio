# NB3 Live2D Studio — 通用 Nano Banana 3 自动拆件流水线 & 零 SDK WebGL2 工作台

基于 **Nano Banana 3 (`gemini-nano-banana-3`)** 通用角色无关像素锁定隔离重绘 + **纯品红 `#FF00FF` 数学反混色抠像** + **自动地标检测微件拆分** + 零官方 SDK 自研 **WebGL2** 引擎打造的 Live2D 自动拆件程序与实时互动工作台。

只需上传**任意一张角色正面图（或动态立绘）**，即可自动调用 Nano Banana 3 拆分为 **35–45 个像素级对齐的 RGBA Live2D 部件**，自动生成 `rig.json`、热加载至 WebGL2 实时驱动预览，并支持一键打包下载全部部件 ZIP。

---

## 一键使用（网页上传自动拆件 / 命令行）

### 方式 A：网页端上传立绘自动拆件（推荐）
```bash
npm install
export NB3_API_KEY="your-nb3-api-key"   # 可选；不设也可在网页弹窗临时填入
npm run studio
```
打开浏览器访问 `http://localhost:5173`，点击顶部 **「上传立绘自动拆件」**：
1. 拖入任意角色正面图（PNG / JPG / WebP），填写角色名与 Key；
2. 后端自动串/并行执行 **正面纯品红基准归一化 → 16 组通用像素锁定隔离（内置防放大自动检测重试、4 req/min 节流与断点续传）→ 2K 反混色抠像与自动地标微件拆分**；
3. 网页端实时显示 SSE 拆件进度，完成后自动热加载至 WebGL2 互动画布，支持点击 **「拆件图鉴」** 检视全部部件、拖动 **「拆件爆炸展开」** 滑杆查看遮挡补全层，以及一键 **下载 ZIP 部件包**。

### 方式 B：命令行批处理（支持断点续传）
```bash
export NB3_API_KEY="your-nb3-api-key"
node scripts/auto_decompose.mjs \
  --input path/to/your_front_character.png \
  --out-dir ./output/my_char \
  --name "My Character" \
  --already-front
```
- 若输入图已是标准正面站姿，加 `--already-front`；若为动态斜视角立绘，省略该参数即可自动规范化为对称正面 A-pose。
- 若中途触发 API 限流（如 30 req/小时），已生成的原始层会保留在 `<out-dir>/raw/`，配额恢复后原命令重跑将自动跳过已完成层继续执行。

---

## 多角色实测验收结果

仓库内置两套不同画风、不同瞳色（薄荷绿瞳 / 紫瞳）、不同配饰结构（有兽耳尾巴 / 无兽耳发花水手服）的实测模型，可在工作台顶部下拉框直接切换体验：

### 1. Mint Kemono（薄荷兽耳少女 · 43 个独立 RGBA 部件）
| 43 部件重组与表情/物理位移对比 | 眼部与口部微件 4× 放大检视 |
|---|---|
| ![Mint Kemono Assembly](./assets/verify/verify_assembly.png) | ![Mint Kemono Micro Parts](./assets/verify/verify_micro_parts.png) |

### 2. Monochrome Katana（黑白发紫瞳太刀少女 · 通用流水线零手调一次产出 40 部件）
> 完全未针对该角色写任何硬编码坐标或瞳色阈值，自动定位人脸中轴、紫瞳果冻眼、发花发饰自动前置层级与独立水手服内搭补全：

![Monochrome Katana Universal Verification](./assets/verify/verify_katana_girl.png)

---

## 拆件技术架构

### Stage 1：通用像素锁定隔离与遮挡补全（[`scripts/auto_decompose.mjs`](./scripts/auto_decompose.mjs)）
- **正交品红抠像背景 (`#FF00FF`)**：特征值 `min(R, B) - G = 255`，与动漫角色常见的纯白服饰、薄荷绿、浅粉、薰衣草紫和深棕描边均正交，可同时无损抠出白外套、薄荷绿发与浅粉细节。
- **16 组通用解剖层**：`face_base`、`body_inner`（颈部向上延伸防转头穿帮 + 补全遮挡内搭）、`outerwear`（可选）、`arms_sleeves`（圆肩补全）、`back_hair`、`hair_bangs`、`hair_sides`、`headgear`（可选）、`ears_human`（可选）、`accessories_back`（可选）、`accessories_front`（可选）、`features_neutral`、`eyes_iris_only`（AI 补全无睫毛遮挡、无高光空洞的完整椭圆虹膜）、`expr_alt`、`mouth_pout`、`eyes_starry`。
- **防放大自动校验与重试**：每张隔离层生成后自动统计前景占比，若超过上限（例如虹膜层被模型意外放大居中）即自动追加防放大约束重试。
- **限流友好与断点续传**：内置请求间隔节流（适配 `4 req/min`）、`429` 退避重试以及 `raw/` 断点复用。

### Stage 2：零硬编码坐标通用抠像与自动地标拆件（[`scripts/universal_process_rig.py`](./scripts/universal_process_rig.py)）
- **数学反混色去溢色**：仅在纯品红背景 5px 边界带内反解 $C_{\text{obs}} = \alpha C_{\text{fg}} + (1-\alpha)(255,0,255)$，消除描边与白色衣物的紫边并保护内部粉/紫色区域。
- **全自动地标定位与瞳色无关拆眼**：
  - 由 `face_base` 质心自动确定对称中轴 `MID_X` 与 `headPivot` / `neckPivot`；
  - 由 `eyes_iris_only` 自动定位左右虹膜中心与半径，并通过与 `features_neutral` 亮度差分提取任意瞳色的主/次高光、无噪点眼白 Stencil 蒙版及闭合形态学上下睫毛；
  - 智能判定头饰层级（高出头顶的兽耳置于刘海后方，别在刘海上的发花/发夹自动前置为 `hairpin_R/L`）；
  - 自动跳过当前角色不存在的可选层，避免导出空白 PNG。

### Stage 3：零官方 SDK 自研 WebGL2 渲染与 Physics3 物理（[`src/engine/`](./src/engine/)）
- 4×4 三次贝塞尔曲面 FFD（脸颊鼓腮、后发与狼尾 S 波）+ 1D 三次贝塞尔路径变形（睫毛、眉毛、嘴唇）；
- WebGL2 硬件 Stencil 蒙版（眼白裁剪虹膜/高光/星芒、口腔内壁裁剪牙齿/舌头、颈部裁剪下颌影）；
- 统一 `Body → Neck → Head` 前向运动学，以及二次元**透眉、透眼、动态刘海额头投影**；
- 11 组耦合多段摆锤物理（刘海、双侧发、后发、狼耳/头饰、狼尾、耳环、腰包/挂件、相机、2D 果冻眼高光、外眼角睫毛微颤）。

---

## 目录结构

```text
.
├── scripts/
│   ├── nb3_client.mjs            # Nano Banana 3 API 客户端（支持 txt2img/img2img/erase、429 退避）
│   ├── auto_decompose.mjs        # 通用任意角色 3 阶段自动拆件编排（防放大校验 + 断点续传）
│   ├── universal_process_rig.py  # 零硬编码坐标/瞳色无关的反混色抠像与自动地标拆件脚本
│   ├── generate_all_parts.mjs    # Mint Kemono 角色定制版生成脚本
│   └── process_rig.py            # Mint Kemono 角色 43 部件处理脚本
├── server/
│   └── index.mjs                 # 零第三方依赖本地 HTTP + SSE 拆件后端 & ZIP 打包服务
├── src/
│   ├── engine/                   # 零 SDK WebGL2 渲染器、贝塞尔变形器、Physics3 物理引擎
│   ├── components/               # 拆件图鉴弹窗、上传立绘自动拆件弹窗
│   ├── types/                    # 参数、表情与 AIUEO 预设定义
│   └── App.tsx                   # 互动工作台主界面（支持多模型切换与拆件爆炸展开）
├── public/
│   ├── model/                    # 内置实测模型 1：Mint Kemono (43 部件 + rig.json)
│   └── models/katana_girl/       # 内置实测模型 2：Monochrome Katana (40 部件 + rig.json)
└── assets/
    ├── reference_input.jpg       # 示例输入立绘
    ├── samples/                  # 验证用测试立绘
    └── verify/                   # 自动拆件视觉对比验收图
```
