# OptiRFT-Agent：面向航拍与光学遥感小目标的多模态视觉强化定位与局部放大重看 Agent 系统

基于开源视觉强化微调框架 [`Liuziyu77/Visual-RFT`](https://github.com/Liuziyu77/Visual-RFT) 与 **`Qwen/Qwen2.5-VL-3B-Instruct`** 深度重构的端到端多模态强化定位（Visual-GRPO）与 **Thinking-with-Images** 局部放大重看视觉 Agent 系统，支持 **16GB NVIDIA Jetson Orin NX** 解耦混合精度边缘部署（`FP16` 视觉编码器 `mmproj` + `Q4_K_M` 语言解码器）。

---

## 核心工程发现与算法改进

### 1. 修复上游 `Visual-RFT` 在 `Qwen2.5-VL` 与微小目标上的两处源码缺陷
- **动态视觉网格像素坐标双向对齐（[`scripts/rsvg_protocol.py`](scripts/rsvg_protocol.py)）**：上游 `Visual-RFT` 硬编码 `Qwen2VL` 的 `[0, 1000]` 归一化坐标，而 `Qwen2.5-VL` 实际输出 `28px` 倍数 `smart_resize` 网格上的绝对像素坐标 `bbox_2d`。本项目实现了双向精确投影及按底图 `SHA-256` 严格分组的零图像泄漏 `DIOR-RSVG` 数据管线（`Train=600 / Val=100 / Test=300`）。
- **消除微小目标 GRPO 零梯度死区（[`scripts/rewards_diou.py`](scripts/rewards_diou.py)）**：上游 `grpo.py` 将 `IoU <= 0.5` 的预测框直接截断置零。实测在面积 `< 2%` 的航拍微小目标上，无论冷启动（**`52.03%`**）还是 SFT 热启动后（**`53.33%`**），超过一半的 $G=4$ 采样组均因截断置零落入**组内零优势死区（Zero-Gradient Dead Zone）**。本项目设计了**严格保序 `DIoU` 连续奖励塑形（Dominance-Preserving DIoU Shaping）**：
  - 非重叠区（$\text{IoU} = 0$）：$R_{\text{loc}} = 0.20 \cdot S_{\text{center}}^2 \cdot (0.5 + 0.5 \, S_{\text{shape}}) \in (0, 0.20]$
  - 重叠区（$\text{IoU} > 0$）：$R_{\text{loc}} = 0.20 + 0.65 \, \text{IoU} + 0.10 \, S_{\text{center}} + 0.05 \, S_{\text{shape}} \in (0.20, 1.00]$
  - 配合**双 LoRA 参考策略锚定（`default` 可训练策略 + 冻结 `sft_ref` 参考策略，仅增 `35 MB` 显存）**，将小目标零梯度死区率从 **`53.33%` 降至 `0.00%`**，单卡 24GB GPU 峰值显存仅 **`8.95 GiB`**。

### 2. 消除局部放大重看中的空间参照系漂移（[`scripts/visual_zoom_agent.py`](scripts/visual_zoom_agent.py)）
- **问题定位**：航拍指代描述常含全局方位词（如 `"in the bottom-right"`）。以 Stage-1 粗扫框为中心裁剪局部视窗后，目标在局部图中变为居中（`center`），直接透传原查询会导致模型跑向局部图角落误检。
- **解决方案**：当 Stage-1 预测面积 `< 2.0%` 时，自动裁剪上下文保持视窗并重采样至与训练同分布的 **`756×756`（`27×27 = 729` 视觉 Token）** 网格，剥离全局方位词并换算为目标在裁剪窗内的真实局部方位，配合 **`IoU(粗扫框, 精修框) >= 0.25` 与尺度比 `[0.35, 2.65]` 锚点一致性护栏**，使微小目标 `Acc@0.5` 从消歧前的 `19.87%` 提升至 **`42.31%`（`+22.44%`）**。

### 3. 16GB Jetson Orin 真机解耦混合精度多模态部署与 `tegrastats` 实测（[`jetson/`](jetson/)）
- **双 GGUF 解耦混合精度**：保留 ViT + Patch Merger 视觉投影器（`mmproj-optirft-qwen2.5-vl-3b-f16.gguf`，**`1.3 GiB`**）为 **`FP16`** 以防低比特量化破坏空间坐标敏感度，仅将 3B 语言解码器量化为 **`Q4_K_M`（`1.8 GiB`）**，模型总重仅 **`3.1 GiB`**。
- **16GB Jetson Orin（`aarch64`, Ampere `SM 8.7`）真机 `tegrastats` 实测**（详见 [`results/jetson_orin_nx_vlm_metrics.json`](results/jetson_orin_nx_vlm_metrics.json)）：
  - 整机统一内存峰值：**`12.46 GiB / 15.29 GiB`**（留有 `2.83 GiB` 安全余量，零 Swap 抖动）；
  - 板载运行功耗：**平均 `17.39 W` / 峰值 `18.20 W`**（满足 `<20W` 机载/边缘载荷功耗包络）；
  - 端到端推理延迟与能耗：单阶段全图定位平均 **`7.60 s/frame`（最快 `4.57 s`，`132.25 J/frame`）**，两阶段 `Zoom-in` 重看平均 **`11.13 s/frame`（`193.59 J/frame`）**；在微小飞机样本上由单次粗扫偏移框精修至亚像素贴合（`IoU = 96.4%`）。

---

## 五组控制变量实测消融结果（`DIOR-RSVG` Held-Out `N=300`）

完整评测归档与逐样本预测保存在 [`results/optirft-results.zip`](results/optirft-results.zip)（`SHA-256: 647ec17ce5a09f899a1eaea09b11329dac91ffa2dd0b28f91fbd2a4616690cf6`），详细实验报告见 [`docs/OPTIRFT_RESULTS.md`](docs/OPTIRFT_RESULTS.md)：

| 受控实验组（Controlled Arm） | 总 Acc@0.5 | 高精 Acc@0.75 | Overall mIoU | Small (<2%) Acc@0.5 | Medium Acc@0.5 | Large Acc@0.5 | 小目标训练死区率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ① `Qwen2.5-VL-3B` (Zero-Shot 基座) | 38.00% | 20.67% | 37.12% | 28.85% | 43.16% | 57.14% | — |
| ② `Multimodal LoRA SFT` | 53.33% | 35.00% | 47.42% | 39.10% | 71.58% | 63.27% | — |
| ③ `SFT + Visual-GRPO` (原版截断 IoU) | 53.67% | 35.00% | 47.51% | 37.82% | 71.58% | 69.39% | 53.33% |
| ④ `SFT + Visual-GRPO` (**保序连续 DIoU**) | **55.67%** | **36.33%** | **49.23%** | **40.38%** | **72.63%** | **71.43%** | **0.00%** |
| ⑤ `SFT + DIoU-GRPO` + **参照系锚定 Zoom-in Agent** | **56.67%** | 36.00% | **49.52%** | **42.31%** | **72.63%** | **71.43%** | **0.00%** |

---

## 目录结构

```text
vlm-optical-agent/
├── docs/
│   └── OPTIRFT_RESULTS.md          # 完整五组受控消融、死区率与参照系消歧实测报告
├── results/
│   ├── optirft-results.zip         # 300 样本五组逐题评测 JSON 与训练回执归档
│   └── optirft-results-round1-coldstart.zip # Zero-Shot 冷启动 RL 死区对照归档
├── scripts/
│   ├── rsvg_protocol.py            # Qwen2.5-VL 28px smart_resize 双向坐标投影与防泄漏审计
│   ├── prepare_rsvg_data.py        # DIOR-RSVG 防泄漏构建 (Train=600 / Val=100 / Test=300)
│   ├── rewards_diou.py             # 原版截断 IoU vs 保序 DIoU 奖励与 GRPO 组优势计算
│   ├── train_vlm_sft.py            # 多模态 LoRA SFT 训练器 (单卡峰值显存 9.48 GiB)
│   ├── train_visual_grpo.py        # 双适配器 SFT 参考锚定在线 Visual-GRPO 训练器 (8.95 GiB)
│   ├── visual_zoom_agent.py        # Stage-1 粗扫 + Stage-2 756x756 局部参照系消歧重看 Agent
│   ├── eval_rsvg_bench.py          # 五组受控消融与小/中/大尺度分层断点评测器
│   ├── run_autodl_pipeline.sh      # AutoDL 单卡 24GB GPU 一键断点续跑流水线
│   ├── summarize_optirft_results.py# 实测结果归档与 Markdown 报告生成器
│   └── web_server.py               # 光学遥感视觉定位交互巡检台后端 (:6008)
├── jetson/
│   ├── export_vlm_gguf.sh          # LoRA 合并与 LLM Q4_K_M + mmproj FP16 双 GGUF 导出
│   ├── start_jetson_vlm.sh         # 16GB Jetson Orin NX llama-server --mmproj 启动脚本
│   └── bench_jetson_vlm.py         # Jetson 端到端延迟与 tegrastats 功耗/内存采集
├── static/                         # 零外部依赖光学巡检台前端 (SVG 矢量框 + 局部放大镜 + 消融面板)
├── tests/                          # 14 项坐标投影、保序奖励与仿射逆映射单元测试
└── start.bat                       # Windows 一键启动可视化巡检台 (http://127.0.0.1:6008/)
```

---

## 快速启动

### 1. 克隆仓库并运行单元测试与可视化工作台
```bash
git clone https://github.com/LuckyRanz/optirft-visual-agent.git
cd optirft-visual-agent
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/web_server.py
```
浏览器打开 `http://127.0.0.1:6008/`（Windows 直接双击 `start.bat`）。切到顶部 **「奖励曲线与五组消融」** 标签页即可直接查看从 `results/optirft-results.zip` 实时解包加载的五组真实评测数据。

### 2. AutoDL 单卡 24GB GPU 一键复现五组受控消融
```bash
bash scripts/run_autodl_pipeline.sh
```

### 3. 16GB Jetson Orin NX 边缘部署与基准压测
```bash
bash jetson/export_vlm_gguf.sh
bash jetson/start_jetson_vlm.sh
python3 jetson/bench_jetson_vlm.py --samples data/demo_rsvg/rsvg_test.json
```
