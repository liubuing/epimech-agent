# EpiMech-Agent / EpiMech-FM

**多领域公共卫生智能体 + 机制约束时空基础模型（研究原型）**

本项目的主交付是 **EpiMech-Agent**：一个本地优先、可审计、可审批的多领域公共卫生智能体。它把 EpiMech-FM 预测模型作为工具，接入持续补给的数据连接器、证据库、SQLite 记忆、治理知识库和安全闸。

人类传染病是核心场景，同时覆盖动物疫病、植物病虫害与媒介生物治理。智能体可以：

1. 进行时空预测、概率风险、机制归因和干预情景比较；
2. 持续接入版本化数据源，记录哈希、许可证、as-of 时间和数据质量；
3. 随着新数据补充执行时间回测、漂移检查和模型晋升门槛；
4. 针对新型病毒和突发公共卫生事件生成可审查的治理方案卡；
5. 提供人类生物治理、动物疫病防控和植物/媒介生物防治的高层决策支持。

> 本项目是可复现研究原型，不是自主执行系统。合成数据结果只证明架构与工程流程可运行，不代表真实世界性能；不可直接用于临床、检疫或施药决策。

## Agent 快速开始

```bash
# 人类传染病治理
python scripts/run_agent.py \
  --task "新型呼吸道病毒暴发，请给出治理方案" \
  --domain human --intent governance \
  --data artifacts/demo_data.npz --device cpu

# 植物害虫生物防治
python scripts/run_agent.py \
  --task "作物害虫暴发，需要生物防治方案" \
  --domain plant --intent bio_control \
  --data artifacts/demo_data.npz --device cpu

# 持续数据补给（每 24 小时）
python scripts/sync_agent_data.py \
  --source local --data-path artifacts/demo_data.npz --interval-hours 24
```

完整架构、SDK、连接器、可靠性闭环和安全边界见 [AGENT_GUIDE.md](AGENT_GUIDE.md)。

## MCP 智能体

Agent 已注册 20 个自有工具，并暴露为 MCP Server：

```bash
python scripts/run_mcp_server.py --config configs/agent.yaml --transport stdio
```

客户端配置见 `configs/mcp.json`。支持工具发现、直接工具调用、受治理任务执行、WIS 最优/覆盖优先双模式 hybrid 查询、增量数据同步、证据写入、人类生物对策、植物天敌/生防库和双角色审批流。治理任务会自动为高风险选项创建多角色审批请求。

## 公开数据与真实考核

已完成 FluSight 2021–22/2022–23 论文固定版本的真实时间外考核，以及 OWID 跨数据集压力测试。

- 数据、协议、指标和负结果：见 [BENCHMARK.md](BENCHMARK.md)
- FluSight 主结果：EpiMech-FM WIS 38.72，官方 FluSight baseline WIS 31.35，配对 relative WIS 1.235；**当前模型尚未超过强基线**；
- 无预训练消融：WIS 37.52，略优于预训练版本（38.72）；合成预训练在该任务上未带来收益；
- 锚点残差实验：校准期处于快速下降段，锚定 persistence 导致区间校准过宽，WIS 91.16；关闭校准后 WIS 8.54 但 90% 覆盖仅 16.5%，不可靠；已作为负消融记录，主配置保持关闭；
- 校准 Regime 对照：pooled validation+calibration WIS 129.64，relative scaling WIS 38.58，log-space WIS 43.69；默认仍为绝对校准（WIS 38.72）；
- 多季节 Delphi HHS 扩展：64 训练 / 14 下降期验证 / 6 校准 / 8 测试窗口；主模型 WIS 121.43，persistence 65.48；
- Delphi 滚动下降季节验证：2022–23 hybrid WIS 13.38、2023–24 hybrid WIS 42.32，均值 27.85，优于 teacher 均值 78.67 和 persistence 均值 37.08；但单个赛季并非都超过 persistence，区间覆盖仍不足；
- 校准集区间缩放：使用当前季节 calibration 留一窗口交叉验证选择区间宽度；Delphi 2023–24 90% 覆盖提升到 96.3%，但 WIS 升至 68.30；作为可靠性优先的可选模式；
- 双模式 hybrid：同时导出 WIS 最优与覆盖优先两套预测、指标、基线对比和图；Delphi 2023–24 两模式分别为 WIS 42.32/覆盖 64.9% 与 WIS 68.30/覆盖 96.3%；
- persistence 集成：FluSight 验证集选择模型权重 0.5；关闭校准 WIS 20.58 但 90% 覆盖仅 3.2%，加入校准 WIS 53.74；默认关闭；
- distributional persistence hybrid：FluSight 测试 WIS 27.32、relative WIS 0.871；Delphi 下降期验证选择 `ratio` 残差、神经权重 0.25、区间缩放 0.5，测试 WIS 42.32，优于 persistence 65.48；
- Regime KNN：用水平、趋势、季节和人口寻找相似状态；FluSight WIS 55.10、Delphi WIS 158.20，均差于现有 hybrid，已作为负结果记录；
- Hybrid 蒸馏：FluSight 学生 WIS 28.71；Delphi 下降期验证下学生 WIS 100.12，仍差于显式 hybrid 42.32，且覆盖不足；
- Coverage-aware 蒸馏：加入 90%/95% 覆盖惩罚后，FluSight 学生 WIS 34.84、90%/95% 覆盖 93.8%/99.8%，可靠性明显改善；Delphi 同样设置过强，WIS 134.95，默认仍使用显式 hybrid；
- 自适应覆盖权重：FluSight 权重 126.87、学生 WIS 29.54、90%/95% 覆盖 84.3%/98.1%；Delphi 下降期验证下 auto 学生 WIS 100.12、覆盖仍不足，默认继续使用显式 hybrid；
- OWID 补充运行：MAE 17.44，持续性基线 17.58，WAPE 99.4%，仍是弱压力测试。

复现命令：

```bash
python scripts/download_benchmark_data.py --source all
python scripts/prepare_flusight_data.py --output artifacts/flusight_data.npz
python scripts/run_flusight_benchmark.py --config configs/flusight_benchmark.yaml \
  --data artifacts/flusight_data.npz --output-dir artifacts/flusight_benchmark --device cuda
```

---

## 1. 研究结论

截至 2026-12-18，调研没有发现可充分核实的、覆盖“人类传染病 + 植物病虫害传播影响”的统一时空基础模型。

- Hugging Face 上直接匹配的疫情模型主要是登革热 Ridge/LightGBM；植物方向主要是静态图像分类/检测。
- GitHub 上有 EpiNow2、Covasim、EpiDeep、EpiForecaster、Graph WaveNet、Time-Series-Library、epifitter/epiphy 等可借鉴组件，但它们是统计模型、ABM、通用时空模型或病害曲线工具，不是统一基础模型。
- Nature/Science 系列可核实的强证据主要来自分层概率预测（Dante）、移动性—SEIR 混合模型（AMM–PatchSim）和概率集成评估（FluSight）。2025–2026 年 LLM 与疾病无关集成是新兴方向，但尚未形成成熟的跨疾病基础模型。

完整来源、许可证和排除项见 [RESEARCH.md](RESEARCH.md)。

---

## 2. 模型架构

```text
病例/虫情 + 气象/遥感/移动性/防治序列
                  │
          Patch Transformer 时间编码
                  │
        图注意力空间编码 + 领域/静态嵌入
                  │
        ┌─────────┴─────────┐
        │                   │
  机制解码器           概率残差头
  SEIR/SEI            多提前期分位数
  β / σ / γ / 报告率      + 保角校准
        │
 干预条件反事实 + Rt + 归因
        │
 预算约束干预优化 / API / 面板
```

### 核心设计

- **共享时空编码器**：Patch Transformer 学习时间模式，图注意力学习区域传播关系，领域嵌入适配人类/动物/植物。
- **机制解码器**：可微 SEIR/SEI 前向模拟，学习传播率、潜伏率、恢复/清除率、报告率和空间耦合。
- **受约束干预**：干预效应使用非负权重，显式降低传播率或提高清除率，保证机制层的单调性。
- **概率预测**：机制轨迹叠加神经残差，输出 0.1/0.5/0.9 分位数，并在验证集上做保角校准。
- **反事实一致性**：合成数据包含加强干预的反事实样本，训练时同时约束预测效应和单调性。
- **干预优化**：枚举预算内控制组合，返回 Pareto 前沿，用于情景比较而非自动决策。

---

## 3. 快速开始

当前机器已具备依赖时，无需安装项目本身：

```bash
# 1. 生成多领域合成数据
python scripts/make_demo_data.py --samples 384 --regions 18

# 2. GPU 训练（自动检测 CUDA，CPU 也可运行）
python scripts/train_demo.py --config configs/default.yaml \
  --data artifacts/demo_data.npz --output-dir artifacts --device auto

# 3. 启动 API 和面板
python scripts/serve.py --host 127.0.0.1 --port 8000
```

打开：

- 面板：<http://127.0.0.1:8000/>
- 健康检查：<http://127.0.0.1:8000/health>
- 演示预测：<http://127.0.0.1:8000/demo>
- 交互式 API 文档：<http://127.0.0.1:8000/docs>

### 公开数据

```bash
# 可选：安装 Hugging Face 数据集依赖
python -m pip install "datasets>=2.19"

# 从 Hugging Face EPI-Eval/owid-covid 镜像或 OWID 官方地址获取数据
python scripts/prepare_public_data.py --max-samples 80

# 单独训练公开数据适配模型
python scripts/train_demo.py --config configs/default.yaml \
  --data artifacts/owid_sample.npz --output-dir artifacts/owid_run --epochs 12
```

公开数据适配器支持两种 OWID  schema：

- 完整 OWID：目标为每万人平滑周发病率；
- Hugging Face `EPI-Eval/owid-covid`：目标为周病例数（千人）。

两者都是发病率代理，不是 SEIR 患病率。公开数据运行不包含真实反事实标签，因此会自动关闭反事实一致性损失。

---

## 4. API

| 方法 | 路径 | 功能 |
|---|---|---|
| GET | `/health` | 服务健康检查 |
| GET | `/demo` | 合成数据演示预测 |
| POST | `/predict` | 时空概率预测 |
| POST | `/counterfactual` | 干预反事实对比 |
| POST | `/explain` | 时间/空间归因、Rt、干预敏感性 |
| POST | `/optimize` | 预算约束干预 Pareto 优化 |

请求字段：

```json
{
  "history": [[[0.0, 20.0, 60.0]]],
  "future_interventions": [[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]],
  "static": [[1.0, 0.0, 0.0, 0.5, 0.5]],
  "adjacency": [[0.0]],
  "domains": [0]
}
```

- `history`: `[time, regions, features]`
- `future_interventions`: `[horizon, regions, controls]`
- `static`: `[regions, static_features]`
- `adjacency`: `[regions, regions]`
- `domains`: `0=human, 1=animal, 2=plant`

---

## 5. 已完成的训练与评估

### 合成多领域数据

- 384 个样本，18 个区域，52 周历史，8 周预测；
- 8 轮掩码预训练 + 30 轮监督微调；
- RTX 3080 20GB，PyTorch 2.12.0 CUDA。

| 指标 | EpiMech-FM | 持续性预测 | 仅机制 | 仅神经残差头 |
|---|---:|---:|---:|---:|
| MAE | **0.0645** | 0.7785 | 0.0687 | 0.3519 |
| RMSE | **0.1094** | 0.9462 | 0.1099 | 0.4304 |
| WAPE | **16.7%** | 201.5% | 17.8% | 91.1% |
| 90% 区间覆盖 | **90.7%** | — | — | — |

### OWID 公开数据管线验证

- 12 国，46 个滚动窗口，8 周预测；
- 单独训练 12 轮；
- MAE 311.16，持续性基线 348.88，WAPE 89.1%；
- 区间覆盖 88.0%，但区间很宽。

公开数据运行只证明数据适配和训练管线可用。其字段缺失、样本量小、目标口径与合成数据不同，尚不能作为真实世界预测性能证据。

详细结果见 [artifacts/report.md](artifacts/report.md)。

---

## 6. 项目结构

```text
configs/                 模型与 Agent 配置
src/epifoundation/
  agent/                 Agent Runtime、工具、连接器、证据、记忆、治理、生物引擎
  data/                  合成数据、公开数据适配、DataLoader
  models/                时间编码、图编码、机制解码、概率头
  losses.py              预训练、预测、反事实损失
  train.py               预训练、微调、校准、导出
  evaluate.py            基线、指标、预测 CSV、图
  intervention.py        归因、反事实、预算优化
  api.py                 FastAPI 与可选 /agent/run
  static/dashboard.html  无外部前端依赖面板
scripts/                 数据生成、训练、同步、Agent、服务入口
tests/                   模型、API、连接器、治理、Agent 测试
artifacts/               模型、指标、预测、Agent 任务与报告
```

---

## 7. 验证

```bash
python -m pytest
```

当前结果：**102 passed**。覆盖模型、API、连接器、证据、记忆、工具权限、任务规划、治理安全闸、FluSight/Delphi 适配、WIS 评分、锚点解码、集成权重、hybrid 残差分位数、Regime KNN、蒸馏损失、自适应覆盖权重、校准集区间缩放、领域工具、审批编排和 MCP 集成。

---

## 8. 限制与后续工作

- 合成数据不能替代真实疫情和植物病虫害数据；
- 植物病虫害公开时序数据远少于人类传染病，当前植物部分主要使用机制合成数据；
- 反事实识别依赖机制假设和干预标签，不能自动消除未测量混杂；
- 公开 OWID 适配器是简化版，尚未融合 NASA POWER 气象、流动性和作物生育期；
- 需要跨季节、跨区域、跨疾病外部验证和消融实验，才能判断候选创新是否可靠；
- 模型输出应作为研究和情景分析工具，不能替代专业公共卫生和植物保护决策。
