# System Card: EpiMech-Agent / EpiMech-FM v0.2.0

## 概述

- **系统名称**：EpiMech-Agent（多领域公共卫生智能体）
- **核心模型**：EpiMech-FM（Mechanism-constrained Epidemic Foundation Model）
- **版本**：Agent 0.3.0 / 模型 0.1.0
- **类型**：本地优先、可审计、可审批的公共卫生决策支持智能体
- **领域**：人类传染病、动物疫病、植物病虫害与媒介生物
- **开发语言**：Python / PyTorch / FastAPI / SQLite
- **许可**：MIT

EpiMech-Agent 通过白名单工具调用模型、数据连接器、证据库和治理知识库。LLM 仅为可选叙述组件，不承担数值计算、权限判定或最终决策。

## 预期用途

- 研究多区域、多提前期疫情/虫情概率预测；
- 研究共享时空表示在不同疾病和植物病虫害之间的迁移；
- 研究传播机制、Rt、空间传播注意力和干预敏感性；
- 在明确假设下比较防治情景和预算方案；
- 作为教学和可复现工程基线。

## 不预期用途

- 不用于临床诊断、治疗建议、检疫决策或自动施药；
- 不用于替代公共卫生、动物防疫或植物保护专业人员；
- 不把合成数据指标当作真实世界效果证据；
- 不把反事实模拟当作已识别的因果效应；
- 不用于在缺乏本地校准和外部验证的地区做高风险决策。

## 输入

- `history`：`[time, regions, features]`，包含观测负担、气象、流动性、宿主易感性、报告能力和控制负担；
- `future_interventions`：`[horizon, regions, controls]`；
- `static`：`[regions, static_features]`，包含领域 one-hot 和静态区域特征；
- `adjacency`：`[regions, regions]`，空间邻接/传播网络；
- `domains`：`0=human, 1=animal, 2=plant`。

## 输出

- 未来多提前期 0.1/0.5/0.9 分位数；
- 保角校准后的预测区间；
- SEIR/SEI 潜状态、传播率、潜伏率、恢复/清除率、报告率；
- Rt 近似；
- 时间注意力、空间注意力、干预敏感性和留一干预效应；
- 预算约束干预 Pareto 前沿。

## 人类传染病干预

检测、隔离、口罩、疫苗、移动性管理、治疗。

## 动物疫病干预

疫苗、隔离、扑杀、移动控制、卫生、治疗。

## 植物病虫害干预

化学防治、生物防治、抗性品种、卫生清除、媒介控制、水肥管理。

## 训练数据

### 合成多领域数据

- 384 样本、18 区域、52 周历史、8 周预测；
- 人类/动物/植物三域；
- 空间 SEIR/SEI、季节性气象、报告延迟、右截尾、防治冲击和反事实样本。

### 公开数据适配

- Hugging Face `EPI-Eval/owid-covid`，CC BY 4.0；
- 12 国、46 个滚动窗口；
- 目标为周病例数（千人），不是 SEIR 患病率；
- 公开数据运行不含真实反事实标签。

## 评估

### 合成数据测试集

| 指标 | 数值 |
|---|---:|
| MAE | 0.0645 |
| RMSE | 0.1094 |
| WAPE | 16.7% |
| 90% 区间覆盖 | 90.7% |
| 90% 区间宽度 | 0.3521 |

持续性基线 MAE 为 0.7785，仅机制基线为 0.0687，仅神经残差头为 0.3519。

### OWID 公共管线测试

| 指标 | 数值 |
|---|---:|
| MAE | 311.16 |
| 持续性 MAE | 348.88 |
| WAPE | 89.1% |
| 区间覆盖 | 88.0% |
| 区间宽度 | 1393.49 |

该结果只证明管线可运行，不能作为真实世界预测性能证据。

## 训练环境

- Python 3.14.5
- PyTorch 2.12.0+cu130
- NVIDIA GeForce RTX 3080，20GB
- 8 轮掩码预训练 + 30 轮合成数据微调

## 局限

- 植物病虫害真实传播时序数据不足，当前植物部分主要依赖合成数据；
- 公开 OWID 适配器字段和尺度经过简化，尚未融合气象、流动性和作物生育期；
- 机制参数和干预效应依赖合成先验，真实数据上需要重新校准；
- 反事实预测依赖无未测量混杂和机制正确等假设；
- 模型尚未完成跨季节、跨区域、跨疾病外部验证和消融实验；
- 预测区间在分布外事件、新发传染病和极端气候下可能失效。

## 伦理与风险

- 输出可能被误用为确定性决策依据，应在界面和文档中持续保留风险提示；
- 干预优化只应用于情景比较，需由专业人员结合成本、可行性和伦理审查；
- 使用真实数据时应遵守数据许可、隐私和生物安全要求。

## Agent 工具与数据

- 工具：`data.status`、`data.sync`、`evidence.search`、`epi.forecast`、`epi.counterfactual`、`epi.explain`、`epi.optimize`、`evaluation.backtest`、`bio.options`、`governance.compose`、`risk.assess`。
- 连接器：本地文件、合成数据、OWID、Hugging Face、NASA POWER；WHO GHO、GBIF、EPPO、CDC Socrata 默认关闭。
- 记忆：SQLite 任务、步骤、工具调用、产物、反馈、模型注册和数据版本。
- 证据：来源、定位、版本、哈希、检索时间、as-of、许可证、支持/反对结论和置信度。

## Agent 可靠性机制

- 数据同步记录 SHA-256、ETag/Last-Modified、来源和许可证；
- 数据质量报告新鲜度、完整性、有效性、修订率和来源滞后；
- 新数据将模型标记为 `needs_evaluation`；
- 时间顺序回测避免相邻滚动窗口泄漏；
- 模型晋升默认关闭，必须人工审批；
- 所有工具调用和报告持久化，可审计和重放。

## Agent 安全边界

- 仅支持高层监测、预防、防护、诊断/治疗证据摘要和治理比较；
- 拒绝病原体设计、合成、增强、培养/剂量/操作条件、传播优化和扩散指导；
- 生物防治仅输出宿主范围、非靶标风险、环境持留、抗性、IPM、法规、检疫、田间试验和回退方案；
- 不自动执行采购、发布、施药、隔离、接种、治疗或公众建议；
- 高风险方案必须由领域负责人、生物安全和法务人工审批。

## Agent 验证

- `python -m pytest`：102 passed；
- Agent 注册 20 个自有工具，MCP Server 暴露 15 个工具；
- 治理任务会自动识别审批选项并创建多角色审批请求，任务状态为 `completed_with_approvals`；
- MCP stdio 联调通过：工具发现、状态查询、Delphi 2024 高风险覆盖优先模式、人类对策查询和审批创建成功；
- 人类传染病治理任务：8 个方案卡、8 个证据 ID、8 项审批要求；
- 植物害虫生物防治任务：6 个生物治理方案卡；
- 危险请求：被安全闸拒绝；
- 本地 API：`POST /agent/run` 返回 `advisory_only` 报告。

## 公开数据真实考核

FluSight 2021–22/2022–23 论文固定版本，53 个州/DC/PR/VI 地点，23 个分位数，1–4 周预测，独立校准与时间外测试：

- EpiMech-FM：WIS 38.72，MAE 36.22，90% 覆盖 0.853；
- 无预训练消融：WIS 37.52，MAE 33.89；
- 官方 FluSight baseline：WIS 31.35，MAE 7.38；
- 简单 persistence：WIS 8.73，MAE 8.73；
- 配对 relative WIS：1.235，**模型尚未超过强基线**；合成预训练未带来改善；
- 锚点残差负消融：校准期快速下降导致锚点误差大，WIS 91.16，默认关闭。
- 校准 Regime 消融：pooled calibration WIS 129.64，relative scaling 38.58，log-space 43.69；默认绝对校准 WIS 38.72。
- 多季节 Delphi HHS（下降期 validation）：主模型 WIS 121.43，persistence 65.48；hybrid WIS 42.32，已优于 persistence。
- Delphi 滚动下降季节：2022–23/2023–24 hybrid WIS 13.38/42.32，均值 27.85；teacher 均值 78.67，persistence 均值 37.08。hybrid 平均更优，但覆盖仍不足。
- 校准集区间缩放：Delphi 2023–24 90%/95% 覆盖 0.963/0.986，但 WIS 68.30；作为可靠性优先的可选模式。
- 双模式 hybrid：同时输出 WIS 最优与覆盖优先配置；Delphi 2023–24 分别为 WIS 42.32/覆盖 0.649 与 WIS 68.30/覆盖 0.963。
- persistence 集成：验证集选择权重 0.5；无校准 WIS 20.58 但覆盖严重不足，校准后 WIS 53.74；默认关闭。
- distributional persistence hybrid：FluSight WIS 27.32、relative WIS 0.871，但 90% 覆盖 0.431；Delphi 下降期 validation 下 WIS 42.32、90% 覆盖 0.649。Delphi 默认使用该 hybrid。
- Regime KNN：FluSight WIS 55.10、Delphi WIS 158.20，未超过 hybrid 或 persistence，仅作为负结果保留。
- Hybrid 蒸馏：FluSight 学生 WIS 28.71、90% 覆盖 0.414；Delphi 下降期 validation 下学生 WIS 100.12、90% 覆盖 0.257，仍不替代显式 hybrid。
- Coverage-aware 蒸馏：FluSight WIS 34.84、90%/95% 覆盖 0.938/0.998；Delphi WIS 134.95，过强惩罚导致点预测恶化。仅作为可选分支。
- 自适应覆盖权重：FluSight WIS 29.54、90%/95% 覆盖 0.843/0.981；Delphi 下降期 validation 下 auto 学生 WIS 100.12、覆盖仍不足。Delphi 默认仍使用显式 hybrid。

该负结果已记录在 `BENCHMARK.md`，不将合成数据指标或 Agent 指标包装成真实世界效果。

OWID 补充压力测试：MAE 17.44，持续性 17.58，WAPE 99.4%，仅作为弱跨疾病压力测试。
