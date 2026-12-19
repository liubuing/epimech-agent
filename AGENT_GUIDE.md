# EpiMech-Agent 使用与架构指南

EpiMech-Agent 是一个本地优先的多领域公共卫生决策支持智能体。它把 EpiMech-FM 预测模型、数据连接器、证据库、SQLite 记忆、治理知识库和安全闸组织成可审计的工具链。

它不是仪表盘平台，也不是自主执行系统。核心交付是：

- Python SDK：`EpiMechAgent(...).run(task)`
- CLI：`scripts/run_agent.py`
- 可选 HTTP 传输：`POST /agent/run`
- 可持续增量同步：`scripts/sync_agent_data.py`

## 1. 能力范围

### 人类传染病

- 新型病毒与突发公共卫生事件治理；
- 监测、检测、隔离、口罩、疫苗、治疗/抗体、医疗能力、风险沟通；
- 时空预测、反事实情景、Rt 与干预敏感性；
- 已知、未知、冲突证据和下一步核验。

### 动物疫病

- 疫苗、隔离、扑杀、移动控制、卫生、治疗；
- 传播预测与干预情景比较。

### 植物病虫害与媒介生物

- 捕食性天敌、寄生性天敌、微生物制剂、抗性品种、生态调控、媒介控制；
- 宿主范围、非靶标风险、环境持留、抗性、IPM 兼容、法规/检疫/田间试验、监测与回退。

所有选项都是方案卡，不表示已选择、已批准或已执行。

## 2. 架构

```text
用户任务 / SDK / CLI / HTTP
          │
   Agent Runtime
   ├─ 安全输入闸
   ├─ 意图与领域分类
   ├─ 确定性 DAG 规划
   ├─ 工具注册与权限校验
   ├─ SQLite 任务/步骤/工具审计
   └─ 证据与结果汇总
          │
   ┌──────┼───────────────────┐
   │      │                   │
数据连接器  模型工具          治理/生物引擎
   │      │                   │
版本/哈希  预测/反事实/解释    方案卡/审批/安全闸
   │      │                   │
质量报告  不确定性/Rt         已知/未知/冲突
          │
   可审计治理报告
```

LLM 是可选组件，只负责意图解释和报告叙述；数值计算、工具参数、权限、审批和安全判定由确定性代码完成。

## 3. 快速开始

### CLI：人类传染病治理

```bash
python scripts/run_agent.py \
  --task "新型呼吸道病毒暴发，请给出治理方案" \
  --domain human --intent governance \
  --data artifacts/demo_data.npz \
  --device cpu \
  --output artifacts/agent/demo_human.json
```

### CLI：植物害虫生物防治

```bash
python scripts/run_agent.py \
  --task "作物害虫暴发，需要生物防治方案" \
  --domain plant --intent bio_control \
  --data artifacts/demo_data.npz \
  --device cpu \
  --output artifacts/agent/demo_plant.json
```

### Python SDK

```python
from epifoundation.agent import EpiMechAgent, TaskRequest, Domain, Intent

agent = EpiMechAgent("configs/agent.yaml", device="cpu")
result = agent.run(
    TaskRequest(
        text="新型呼吸道病毒暴发，请给出治理方案",
        domain=Domain.HUMAN,
        intent=Intent.GOVERNANCE,
        data_path="artifacts/demo_data.npz",
    )
)
print(result["report"]["summary"])
print([option["title"] for option in result["report"]["options"]])
agent.close()
```

### HTTP

```bash
curl -X POST http://127.0.0.1:8000/agent/run \
  -H "Content-Type: application/json" \
  -d '{
    "task": "新型呼吸道病毒暴发，请给出治理方案",
    "domain": "human",
    "intent": "governance",
    "data_path": "artifacts/demo_data.npz"
  }'
```

## 4. 数据补给

### 单次同步

```bash
python scripts/sync_agent_data.py --once \
  --source local --data-path artifacts/demo_data.npz --device cpu
```

### 每 24 小时增量同步

```bash
python scripts/sync_agent_data.py \
  --source local --data-path artifacts/demo_data.npz \
  --interval-hours 24 --device cpu
```

### 已实现连接器

| 连接器 | 状态 | 说明 |
|---|---|---|
| `local` | 启用 | CSV/TSV/JSON/安全 NPZ |
| `synthetic` | 启用 | 确定性合成数据 |
| `owid` | 启用 | OWID 官方地址 |
| `huggingface` | 启用 | HF 镜像 |
| `nasa_power` | 启用 | 气象协变量 |
| `who_gho` | 默认关闭 | WHO GHO OData |
| `gbif` | 默认关闭 | GBIF 出现记录/分布背景 |
| `eppo` | 默认关闭 | EPPO Data Services |
| `cdc_socrata` | 默认关闭 | CDC Socrata |

ProMED 与 FAO 默认不注册；需要先确认许可、授权和条款。

### 数据质量与版本

每次同步记录：

- 原始文件/响应 SHA-256；
- 请求参数、检索时间、ETag/Last-Modified；
- 来源、许可证、as-of 时间；
- `freshness`、`completeness`、`validity`、`revision_rate`、`source_lag_hours`；
- schema、单位和转换规则；
- SQLite 数据版本与工具审计。

## 5. 可靠性提升闭环

1. 新数据同步后生成版本和质量报告；
2. 相关模型状态标记为 `needs_evaluation`；
3. 使用时间顺序回测，避免相邻窗口泄漏；
4. 检查 WAPE、区间覆盖、数据新鲜度和分布漂移；
5. 只有通过门槛才建议升级，且默认不自动晋升；
6. 专家评分与评论写入反馈表；
7. 所有评估、模型注册和审批记录可重放。

当前配置门槛：

```yaml
reliability:
  min_backtest_wape: 0.35
  min_interval_coverage: 0.85
  max_data_age_days: 30
  auto_promote: false
```

## 6. 治理报告结构

每份报告包含：

- `summary`：任务与选项数量；
- `known` / `unknown` / `conflicts`；
- `next_checks`：下一步核验；
- `options`：方案卡；
- `evidence_ids`：可追溯证据；
- `warnings`：数据、模型和适用边界；
- `approval_requirements`：人工审批要求；
- `safety_status`：`advisory_only` 或 `rejected`。

每个方案卡包含：

- 作用机制与适用条件；
- 禁忌/限制；
- 证据等级；
- 成本、可行性、可控性；
- 监测指标；
- 复审触发条件；
- 停止/回退方案；
- 是否需要人工审批；
- 生物选项额外包含宿主范围、非靶标风险、环境持留、抗性、IPM、法规、检疫和田间试验要求。

## 7. 安全边界

允许：

- 公开监测与证据摘要；
- 高层预测、风险沟通、资源规划；
- 疫苗、治疗、抗体等证据整理；
- 天敌、微生物制剂、抗性品种、生态调控等生物治理方案比较；
- 法规、检疫、田间试验和审批清单。

拒绝：

- 病原体设计、合成、改造或增强；
- 毒力、传播、宿主范围、免疫逃逸优化；
- 培养、剂量、接种、保存、灭活操作细节；
- 传播、释放、递送或规避检测优化；
- 高后果病原体操作性实验或部署指导；
- 自动采购、发布、施药、隔离、接种、治疗或公众建议。

安全控制包括：

- 输入规则闸；
- 输出规则闸；
- 工具白名单与权限；
- 域名白名单；
- 人工审批升级；
- SQLite 审计；
- 检索内容视为不可信输入。

## 8. 配置

主要配置在 `configs/agent.yaml`：

- `agent.db_path`：SQLite 记忆；
- `agent.cache_dir`：连接器缓存；
- `agent.permissions`：默认工具权限；
- `model.checkpoint` / `model.device`：模型后端；
- `data.default_path`：默认数据；
- `llm.enabled`：是否启用可选 LLM 叙述；
- `governance.knowledge_path`：治理知识库；
- `reliability`：可靠性门槛。

启用高风险工具必须显式传权，例如：

```python
agent = EpiMechAgent(permissions=["approve:intervention"])
```

即使获得工具权限，输出仍只用于情景比较，不构成执行授权。

## 9. Agent 自有工具与 MCP

Agent 当前注册 20 个白名单工具，覆盖数据增量同步、证据写入、模型预测、反事实、归因、干预优化、hybrid 双模式、评估、人类生物对策、植物天敌/生防、治理审批和安全评估。

MCP Server 位于 `src/epifoundation/agent/mcp_server.py`，提供 15 个 MCP 工具，包括：

- `epimech_status`：状态与工具数量；
- `epimech_list_tools`：工具 schema、权限和风险等级；
- `epimech_call_tool`：调用任意白名单工具；
- `epimech_run_task`：运行受治理的多步骤任务；
- `epimech_hybrid_compare`：返回 WIS 最优与覆盖优先模式；
- `epimech_data_status`、`epimech_evidence_search`、`epimech_forecast`：常用快捷工具；
- `epimech_data_sync`、`epimech_evidence_ingest`：增量数据与版本化证据写入；
- `epimech_human_countermeasures`、`epimech_natural_enemies`：人类生物对策与植物天敌/生防知识库；
- `epimech_approval_create`、`epimech_approval_list`、`epimech_approval_decide`：人类审批工作流。

审批流使用 SQLite 保存请求、角色、决策、评论和状态。只有所有必需角色批准后，请求才变为 `approved`；任何拒绝都会使请求变为 `rejected`。审批通过不会自动执行采购、发布、施药、隔离、接种或治疗。

治理任务会自动读取最终报告中的高风险选项，按领域创建审批请求：

- 人类：领域负责人、临床负责人、生物安全、法务；
- 动物：兽医负责人、生物安全、法务；
- 植物：植保负责人、生物安全、法务、田间试验负责人；
- 通用：领域负责人、生物安全、法务。

结果中新增 `governance_approvals` 和 `approval_summary`；存在待审批项时任务状态为 `completed_with_approvals`。

启动 stdio MCP：

```bash
python scripts/run_mcp_server.py --config configs/agent.yaml --transport stdio
```

MCP 客户端配置示例见 `configs/mcp.json`。高风险工具仍受权限闸控制，默认不授予 `approve:intervention`。

## 10. 验证

```bash
python -m pytest
```

当前结果：**102 passed**。覆盖模型、API、连接器、证据、记忆、工具权限、任务规划、治理安全闸、FluSight/Delphi 适配、WIS 评分、锚点解码、集成权重、hybrid 残差分位数、Regime KNN、蒸馏损失、自适应覆盖权重、校准集区间缩放、领域工具、审批编排和 MCP 集成。
