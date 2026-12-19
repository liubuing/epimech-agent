# EpiMech-FM 训练与构建报告

日期：2026-12-18

## 1. 交付物

- `src/epifoundation/`：数据、模型、训练、评估、干预和 API 代码；
- `artifacts/checkpoints/best.pt`：合成多领域最佳模型；
- `artifacts/demo_data.npz`：384 样本合成数据；
- `artifacts/metrics/metrics.json`：合成数据测试指标；
- `artifacts/predictions.csv`：测试集预测；
- `artifacts/forecast.png`：预测图；
- `artifacts/owid_run/`：公开 OWID 管线独立训练结果；
- `README.md`、`RESEARCH.md`、`MODEL_CARD.md`：使用、调研和模型说明。

## 2. 环境

- OS：Windows 10
- Python：3.14.5
- PyTorch：2.12.0+cu130
- GPU：NVIDIA GeForce RTX 3080，20GB
- 训练设备：CUDA

## 3. 合成多领域训练

- 样本：384
- 区域：18（人类 8、动物 5、植物 5）
- 历史：52 周
- 预测：8 周
- 特征：8
- 干预通道：6
- 预训练：8 轮掩码重建
- 微调：30 轮，最佳验证损失 0.07796
- 保角 90% 分位数：0.17416

### 测试指标

| 模型 | MAE | RMSE | WAPE | 区间覆盖 |
|---|---:|---:|---:|---:|
| EpiMech-FM | **0.06455** | **0.10936** | **0.16705** | **0.90725** |
| 持续性预测 | 0.77849 | 0.94623 | 2.01473 | — |
| 仅机制 | 0.06875 | 0.10986 | 0.17792 | — |
| 仅神经残差头 | 0.35187 | 0.43043 | 0.91064 | — |

## 4. 公开数据管线

- 数据：Hugging Face `EPI-Eval/owid-covid`，CC BY 4.0；
- 国家：12；
- 滚动窗口：46；
- 训练：8 轮预训练 + 12 轮微调；
- 测试 MAE：311.16；
- 持续性 MAE：348.88；
- WAPE：0.8909；
- 区间覆盖：0.8802；
- 区间宽度：1393.49。

该运行只验证公开数据适配和训练流程。数据字段缺失、样本量小、目标口径与合成数据不同，因此不将结果作为真实世界性能证据。

## 5. 验证

- `python -m pytest`：**102 passed**；
- 覆盖：模型、API、连接器、证据、记忆、治理安全闸、FluSight 适配、WIS 评分和时间泄漏测试；
- Agent 详细报告见 [agent/report.md](agent/report.md)。
- 本地服务：
  - `GET /health` 返回 `ok`；
  - `GET /demo` 返回 8 周、18 区域、6 干预通道；
  - `GET /` 面板返回 HTTP 200。

## 6. 已知问题

- 公开 OWID 模型性能较弱，需更完整的数据、气象融合和滚动回测；
- 植物病虫害真实传播数据不足；
- 尚未完成真实数据外部验证、消融和因果敏感性分析；
- 合成数据结果不能外推为临床或农业效果。

## 7. 公开数据真实考核

FluSight 2021–22/2022–23 论文固定版本（Zenodo DOI `10.5281/zenodo.12686773`，CC BY 4.0）已完成合成预训练、真实微调、验证早停、独立校准和时间外测试：

- EpiMech-FM：WIS 38.72，MAE 36.22，50/90/95% 覆盖 0.254/0.853/0.955；
- 无预训练消融：WIS 37.52，MAE 33.89；
- 官方 FluSight baseline：WIS 31.35，MAE 7.38；
- 简单 persistence：WIS 8.73，MAE 8.73；
- 配对 relative WIS：1.235，当前模型尚未超过强基线；合成预训练在该任务上未带来改善；
- 锚点残差负消融：校准期快速下降导致 WIS 91.16，默认关闭。

详细协议、指标和负结果见 [../BENCHMARK.md](../BENCHMARK.md)。

OWID 跨数据集补充运行：MAE 17.44，持续性 17.58，WAPE 99.4%，仍是弱压力测试。
