# 调研报告：传染病与病虫害传播影响模型

调研日期：2026-12-18。本文区分“可复现开源实现”“前沿论文方法”和“候选创新”，不把未核实项目或名称相似的单细胞模型当作流行病学依据。

## 1. Hugging Face

### 1.1 直接相关的疫情预测模型

| 模型/数据集 | 链接 | 任务与架构 | 许可证 | 判断 |
|---|---|---|---|---|
| Sri Lanka dengue forecast | <https://huggingface.co/manthilaffs/sri-lanka-dengue-forecast> | 25 区、周度、1–4 周登革热；H1 Ridge，H2–H4 LightGBM；含权重、特征清单、校验和、固定 revision | Apache-2.0 | 最直接可用的疫情预测模型；原始研究数据未公开，完整重训不可复现 |
| CDC ensemble forecast archive | <https://huggingface.co/datasets/HHS-Official/cdc-covid-19-cases-and-deaths-ensemble-forecast-ar> | 美国全国/州/县病例与死亡观测、点预测和区间预测 | CC BY 4.0 | 官方数据资产，适合概率预测和集合评估；已停止更新 |
| EPI-Eval OWID COVID | <https://huggingface.co/datasets/EPI-Eval/owid-covid> | 238 个 location，2020–2024，约 39.7 万行 | CC BY 4.0 | 适合跨国时序预训练；本演示实际使用该镜像 |
| Provisional influenza/pneumonia deaths | <https://huggingface.co/datasets/HHS-Official/provisional-death-counts-for-influenza-pneumonia-a> | 周度、多年龄组流感/肺炎/COVID 死亡 | 未标注 | 小数值抑制和缺失处理需额外注意 |

### 1.2 植物病害/虫害模型

| 模型/数据集 | 链接 | 任务 | 许可证 | 判断 |
|---|---|---|---|---|
| Swin Tiny PlantDisease | <https://huggingface.co/gianlab/swin-tiny-patch4-window7-224-finetuned-plantdisease> | 15 类叶片病害分类 | Apache-2.0 | 有权重和训练说明；不是传播预测 |
| MobileNetV2 Plant Disease | <https://huggingface.co/linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification> | PlantVillage 38 类分类 | other | 可下载，但许可和复现信息不足 |
| DETR-ResNet50 Plant Disease | <https://huggingface.co/susnato/detr-resnet-50_finetuned-plant_disease_detection_processed> | 病害检测 | Apache-2.0 | 训练数据和标签集合未知，仅作架构参考 |
| PlantDoc classification | <https://huggingface.co/datasets/Project-AgML/plant_doc_classification> | 2,569 图、28 类 | CC BY-SA 4.0 | 静态图像分类，不是时空传播 |
| PlantDoc detection | <https://huggingface.co/datasets/Project-AgML/plant_doc_detection> | 2,346 图、8,435 框 | 未标注 | 使用前需核上游许可 |

**结论**：Hugging Face 上没有现成的“传染病 + 植物病虫害传播影响预测基础模型”。疫情方向官方数据强于官方模型；植物方向主要是图像分类/检测。

## 2. GitHub

| 项目 | 链接 | 类型 | 许可证 | 可借鉴点 |
|---|---|---|---|---|
| EpiNow2 | <https://github.com/epiforecasts/EpiNow2> | renewal equation + Stan 贝叶斯 | MIT + additional | 报告延迟、右截尾、nowcasting、Rt |
| Covasim | <https://github.com/InstituteforDiseaseModeling/Covasim> | 个体 ABM | MIT | 接触网络、疫苗、检测、隔离、情景扫描 |
| OpenABM-Covid19 | <https://github.com/BDI-pathogens/OpenABM-Covid19> | 城市尺度 ABM | GPL-3.0 | 家庭/工作场所网络、数字接触追踪 |
| EpiModel | <https://github.com/statnet/EpiModel> | 随机网络传染病模型 | GPL-3.0 | 动态网络、敏感性分析 |
| EpiEstim | <https://github.com/mrc-ide/EpiEstim> | Rt 估计 | GPL-3.0 | 序列间隔、Rt 不确定区间 |
| EpiDeep | <https://github.com/epideep/source> | KDD 2019 深度疫情预测 | NOASSERTION | 季节曲线嵌入、峰值/起点多任务 |
| EpiForecaster | <https://github.com/lewis-k-s/EpiForecaster> | Transformer + 可微 SIRD + 移动性图 | 记录不一致 | 机制—神经混合、多观测头；成熟度低 |
| Graph WaveNet | <https://github.com/nnzhan/Graph-WaveNet> | 图时空预测 | MIT | 自适应邻接、多尺度时空卷积 |
| MTGNN | <https://github.com/nnzhan/MTGNN> | 多变量图神经网络 | MIT | 自适应图学习、多步预测 |
| DCRNN | <https://github.com/liyaguang/DCRNN> | 扩散卷积 RNN | MIT | 有向图扩散、编码器—解码器 |
| Time-Series-Library | <https://github.com/thuml/Time-Series-Library> | PatchTST/iTransformer/TimesNet 等 | MIT | 现代时序骨干和统一数据管道 |
| epifitter | <https://github.com/emdelponte/epifitter> | 病害进展曲线 | 需核验 | logistic/Gompertz/Richards、AUDPC |
| epiphy | <https://github.com/suzannetoub/epiphy> | 植物病害流行病学 R 包 | 需核验 | 病害进展和流行病学指标 |
| Mesa | <https://github.com/projectmesa/mesa> | 通用 Python ABM | BSD-3-Clause | 空间网格、调度器、实验运行器 |

**结论**：现有开源资产强在“实时统计预测、ABM 干预评估、通用时空深度学习、病害曲线分析”，缺少把三者统一起来并支持跨领域迁移的基础模型。

## 3. Nature/Science 系列前沿证据

### 3.1 已完整核实的代表工作

#### Dante：多层空间概率流感预测

- 论文：*Multiscale influenza forecasting*，Nature Communications，2021。
- DOI：<https://doi.org/10.1038/s41467-021-23234-5>
- 全文：<https://pmc.ncbi.nlm.nih.gov/articles/PMC8137955/>
- 代码：<https://github.com/lanl/Dante>
- 架构：分层贝叶斯模型，州级潜变量 logit 分解为全国、州、季节和州—季节交互，再按人口权重聚合到区域/全国。
- 借鉴：多尺度一致性、概率预测、分层结构。
- 局限：依赖历史季节结构，不显式建模交通、行为、变异或干预。

#### AMM–PatchSim：移动性网络 + SEIR

- 论文：*Forecasting influenza activity using machine-learned mobility map*，Nature Communications，2021。
- DOI：<https://doi.org/10.1038/s41467-021-21018-5>
- 全文：<https://pmc.ncbi.nlm.nih.gov/articles/PMC7873234/>
- 代码：<https://github.com/NSSAC/AMMFluForecasting>、<https://github.com/NSSAC/PatchSim>
- 架构：机器学习估计移动性网络，输入确定性斑块 SEIR，再用贝叶斯重要性采样校准。
- 借鉴：数据驱动空间耦合 + 机制动力学 + 概率校准。
- 局限：原始 Google AMM 数据不公开，移动性样本代表性有限。

#### FluSight：多模型实时预测评估

- 论文：*Evaluation of FluSight influenza forecasting in the 2021–22 and 2022–23 seasons...*，Nature Communications，2024。
- DOI：<https://doi.org/10.1038/s41467-024-50601-9>
- 全文：<https://pmc.ncbi.nlm.nih.gov/articles/PMC11282251/>
- 数据：<https://github.com/cdcepi/Flusight-forecast-data>
- 架构：多团队统计、机制、机器学习混合预测，按分位数取中位数集成，统一 WIS/区间覆盖评估。
- 借鉴：滚动原点、概率评分、集成与模型档案。
- 局限：转折点和长提前期仍是难点，区间常过窄。

### 3.2 已核实题录、但未据此推断全文细节

| 标题 | 期刊/年份 | DOI | 判断 |
|---|---|---|---|
| *Machine learning for data-centric epidemic forecasting* | Nature Machine Intelligence, 2024 | <https://doi.org/10.1038/s42256-024-00895-7> | 数据驱动疫情预测前沿，不等于基础模型 |
| *Advancing real-time infectious disease forecasting using large language models* | Nature Computational Science, 2025 | <https://doi.org/10.1038/s43588-025-00798-6> | LLM 用于实时疫情预测的新兴信号 |
| *A disease-agnostic approach to ensemble learning for infectious disease forecasting* | Nature Communications, 2026 | <https://doi.org/10.1038/s41467-026-70937-8> | 跨疾病泛化最值得跟进，尚不能确认统一基础模型 |
| *PlantCLR: contrastive self-supervised pretraining for generalizable plant disease detection* | Scientific Reports, 2026 | <https://doi.org/10.1038/s41598-026-45684-x> | 植物病害自监督预训练，但任务是检测 |
| *AgroDualNet: a dual deep learning-based crop disease forecasting and fruit ripening detection* | Scientific Reports, 2026 | <https://doi.org/10.1038/s41598-026-49002-3> | 题录与病害预测相关，需读全文核实 |

### 3.3 研究空白判断

- 未找到可核实的 `EpiGraphGPU` 论文或实现。
- 未找到 Nature/Science 系列中已确立的“统一流行病学时空基础模型”。
- 未找到充分证据支持的全球跨疾病、跨人类—动物—植物泛化预测基础模型。
- 植物病害领域的主要缺口是：从图像分类转向可验证的时空传播、跨区域泛化和提前量预测。

## 4. 排除项

- `EpiFoundation`：已核实为单细胞 scATAC-seq 基础模型（<https://github.com/UCSC-VLAA/EpiFoundation>），与流行病学无关。
- `EpiGraphGPU`：Crossref、GitHub、arXiv、Europe PMC 均未找到可核实一手来源。
- `EPIFORGE`：未找到与传染病建模相符的可核实论文或官方仓库。
- Hugging Face 上若干空模型卡、空 README、训练数据为 `None` 或仅做 SIR 知识问答的项目，不进入核心依据。

## 5. 从前沿证据到 EpiMech-FM 的映射

| 前沿证据 | EpiMech-FM 设计 |
|---|---|
| Dante 的分层概率预测 | 多区域共享编码器 + 分位数头 + 保角校准 |
| AMM–PatchSim 的移动性—机制耦合 | 图注意力空间耦合 + 可微 SEIR/SEI |
| FluSight 的概率评估 | 滚动原点、WAPE/MAE/RMSE、区间覆盖、基线对照 |
| EpiNow2 的延迟/右截尾 | 合成数据注入报告延迟和右截尾；真实数据适配器预留 |
| Covasim 的干预模块 | 领域防治向量、非负干预效应、反事实一致性 |
| EpiDeep 的季节嵌入 | Patch Transformer + 领域/静态嵌入 |
| epifitter/epiphy 的病害进展 | 植物病虫害 SEI/去除项和发生曲线输出 |
| 通用时序基础模型范式 | 多领域掩码预训练 + 下游微调 |

## 6. 候选创新与验证要求

EpiMech-FM 的创新是以下可检验假设的组合，不预先宣称已达到世界领先：

1. **跨领域共享表示 + 领域机制解码**能否同时改善人类传染病和植物病虫害的小样本迁移；
2. **非负干预效应 + 反事实一致性**能否比纯黑箱模型提供更可靠的情景比较；
3. **机制轨迹 + 概率残差 + 保角校准**能否在保持可解释性的同时获得校准良好的区间；
4. **预算约束 Pareto 优化**能否在真实防治成本下产生可解释的方案集合。

必须通过以下验证才能确认：

- 真实人类传染病数据上的跨季节、跨区域回测；
- 真实植物病虫害发生/扩散数据上的跨作物、跨区域回测；
- 与 EpiNow2、SEIR、PatchTST、Graph WaveNet 等强基线比较；
- 干预标签质量、未测量混杂和机制假设的敏感性分析；
- 消融实验：去掉机制头、去掉干预约束、去掉图编码、去掉预训练。

## 7. Agent 化与数据治理参考

- Ollama 工具调用官方流程：<https://docs.ollama.com/capabilities/tool-calling>
- vLLM OpenAI 兼容服务：<https://docs.vllm.ai/en/latest/serving/online_serving/>
- WHO 健康领域 AI 伦理治理：<https://www.who.int/publications/i/item/9789240084759>
- W3C PROV 来源追溯：<https://www.w3.org/TR/prov-overview/>
- OWASP GenAI Top 10：<https://genai.owasp.org/llm-top-10/>

Agent 化采用“确定性后端 + 可选小型 LLM + 白名单工具 + 版本化数据 + 人工审批”，不让 LLM 直接执行工具或承担数值计算。公开数据接口的实际状态：

- WHO GHO OData、GBIF、EPPO Data Services、CDC Socrata 已确认入口；
- NASA POWER 已实测可用；
- OWID 可通过官方 CSV 或 Hugging Face 镜像获取；
- WHO DON 未找到稳定官方 API/RSS；
- ProMED 无官方 API，版权归 ISID，不默认自动抓取；
- FAO/FAOSTAT 需确认账号与授权；
- GLEAM 作为离线模型组件，不作为实时数据源。

## 8. 已下载并考核的数据

- FluSight 2021–22/2022–23：Zenodo DOI `10.5281/zenodo.12686773`，CC BY 4.0，已用于主真实考核；
- OWID COVID compact：<https://catalog.ourworldindata.org/garden/covid/latest/compact/compact.csv>，已修复时间泄漏并用于补充压力测试；
- AMM-FluForecasting：<https://github.com/NSSAC/AMMFluForecasting>，MIT，已审计 NJ 监测数据并计算 persistence 基线；
- Dante：<https://github.com/lanl/Dante>，BSD-3-Clause，已审计 `dat.Rdata`；环境缺少 R/JAGS，未执行模型。

