# DL-VAE · ICML 2027 实验工程

**2026-12-10 更新**　当前研究入口为 [四数据集实验说明](docs/PANEL_2027.md)，实测结果见 [本机研究报告](docs/ICML2027.html)。在项目根目录使用已有 PyTorch 环境执行 `./scripts/reproduce_panel.ps1`，默认写入新的复现实验目录，不安装依赖。已完成的权重、逐窗口分数、切分和汇总保存在 `runs/panel_20261210/`。请勿将包含本机路径的工程直接作为匿名附件。

本轮新增历史影响有界的条件 DL-VAE 与持续异常评分。后者是查看 CICIDS2017 后设计的探索性方案。四套数据均不使用攻击标签训练模型，按族分析只覆盖测试段实际出现的类别。尚不支持液态模块普遍优于简单方法或跨域误报可控的结论。

## 历史版本 ACED-DL-VAE

以下为 TensorFlow 原型的历史说明。旧配置中的顺序可为行号，时间含义取决于原文件。旧版配置、安装示例和早期自检结果不适用于上述 PyTorch 实验。

本目录是从本机 `D:\model code\DLDGT\dlvae` 中的 DL-VAE/LiquidVAE 基线出发建立的独立研究工程。它保留了可重复比较的 `LegacyDLVAE`，同时修复原实现中长度为 1 的伪时序、全数据拟合缩放器、随机逐行切分、测试攻击参与生成、硬编码路径及单次运行等问题。

新方法暂名 **ACED-DL-VAE**（Attributed, Conformal, Environment-Disentangled DL-VAE）。它是一个研究原型，不把“代码存在”表述成“论文一定接收”，也不把合成样本称为真实零日攻击。是否达到 ICML 水平必须由预注册协议下的真实多种子结果、强基线和统计检验决定。

## 方法变化

- 对同一 capture 内的真实多记录窗口建模，时间间隔直接控制稳定的 liquid 状态衰减；不再把一条表格记录 reshape 成 `(1, features)` 后声称获得时序依赖。
- 使用缺失感知的 49 维语义模式统一 CICIDS2017、CSE-CIC-IDS2018、CIC-UNSW-NB15 与 CIC-IoT-2023；源数据没有的坐标保留 mask，不把缺失误当作 0。
- 用可学习混合高斯先验表达多模态正常行为，并用重尾 Student-t 解码似然降低极端流量值的支配作用。
- 训练目标包含遮蔽一致性、跨环境潜变量矩匹配、连续状态平滑和“已知攻击高于良性”的排序项；留出的攻击族从不进入训练。
- 阈值只由独立良性校准集确定，使用有限样本 split-conformal 次序统计量，并输出 p 值与良性误报率置信区间。
- 输出逐特征异常证据、梯度证据及受约束的反事实；协议字段（如 protocol）默认不作为可连续修改的反事实变量。

## 工程结构

```text
configs/                 可复现实验配置
docs/                    方法、实验协议和投稿就绪审计
scripts/                 数据审计、多种子、消融和单次运行入口
src/dlvae_icml/
  data.py                四个 IDS 数据集与通用 NPZ 适配器
  splits.py              时间、留一攻击族和跨数据集切分
  model.py               ACED-DL-VAE 与 LegacyDLVAE
  training.py            无泄漏训练和早停
  calibration.py         共形阈值与 p 值
  explain.py             特征证据、梯度和反事实
  baselines.py           PCA、Isolation Forest、OCSVM、legacy DL-VAE
tests/                   模式、切分、校准、模型和端到端测试
```

## 快速验证

在本目录执行：

```powershell
D:\Users\xlq\Miniconda3\envs\tensorflow\python.exe -m pip install -e .
D:\Users\xlq\Miniconda3\envs\tensorflow\python.exe -m pytest
D:\Users\xlq\Miniconda3\envs\tensorflow\python.exe scripts\run_experiment.py --config configs\quick_synthetic.json
```

若现有环境尚未安装 pytest，可先运行无额外测试依赖的 `scripts\self_check.py`；它会检查共形次序统计量、留一攻击族泄漏、窗口边界、缺失感知缩放以及 liquid/GRU 两种前向路径。

真实数据单次运行：

```powershell
D:\Users\xlq\Miniconda3\envs\tensorflow\python.exe scripts\audit_data.py --config configs\leave_one_family_cicids2017.json
D:\Users\xlq\Miniconda3\envs\tensorflow\python.exe scripts\run_experiment.py --config configs\leave_one_family_cicids2017.json
```

五个随机种子与消融：

```powershell
D:\Users\xlq\Miniconda3\envs\tensorflow\python.exe scripts\run_multiseed.py --config configs\leave_one_family_cicids2017.json --seeds 11,22,33,44,55
D:\Users\xlq\Miniconda3\envs\tensorflow\python.exe scripts\make_ablation_configs.py --base configs\cross_dataset_full.json --output configs\ablations
```

每次运行会保存解析后的配置、数据覆盖审计、预处理统计量、最佳权重、逐窗口预测、总体/逐攻击族指标、训练曲线、特征证据、反事实和运行环境清单。

`train.device` 可取 `cpu`、`gpu` 或 `auto`。当前机器的 TensorFlow 编译目标需要 cuDNN 8.2.1，而已加载运行库为 8.0.5；`quick_synthetic.json` 因此显式使用 CPU。正式 GPU 实验前应安装与该 TensorFlow 构建匹配的 CUDA/cuDNN，并把配置改为 `gpu` 或 `auto`。

## 通用 NPZ 接口

为避免论文只对网络流量成立，`data.py` 支持通用时序异常数据。NPZ 至少包含二维 `x` 和二元 `y`；可选 `mask`、`family`、`domain`、`group`、`time`、`feature_names`。因此可在取得各自合法数据后加入 SMD、SMAP/MSL、SWaT/WADI 或其他非网络领域基准，而不改变模型代码。

## 研究边界

当前代码给出了严谨实验的基础设施，但尚不能替代以下证据：全部攻击族的留一评估、每个数据集至少五种子、现代深度时序基线的相同切分复现、捕获级配对统计检验、计算/内存曲线、解释忠实度人工或干预验证，以及对共形交换性在概念漂移下失效的分析。完整清单见 `docs/EXPERIMENT_PROTOCOL.md` 与 `docs/REVIEW_READINESS.md`。

本机已完成的编译、自检、四数据适配审计和真实 CICIDS2017 smoke 结果记录在 `docs/VALIDATION_REPORT.md`。该报告同时保留了表现很差的 held-out 结果，防止把工程冒烟测试误包装成论文证据。

## 理论来源与实现关系

VAE 的重参数化与 ELBO 来自 [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)；连续时间门控的设计动机来自 [Liquid Time-constant Networks](https://ojs.aaai.org/index.php/AAAI/article/view/16936)；不规则/部分观测时序的对照应包含 [Neural CDE](https://proceedings.neurips.cc/paper/2020/hash/4a5876b450b45371f6cfe5047ac8cd45-Abstract.html)；事件序列异常检测中的有限样本误报控制可参照 [CADES](https://proceedings.mlr.press/v267/zhang25dn.html)。本工程没有复制这些论文的代码，具体组合与实验假设必须通过消融证明，而不能仅靠引用宣称创新。
