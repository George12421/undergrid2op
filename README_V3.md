# Grid2Op36 Causal Inference Project — V3

本版本以用户上传的完整 V2 源码为基础，新增十轮准静态级联预测、Grid2Op 原始 Chronics 未来十步预测、级联树自适应扩展、工况可行性扫描，以及 CFCRS 综合风险评分。

V3 使用独立的 `output_v3/` 目录，不覆盖 V2 的数据、模型或图像结果。

---

## 1. V3 研究任务定义

V3 将“未来十步”拆成两个独立任务，不混合标签：

### Task A：未来十轮准静态 AC 级联传播

- 输入：初始故障前的电网状态 + 初始故障线路 one-hot 标记。
- 初始故障后，按 `rho >= 1.0` 搜索过载线路。
- 每次只切除一条候选线路，重新计算 AC 潮流，再继续搜索。
- `max_depth=11` 表示初始故障线路 + 最多十轮后续线路故障。
- 终端候选线路如果切除会导致孤岛，或切除后 AC 潮流不收敛，都会被计入终端故障事件。
- 搜索树先使用100个叶节点上限；若截断，则只对该样本重新搜索并逐步扩大到300、900、2700，最后到 `max_leaves_ceiling`（默认3000）。
- 达到最大搜索上限仍未完成时，保留已经观测到的下界，并标记右删失；不再直接丢弃样本。

这仍然是准静态 AC 级联树，不是电磁暂态保护仿真，也不自动模拟 AGC 或主动负荷切除。

### Task B：原始 Grid2Op Chronics 未来十个时间步

- 训练和测试均使用各自独立 Chronics ID 的自然运行状态。
- 在一个原始运行快照上施加初始线路故障。
- 使用 `env.copy()` 克隆当前环境，再用 `env.step()` 推进最多十个真实 Chronics 时间步。
- 统计初始故障线路以外的新增线路跳闸事件。
- 初始故障动作本身触发的其他线路跳闸也会计入；所选初始故障线路本身不计入新增跳闸数。
- 如果在十步之前发生 Game Over 或 Chronics 结束，标记为不完整/右删失，不把已观测的故障数伪装成完整十步标签。

### 两个任务的数据集必须分开生成和训练

| 任务 | 训练数据 | 独立测试数据 |
|---|---|---|
| 十轮级联树 | 受控工况（controlled）+ train Chronics | 原始自然工况（raw）+ test Chronics |
| 十步 Chronics | 原始自然工况（raw）+ train Chronics | 原始自然工况（raw）+ test Chronics |

这样不会把人为静态注入后的工作点，误当成未来真实 Chronics 时间序列。

---

## 2. 关键负荷：Grid2Op 不提供语义标签

`l2rpn_neurips_2020_track1_small` 有37个负荷，其中部分是与外部电网互联的等效功率点。Grid2Op 提供负荷编号、名称、所属变电站以及 P/Q 等信息，但不提供医院、通信中心、一级/二级重要用户等关键负荷语义标签。

因此 V3 不会按负荷大小自动猜测关键负荷。

运行：

```bash
python run_pipeline.py v3-inspect-loads --out output_v3
```

会生成：

- `output_v3/load_inventory.csv`：负荷编号、名称、所属变电站、参考 P/Q、有功功率正负标记。
- `output_v3/critical_loads.csv`：用户编辑的关键负荷配置模板。

`critical_loads.csv` 列：

| 字段 | 含义 |
|---|---|
| load_id | Grid2Op 零起始负荷编号 |
| is_critical | 是否关键负荷，1为关键、0为普通 |
| critical_weight | 关键程度权重，必须大于0 |
| critical_level | 用户自行填写的一级/二级等等级 |
| notes | 负荷用途、来源或备注 |

请根据真实网架资料填写，不要仅凭 `load_p` 大小推断关键负荷。参考功率为负的负荷可能代表外部互联，不应未经核实就列为用户侧关键负荷。

**如果没有任何关键负荷被标记，V3 仍会生成线路跳闸数和总负荷损失标签，但关键负荷损失及完整 CFCRS 评分会标记为无效，不会错误地填成0。**

---

## 3. CFCRS 综合风险评分

暂定名称：Cascading Failure Comprehensive Risk Score（CFCRS）。

三个组成量：

1. `N10`：初始故障之后未来十轮/十步的新增线路跳闸事件数，不包含所选初始故障线路。
2. `P_loss`：终端未供电有功功率估计值，单位 MW；归一化为初始正负荷总量的比例。
3. `P_critical_loss`：关键负荷加权未供电功率占关键负荷加权参考功率的比例。

评分：

\[
S_{\mathrm{CFCRS}} =
100\left[
0.2\min\left(\frac{N_{10}}{10},1\right)
+0.4 I_{\mathrm{load}}
+0.4 I_{\mathrm{critical}}
\right]
\]

初始风险等级：

- 安全：`S < 20`
- 预警：`20 <= S < 50`
- 紧急：`S >= 50`

0.2/0.4/0.4权重、10条线路参考值及20/50阈值均为**V3初始研究参数**，不是 Grid2Op 或 IEEE 的强制标准；应在实验中进行敏感性分析和阈值校准。

### 负荷损失的估计边界

Grid2Op 该环境不会自动提供一个可直接用于所有孤岛场景的“实际切负荷 MW”标签。V3 当前使用透明的组件有功平衡估计：

- 根据跳闸后的线路拓扑划分连通分量；
- 对每个分量计算正负荷、发电机出力和负荷侧负注入；
- 对存在功率缺额的分量，按正负荷比例分配未供电功率；
- 对已经断开的负荷母线，计入其正负荷。

这是一种准静态组件功率平衡代理量，不是 AC OPF 最优切负荷结果，也不是 Grid2Op 内置的实际 load-shedding 观测。报告和论文必须保留这个限定。若后续需要严格的实际失负荷量，应增加带负荷切除/孤岛平衡策略的潮流或优化仿真。

---

## 4. V3 项目准备

建议 PyCharm 使用 Python 3.10/3.11，安装：

```bash
pip install -r requirements.txt
```

### 第一步：从 V2 复制必要因果矩阵和场景划分

默认 V2 输出目录为 `output/gnn_v2_expanded`：

```bash
python run_pipeline.py v3-prepare --source-out output/gnn_v2_expanded --source-split output/gnn_v2_expanded/chronics_split_expanded.json --out output_v3
```

复制内容：
- `causal_results_csv/mask_0.5`
- `causal_results_csv/mask_1`
- `grid_metadata.json`
- `chronics_split_expanded.json`，在 V3 中保存为 `chronics_split_v3.json`

如果你的 V2 输出路径不同，请修改 `--source-out` 和 `--source-split`。V3 会检查已有目标文件是否与源文件完全一致，不会静默覆盖不同版本。

### 第二步：导出并填写关键负荷

```bash
python run_pipeline.py v3-inspect-loads --out output_v3
```

编辑 `output_v3/critical_loads.csv`，把确认的关键负荷 `is_critical` 改成1，并填写权重。

### 第三步：扫描训练工况可行性

```bash
python run_pipeline.py v3-scan-conditions --out output_v3 --split-file output_v3/chronics_split_v3.json --split train --max-chronics 30 --snapshots-per-chronics 3 --stride 4 --load-factors 0.8 1.0 1.2 --renew-shares 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 --min-feasibility-ratio 0.70
```

输出：
- `condition_feasibility_v3.csv`
- `condition_feasibility_v3.json`

程序会分别统计每个负荷系数×新能源目标渗透率组合的注入可行率和 AC 潮流收敛率，并优先推荐所有负荷系数都可行的共同新能源水平。若共同水平多于3个，会选取低/中/高三个代表水平。

扫描只是在抽取的 Chronics 快照上进行的可行性估计。正式数据生成前应检查报告。如果没有共同可行新能源水平，不要强行声称完整九工况；应根据扫描结果调整负荷系数或新能源候选水平，再重新扫描。

### 第四步：生成四份 V3 数据集

`--samples` 指基础 Chronics 快照数量，不是最终 NPZ 样本行数。每个基础快照还会乘以抽取的初始故障线路数和工况数。

建议正式规模先从每条 Chronics 两个时间点开始：
- 384个训练 Chronics，`samples=768`，目标约每个场景2个基础快照；
- 192个测试 Chronics，`samples=384`，目标约每个场景2个基础快照；
- `stride=4`，通常对应时间步0、4等多个时间位置，而不是只取第0步。

#### A. 十轮级联树：受控训练集

```bash
python run_pipeline.py v3-data --out output_v3 --task cascade --mode controlled --split-file output_v3/chronics_split_v3.json --split train --samples 768 --episodes 0 --stride 4 --faults-per-snapshot 4 --condition-file output_v3/condition_feasibility_v3.json --max-depth 11 --initial-max-leaves 100 --max-leaves-ceiling 3000 --rho-threshold 1.0
```

#### B. 十轮级联树：原始 Chronics 独立测试集

```bash
python run_pipeline.py v3-data --out output_v3 --task cascade --mode raw --split-file output_v3/chronics_split_v3.json --split test --samples 384 --episodes 0 --stride 4 --faults-per-snapshot 4 --max-depth 11 --initial-max-leaves 100 --max-leaves-ceiling 3000 --rho-threshold 1.0
```

#### C. 未来十个 Chronics 时间步：自然训练集

```bash
python run_pipeline.py v3-data --out output_v3 --task chronics --mode raw --split-file output_v3/chronics_split_v3.json --split train --samples 768 --episodes 0 --stride 4 --faults-per-snapshot 4 --horizon 10
```

#### D. 未来十个 Chronics 时间步：自然独立测试集

```bash
python run_pipeline.py v3-data --out output_v3 --task chronics --mode raw --split-file output_v3/chronics_split_v3.json --split test --samples 384 --episodes 0 --stride 4 --faults-per-snapshot 4 --horizon 10
```

四个默认文件名：

- `gnn_train_controlled_cascade_v3.npz`
- `gnn_test_raw_cascade_v3.npz`
- `gnn_train_raw_chronics_v3.npz`
- `gnn_test_raw_chronics_v3.npz`

每个 NPZ 都会生成同名 `_report.json`，报告实际时间步分布、Chronics ID、工况样本数、树截断数、删失数和标签有效数。

### 第五步：训练双图 GNN

十轮级联任务：

```bash
python run_pipeline.py v3-train --out output_v3 --task cascade --graph dual --train-dataset output_v3/gnn_train_controlled_cascade_v3.npz --test-dataset output_v3/gnn_test_raw_cascade_v3.npz --epochs 100 --batch-size 32 --hidden-dim 64 --patience 12 --device auto
```

十步 Chronics 任务：

```bash
python run_pipeline.py v3-train --out output_v3 --task chronics --graph dual --train-dataset output_v3/gnn_train_raw_chronics_v3.npz --test-dataset output_v3/gnn_test_raw_chronics_v3.npz --epochs 100 --batch-size 32 --hidden-dim 64 --patience 12 --device auto
```

### 第六步：图结构对比与双分支控制实验（可选）

四种单分支基线仍可按五个随机种子运行：

```bash
python run_pipeline.py v3-compare --out output_v3 --task cascade --train-dataset output_v3/gnn_train_controlled_cascade_v3.npz --test-dataset output_v3/gnn_test_raw_cascade_v3.npz --seeds 2026 2027 2028 2029 2030 --epochs 100 --batch-size 32 --hidden-dim 64 --patience 12 --device auto
```

单分支图结构：
- 未掩码因果图
- 0.5掩码因果图
- 物理线路线图
- 全连接图

为区分“因果图本身的作用”和“双分支模型参数量增加带来的收益”，新增两个参数匹配控制。建议单独运行以下比较：

```bash
python run_pipeline.py v3-compare --out output_v3 --task cascade --train-dataset output_v3/gnn_train_controlled_cascade_v3.npz --test-dataset output_v3/gnn_test_raw_cascade_v3.npz --graphs causal_mask05 dual dual_physical_control dual_causal_shuffled --seeds 2026 2027 2028 2029 2030 --epochs 100 --batch-size 32 --hidden-dim 64 --patience 12 --device auto
```

新增双分支实验：
- `dual`：物理图分支 + 与初始故障线路正确对应的有向因果图分支。
- `dual_physical_control`：保持双分支结构和参数量不变，但第二分支也使用物理图；用于判断双分支的性能提升是否仅来自模型容量增加。
- `dual_causal_shuffled`：保留因果矩阵集合，但将其循环错配到其他初始故障；用于检验“故障—因果矩阵正确对应”是否带来额外收益。

每个训练结果还会记录可训练参数量、外部测试集推理总耗时、单样本平均推理耗时和吞吐率。推理耗时用于同一运行环境下的相对比较，不应跨不同硬件直接比较。

十步 Chronics 任务也可以将命令中的数据集路径替换为对应的 raw train/test 数据集。

---

## 5. 训练图像和结果文件

V3 不删除训练曲线。每个任务、图结构和随机种子分别保存：

- `training_loss_curve.png`：训练/验证总损失曲线
- `target_loss_curves.png`：线路跳闸数、总负荷损失、关键负荷损失、CFCRS分目标曲线
- `test_scatter_trip_count.png`
- `test_scatter_load_loss_fraction.png`
- `test_scatter_critical_loss_fraction.png`
- `test_scatter_cfcrs_score.png`
- `test_error_distribution_*.png`
- `test_risk_confusion_matrix.png`（只有存在有效CFCRS类别标签时生成）
- `external_test_predictions.csv`
- `metrics_v3.json`
- `training_history_v3.json`
- `risk_gnn_v3.pt`

图结构及双分支控制对比会额外生成：
- `comparison_per_seed.csv`
- `comparison_mean_std.csv/json`
- `comparison_metric_summary.png`

V2 的 `gnn_compare_train_v2.py` 和原有绘图脚本保留在源码中，供旧实验复现；V3 的主入口不再暴露过时的 V1 GNN 采集/训练命令。

---

## 6. 截断、删失和风险类别解释

- 搜索树达到最大叶节点上限：自适应重试；最终仍截断时保留下界并标记 `cascade_tree_truncated=1`。
- 对级联树，先计算每个终端分支的CFCRS，再选取综合风险最高的同一条路径作为风险标签；该路径上的跳闸数、总负荷损失、关键负荷损失和评分保持一致。另存所有已探索路径中的最大跳闸数作为审计字段。
- 搜索达到十轮深度：标记右删失，表示至少观察到该故障规模。
- Chronics 在十步前提前终止：保留已观察到的跳闸数和终端状态，标记 `chronics_censored=1`。
- 对删失样本，回归损失只惩罚预测值低于下界的情况。
- 对未完成搜索/时间序列，如果已观测的 CFCRS 下界达到紧急阈值，可以确认紧急；如果没有达到阈值，不能擅自确定为安全或预警，分类损失会屏蔽该样本。
- 未配置关键负荷时，CFCRS 和对应分类任务不可用，但线路跳闸和总负荷损失仍可训练。

---

## 7. 开发与验证说明

本项目保留 V2 必要模块和测试以支持历史结果复现；清理了 Python 缓存、临时网格检查脚本和旧版一键消融脚本。V3 的 `run_pipeline.py` 只公开因果发现必要命令与 V3 数据、训练、比较流程。

本次 GitHub Actions 验证（Ubuntu / Python 3.11）：
- 项目依赖安装成功（包括 Grid2Op、LightSim2Grid、PyTorch CPU）；
- `compileall` 语法检查通过；
- 完整 `tests/` 测试套件：49项通过；
- 覆盖 Chronics 提前终止观测、因果矩阵按故障索引路由、GNN 前向/反向传播、双分支参数匹配控制和合成数据训练；
- CI 结果与测试日志保存在 GitHub Actions 运行记录中。

注意：测试套件使用合成数据和模拟观测验证逻辑，并未下载真实 `l2rpn_neurips_2020_track1_small` Chronics 数据，也未执行真实36节点的大规模数据采集、五随机种子训练或 AC 潮流实验。正式实验仍需在包含该环境数据的机器上运行。
