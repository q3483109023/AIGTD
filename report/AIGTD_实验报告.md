# 面向人机混合文本的 AI 生成句子检测：统计—语义融合与选择性上下文的实证研究

数据挖掘课程实验报告（内容定稿候选；封面信息和教师正式提交格式待核对）

## 摘要

人机混合文本检测要求在文章内部识别人工撰写与机器生成的句子，普通文章级分类不能直接满足该任务。针对 AIGTD 数据中的同源文章、重复文本与类别不平衡，本实验建立按来源分组、逐折清除重叠文本的五折 OOF 评估协议，并比较 TF-IDF + SVM、RoBERTa 及四种分数融合方案。三个训练种子下，标准 Stacking 在 11,682 句 Novel 开发验证集上的 Macro-F1 为 0.9184 ± 0.0016，比 RoBERTa 平均提高 1.0129 个百分点；等权融合取得近似结果，重复文本降权仅提高 0.0200 个百分点。News 子集上 RoBERTa 的平均 Macro-F1 为 0.8801，高于各融合方案，说明整体收益不等同于目标领域收益。进一步在严格匹配的上下文实验中，提出基于长句预测分歧的 Human-veto 规则，在同协议 OOF 上将 Context 的 Macro-F1 从 0.8998 提升至 0.9067，减少 449 个 Human 假阳性，同时增加 185 个 Machine 假阴性。已有冻结 Stacking 模型完成 500 篇、4,264 句无标签测试推理及通用输出校验。实验结论限于开发验证及工程验收，不将无标签测试预测或重复使用的验证数据视为独立盲测成绩。

关键词：人机混合文本；句子级检测；OOF；数据泄漏控制；Stacking；选择性上下文

## 1. 任务与研究问题

输入为按顺序排列的文章句子，输出每句的二元类别 Human（0）或 Machine（1，GPT-3.5-turbo 生成）。目标不是判断整篇文章是否由 AI 撰写，而是保留文章及句子顺序，逐句预测。课程要求 Accuracy、Precision、Recall、Macro-F1 和 Micro-F1，展示值保留四位小数。Precision/Recall 的 averaging 未明确指定，因此本文同时说明宏平均和正类定义。

研究问题：(1) 如何避免同源文章及重复文本造成的评估偏差？(2) 统计和语义特征是否互补，复杂融合是否优于简单融合？(3) 上下文是否总有帮助，如何利用预测分歧减少误判？(4) 方法收益能否跨训练种子和领域稳定复现？

## 2. 数据与评估协议

| 数据部分 | 文章记录数 | 句子数 | 用途 |
|---|---:|---:|---|
| 原始有标签数据 | 5,000 | 66,471 | 构建开发训练/验证划分 |
| OOF Train | 3,983 | 52,864 | 五折基础模型与融合器训练 |
| Full Validation | 1,017 | 13,607 | 开发验证原始范围 |
| Novel Validation | 1,017 | 11,682 | 与 OOF Train 全部规范化目标文本不重叠的开发验证子集 |
| 无标签 Test | 500 | 4,264 | 逐句推理与提交格式验证 |

原始有标签数据包含 22,418 句 Human 与 44,053 句 Machine；OOF Train 的对应计数为 17,731 和 35,133；Novel 为 4,613 和 7,069。Novel 包含 619 个来源 ID，Academic 10,939 句、News 743 句。Novel 的文章记录数和来源 ID 数不是同一概念。

### 2.1 同源分组与重复文本清理

文本规范化采用 Unicode NFKC、casefold、空白折叠，不删除标点或改变词序。OOF Train 中有 5,399 个重复规范化文本组，涉及 17,008 行；45 个组包含冲突标签，1,020 个重复组分布于多个验证折。重复文本本身不是错误：保留冲突标签及原始评估样本，避免擅自更改任务。

按 source_article_id 将同源文章完整分入同一折。对每个验证折，从其候选训练集删除所有与该折验证目标句规范化后完全相同的样本。五折划分固定，训练随机种子变化不改变划分。

| Fold | 验证句数 | 清理前训练句数 | 删除句数 | 清理后训练句数 | 清理比例 |
|---:|---:|---:|---:|---:|---:|
| 0 | 10,566 | 42,298 | 4,939 | 37,359 | 11.68% |
| 1 | 10,567 | 42,297 | 4,882 | 37,415 | 11.54% |
| 2 | 10,578 | 42,286 | 5,014 | 37,272 | 11.86% |
| 3 | 10,574 | 42,290 | 4,753 | 37,537 | 11.24% |
| 4 | 10,579 | 42,285 | 5,005 | 37,280 | 11.84% |

清理后逐折来源 ID 与规范化目标文本交集均为零；每条 OOF 样本恰好在一个验证折得到基础预测。该协议不保证语义近重复完全隔离。上下文实验另行采用更严格的窗口组件清理，不与目标句清理混用。

### 2.2 评价指标

以 Machine 为正类，TP 为机器句正确识别数，FP 为人工句误报为机器数，FN 为机器句误报为人工数，TN 为人工句正确识别数。

- Accuracy = (TP + TN) / N；单标签二分类的 Micro-F1 等于 Accuracy。
- Precision_M = TP/(TP+FP)，Recall_M = TP/(TP+FN)；Human 指标交换正负类计算。
- F1_c = 2 Precision_c Recall_c/(Precision_c + Recall_c)；Macro-F1 为两类 F1 的算术平均。
- Macro-P、Macro-R 分别为两类 Precision、Recall 的算术平均。ROC-AUC 与 AP 为辅助排序指标；SVM、RoBERTa 使用逐折标准化 margin；Veto 的 min(z_s,z_r) 仅是历史连续排序代理，不等价于其双阈值规则的概率。
- 置信区间采用来源 ID 配对 cluster bootstrap：对同一批来源组有放回重采样、同时计算两个方法的指标差，取 2.5% 与 97.5% 分位数；主实验每种子 2,000 次，article_key 为敏感性分析单位。该区间条件于既定模型，不传播训练随机性，也不能消除跨来源重复依赖。

## 3. 模型与方法

### 3.1 基础模型

TF-IDF + Linear SVM 使用词 unigram/bigram 与字符 2–5 gram，配置 min_df=2、max_features=250000、C=2.0、max_iter=3000；保留 decision_function 原始 margin，不将其 sigmoid 当作校准概率。RoBERTa-base 对目标句进行二分类微调，保存 logits[1]−logits[0]；max_length=256、train/eval batch size=16/32、学习率 2e-5、weight decay=0.01、类别加权损失、每折固定 3 epochs。三个训练种子为 42、2024、3407，折内采用 seed+fold。外层 OOF 验证不用于 early stopping；3 epochs 是历史开发设置。

### 3.2 分数融合

对每个基础模型和折 k，利用该折 OOF 验证分数分布计算均值 μ 和标准差 σ，令 z=(s−μ)/σ。将相同统计量应用到该折模型对 Novel 的预测，绝不在 Novel 或 Test 上重新拟合标准化。Novel 每个来源组通过确定性的最大组优先负载均衡分配到唯一折，再使用对应基础模型和元分类器。

对比方法：

- SVM / RoBERTa：分别对标准化分数使用 OOF 选定阈值。
- Equal Fusion：s=(z_s+z_r)/2，在 OOF 上选择阈值。
- SVM Veto：当 z_s≥t_s 且 z_r≥t_r 时预测 Machine，两个阈值通过 OOF 网格搜索选定。
- Standard Stacking：p=σ(w_s z_s+w_r z_r+b)，LogisticRegression C=1。以原 OOF 折交叉拟合元模型，留出一折、对其他折元训练数据做相同文本 purge，然后训练并预测留出折。阈值基于拼接后的 OOF 元预测选择。
- Weighted Stacking：仅改变元训练行的权重；若规范化句在当前清理后的元训练子集出现 m 次，初始权重为 1/m，再归一至均值 1。其他设置和评估样本保持一致，保留冲突标签。

注意：元交叉拟合并非严格嵌套端到端 CV，因为不同 OOF 基模型训练数据可能包含其他折样本；OOF 阈值选择后的指标是开发诊断，主融合对比报告独立于拟合输入的 Novel 开发验证表现，而不是盲测。

### 3.3 选择性上下文（E2）

另建严格窗口清理的五折训练集，Sentence-matched 仅使用目标句，Context 使用前句、目标句和后句。两者使用完全相同的训练/验证目标样本及训练设置，窗口清理还排除与留出折及 Novel 目标窗口组件重复的训练样本，避免将数据量改变归因于上下文本身。

基于上下文错误分析，固定规则为：默认采用 Context 预测；若目标句以空白分词计数不少于 20、Context 的 Machine 概率达到 0.5 而 Sentence-matched 的 Machine 概率低于 0.5，则改判 Human。该规则只依赖输入句长和两个模型输出，不依赖标签、错误标记或来源 ID。20 词条件源自开发探索，属于小型可解释决策改进，不是新的基础神经网络或严格误报保证。

## 4. 实验设置与主要结果

### 4.1 同协议融合对比

以下均为三个训练种子在同一 Novel 数据上的指标均值，Macro-F1 附样本标准差。Macro-P/R 明确采用类宏平均。三个种子不代表三个独立数据集。

| 方法 | Accuracy | Macro-P | Macro-R | Macro-F1（均值 ± SD） | Micro-F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| SVM | 0.8857 | 0.8815 | 0.8786 | 0.8800 ± 0.0000 | 0.8857 | 0.9506 | 0.9685 |
| RoBERTa | 0.9136 | 0.9161 | 0.9027 | 0.9083 ± 0.0029 | 0.9136 | 0.9648 | 0.9710 |
| Equal Fusion | 0.9227 | 0.9230 | 0.9146 | 0.9184 ± 0.0015 | 0.9227 | 0.9738 | 0.9828 |
| SVM Veto | 0.9183 | 0.9184 | 0.9100 | 0.9137 ± 0.0022 | 0.9183 | 0.9718 | 0.9809 |
| Stacking | 0.9226 | 0.9221 | 0.9154 | 0.9184 ± 0.0016 | 0.9226 | 0.9734 | 0.9826 |
| Weighted Stacking | 0.9227 | 0.9220 | 0.9158 | 0.9186 ± 0.0016 | 0.9227 | 0.9735 | 0.9826 |

![图1 不同融合方法整体表现（Seed 42）](../results/final_experiments/seed_42/figures/fig01_model_comparison.png)

图1：单种子详细对照，三个种子的总体统计以上表为准。

| 方法 | Seed 42 | Seed 2024 | Seed 3407 |
|---|---:|---:|---:|
| SVM | 0.8800 | 0.8800 | 0.8800 |
| RoBERTa | 0.9093 | 0.9049 | 0.9105 |
| Equal Fusion | 0.9169 | 0.9183 | 0.9199 |
| SVM Veto | 0.9144 | 0.9155 | 0.9112 |
| Stacking | 0.9174 | 0.9175 | 0.9203 |
| Weighted Stacking | 0.9174 | 0.9180 | 0.9204 |

![图2 多种子稳定性](../results/final_experiments/multiseed/fig02_multiseed_stability.png)

图2：单个点为单次训练结果，黑色标记及误差线为均值和样本标准差；不是置信区间。Stacking 相对 RoBERTa 在三个种子均提升，平均 +1.0129 pp；Equal Fusion 平均 +1.0097 pp。Stacking 相对 Equal Fusion 仅 +0.0032 pp；复杂融合不具有明确性能优势。

### 4.2 统计可靠性与重复文本降权

| Seed | 配对比较 | Bootstrap 平均 ΔMacro-F1（pp） | 95% CI（pp） |
|---:|---|---:|---|
| 42 | Stacking minus RoBERTa | 0.7974 | [0.3554, 1.2472] |
| 42 | Stacking minus Equal Fusion | 0.0489 | [-0.1195, 0.2194] |
| 42 | Weighted Stacking minus Stacking | 0.0017 | [-0.0887, 0.1052] |
| 2024 | Stacking minus RoBERTa | 1.2561 | [0.7293, 1.7972] |
| 2024 | Stacking minus Equal Fusion | -0.0745 | [-0.1680, 0.0082] |
| 2024 | Weighted Stacking minus Stacking | 0.0473 | [-0.0079, 0.1257] |
| 3407 | Stacking minus RoBERTa | 0.9723 | [0.4775, 1.4738] |
| 3407 | Stacking minus Equal Fusion | 0.0297 | [-0.1537, 0.2333] |
| 3407 | Weighted Stacking minus Stacking | 0.0096 | [0.0000, 0.0291] |

![图3 来源组配对 Bootstrap（Seed 42）](../results/final_experiments/seed_42/figures/fig03_bootstrap_ci.png)

三个种子的 Stacking–RoBERTa 置信区间下限均高于零；Stacking–Equal Fusion 区间均包含零。加权方案在整体平均提高 0.0200 pp，但其区间未给出明确正收益；News 平均下降 0.0301 pp。因而保留原 Stacking，不把降权包装为主要创新。

![图4 重复文本降权（Seed 42）](../results/final_experiments/seed_42/figures/fig08_duplicate_weighting.png)

### 4.3 领域差异

News 是无标签目标测试的领域，Novel News 仅 743 句。下表为三种子 News 均值。

| 方法 | Accuracy | Macro-P | Macro-R | Macro-F1（均值 ± SD） | Micro-F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| SVM | 0.8318 | 0.8139 | 0.8280 | 0.8195 ± 0.0000 | 0.8318 | 0.9064 | 0.9468 |
| RoBERTa | 0.8937 | 0.8926 | 0.8712 | 0.8801 ± 0.0071 | 0.8937 | 0.9430 | 0.9620 |
| Equal Fusion | 0.8883 | 0.8805 | 0.8721 | 0.8759 ± 0.0086 | 0.8883 | 0.9504 | 0.9711 |
| SVM Veto | 0.8905 | 0.8821 | 0.8758 | 0.8788 ± 0.0046 | 0.8905 | 0.9400 | 0.9667 |
| Stacking | 0.8887 | 0.8793 | 0.8757 | 0.8772 ± 0.0047 | 0.8887 | 0.9496 | 0.9706 |
| Weighted Stacking | 0.8883 | 0.8784 | 0.8759 | 0.8769 ± 0.0052 | 0.8883 | 0.9497 | 0.9706 |

![图5 分领域对比（Seed 42）](../results/final_experiments/seed_42/figures/fig05_domain_comparison.png)

整体收益受到 Academic 占比 93.64% 的影响。News 上 RoBERTa 平均 Macro-F1 最高（0.8801），Stacking 平均下降 0.2931 pp，Equal Fusion 下降 0.4237 pp，Veto 下降 0.1367 pp；均只有一个种子改善。与此同时，Stacking 和 Equal Fusion 的平均 AUC 高于 RoBERTa。该现象提示排序与固定阈值分类存在差异，但不证明阈值迁移是唯一原因，也不支持在 Novel News 反复选阈值。

### 4.4 错误分析

Seed 42 中，Stacking 相比 RoBERTa 修正 266 个错误、引入 184 个错误，净减少 82 个；Human FP 从 686 降到 562，Machine FN 从 311 增至 353。Seed 2024 净减少 130 个错误，Seed 3407 净减少 102 个错误。三种子 Stacking 的平均 FP 为 548.3，低于 RoBERTa 的 688.0；平均 FN 为 356.0，高于 RoBERTa 的 321.0。融合机制改变了错误代价，而非同时消除所有错误。

![图6 混淆矩阵（Seed 42）](../results/final_experiments/seed_42/figures/fig04_confusion_matrices.png)

![图7 错误修正与引入（Seed 42）](../results/final_experiments/seed_42/figures/fig07_error_correction.png)

![图8 句长分组分析（Seed 42）](../results/final_experiments/seed_42/figures/fig06_length_analysis.png)

句长分析是描述性的；各组样本数不等，不能据此把长度当成融合效果的因果变量。原始文本案例和逐句预测只保存于服务器，报告仓库不发布原始文本或来源 ID。

## 5. 上下文实验与 E2 改进

### 5.1 严格配对 OOF

| 方法 | Accuracy | Machine Precision | Machine Recall | Macro-F1 | Micro-F1 | Human FP | Machine FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sentence-matched | 0.8941 | 0.8894 | 0.9601 | 0.8760 | 0.8941 | 4,196 | 1,403 |
| Context | 0.9144 | 0.9040 | 0.9747 | 0.8998 | 0.9144 | 3,636 | 890 |
| E2 长句 Human-veto | 0.9194 | 0.9144 | 0.9694 | 0.9067 | 0.9194 | 3,187 | 1,075 |

Context 在严格匹配的总体 OOF 上优于 Sentence-matched，但部分折出现负收益。例如 Fold 4 的 Macro-F1 从 0.8682 变为 0.8668，Human FP 由 1,015 增至 1,091。选择性使用上下文具有实际动机。

E2 相对 Context 的 Macro-F1 提高 0.6825 pp，Accuracy 提高 0.4994 pp，Human FPR 从 0.2051 降至 0.1797（−2.5323 pp），Machine Recall 从 0.9747 降至 0.9694。五折 Macro-F1 差值均非负；开发过程中尝试过多个规则，固定规则复核并非全新确认性试验。

### 5.2 固定规则 Novel 复核

| 协议 | 方法 | Accuracy | Macro-F1 | Human FP | Machine FN |
|---|---|---:|---:|---:|---:|
| 五折平均概率 | Sentence-matched | 0.8950 | 0.8851 | 1,098 | 129 |
| 五折平均概率 | Context | 0.9140 | 0.9064 | 935 | 70 |
| 五折平均概率 | E2 | 0.9192 | 0.9126 | 851 | 93 |
| 来源匹配单折 | Sentence-matched | 0.8887 | 0.8780 | 1,156 | 144 |
| 来源匹配单折 | Context | 0.9046 | 0.8958 | 1,027 | 87 |
| 来源匹配单折 | E2 | 0.9129 | 0.9056 | 907 | 110 |

固定规则不重新调整 20 词和 0.5 阈值。2,000 次 source cluster bootstrap 下，五折平均协议 ΔMacro-F1=+0.006168，95% CI [+0.003962,+0.008624]；来源匹配单折协议 Δ=+0.009788，CI [+0.006861,+0.012892]。两协议均体现降低 FP、增加 FN 的代价。E2 的上下文清理及预测协议与主融合实验不同，因此不跨协议进行方法排名或宣称超越 Stacking。

![图9 E2 的同协议表现与错误代价](assets/e2_context_tradeoff.svg)

图9：基于已记录的 E2 Novel 两种协议统计生成；图的两个面板分别显示每种协议内的 Macro-F1，以及 Context→E2 的 FP/FN 数量变化。原始数据见 assets/e2_novel.csv。

## 6. 最终工程交付与测试

保留已冻结并通过真实服务器验证的 Seed 42 OOF Stacking 作为工程交付模型，原因是其已有端到端推理、阈值复现及输出校验记录，并不是宣称它在 News 上最优。保留 RoBERTa 作为目标领域强基线。不得依据本次开发验证结果直接宣称某模型在未知测试集胜出，也不依据无标签测试预测分布调参。

冻结推理流程：解析原 JSON 并保留文章顺序→按来源 ID 分配一折→加载该折 SVM 与 RoBERTa→使用 OOF 标准化统计→对应 Logistic 元模型→概率阈值 0.585→输出逐句类别。历史服务器验收：Novel replay 11,682 句通过，元预测最大绝对差 2.22e-16；真实 CUDA 无标签推理 500 篇、4,264 句，五折句数分别为 853、853、853、853、852；预测 Human 1,548 句、Machine 2,716 句；通用 JSON/CSV 顺序、文本、标签和阈值一致性检查通过。

**上述类别数量不是测试集真实类别分布，也不是准确率。** 教师正式提交 schema 尚未核对，独立盲测标签/成绩不可用。若后续得到官方成绩，单列测试结果；若得到指定 schema，仅做格式转换与二次验证。

## 7. 局限与结论

1. Novel 重复用于开发分析，不是未经使用的独立测试集；所有训练种子使用固定划分，无法估计跨数据集的方差。
2. 同源分组和精确文本清理显著降低特定泄漏风险，但不排除语义近重复、跨来源相关及冲突标签造成的不可辨识性。
3. OOF meta cross-fitting 非完整外层嵌套，训练侧阈值搜索存在选择偏差；配对 Bootstrap 只刻画既定模型的样本不确定性。
4. News 样本量有限，训练来源和测试目标存在领域差异；对固定决策阈值的领域适配需要额外独立数据和预先规定的验证方案。
5. E2 规则源自探索，对 Human FP 的下降伴随 Machine FN 增长，不能将观察相关性当作因果机制或统计保证。

本实验完成了人机混合文本句子级检测的训练、融合、上下文改进及推理链路。核心证据表明：严格数据协议是可信评估的前提；统计与语义分数融合稳定改善总体检测性能，但可学习融合相对等权平均没有明确优势；重复文本降权的增益有限；选择性上下文在自身配对协议内提供可解释的误判权衡。综合开发结果与已验证的推理实现，保留冻结 Stacking 为工程基线，停止新增训练和调参，待官方格式与测试成绩确认后完成最终提交。

## 8. 复现与证据索引

原始数据和模型检查点留在实验服务器。依赖见 requirements.txt；训练配置见 configs/experiment.yaml（OOF 训练命令覆盖 epochs 为 3）。报告主实验对应 Git commit c0a21d17cf8e40a2de5dbdc6551c82dc957583d2；训练与汇总代码 commit 0c190e4ee2420853f125b754195bfb123d5ce07c。Seed 42 主报告代码 commit d00e11ec93914ad56f0f7f403d73c659e57db5b3。运行目录为项目根目录。

- 数据审计：[逐折清理统计](../results/oof_purged_group_audit/summary.txt)、[重复数据汇总](../results/analysis_review/summary.json)。
- 主实验：[逐种子结果](../results/final_experiments/multiseed/per_seed_metrics.csv)、[均值标准差](../results/final_experiments/multiseed/mean_std.csv)、[配对差值](../results/final_experiments/multiseed/paired_summary.csv)。
- 配对置信区间：[42](../results/final_experiments/seed_42/bootstrap.csv)、[2024](../results/final_experiments/seed_2024/bootstrap.csv)、[3407](../results/final_experiments/seed_3407/bootstrap.csv)。
- 训练记录：[2024](../results/final_experiments/seed_2024/training_protocol.json)、[3407](../results/final_experiments/seed_3407/training_protocol.json)。
- 上下文：[匹配实验指标](../results/context_oof_analysis/metrics_overall.csv)、[E2 开发协议](../docs/e2_selective_context_protocol.md)、[固定规则复核](../docs/e2_fixed_rule_novel_recheck.md)。
- 工程：[冻结模型与验收](../docs/freeze_candidate.md)、[推理实测记录](../docs/oof_stacking_test_inference.md)、[完整任务记录](../docs/AIGTD_任务总纲与实验记录_V3.md)。
- 运行入口：python -m scripts.final_fusion_experiments；python -m scripts.run_multiseed；python -m scripts.run_multiseed --summary-only。无须重训即可根据已有完成结果重新汇总。

## 参考文献（方法背景）

[1] Salton G, Buckley C. Term-weighting approaches in automatic text retrieval. Information Processing & Management, 1988, 24(5): 513–523.

[2] Cortes C, Vapnik V. Support-vector networks. Machine Learning, 1995, 20: 273–297.

[3] Liu Y, et al. RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692, 2019.

[4] Wolpert D H. Stacked generalization. Neural Networks, 1992, 5(2): 241–259.

[5] Efron B, Tibshirani R J. An Introduction to the Bootstrap. Chapman & Hall, 1993.

课程任务依据及 AIGTD 数据出处以教师原始任务材料为准；仓库台账没有给出可核验的 AIGTD 原始论文完整著录，不擅自补造。正式提交前核对老师要求的封面信息、课程任务来源、引用格式与预测 schema。
