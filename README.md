# Project idea 1：晶圆图分类器的自动找错（概念验证）

题目：在固定的查询预算下，比较网格搜索、随机搜索、贝叶斯优化（TPE）和 LLM agent，看谁能用最小的扰动找出晶圆图缺陷分类器的失效条件。

## 文件夹结构

| 位置 | 内容 |
|---|---|
| `data/raw/wm811k.zip` | Kaggle 上的 WM-811K 原始数据（qingyi 版，157 MB，里面是 2.1 GB 的 LSWMD.pkl，没有解压） |
| `data/processed/` | 转换后的有标签子集：`wm811k_labeled.npz`（晶圆图）和 `.csv`（批次、标签、良率等）；`split_seed0.csv` 是按批次划分的训练/验证/测试 |
| `poc/` | 全部代码，见下表 |
| `models/` | 训练好的 SVM 和 CNN |
| `results/` | 各步结果：`eda/`、`baselines/`、`robustness/`、`search/`、`logs/` |
| `reference/wafermap_MultiNN/` | Kang & Kang (2021) 的原始代码，MIT 许可证，只作参考 |

| 脚本 | 作用 |
|---|---|
| `poc/scan_pickle.py` | 不加载 pickle，先列出它会调用的所有模块，确认安全 |
| `poc/prepare_data.py` | 把 LSWMD.pkl 转成不含 pickle 的 npz + csv |
| `poc/wafer.py` | 共用代码：读数据、按批次划分、Wu (2015) 59 个特征、CNN 输入、扰动函数 |
| `poc/eda.py` | 数据概况和扰动示例图 |
| `poc/train_baselines.py` | 训练两个基线：Wu 特征 + SVM，小型 CNN |
| `poc/robustness_grid.py` | 每次只动一个扰动，画鲁棒性曲线；含中值滤波去噪 |
| `poc/failure_search.py` | 找错方法在同一预算下的对比：网格、随机、TPE、TPE+缩小、agent；含缩小工具和有效性检查 |
| `poc/agent.py` | LLM agent（本地 Qwen3-4B-Instruct-2507）：第二版只提议扰动，第三版还能调用缩小工具 |
| `poc/test_wafer.py` | 单元测试（24 个）：扰动、特征、有效性（含 ±10 个百分点规则）、去噪、缩小工具、预算、agent 回复解析 |
| `poc/classifiers.py` | 把各版本分类器包成同一个接口，按名字加载：svm、cnn、cnn_aug_all、cnn_aug_no_occl，以及加 `_cc<k>` 的去噪版本 |
| `poc/plot_search.py`、`poc/show_failures.py` | 找错结果的画图 |
| `poc/train_robust.py` | 用扰动做数据增强重训 CNN（修复的可行性检查） |
| `poc/feasibility.py` | 在验证集上选去噪参数；各版本（基线、重训、去噪）的鲁棒性曲线 |
| `poc/label_sheet.py` | 人工盲标：生成对照图和填写表（`make`），按方法统计"标签仍成立"的比例（`score`） |

## 怎么运行

环境：`C:\Users\19180\anaconda3\envs\wafer`（Python 3.11、PyTorch 2.11 + CUDA 12.8、scikit-learn、Optuna、transformers）。在本文件夹下依次运行：

```bash
E=/c/Users/19180/anaconda3/envs/wafer/python.exe
$E -I poc/scan_pickle.py data/raw/wm811k.zip
$E -I poc/prepare_data.py
$E -I poc/eda.py
$E -I poc/train_baselines.py --seed 0
$E -I poc/robustness_grid.py --seed 0
$E -I poc/failure_search.py --seed 0 --methods grid,random,tpe,tpe_shrink --per-class 4 --repeats 3 --occlusion remove --tag v3_classical_remove
$E -I poc/failure_search.py --seed 0 --methods grid,random,tpe,tpe_shrink --per-class 4 --repeats 3 --occlusion pass --tag v3_classical_pass
$E -I poc/failure_search.py --seed 0 --methods grid,random,tpe,tpe_shrink,agent_v2,agent_v3 --models cnn --per-class 2 --agent-repeats 1 --tag v3_agent
$E -I poc/plot_search.py v3_compare
$E -I poc/label_sheet.py make v3_compare --per-method 8 --name v3
$E -I poc/label_sheet.py score v3
$E -I -m pytest poc -q -p no:cacheprovider
```

开源模型的权重（约 8 GB）在 Hugging Face 的默认缓存 `C:\Users\19180\.cache\huggingface`，不在这个文件夹里，免得 OneDrive 同步。

## 结果

概念验证的结果、发现的问题和建议的调整见 [概念验证小结.md](概念验证小结.md)。

画图脚本：`poc/plot_search.py <tag> ...`（找错的随预算曲线）、`poc/show_failures.py <tag> ...`（最佳失效的原图和扰动图对照）。
