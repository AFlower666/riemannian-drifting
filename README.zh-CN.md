# 黎曼流形上的一步式生成

[English](README.md) | **简体中文**

基于 PyTorch 的研究原型，训练时使用漂移场，采样时只运行一次生成器前向。主要实验对象为对称正定矩阵（SPD），球面分支在 Earthquake 和 Fire 上进行了无条件生成实验。

## 快速开始

从仓库根目录运行。仓库附带的权重可以直接生成 8×8 SPD 矩阵，无需训练数据。

```bash
python -m pip install -r requirements.txt
```

```python
import torch
from spd_drifting.models import MatrixExponentialGenerator

state = torch.load("results/spd/seed25201/final.pt", map_location="cpu", weights_only=True)
generator = MatrixExponentialGenerator(noise_dim=36, matrix_size=8, hidden_dim=128).double()
generator.load_state_dict(state["model"])
generator.eval()

with torch.inference_mode():
    noise = torch.randn(16, 36, dtype=torch.float64)
    factor = state["factor"]
    samples = factor @ generator(noise) @ factor.mT

print(samples.shape)  # torch.Size([16, 8, 8])
```

以下命令用于检查数值实现。

```bash
python -m unittest discover -s tests
python -X utf8 -B -c "import runpy; runpy.run_path('tests/test_sphere_reference_research.py', run_name='__main__')"
```

## 仓库目录

| 目录 | 内容 |
| --- | --- |
| [`spd_drifting/`](spd_drifting/) | 流形几何、漂移目标、生成器，以及 SPD、Taxi 和球面实现。 |
| [`synthetic_datasets/`](synthetic_datasets/) | 3×3 SPD 混合数据、均匀球面数据和球面混合数据，以及标签和生成脚本。 |
| [`results/`](results/) | 精选实验结果表、评估配置和一份 SPD 预训练权重。 |
| [`tests/`](tests/) | 几何、训练目标、生成和评估的数值检查。 |

## 方法与结果

### SPD

[Log-Euclidean 训练器](spd_drifting/le_training.py) 使用[独立生成的负参考](spd_drifting/independent_reference_drift.py)，在对称 log 坐标中构造停止梯度的训练目标。采样只需一次网络前向、矩阵指数和固定合同变换 $`C\exp(S_\theta(z))C^\top`$。仓库也保留了 [AIRM 实现](spd_drifting/simple_spd_drifting.py)。

在重复使用的官方 8×8 基准上，五种子确认中，独立负参考的无偏 Energy 均值为 **0.000346**，自批量 LE 为 **0.001162**。在相同训练时间和末期调度下，自批量 LE 表现已接近独立负参考方案。另一项五种子消融中，完整方案的有偏 MMD² 均值为 **0.000476848**，自批量参考加恒定学习率为 **0.000745144**。这些结果对应各自的基准和评估协议。 [独立参考确认](results/spd/independent_reference.json) · [等时间对照](results/spd/fair_comparison.json) · [消融表](results/spd/ablation_results.csv)

### Taxi

在 Taxi 开发划分上，独立负参考加末期衰减、同预算自批量 LE、原条件 LE 和 log-v-DDPM 的条件 Energy 均值分别为 **0.297360**、**0.297309**、**0.297089** 和 **0.298251**。同一 CPU 计时协议下，新 LE 和 log-v-DDPM 生成 256 个矩阵分别约需 **2.36 毫秒**和 **20.83 毫秒**。 [迁移结果](results/taxi/transfer_summary.json) · [推理计时](results/taxi/transfer_timing.json)

### 球面

[球面实现](spd_drifting/sphere_research.py) 输出单位向量，通过切空间漂移构造冻结目标。v2 对每个数据集用五个训练种子比较了七种方法。表中是开发验证集均值。

| 数据与方法 | 验证 MMD² × 1000 | 验证测地 $`W_2^2`$ |
| --- | ---: | ---: |
| Earthquake，合并参考 | 1.0804 | 0.05693 |
| Earthquake，交叉可靠性 | 1.2143 | 0.05719 |
| Fire，合并参考 | 1.6755 | 0.07072 |
| Fire，交叉可靠性 | 0.9699 | 0.07387 |

交叉可靠性在 Fire 上改善了 MMD²，同时测地指标升高。Earthquake 上两项指标均升高，因此默认保留球面基础方法。独立测试集评估和发表方法的同协议比较仍待完成。 [配置和结果](results/README.md#sphere)

## 数据

[仓库附带的合成数据](synthetic_datasets/README.md)可以在本地重新生成。官方 8×8 基准、Taxi 原始输入及 Earthquake 和 Fire 数据需另行获取。仓库附有实验配置与汇总，完整重训还需要原实验运行脚本。 [官方 8×8 数据来源核验](results/spd/official8_data_audit.json) · [Earth 数据来源说明](https://github.com/facebookresearch/riemannian-fm#data)

## 研究参考

- [Generative Modeling via Drifting](https://github.com/lambertae/drifting)
- [Riemannian Flow Matching on General Geometries](https://github.com/facebookresearch/riemannian-fm)
- [Kernel-Gradient Drifting Models](https://github.com/jcarrascopollo/kgd_thesis)
