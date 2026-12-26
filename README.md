# JEPA Mini

**An executable, inspectable introduction to joint-embedding prediction.**

Start with a masked synthetic example, follow the forward pass and hand-derived gradients, and run the training loop on a laptop CPU. NumPy only; no checkpoints, external dataset, API keys or GPU.

This is an independently written teaching model inspired by the core idea of I-JEPA, **not** a reproduction of Meta's full architecture or benchmark.

## 1. What is being learned?

Can the model use visible parts of a sample to predict the hidden part's **representation**, without reconstructing its raw values?

Every synthetic sample contains four eight-dimensional patches. A shared three-dimensional factor generates all four, with position-specific projection matrices, offsets and independent noise. During training, one random patch is withheld from the student. The target branch sees the complete sample.

```text
4 synthetic patches (4 × 8)
            │
            ├── mask 1 patch ── mean of 3 visible patches ── context encoder
            │                                                       │
            │                                             predictor + position
            │                                                       │
            │                                                  predicted 6-D
            │                                                       │
            └── target encoder on all 4 patches ── select target 6-D ┘
                                      │                     MSE
                         no gradient / EMA update
```

## 2. Implementation

Let `X` be the input sample, `k` the withheld patch position, `c` the mean of the other patches, and `W`, `W̄`, `P` the student, teacher and predictor matrices.

| Step | Formula | Shape per sample |
|---|---|---|
| Context input | c = mean(X excluding k) | 8 |
| Context embedding | h = tanh(cW) | 6 |
| Prediction | y_hat = hP + b[k] | 6 |
| Target embedding | y = tanh(X[k] W̄) | 6 |
| Loss | mean((y_hat − y)²) | scalar |

**Backpropagation** updates only the student and predictor:

- Let E = y_hat − y and G = 2E / (batch size × embedding width).
- ∇P = hᵀG.
- ∇W = cᵀ[(GPᵀ) ⊙ (1 − h²)].
- The position-bias gradient is the sum of G across samples with that target index.
- Update W, P and b by gradient descent.

After each optimizer step, the target encoder moves slowly towards the student: `W̄ ← m W̄ + (1 − m) W`. This is an exponential moving average (EMA). The target receives no loss gradient. A test checks the numerical gradients independently using central finite differences.

## 3. Run

Requires Python 3.9+ and NumPy. No other runtime dependencies.

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

python jepa.py --seed 7 --steps 800 --output results.json
python -m unittest -v test_jepa.py
```

Defaults: 1,024 training samples, 512 independent validation samples from the same synthetic generator, batch size 64, learning rate 0.05, constant EMA momentum 0.99.

## 4. Observed results

Measured using Python 3.12.16 / NumPy 2.3.5, with 800 updates per seed. Values are rounded. The default run's full results are in [results.json](results.json).

| Seed | Initial MSE | Final MSE | Final position-only MSE | Final teacher std | Final effective rank |
|---:|---:|---:|---:|---:|---:|
| 7 | 0.3068 | 0.01636 | 0.4510 | 0.6786 | 3.618 |
| 21 | 0.5364 | 0.01728 | 0.5304 | 0.7322 | 4.126 |
| 42 | 0.7813 | 0.01313 | 0.4746 | 0.6935 | 3.988 |

The position-only baseline uses the mean teacher embedding at each target position on the validation split (an intentionally favorable, in-split baseline with no per-sample context). At seed 7, the final model has much lower MSE than this baseline; this indicates that the visible patches contain useful predictive information. The teacher changes during training, so the initial and final losses are not strictly comparable against a fixed target. Teacher embedding standard deviation and entropy-based effective rank help detect obvious collapse; they do not prove useful or semantic representations.

The seven included tests cover mask shape and target isolation, exact EMA, frozen-teacher behavior, numerical gradients, predictive learning, and seeded determinism. All passed in the tested environment.

## 5. Limits / 与完整 I-JEPA 的差别

| This exercise | Published I-JEPA |
|---|---|
| Four synthetic feature vectors | Real images split into spatial patches |
| A pooled context and a small tanh map | Context and target Vision Transformers |
| Independent per-patch teacher features; targets selected after encoding | Contextualized target representations produced from the complete image |
| One random withheld patch | Multiple spatial target blocks and separately sampled context masks |
| Linear predictor with position bias | Narrow ViT predictor, with location-conditioned mask tokens |
| Plain SGD and constant EMA | AdamW and scheduled teacher momentum |

This exercise investigates latent prediction rather than pixel reconstruction. It does not establish that the model learns real-world semantics, prevents all collapse, predicts the future, or outperforms a masked autoencoder. A useful next study is to compare a fixed teacher with EMA using a downstream linear probe on separately generated unseen labels.

## 中文速览

- **数据**：同一样本的四个块共享一个隐藏因子；随机遮挡其中一个，训练输入只有其余三个。
- **模型**：学生编码器把可见块映射到向量空间，预测器根据目标位置估计被遮挡块的向量；老师编码器为预测提供目标。
- **训练**：计算预测向量与目标向量的均方误差，通过手工推导的梯度更新学生和预测器，老师通过 EMA 更新，不参与梯度传播。
- **结果**：三次不同随机种子的验证结果都优于仅依靠目标位置的均值基线；本实验也记录老师向量的方差特征和有效秩，避免仅用损失下降宣称成功。
- **边界**：这是一套最小机制示范，不是完整 ViT 实现，更不是对 ImageNet 结果的复现。

## Primary reference

Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (2023). [Paper](https://arxiv.org/abs/2301.08243) · [Authors' official implementation](https://github.com/facebookresearch/ijepa).

No upstream code or assets are redistributed in this repository.
