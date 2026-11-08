# stanford-cs231n-cs229-cs336

> Stanford CS231n / CS229 / CS336 学习记录

`已完成`

以课程作业与讲义为主线，把深度学习与语言模型的基础从公式推导做到工程实现。

## CS231n · Deep Learning for Computer Vision

完成 A1–A3 全部作业：

| 作业 | 内容 |
| --- | --- |
| A1 | kNN / SVM / Softmax：梯度推导与向量化 |
| A2 | 两层全连接网络：BatchNorm / Dropout / Adam |
| A3 | CNN 与 ResNet 微调 |

在 CIFAR-10 上走通「预处理—实现—调参—评估」全链路。

## CS229 / CS336 · 机器学习与语言模型

- **CS229**：机器学习基础
- **CS336**：语言模型从零构建 —— Transformer、训练与并行、缩放定律与评测

## 代码

```
cs231n/a1/classifiers/   # knn.py · linear_svm.py · softmax.py（向量化实现 + 数值梯度校验）
cs231n/a2/               # layers.py（affine / ReLU / BatchNorm / Dropout）
                         # optim.py（SGD+Momentum / Adam）· two_layer_net.py
cs231n/a3/conv.py        # 朴素 conv2d / max-pool / 残差块（conv-BN-ReLU-conv-BN + skip）
cs229/linear_models.py   # 最小二乘、线性回归 GD、逻辑回归、GDA
cs336/mini_gpt.py        # 从零实现 decoder-only Transformer：LayerNorm、因果多头注意力、
                         # GELU MLP、残差连接、交叉熵、Adam（含解析梯度）
tests/                   # 33 个测试：梯度校验、因果性、训练收敛
```

## 运行

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -t .   # 33 个测试
```

## 关键词

`深度学习` · `计算机视觉` · `Transformer` · `训练并行` · `缩放定律`

## 联系

[1185099837@qq.com](mailto:1185099837@qq.com) · [@Yiheng-Hu-Henry](https://github.com/Yiheng-Hu-Henry)
