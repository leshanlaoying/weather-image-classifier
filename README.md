# 天气图像分类

给定一张户外照片，程序会输出 `Cloudy`（多云）、`Rain`（雨天）、`Shine`（晴天）或 `Sunrise`（日出）。项目使用预训练的 ResNet-18 提取图像特征，再用 scikit-learn 训练一个四分类逻辑回归模型。训练和单图预测都可以在 CPU 上运行。

## 数据集

数据集是 **Multi-class Weather Dataset for Image Classification**。原始发布者为 Gbeminiyi Ajayi，版本为 1，数据页标注许可为 CC BY 4.0，DOI 为 `10.17632/4drtyfjtfy.1`。复现时可从 Kaggle 镜像下载，压缩包自带四个类别子目录，1,125 张图片的大小和 CRC32 均与原项目本地数据匹配。训练图像、个人测试图片和生成的模型文件均在本地准备。[Mendeley Data 原始发布页](https://data.mendeley.com/datasets/4drtyfjtfy/1) · [Kaggle 镜像](https://www.kaggle.com/datasets/pratik2901/multiclass-weather-dataset)

原项目本地数据的文件统计如下。类别由子目录名决定，数字标签由代码中的固定顺序决定。

| 标签 | 子目录 | 含义 | 图片数 |
| --- | --- | --- | ---: |
| 0 | `Cloudy` | 多云 | 300 |
| 1 | `Rain` | 雨天 | 215 |
| 2 | `Shine` | 晴天 | 253 |
| 3 | `Sunrise` | 日出 | 357 |
| | **合计** | | **1,125** |

把 Kaggle 压缩包解压后，将其中的 `Multi-class Weather Dataset` 文件夹放到仓库根目录。若下载的是平铺版本，按 `cloudy`、`rain`、`shine`、`sunrise` 文件名前缀放入相应目录，保留原文件名及扩展名。目录名的大小写要与示例一致。数据也可以保存在其他位置，通过 `--data-dir` 指定。

```text
weather-image-classifier/
├── README.md
├── requirements.txt
├── train.py
├── predict.py
└── Multi-class Weather Dataset/  # 下载后在本地准备
    ├── Cloudy/
    ├── Rain/
    ├── Shine/
    └── Sunrise/
```

## 从零复现

### 1. 建立环境

原项目在 **Windows x86-64、Python 3.8.20、CPU** 下运行。依赖固定了该环境所用的 PyTorch、TorchVision、img2vec-pytorch、Pillow 和 scikit-learn 等版本。Python 3.8 用于复现这套环境，建议用独立虚拟环境安装。以下命令适用于 Windows PowerShell，需要事先安装 Python 3.8。

```powershell
git clone https://github.com/leshanlaoying/weather-image-classifier.git
cd weather-image-classifier
py -3.8 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

`requirements.txt` 通过 PyTorch 官方 CPU 索引安装相互匹配的 `torch==2.4.1+cpu` 和 `torchvision==0.19.1+cpu`。训练或预测首次初始化 ResNet-18 时，需要联网下载约 45 MiB 的 ImageNet 预训练权重，后续运行复用 PyTorch 的缓存。[PyTorch 版本安装说明](https://pytorch.org/get-started/previous-versions/#v241)

### 2. 训练并评估

把数据整理好后，在仓库根目录运行以下命令。

```powershell
.\.venv\Scripts\python.exe train.py --data-dir "Multi-class Weather Dataset" --model weather_model.pkl
```

已有原项目文件夹时，`--data-dir` 可以直接指向其中的 `Multi-class Weather Dataset`。训练脚本读取该目录，将模型写到 `--model` 指定的位置，默认在当前工作目录生成 `weather_model.pkl`。

脚本会打印每类读入的图片数和测试集准确率。完整的本地数据按 80% / 20% 划分为 900 张训练图片和 225 张测试图片。发布版先按文件名排序，再使用 `random_state=42` 做可重复的随机切分。数据内容、文件名或库版本的变化都可能影响结果。

### 3. 预测自己的图片

```powershell
.\.venv\Scripts\python.exe predict.py "C:\图片\户外照片.jpg" --model weather_model.pkl
```

把示例路径替换成一张可读的 JPG 或 PNG。脚本会输出 `预测结果：<类别>`。`--model` 指向上一步生成的文件。`joblib.load` 反序列化时可以执行代码，请仅加载自己训练或可信来源的模型文件。

## 工作原理

```text
训练：带标签的图像 → RGB 预处理 → ResNet-18 → 512 维特征 → 拟合逻辑回归 → 保存模型
预测：待识别图像   → RGB 预处理 → ResNet-18 → 512 维特征 → 加载逻辑回归 → 输出类别
```

1. **图像预处理**。Pillow 读取图片并转成 RGB。`img2vec-pytorch` 把像素转成浮点张量并缩放到 `[0, 1]`，随后调整为 `224 × 224`，使用 ImageNet 的通道均值和标准差做归一化。训练和预测调用同一套预处理。[img2vec-pytorch 实现](https://github.com/christiansafka/img2vec/blob/master/img2vec_pytorch/img_to_vec.py)
2. **迁移学习**。ResNet-18 已经在 ImageNet 上训练过，项目直接调用其默认的 `avgpool` 层输出，每张图得到一个 512 维向量。卷积网络只做前向计算，项目训练时更新的是后面的逻辑回归参数。[TorchVision ResNet-18](https://docs.pytorch.org/vision/0.19/models/generated/torchvision.models.resnet18.html)
3. **多分类逻辑回归**。分类器对每类计算一个分数 `w_k · x + b_k`，再用 softmax 将分数转为类别概率，选出概率最大的类别。代码使用 `LogisticRegression(max_iter=1000)`，在固定版本下默认采用 `lbfgs` 求解和 L2 正则化。[scikit-learn 逻辑回归文档](https://scikit-learn.org/1.3/modules/generated/sklearn.linear_model.LogisticRegression.html)
4. **评估与保存**。准确率等于测试集中预测正确的图片数除以测试图片总数。脚本用 `joblib` 保存分类器和类别列表，预测时用类别列表把数字结果还原为名称。ResNet-18 权重由 TorchVision 单独管理。[scikit-learn 准确率文档](https://scikit-learn.org/1.3/modules/generated/sklearn.metrics.accuracy_score.html)

## 结果如何解读

发布版在 Windows CPU 上读取了全部 1,125 张图，固定切分下预测正确 219 / 225 张，测试集准确率为 **97.33%**。用训练生成的模型运行单图预测也已验证。

- 这是一次固定种子的随机留出评估，代码沿用原项目的切分方式。用 SHA-256 检查这次切分，有 7 张测试图片在训练集中存在内容相同的副本，可能抬高测试分数。比较模型时，可以先按图像内容去重，或把同源图片放进同一划分，再报告混淆矩阵和宏平均 F1。
- 四个类别的样本量不同。准确率反映整体命中率，混淆矩阵更适合查看多云、晴天等外观相近的场景被混淆的频率。
- 模型总会从四个已知标签里选一个。雪、雾、室内照片和夜景等输入超出这组标签，输出应当仅作为图像分类演示来理解。

## 涉及的知识点

| 知识点 | 对照项目学习 |
| --- | --- |
| 监督学习与标签编码 | 用目录名给图像打标签，理解类别索引如何随模型一起保存。 |
| CNN、残差连接与全局平均池化 | 从 `224 × 224` 的 RGB 张量追踪到一张图对应的 512 维特征。 |
| 迁移学习与固定特征提取 | 理解为何小数据集上可以复用预训练网络，只拟合下游分类器。 |
| 多分类逻辑回归、softmax 和 L2 正则化 | 理解线性分类器如何根据特征为四类评分，正则化如何约束权重。 |
| 划分、随机种子与数据泄漏 | 对照训练命令理解留出测试的作用，以及重复图片为什么会影响分数。 |
| 模型持久化与推理一致性 | 对比 `train.py` 和 `predict.py`，理解输入预处理、特征维度与类别映射如何保持一致。 |

课程背景来自 B 站《计算机视觉实战》。数据的学术来源与许可见 [Mendeley Data 发布页](https://data.mendeley.com/datasets/4drtyfjtfy/1)。
