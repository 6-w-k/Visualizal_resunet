# ResUNet 特征画板

下载或克隆本仓库，双击 `index.html` 可离线查看 5 个马匹样本。输入原图和 8 个网络阶段等宽排列。每个多通道列支持独立上下滚动，点击图像可放大。

## 模型与数据

模型基于 [rishikksh20/ResUnet](https://github.com/rishikksh20/ResUnet/tree/99985126ada5d649f8a3e2fd828cc67f1e606920)。在 [Weizmann Horse](https://www.kaggle.com/datasets/ztaihong/weizmann-horse-database) 的 262 对训练图像上训练 75 轮，以 65 对验证图像选取权重。第 65 轮验证集平均 Dice 为 0.8688。

`weights/best.pt` 包含推理参数、轮次和验证 Dice。训练使用 224 × 224 输入。画板用同一组权重在 256 × 256 输入上重新推理，展示各隐藏通道独立归一化后的响应，输出层使用 0 到 1 的固定概率色标。

## 重新导出特征图

在仓库根目录运行。建议使用 Python 3.11 和 PyTorch 2.4，导出脚本自动选择 CUDA 或 CPU。

```sh
python -m pip install torch numpy pillow
python export_features.py
```

生成的 `horse-feature-assets.zip` 可解压到 `assets/`。网页自带已导出的图像。

## 训练入口

`train_horse.py` 使用 CUDA。在仓库根目录准备 `data/train` 和 `data/valid`，各含 `input_crop` 与 `mask_crop` 子目录。照片与掩膜使用同名 JPG。原实验按文件名排序后用 Python 随机种子 42 打乱，前 262 对训练，后 65 对验证。输入等比缩放并居中补边至 224 × 224，掩膜使用最近邻缩放，读入时以 128 为阈值。

运行 `python train_horse.py`，每轮验证并更新根目录的 `last.pt`，验证 Dice 提高时更新 `best.pt`。
