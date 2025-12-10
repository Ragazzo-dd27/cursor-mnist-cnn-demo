# 简介
基于 PyTorch 的 MNIST 卷积神经网络示例，包含数据加载、训练、验证与推理可视化。

# 目录结构
- `config.py`：超参数与路径配置。
- `data.py`：数据集加载与预处理。
- `model.py`：`SimpleCNN` 模型。
- `train.py`：训练/验证循环，保存最佳模型。
- `inference.py`：加载最佳模型，随机抽取测试样本可视化预测。
- `data/`：自动下载的 MNIST 数据。
- `best_mnist_cnn.pth`：训练得到的最佳权重（运行后生成）。

# 环境准备
1. 安装依赖（建议使用虚拟环境）：
   ```bash
   pip install torch torchvision matplotlib
   ```
2. （可选）如需更快下载，提前手动放置 MNIST 数据至 `data/`。

# 训练
```bash
python train.py
```
- 训练完成会在当前目录生成 `best_mnist_cnn.pth`。
- 可在 `config.py` 中调整学习率、批大小、训练轮数等。

# 推理与可视化
```bash
python inference.py             # 默认随机抽 5 张
python inference.py --sample-size 10  # 自定义抽样数量
```
- 窗口会显示每张图的预测值与真实标签。
- 已设置中文字体回退，若仍乱码可将标题改为英文或安装中文字体。

# 复现性
- `config.py` 中的随机种子固定；推理阶段设置了确定性模式。

# 许可证
根据实际需要自行添加（默认未指定）。

