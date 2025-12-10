import torch

# 基础超参数配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 64
epochs = 5
learning_rate = 1e-3
seed = 42
data_dir = "./data"
model_path = "best_mnist_cnn.pth"
num_workers = 2


