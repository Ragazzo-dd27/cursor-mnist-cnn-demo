import argparse
import random
import torch
import matplotlib
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

from config import device, data_dir, model_path, seed
from model import SimpleCNN


def setup_font():
    """
    设置 Matplotlib 字体，避免中文乱码；Windows 通常有 SimHei。
    若本机缺少中文字体，可改为英文字段。
    """
    matplotlib.rcParams["font.family"] = ["SimHei", "Arial Unicode MS", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False


def set_seed(seed_value: int):
    random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
    # 确保可复现性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_model():
    model = SimpleCNN().to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def load_test_dataset():
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    test_ds = datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform
    )
    return test_ds


@torch.no_grad()
def sample_and_predict(model, test_ds, sample_size=5):
    sample_size = min(sample_size, len(test_ds))
    indices = random.sample(range(len(test_ds)), sample_size)
    imgs, labels = zip(*(test_ds[i] for i in indices))

    batch = torch.stack(imgs).to(device)
    logits = model(batch)
    preds = logits.argmax(dim=1).cpu().tolist()
    labels = [lbl for lbl in labels]

    return imgs, preds, labels


def plot_results(imgs, preds, labels):
    plt.figure(figsize=(12, 3))
    for i, (img, pred, label) in enumerate(zip(imgs, preds, labels)):
        plt.subplot(1, len(imgs), i + 1)
        plt.imshow(img.squeeze(0), cmap="gray")
        plt.title(f"预测: {pred}\n真实: {label}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="MNIST CNN 推理演示")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5,
        help="随机抽取的测试样本数量，默认 5",
    )
    args = parser.parse_args()

    set_seed(seed)
    setup_font()
    model = load_model()
    test_ds = load_test_dataset()
    imgs, preds, labels = sample_and_predict(model, test_ds, sample_size=args.sample_size)
    plot_results(imgs, preds, labels)


if __name__ == "__main__":
    main()


