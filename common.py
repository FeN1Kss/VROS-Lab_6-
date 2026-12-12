import os

import tcpfix
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

NAME = "bloodmnist"
K = 8
C = 3
C1, C2, H = 64, 128, 512
P_MAX = 2
B = 192
K_C = 10
S_F = 25
N_TRAIN = 7000
N_EP = 3
LR0 = 0.02
MOMENTUM = 0.9
C_PHYS = int(os.environ.get("C_PHYS", "6"))
N_TH = C_PHYS // P_MAX
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", NAME + ".npz")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ckpt")


def load_split(path, split, n=None):
    d = np.load(path)
    x = d[f"{split}_images"][:n]
    y = d[f"{split}_labels"][:n].reshape(-1)
    if x.ndim == 3:
        x = x[:, None, :, :]
    else:
        x = x.transpose(0, 3, 1, 2)
    x = torch.from_numpy(np.ascontiguousarray(x)).float()
    x = (x / 255 - 0.5) / 0.5
    return TensorDataset(x, torch.from_numpy(y.astype(np.int64)))


class Net(nn.Module):
    def __init__(self, C, c1, c2, h, K):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(C, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(7 * 7 * c2, h), nn.ReLU(),
            nn.Linear(h, K),
        )

    def forward(self, x):
        return self.head(self.features(x))


def n_params_formula(C, c1, c2, h, K):
    return 9 * C * c1 + c1 + 9 * c1 * c2 + c2 + 49 * c2 * h + h + h * K + K


def build_model():
    torch.manual_seed(0)
    model = Net(C, C1, C2, H, K)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == n_params_formula(C, C1, C2, H, K)
    return model


def setup_threads():
    torch.set_num_threads(N_TH)


def env_rank_world():
    return int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))


def make_loader(train, b, rank, world):
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, shuffle=True, seed=0)
    loader = DataLoader(train, batch_size=b, sampler=sampler, drop_last=True)
    return sampler, loader


def endless_batches(train, b, rank, world):
    sampler, loader = make_loader(train, b, rank, world)
    epoch = 0
    while True:
        sampler.set_epoch(epoch)
        for x, y in loader:
            yield x, y
        epoch += 1


def evaluate(model, test):
    model.eval()
    xs, ys = test.tensors
    probs = []
    with torch.no_grad():
        for i in range(0, len(xs), 512):
            probs.append(torch.softmax(model(xs[i:i + 512]), dim=1))
    prob = torch.cat(probs).numpy()
    y = ys.numpy()
    acc = float((prob.argmax(axis=1) == y).mean())
    auc = float(roc_auc_score(y, prob, multi_class="ovr", average="macro"))
    model.train()
    return acc, auc
