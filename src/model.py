"""Small Conv1D heartbeat classifier, sized to fit a small FPGA with hls4ml.

Only layers that hls4ml's PyTorch frontend supports are used:
Conv1d, ReLU, MaxPool1d, Flatten, Linear. (No BatchNorm/Dropout to keep the
hardware graph simple; softmax is left out of the model and applied in software.)

Shapes for the default settings (input length 187):
    Conv1d(1->8,  k=7)  -> 8 x 181 -> MaxPool(4) -> 8 x 45
    Conv1d(8->16, k=5)  -> 16 x 41 -> MaxPool(4) -> 16 x 10
    Flatten             -> 160
    Linear(160->32) -> ReLU -> Linear(32->5)
About 6k parameters and about 42k multiply-accumulates per beat.
"""

import torch.nn as nn

from data import N_SAMPLES


def _out_len(length, kernel, pool):
    return (length - kernel + 1) // pool


class ECGNet(nn.Module):
    def __init__(self, n_classes=5, c1=8, c2=16, k1=7, k2=5, pool=4, hidden=32):
        super().__init__()
        length = _out_len(_out_len(N_SAMPLES, k1, pool), k2, pool)
        self.config = dict(n_classes=n_classes, c1=c1, c2=c2, k1=k1, k2=k2,
                           pool=pool, hidden=hidden)
        self.conv1 = nn.Conv1d(1, c1, kernel_size=k1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(pool)
        self.conv2 = nn.Conv1d(c1, c2, kernel_size=k2)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(pool)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(c2 * length, hidden)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(hidden, n_classes)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        return self.fc2(x)  # logits, apply softmax/argmax outside the model
