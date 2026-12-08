"""cnn_model.py - load and call Amr's Custom CNN (for Ayman / Wael).
Usage:
    from cnn_model import load_model, predict_digit, predict_batch
    model = load_model("best_custom_cnn.pth")          # CPU or GPU automatically
    digit, conf = predict_digit(model, crop)            # crop: 28x28 uint8, WHITE digit on BLACK background
Input contract (same as training): grayscale, 28x28, white digit on black (like MADBase), values 0-255.
Normalisation applied here: (x/255 - 0.5) / 0.5  ->  range [-1, 1]  (identical to transforms.Normalize((0.5,), (0.5,)))."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def load_model(path="best_custom_cnn.pth", device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CustomCNN().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    model.device = device
    return model


def preprocess(img):
    """img: PIL image or numpy array (H,W) or (H,W,1/3); returns float tensor [1,1,28,28] in [-1,1]."""
    a = np.array(img)
    if a.ndim == 3:
        a = a.mean(axis=2)
    if a.shape != (28, 28):
        import cv2
        a = cv2.resize(a.astype(np.uint8), (28, 28), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(a.astype(np.float32) / 255.0)
    return ((t - 0.5) / 0.5).unsqueeze(0).unsqueeze(0)


@torch.no_grad()
def predict_batch(model, imgs):
    """imgs: list of 28x28 images -> list of (digit, confidence)."""
    x = torch.cat([preprocess(i) for i in imgs]).to(model.device)
    p = F.softmax(model(x), dim=1)
    conf, idx = p.max(1)
    return list(zip(idx.cpu().tolist(), conf.cpu().tolist()))


def predict_digit(model, img):
    return predict_batch(model, [img])[0]
