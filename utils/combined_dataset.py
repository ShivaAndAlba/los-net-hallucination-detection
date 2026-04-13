import torch
from torch.utils.data import Dataset

class CombinedDataset(Dataset):
    def __init__(self, path, topk_dim=1000):
        data = torch.load(path, map_location="cpu", weights_only=False)
        self.tds = data["tds"][:, :, :topk_dim]
        self.atp = data["atp"]
        self.atp_r = data["atp_r"]
        self.labels = data["labels"].float()
        print(f"Loaded {len(self.labels)} samples from {path}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.tds[idx], self.atp[idx], self.atp_r[idx], self.labels[idx]
