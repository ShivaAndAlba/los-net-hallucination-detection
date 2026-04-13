import torch
from torch.utils.data import Dataset


class CombinedDatasetCTS(Dataset):
    """CombinedDataset + pre-computed text features for CTS-Temporal model."""

    def __init__(self, path, text_features_path=None, topk_dim=1000):
        data = torch.load(path, map_location="cpu", weights_only=False)
        self.tds = data["tds"][:, :, :topk_dim]
        self.atp = data["atp"]
        self.atp_r = data["atp_r"]
        self.labels = data["labels"].float()

        if text_features_path is not None:
            tf_data = torch.load(text_features_path, map_location="cpu", weights_only=False)
            self.text_features = tf_data["text_features"].float()
            threshold = tf_data.get("threshold", "?")
            assert len(self.text_features) == len(self.labels), \
                f"Text features length {len(self.text_features)} != data length {len(self.labels)}"
            print(f"Loaded {len(self.labels)} samples + text features (thr={threshold}) from {path}")
        else:
            self.text_features = None
            print(f"Loaded {len(self.labels)} samples (no text features) from {path}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        if self.text_features is not None:
            return self.tds[idx], self.atp[idx], self.atp_r[idx], self.text_features[idx], self.labels[idx]
        else:
            return self.tds[idx], self.atp[idx], self.atp_r[idx], self.labels[idx]
