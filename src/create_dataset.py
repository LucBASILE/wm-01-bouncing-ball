import numpy as np
import torch

class BallsDataset(torch.utils.data.Dataset):
    def __init__(self, data_path: str):
        with np.load(data_path) as data:
            self.data = torch.from_numpy(data["images_dataset"]).unsqueeze(1)
            self.labels = torch.from_numpy(data["coordinates_dataset"])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


if __name__ == "__main__":
    BallsDataset("./data/train_dataset.npz")
