import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path

class ExerciseDataset(Dataset):
    def __init__(self, data_dir, sequence_length=30, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.sequence_length = sequence_length
        self.samples = []  # (X_window, Y_window)

        # Iterate through all class folders, BUT we no longer use labels
        class_folders = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])

        for class_folder in class_folders:
            for npy_file in class_folder.glob("*.npy"):
                seq = np.load(npy_file)  # shape (150, 119)

                # Count valid frames (ignore padded all-zero frames)
                valid_len = np.count_nonzero(np.any(seq != 0, axis=1))
                if valid_len <= self.sequence_length:
                    continue

                # Create sliding windows
                for i in range(valid_len - self.sequence_length):
                    X_window = seq[i : i + self.sequence_length]
                    Y_target = seq[i + self.sequence_length]

                    self.samples.append((X_window, Y_target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        X_window, Y_target = self.samples[idx]

        if self.transform:
            X_window = self.transform(X_window)

        return (
            torch.tensor(X_window, dtype=torch.float32),
            torch.tensor(Y_target, dtype=torch.float32)
        )
