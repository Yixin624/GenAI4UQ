# data.py — timeseries loader with x_prev for autoregressive training
import os
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
from config import Config

class DataGenerator:
    def __init__(self, config: Config):
        self.config = config

    def load_data(self, t_index: int):
        """
        only sequential：give t_index，sliced from Config.TIMESERIES_NPZ 
          X_t       : (N, Dx) —— training target
          Y_t       : (N, Dy) —— conditional observation
          X_prev    : (N, Dx) —— autoregressive condition (all zeros if t=0)
        return：X_train_val, y_train_val, Xprev_train_val, X_test, y_test, Xprev_test
        （all np.float32）
        """
        assert getattr(self.config, "TIME_SERIES", True), "Only timeseries mode supported."
        assert t_index is not None, "if TIME_SERIES=True give t_index"

        current_dir = os.path.abspath(os.path.dirname(__file__))
        npz_path = getattr(self.config, "TIMESERIES_NPZ", None)
        if npz_path is None:
            raise ValueError("Config.TIMESERIES_NPZ not set.")
        ts_path = os.path.join(current_dir, npz_path)
        if not os.path.exists(ts_path):
            raise FileNotFoundError(f"Timeseries npz not found: {ts_path}")

        pkg = np.load(ts_path)
        if "X_all" not in pkg or "Y_all" not in pkg:
            raise KeyError(f"{ts_path} missing 'X_all' or 'Y_all' keys.")

        X_all = pkg["X_all"]  # (N, T, Dx)
        Y_all = pkg["Y_all"]  # (N, T, Dy)
        N, T, Dx = X_all.shape
        Dy = Y_all.shape[2]
        if t_index < 0 or t_index >= T:
            raise IndexError(f"t_index={t_index} out of range [0, {T-1}]")

        x_t    = X_all[:, t_index, :]                    # (N, Dx) target
        y_t    = Y_all[:, t_index, :]                    # (N, Dy) condition
        if t_index == 0:
            x_prev = np.zeros_like(x_t, dtype=np.float32)
        else:
            x_prev = X_all[:, t_index - 1, :]            # (N, Dx) autoregressive condition
        # unified split: 10% for test, rest for train/val (keep 3-way alignment)
        X_train_val, X_test, y_train_val, y_test, Xprev_train_val, Xprev_test = train_test_split(
            x_t, y_t, x_prev, test_size=0.1, random_state=42
        )

        return (
            X_train_val.astype(np.float32),
            y_train_val.astype(np.float32),
            Xprev_train_val.astype(np.float32),
            X_test.astype(np.float32),
            y_test.astype(np.float32),
            Xprev_test.astype(np.float32),
        )

class CustomDataset(Dataset):
    def __init__(self, X, Y):
        self.X = X if isinstance(X, torch.Tensor) else torch.tensor(X, dtype=torch.float32)
        self.Y = Y if isinstance(Y, torch.Tensor) else torch.tensor(Y, dtype=torch.float32)
        self.X = self.X.contiguous()
        self.Y = self.Y.contiguous()
        if len(self.X) != len(self.Y):
            raise ValueError(f"X and Y sample size mismatch: {len(self.X)} vs {len(self.Y)}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

class DataModule:
    def __init__(self, config: Config):
        self.config = config
        self.data_generator = DataGenerator(config)

    def prepare_dataloaders(self, xTrain, yTrain, batch_size, val_ratio: float = 0.2, seed: int = 42):
        """
        Compose (xTrain, yTrain) into a TensorDataset, then random_split into training and validation subsets,
        returning two DataLoaders. Note: yTrain can be a concatenated "big y" (e.g., [y_t, x_prev, z]).
        """
        # Ensure float32 tensors
        if not isinstance(xTrain, torch.Tensor):
            xTrain = torch.as_tensor(xTrain, dtype=torch.float32)
        if not isinstance(yTrain, torch.Tensor):
            yTrain = torch.as_tensor(yTrain, dtype=torch.float32)

        dataset = TensorDataset(xTrain, yTrain)

        n_total = len(dataset)
        n_val = max(1, int(n_total * val_ratio))
        n_train = n_total - n_val

        g = torch.Generator()
        try:
            g.manual_seed(self.config.RANDOM_SEED.get("torch", seed))
        except Exception:
            g.manual_seed(seed)

        train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=g)

        pin = (self.config.DEVICE == "cuda")
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, drop_last=False, pin_memory=pin
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=pin
        )
        return train_loader, val_loader
