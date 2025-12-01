# train_model.py — autoregressive: input = [y_t, x_{t-1}, z_t] -> x_t
import os
import time
import shutil
import tempfile
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ray.air import session
try:
    from ray.tune import Checkpoint
except Exception:
    try:
        from ray.air import Checkpoint
    except Exception:
        Checkpoint = None

from models import FN_Net
from data import DataModule
from config import Config
from utils import make_folder, make_timestep_dir, save_data, ODEUtils

def train_model(config):
    current_dir = os.path.abspath(os.path.dirname(__file__))
    results_root = os.path.join(current_dir, Config.SAVE_DIRECTORY)
    make_folder(results_root)

    data_module = DataModule(Config())
    ode_utils = ODEUtils(Config())
    device = Config.DEVICE

    # === timeseries only ===
    if not getattr(Config, "TIME_SERIES", True):
        raise RuntimeError("Only time-series mode is supported.")
    if "t_index" not in config or config["t_index"] is None:
        raise ValueError("TIME_SERIES=True 时，必须在 config 中提供 t_index")
    t_index = int(config["t_index"])

    # now return x_prev (aligned with splitting)
    x_sample, y_sample, xprev_sample, X_test, y_test, Xprev_test = data_module.data_generator.load_data(t_index=t_index)
    print(f"[train_model] TIME_SERIES=True, t_index={t_index}")

    savedir_t = make_timestep_dir(results_root, t_index)
    trial_name = session.get_trial_name() if hasattr(session, "get_trial_name") else os.getenv("TUNE_TRIAL_NAME", "trial")
    savedir = os.path.join(savedir_t, trial_name)
    make_folder(savedir)
    checkpoint_dir = os.path.join(savedir, "checkpoints")
    make_folder(checkpoint_dir)

    # ===== Normalization statistics (independent) =====
    # Target x_t
    x_sample_mean = x_sample.mean(axis=0)
    x_sample_std  = np.where(x_sample.std(axis=0) < 1e-8, 1.0, x_sample.std(axis=0))
    # Condition  y_t
    y_sample_mean = y_sample.mean(axis=0)
    y_sample_std  = np.where(y_sample.std(axis=0) < 1e-8, 1.0, y_sample.std(axis=0))
    # Added: recursive condition x_{t-1}
    xprev_mean = xprev_sample.mean(axis=0)
    xprev_std  = np.where(xprev_sample.std(axis=0) < 1e-8, 1.0, xprev_sample.std(axis=0))

    # ===== Normalization =====
    x_sample_normalized    = (x_sample    - x_sample_mean) / x_sample_std
    y_sample_normalized    = (y_sample    - y_sample_mean) / y_sample_std
    xprev_sample_normalized= (xprev_sample- xprev_mean)    / xprev_std

    # Health check
    for name, arr in [("x_sample_normalized", x_sample_normalized),
                      ("y_sample_normalized", y_sample_normalized),
                      ("xprev_sample_normalized", xprev_sample_normalized)]:
        if not np.isfinite(arr).all():
            bad = np.where(~np.isfinite(arr))
            raise ValueError(f"{name} contains non-finite values at indices {bad}")

    # ===== Generative labeling (teacher label for target x_t) =====
    # Consistent with before: use (x_sample_normalized, y_sample_normalized) + zT to generate xTrain (normalized domain)
    TRAIN_SIZE = max(Config.TRAIN_SIZE, int(x_sample.shape[0] * 1))
    idx_sel = np.random.choice(y_sample.shape[0], size=TRAIN_SIZE, replace=True)
    y0_train = y_sample_normalized[idx_sel]               # (B, Dy)
    xprev_sel = xprev_sample_normalized[idx_sel]          # (B, Dx) —— Added, used in input
    zT = np.random.randn(TRAIN_SIZE, x_sample.shape[1])   # (B, Dx)

    xTrain = ode_utils.Gen_labeled_data(
        x_sample_normalized, y_sample_normalized, zT, y0_train, Config.Y_VAR_NEW, Config.IT_SIZE
    )
    xTrain = xTrain.detach().cpu()                        # Target (normalized domain)

    # ===== Concatenate "big y" as model input: [y_t_norm, x_{t-1}_norm, z_t] =====
    yTrain = torch.from_numpy(np.hstack((y0_train, xprev_sel, zT))).float()

    # DataLoader
    train_loader, val_loader = data_module.prepare_dataloaders(xTrain, yTrain, config["batch_size"])

    # ===== Save training package (including x_prev statistics for recursive evaluation) =====
    all_data = {
        'x_sample': x_sample, 'y_sample': y_sample, 'xprev_sample': xprev_sample,
        'y0_train': y0_train, 'zT': zT,
        'xTrain': xTrain.numpy(), 'yTrain': yTrain.numpy(),
        'X_test': X_test, 'y_test': y_test, 'Xprev_test': Xprev_test,
        'x_sample_mean': x_sample_mean, 'x_sample_std':  x_sample_std,
        'y_sample_mean': y_sample_mean, 'y_sample_std':  y_sample_std,
        'xprev_mean': xprev_mean, 'xprev_std': xprev_std,      # Added
        't_index': t_index,
    }
    data_fn = "training_data.npz"
    save_data(savedir, all_data, filename=data_fn)
    data_path = os.path.join(savedir, data_fn)

    # ===== Model =====
    Dx = x_sample.shape[1]
    Dy = y_sample.shape[1]
    input_dim = Dy + Dx + Dx      # y_t + x_{t-1} + z_t
    output_dim = Dx               # Predict x_t
    model = FN_Net(
        input_dim=input_dim,
        output_dim=output_dim,
        n_neurons=config["n_neurons"],
        n_hidden_layers=config["n_hidden_layers"],
        dropout_rate=config["dropout_rate"],
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config["lr"])

    # ===== Resume/Early stopping variables =====
    start_epoch = 0
    best_val_loss = float('inf')
    best_generalization_gap = float('inf')
    train_loss_history, val_loss_history = [], []
    patience_counter = 0
    best_checkpoint_path = None

    ray_ckpt = None
    try:
        ray_ckpt = session.get_checkpoint()
    except Exception:
        ray_ckpt = None

    if ray_ckpt is not None:
        try:
            with ray_ckpt.as_directory() as ckpt_dir:
                state_path = os.path.join(ckpt_dir, "state.pt")
                if os.path.exists(state_path):
                    state = torch.load(state_path, map_location=device)
                    model.load_state_dict(state["model_state_dict"])
                    optimizer.load_state_dict(state["optimizer_state_dict"])
                    start_epoch = int(state.get("epoch", -1)) + 1
                    best_val_loss = float(state.get("best_val_loss", float('inf')))
                    best_generalization_gap = float(state.get("best_generalization_gap", float('inf')))
                    train_loss_history = list(state.get("train_loss_history", []))
                    val_loss_history   = list(state.get("val_loss_history", []))
                    patience_counter   = int(state.get("patience_counter", 0))
                    best_checkpoint_path = state.get("best_checkpoint_path", None)
                    print(f"[RESUME] Resumed from epoch {start_epoch}")
                else:
                    print("[RESUME] Ray checkpoint found but state.pt missing; start fresh.")
        except Exception as e:
            print(f"[RESUME] Failed to restore from Ray checkpoint: {e}")

    min_delta = 1e-4
    patience = 10
    t0 = time.time()
    total_epochs = int(config["max_epochs"])

    for epoch in range(start_epoch, total_epochs):
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device, non_blocking=True)  # Target x_t (norm)
            batch_y = batch_y.to(device, non_blocking=True)  # Input [y_t_norm, xprev_norm, z]
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch_y)
            loss = criterion(outputs, batch_X)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                outputs = model(batch_y)
                val_loss += criterion(outputs, batch_X).item()

        avg_train = train_loss / max(1, len(train_loader))
        avg_val   = val_loss   / max(1, len(val_loader))
        train_loss_history.append(avg_train)
        val_loss_history.append(avg_val)

        gap = avg_val - avg_train

        should_save = False
        if avg_val < best_val_loss - min_delta:
            best_val_loss = avg_val; should_save = True; patience_counter = 0
        if gap < best_generalization_gap:
            best_generalization_gap = gap; should_save = True; patience_counter = 0
        if not should_save:
            patience_counter += 1

        if should_save:
            local_ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": avg_val,
                "train_loss": avg_train,
                "train_loss_history": train_loss_history,
                "val_loss_history": val_loss_history,
                "input_dim": input_dim, "output_dim": output_dim, "t_index": t_index,
                "best_val_loss": best_val_loss,
                "best_generalization_gap": best_generalization_gap,
                "patience_counter": patience_counter,
                "best_checkpoint_path": None,
            }
            ckpt_name = f"checkpoint_{epoch}.pt"
            best_checkpoint_path = os.path.join(checkpoint_dir, ckpt_name)
            torch.save(local_ckpt, best_checkpoint_path)
            local_ckpt["best_checkpoint_path"] = best_checkpoint_path

        epochs_done = epoch + 1
        progress_pct = round(100.0 * epochs_done / total_epochs, 2)
        elapsed = time.time() - t0
        eta_sec = max(0.0, (total_epochs - epochs_done) * (elapsed / max(1, epochs_done)))
        eta_min = round(eta_sec / 60.0, 2)

        payload = {
            "train_loss": avg_train,
            "val_loss":   avg_val,
            "epoch": epoch,
            "patience_counter": patience_counter,
            "checkpoint_path": best_checkpoint_path,
            "data_path": data_path,
            "trial_name": trial_name if (trial_name := os.getenv("TUNE_TRIAL_NAME")) else "trial",
            "progress_pct": progress_pct,
            "elapsed_min": round(elapsed / 60.0, 2),
            "eta_min": eta_min,
            "train_loss_history": train_loss_history,
            "val_loss_history":   val_loss_history,
            "t_index": t_index,
        }

        state_all = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss_history": train_loss_history,
            "val_loss_history": val_loss_history,
            "best_val_loss": best_val_loss,
            "best_generalization_gap": best_generalization_gap,
            "patience_counter": patience_counter,
            "best_checkpoint_path": best_checkpoint_path,
            "t_index": t_index,
        }

        tmpdir = tempfile.mkdtemp()
        try:
            torch.save(state_all, os.path.join(tmpdir, "state.pt"))
            if Checkpoint is not None:
                session.report(payload, checkpoint=Checkpoint.from_directory(tmpdir))
            else:
                session.report(payload)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        if patience_counter >= patience:
            print(f"Early stopping triggered after {epoch + 1} epochs")
            break
        if len(train_loss_history) >= 10:
            if (train_loss_history[-1] - train_loss_history[-10] < -min_delta and
                val_loss_history[-1]   - val_loss_history[-10]   >  min_delta):
                print(f"Early stopping triggered after {epoch + 1} epochs due to overfitting")
                break
