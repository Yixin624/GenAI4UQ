# visualization.py — multidim-friendly metrics & plots
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import r2_score

# SciPy option:(KDE）
try:
    from scipy import stats
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

from config import Config
from utils import save_data


def plot_loss(savedir, train_losses, val_losses):
    os.makedirs(savedir, exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.rcParams.update({'font.size': 14})
    plt.plot(train_losses, label="Training Loss (MSE)")
    plt.plot(val_losses, label="Validation Loss (MSE)")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training and Validation Loss Over Epochs")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(savedir, 'loss_history.png'), dpi=300, bbox_inches='tight')
    plt.close()

# ========== util：R²  ==========
def _compute_r2_all_dims(x_true_2d: np.ndarray, y_pred_2d: np.ndarray):
    """
    input: (N, Dx)
    returns:
      r2_per_dim: (Dx,) — raw values
      r2_macro:   float  — mean over dimensions (ignoring NaN)
    """
    # raw per-dimension R²
    r2_raw = r2_score(x_true_2d, y_pred_2d, multioutput='raw_values')
    r2_raw = np.asarray(r2_raw, dtype=np.float64)

    # Some dimensions may have zero variance, resulting in NaN; overall R² uses "valid dimension mean"
    r2_macro = float(np.nanmean(r2_raw)) if r2_raw.size else float('nan')
    return r2_raw, r2_macro

# ========== visualization: real vs predicted (multidim) ==========
def plot_real_vs_pred(
    savedir,
    val_loader,
    model,
    dims: list[int] | None = None,   # specify which dimensions to plot; None for automatic selection
    max_dims: int = 6,               # maximum number of dimensions to plot when auto-selecting (to avoid too many plots)
    point_size: float = 6.0
):
    """
    Collect the entire validation set, compute per-dimension R² and overall R², and plot real vs predicted scatter plots for several dimensions.
    - When dims=None, automatically select the top max_dims dimensions with the largest variance (more informative).
    - Saves:
        - Validation_R2_per_dim.npy
        - Validation_R2_summary.txt
        - parity_dim{k}.png (several files) 
        - r2_bar.png (per-dimension R² bar chart)
    """
    os.makedirs(savedir, exist_ok=True)
    device = Config.DEVICE
    model.eval()

    # Collect the entire validation set matrices
    xs, ys = [], []
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            outputs = model(batch_y)
            xs.append(batch_X.detach().cpu().numpy())
            ys.append(outputs.detach().cpu().numpy())

    x_true = np.concatenate(xs, axis=0)  # (N, Dx)
    y_pred = np.concatenate(ys, axis=0)  # (N, Dx)
    assert x_true.shape == y_pred.shape, f"Shape mismatch: {x_true.shape} vs {y_pred.shape}"

    N, Dx = x_true.shape

    # Per-dimension / overall R²
    r2_per_dim, r2_macro = _compute_r2_all_dims(x_true, y_pred)

    # Save R² values
    save_data(
        savedir,
        {
            "r2_per_dim": r2_per_dim,
            "r2_macro": np.array([r2_macro], dtype=np.float32),
        },
        filename="Validation_R2_per_dim.npz"
    )
    with open(os.path.join(savedir, "Validation_R2_summary.txt"), "w") as f:
        f.write(f"Validation R2 (macro mean over dimensions): {r2_macro:.6f}\n")
        f.write("Per-dimension R2 (index: value):\n")
        for k, v in enumerate(r2_per_dim):
            f.write(f"  dim {k}: {v:.6f}\n")

    print("Validation performance:")
    print(f"  R² (macro over dims): {r2_macro:.6f}")

    # Select dimensions to plot
    if dims is None:
        # Choose dimensions with larger variance (more informative)
        var = x_true.var(axis=0)
        order = np.argsort(var)[::-1]
        dims_to_plot = order[:min(max_dims, Dx)].tolist()
    else:
        # Validity check
        dims_to_plot = [int(d) for d in dims if 0 <= int(d) < Dx]
        if not dims_to_plot:
            # Fallback to plot at least one dimension
            dims_to_plot = [0]

    # Per-dimension parity plot
    for k in dims_to_plot:
        xt = x_true[:, k]
        yp = y_pred[:, k]

        # Fit line y = a x + b (for reference only)
        if np.allclose(xt.std(), 0):
            slope, intercept = 0.0, float(np.mean(yp))
        else:
            slope, intercept = np.polyfit(xt, yp, 1)

        line = slope * xt + intercept
        r2_k = r2_per_dim[k] if k < len(r2_per_dim) else np.nan

        plt.figure(figsize=(6.2, 5.6))
        plt.rcParams.update({'font.size': 12})
        plt.scatter(xt, yp, s=point_size, alpha=0.7, label='Samples')
        plt.plot(xt, line, color='red', linewidth=1.5,
                 label=f'Fit line (R²={r2_k:.3f})')
        # y=x reference line
        m = [min(xt.min(), yp.min()), max(xt.max(), yp.max())]
        plt.plot(m, m, color='gray', linestyle='--', linewidth=1, label='y = x')

        plt.xlabel("True")
        plt.ylabel("Predicted")
        plt.title(f"Parity plot - dim {k}")
        plt.legend(frameon=False)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(savedir, f'parity_dim{k}.png'), dpi=300, bbox_inches='tight')
        plt.close()

    # Per-dimension R² bar chart (useful for quickly identifying which dimensions are difficult to learn)
    plt.figure(figsize=(min(12, 0.25 * max(Dx, 10)), 4.0))
    plt.rcParams.update({'font.size': 11})
    plt.bar(np.arange(Dx), np.nan_to_num(r2_per_dim, nan=0.0))
    plt.xlabel("Dimension (PC index)")
    plt.ylabel(r"$R^2$")
    plt.title(f"Per-dimension R$^2$ (macro mean={r2_macro:.3f})")
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(savedir, 'r2_bar.png'), dpi=300, bbox_inches='tight')
    plt.close()

# ========== KDE distribution plot (single dimension) ==========
def plot_distribution(savedir, x_test_sample, ensemble_pred, plot_index, inx_obs, case_number=1):
    """
    Equivalent to the original, but more robust:
    - Allows skipping KDE automatically if SciPy is not available (only saves true value vertical line + a note).
    - x_test_sample: (N_test, Dx)    True samples (used for x-axis range)
    - ensemble_pred: (Npath, Dx)     Ensemble predictions for the observation condition
    - plot_index:    Dimension index to plot
    - inx_obs:       Index of the observation sample in the test set (used for naming)
    """
    os.makedirs(savedir, exist_ok=True)
    x_true = x_test_sample[inx_obs]
    x_min = x_test_sample[:, plot_index].min()
    x_max = x_test_sample[:, plot_index].max()
    N_interp = 200
    grid_plot = np.linspace(x_min, x_max, N_interp)

    fig, ax = plt.subplots(figsize=(8, 6))

    if _HAS_SCIPY:
        kernel = stats.gaussian_kde(ensemble_pred[:, plot_index])
        grid_pdf = kernel(grid_plot)
        ax.fill_between(grid_plot, grid_pdf, alpha=0.6)
    else:
        # Fallback mode without SciPy: only plot histogram (density)
        vals = ensemble_pred[:, plot_index]
        ax.hist(vals, bins=30, density=True, alpha=0.6)

    ax.axvline(x_true[plot_index], color='r', linewidth=2, label='True')
    ax.set_xlabel(f"variable_{plot_index}")
    ax.set_ylim(0, None)
    ax.legend()
    plt.tight_layout()
    out_path = os.path.join(savedir, f"distribution_obs_{inx_obs}_case_{case_number}_dim_{plot_index}.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()

# ========== (Optional) Convenient entry point for exporting basic metrics ==========
def evaluate_and_plot(
    savedir,
    val_loader,
    model,
    dims: list[int] | None = None,
    max_dims: int = 6
):
    """
    Convenient function: accomplishes in one go
      - Per-dimension/overall R² evaluation + saving
      - Parity plots for selected dimensions
      - Per-dimension R² bar chart
    """
    return plot_real_vs_pred(savedir, val_loader, model, dims=dims, max_dims=max_dims)

    