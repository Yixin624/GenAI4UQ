# utils.py  — safe I/O + numerically-stable ODE utils + conditional sampling helpers

import os
import math
import time
import uuid
import numpy as np
import torch
from config import Config


def make_folder(folder: str) -> None:
    """Create the folder if it doesn't exist."""
    os.makedirs(folder, exist_ok=True)


def _atomic_save_npz(path: str, data: dict, compressed: bool = False) -> None:
    """
    Robust atomic save for .npz on parallel/network FS:
    - write a unique tmp file in the SAME directory, with .npz suffix
    - fsync file & directory
    - retry os.replace on short-lived visibility issues
    """
    dirpath = os.path.dirname(path) or "."
    os.makedirs(dirpath, exist_ok=True)

    base = os.path.basename(path)
    # Key: temporary filename also ends with .npz to avoid np.savez appending suffix again
    tmp_path = os.path.join(dirpath, f".{base}.{uuid.uuid4().hex}.tmp.npz")

    # Write temporary file
    if compressed:
        np.savez_compressed(tmp_path, **data)
    else:
        np.savez(tmp_path, **data)

    # Explicitly fsync file and directory (needed for some parallel/network FS)
    try:
        with open(tmp_path, "rb") as f:
            os.fsync(f.fileno())
        try:
            dir_fd = os.open(dirpath, os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except Exception:
            pass
    except Exception:
        # Some platforms may not support fsync; ignore
        pass

    # Atomic replace (with retries)
    last_err = None
    for attempt in range(6):
        try:
            os.replace(tmp_path, path)  # Atomic within the same directory
            return
        except (FileNotFoundError, PermissionError) as e:
            last_err = e
            time.sleep(0.05 * (attempt + 1))  # Exponential backoff
    # Last attempt; if still fails, let the error propagate for easier debugging
    os.replace(tmp_path, path)



def make_timestep_dir(base_dir: str, t_index: int | None) -> str:
    """
    For time-series mode, return: base_dir/t{t_index}
    For single-frame mode (t_index None or <0), return: base_dir
    """
    if t_index is None or t_index < 0:
        out = base_dir
    else:
        out = os.path.join(base_dir, f"t{t_index}")
    os.makedirs(out, exist_ok=True)
    return out


def save_data(savedir: str, data_dict: dict, *, filename: str = "training_data.npz", compressed: bool = False) -> str:
    """
    Safely save a dictionary to `savedir/filename` using atomic write.
    Returns the full path written.
    """
    os.makedirs(savedir, exist_ok=True)
    dst = os.path.join(savedir, filename)
    _atomic_save_npz(dst, data_dict, compressed=compressed)
    print(f"Data saved in {dst}")
    return dst


# =========================
# Tensor helpers
# =========================

def _to_tensor(x, device: str, dtype=torch.float32) -> torch.Tensor:
    """Convert numpy/number to tensor on device with dtype (no copy if already tensor)."""
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)


# =========================
# ODE (score-based) utilities — numerically stable
# =========================

class ODEUtils:
    """
    Numerically stable implementation:
      - Clamp lower bounds for alpha/beta2/sigma^2
      - Use log-sum-exp / softmax to avoid exp overflow
      - Check isfinite for zt at each step + clamp as fallback
    """
    def __init__(self, config: Config):
        self.config = config
        self.eps = 1e-8          # small positive floor
        self.clip_big = 1e6      # global clamp to avoid explosions

    # --- coefficients with clamps ---
    def cond_alpha(self, t: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        # alpha = 1 - t + dt  (>= eps)
        a = 1.0 - t + dt
        return torch.clamp(a, min=self.eps)

    def cond_beta2(self, t: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        # beta^2 = t + dt  (>= eps)
        b2 = t + dt
        return torch.clamp(b2, min=self.eps)

    def b(self, t: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        # b = -1 / alpha
        return -1.0 / self.cond_alpha(t, dt)

    def sigma_sq(self, t: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        # sigma^2 = 1 - 2*b*beta2  (>= eps)
        val = 1.0 - 2.0 * self.b(t, dt) * self.cond_beta2(t, dt)
        return torch.clamp(val, min=self.eps)

    @torch.no_grad()
    def solve_ode(
        self,
        t_vec: torch.Tensor,      # (TIME_STEPS+1,)
        zt: torch.Tensor,         # (B, Dx)
        y_sample: torch.Tensor,   # (N, Dy)
        x_sample: torch.Tensor,   # (N, Dx)
        y0_test: torch.Tensor,    # (B, Dy)
        time_steps: int,
        y_var_new
    ) -> torch.Tensor:
        """
        Single ODE rollout (stable version).
        """
        device = zt.device
        eps = self.eps

        # y_var_new may be scalar or vector; convert to tensor with floor
        y_var_new = _to_tensor(y_var_new, device=device, dtype=zt.dtype)
        y_var_new = torch.clamp(y_var_new, min=eps)

        # Likelihood part (B, N): constant across time (only depends on y0 & y_sample)
        diff_y = y0_test[:, None, :] - y_sample[None, :, :]                  # (B,N,Dy)
        log_weight_lik = -0.5 * torch.sum((diff_y ** 2) / y_var_new, dim=2)  # (B,N)

        for j in range(time_steps):
            t_next = t_vec[j + 1]
            dt = t_vec[j] - t_vec[j + 1]     # positive scalar tensor
            dt_val = float(dt.item())

            alpha = self.cond_alpha(t_next, dt).unsqueeze(0)  # (1,)
            beta2 = self.cond_beta2(t_next, dt).unsqueeze(0)  # (1,)
            inv_beta2 = 1.0 / beta2

            # Gaussian part
            diff_x = zt[:, None, :] - alpha * x_sample[None, :, :]           # (B,N,Dx)
            log_weight_gauss = -0.5 * torch.sum((diff_x ** 2) * inv_beta2, dim=2)  # (B,N)

            # Stable softmax weights
            log_w = log_weight_gauss + log_weight_lik                        # (B,N)
            weight = torch.softmax(log_w, dim=1)                             # (B,N)

            # score = E[ -(zt - alpha x)/beta2 | weight ]
            score_gauss = -diff_x * inv_beta2.unsqueeze(-1)                  # (B,N,Dx)
            score = torch.sum(score_gauss * weight[:, :, None], dim=1)       # (B,Dx)

            bcoef = self.b(t_next, dt).unsqueeze(0)                          # (1,)
            sig2  = self.sigma_sq(t_next, dt).unsqueeze(0)                    # (1,)

            # Euler step
            zt = zt - (bcoef * zt - 0.5 * sig2 * score) * dt_val

            # Safety checks & clamp
            if not torch.isfinite(zt).all():
                zt = torch.nan_to_num(zt, nan=0.0, posinf=self.clip_big, neginf=-self.clip_big)
            zt = torch.clamp(zt, -self.clip_big, self.clip_big)

        return zt

    @torch.no_grad()
    def Gen_labeled_data(
        self,
        x_sample,      # (N, Dx) numpy or tensor
        y_sample,      # (N, Dy)
        zT,            # (B, Dx)
        y0_train,      # (B, Dy)
        y_var_new,     # scalar or (Dy,)
        it_size: int
    ) -> torch.Tensor:
        """
        Generate training labels xTrain (stable version + handle tail batch).
        Returns xTrain: (B, Dx) on Config.DEVICE
        """
        device = Config.DEVICE
        # device = getattr(Config, "ODE_DEVICE", "cpu")
        dtype = torch.float32

        x_sample = _to_tensor(x_sample, device, dtype).contiguous()
        y_sample = _to_tensor(y_sample, device, dtype).contiguous()
        y0_train = _to_tensor(y0_train, device, dtype).contiguous()
        zT       = _to_tensor(zT, device, dtype).contiguous()
        y_var_new = _to_tensor(y_var_new, device, dtype)

        # pre-flight checks
        for name, arr in dict(x_sample=x_sample, y_sample=y_sample, y0_train=y0_train, zT=zT).items():
            if not torch.isfinite(arr).all():
                idx = torch.where(~torch.isfinite(arr))
                raise ValueError(f"[Gen_labeled_data] {name} has non-finite at {idx}")

        data_size = y0_train.shape[0]
        Dx = x_sample.shape[1]
        xTrain = torch.empty((data_size, Dx), device=device, dtype=dtype)

        # time grid (from 1 -> 0)
        T = 1.0
        t_vec = torch.linspace(T, 0.0, Config.TIME_STEPS + 1, device=device, dtype=dtype)

        it_size = int(it_size)
        assert it_size > 0, "it_size must be positive"
        n_full = data_size // it_size
        remainder = data_size % it_size

        def _process_span(beg: int, end: int):
            it_zt = zT[beg:end, :]
            it_y0 = y0_train[beg:end, :]
            out = self.solve_ode(t_vec, it_zt, y_sample, x_sample, it_y0, Config.TIME_STEPS, y_var_new)
            xTrain[beg:end, :] = out

        for jj in range(n_full):
            beg = jj * it_size
            end = beg + it_size
            _process_span(beg, end)
            if jj % 10 == 0 or jj == n_full - 1:
                pct = (jj + 1) / max(1, n_full) * 100.0
                print(f"[Gen_labeled_data] {jj + 1}/{n_full} full-batches processed "
                    f"({pct:.1f}%).")


        if remainder > 0:
            beg = n_full * it_size
            end = data_size
            _process_span(beg, end)
            print("[Gen_labeled_data] Tail batch processed.")
            print("[Gen_labeled_data] 100.0% done.")

        # post checks
        if not torch.isfinite(xTrain).all():
            bad = torch.where(~torch.isfinite(xTrain))
            bad_rows = torch.unique(bad[0])[:10].tolist()
            raise ValueError(f"xTrain has non-finite values at rows (first 10): {bad_rows}")

        xTrain = torch.nan_to_num(xTrain, nan=0.0, posinf=self.clip_big, neginf=-self.clip_big)
        xTrain.clamp_(-self.clip_big, self.clip_big)

        return xTrain


# =========================
# Conditional sampling helpers (for evaluation / realizations)
# =========================

def conditional_sample_step(model: torch.nn.Module,
                            y_t_norm: torch.Tensor,
                            Dx: int,
                            Npath: int,
                            device: str) -> np.ndarray:
    """
    Single-step conditional sampling: given standardized observation y_t_norm (1, Dy),
    sample Z~N(0,I) and concatenate with y_t_norm, input to model to generate Npath predictions (PC scores).
    Returns shape: (Npath, Dx)
    """
    assert y_t_norm.ndim == 2 and y_t_norm.shape[0] == 1, "y_t_norm should be (1, Dy)"
    z_t = torch.randn(Npath, Dx, device=device)                 # (Npath, Dx)
    y_rep = y_t_norm.expand(Npath, -1).to(device)               # (Npath, Dy)
    inp = torch.cat([y_rep, z_t], dim=1)                        # (Npath, Dy+Dx)
    with torch.no_grad():
        pred_pc = model(inp).detach().cpu().numpy()             # (Npath, Dx)
    return pred_pc

def conditional_sample_step_autoreg(model: torch.nn.Module,
                                    y_t_norm: torch.Tensor,
                                    xprev_norm: torch.Tensor,
                                    Dx: int,
                                    Npath: int,
                                    device: str) -> np.ndarray:
    """
    Autoregressive single-step sampling: input [y_t_norm (1,Dy), xprev_norm (1,Dx)], sample z_t ~ N(0,I) for each path.
    Returns pred_pc: (Npath, Dx)  —— standardized domain x_t predictions
    """
    assert y_t_norm.ndim == 2 and y_t_norm.shape[0] == 1
    assert xprev_norm.ndim == 2 and xprev_norm.shape[0] == 1
    z_t = torch.randn(Npath, Dx, device=device)                # (Npath, Dx)
    y_rep = y_t_norm.expand(Npath, -1).to(device)              # (Npath, Dy)
    xprev_rep = xprev_norm.expand(Npath, -1).to(device)        # (Npath, Dx)
    inp = torch.cat([y_rep, xprev_rep, z_t], dim=1)            # (Npath, Dy+Dx+Dx)
    with torch.no_grad():
        pred_pc = model(inp).detach().cpu().numpy()
    return pred_pc

def normalize_with_stats(arr: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    std_safe = np.where(std < 1e-8, 1.0, std)
    return (arr - mean) / std_safe


def conditional_sample_step_with_fixed_z(model: torch.nn.Module,
                                         y_t_norm: torch.Tensor,
                                         z_fixed: torch.Tensor,
                                         device: str) -> np.ndarray:
    """
    Single-step conditional sampling (shared fixed Z for the entire segment): z_fixed: (Npath, Dx)
    """
    assert y_t_norm.ndim == 2 and y_t_norm.shape[0] == 1
    assert z_fixed.ndim == 2
    y_rep = y_t_norm.expand(z_fixed.shape[0], -1).to(device)    # (Npath, Dy)
    inp = torch.cat([y_rep, z_fixed.to(device)], dim=1)         # (Npath, Dy+Dx)
    with torch.no_grad():
        pred_pc = model(inp).detach().cpu().numpy()             # (Npath, Dx)
    return pred_pc


def rollout_timeseries_realizations(
    models_by_t,                 # list[nn.Module], length T
    pca_list,                    # list[PCA],      length T
    Y_all: np.ndarray,           # (N, T, Dy)  conditional observations (consistent with timeseries package)
    realization_idx: int,        # which sample to plot trajectories for
    obs_points,                  # [(y,x), ...] list of observation well coordinates (length K)
    H: int, W: int,              # cropped grid height and width
    Npath: int = 100,
    resample_each_step: bool = True,  # True=resample Z each step; False=share the same Z for the entire segment
    device: str = "cuda"
):
    """
    Generate realizations of trajectories for all selected wells (done in memory, not saved to disk).

    Returns:
      well_to_paths: dict[well_id] -> np.ndarray (Npath, T)
      well_to_mean:  dict[well_id] -> np.ndarray (T,)
    """
    T = len(models_by_t)
    Dy = Y_all.shape[2]
    Dx = pca_list[0].n_components

    # Normalization statistics (can be replaced with test set statistics; here using full statistics)
    y_mean = Y_all.mean(axis=0)  # (T, Dy)
    y_std = Y_all.std(axis=0)    # (T, Dy)
    y_std = np.where(y_std < 1e-8, 1.0, y_std)

    # Prepare Z
    z_global = None
    if not resample_each_step:
        z_global = torch.randn(Npath, Dx, device=device)

    well_to_paths = {wid: np.zeros((Npath, T), dtype=np.float32)
                     for wid in range(1, len(obs_points) + 1)}

    for t in range(T):
        model_t = models_by_t[t]
        model_t.eval()

        y_t = Y_all[realization_idx, t, :]                           # (Dy,)
        y_t_norm = ((y_t - y_mean[t]) / y_std[t]).reshape(1, -1)     # (1, Dy)
        y_t_norm = torch.from_numpy(y_t_norm.astype(np.float32)).to(device)

        if resample_each_step:
            pred_pc = conditional_sample_step(model_t, y_t_norm, Dx, Npath, device)
        else:
            pred_pc = conditional_sample_step_with_fixed_z(model_t, y_t_norm, z_global, device)

        field = pca_list[t].inverse_transform(pred_pc).reshape(Npath, H, W)

        for wid, (yy, xx) in enumerate(obs_points, start=1):
            well_to_paths[wid][:, t] = field[:, yy, xx]

    well_to_mean = {wid: paths.mean(axis=0) for wid, paths in well_to_paths.items()}
    return well_to_paths, well_to_mean
