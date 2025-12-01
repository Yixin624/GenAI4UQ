# Evaluation.py — autoregressive rollout with optional teacher forcing + obs_map.json
import os
import json
import glob
import numpy as np
import torch
import ray

from config import Config
from models import FN_Net
from visualization import plot_distribution


# ===== same with config  =====
EVAL_CFG = {
    "select_obs_indices": None,   # specify test sample indices; None means randomly select num_cases
    "num_cases": 5,
    "Npath": 2000,
    # 3 initial: "zero" | "dataset_mean" | "truth"
    "init_mode": getattr(Config, "AR_INIT_MODE", "zero"),
    # whether to enable teacher forcing (use true x_{t-1} at each step)
    "use_teacher_forcing": getattr(Config, "AR_USE_TEACHER_FORCING", False),
}

# ===== paths =====
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
SAVE_DIR = os.path.join(BASE_DIR, Config.SAVE_DIRECTORY)
TS_NPZ_PATH = os.path.join(BASE_DIR, Config.TIMESERIES_NPZ)

# ================= utilities =================
def _dir_t(savedir: str, t: int): return os.path.join(savedir, f"t{t}")

def _find_best_trial_info_path(savedir: str, t_index: int):
    for p in (os.path.join(_dir_t(savedir, t_index), "best_trial_info.json"),
              os.path.join(savedir, f"best_trial_info_t{t_index}.json")):
        if os.path.exists(p): return p
    return None

def _np_load(path: str): return np.load(path, allow_pickle=True)

def _resolve_training_npz(savedir: str, t_index: int):
    info_path = _find_best_trial_info_path(savedir, t_index)
    if info_path:
        try:
            with open(info_path, "r") as f:
                info = json.load(f)
            data_path = info.get("data_path")
            if data_path and os.path.exists(data_path):
                return _np_load(data_path), data_path
        except Exception:
            pass
    patt = glob.glob(os.path.join(_dir_t(savedir, t_index), "*", "training_data.npz"))
    if patt:
        patt.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return _np_load(patt[0]), patt[0]
    raise FileNotFoundError(f"No training_data.npz for t={t_index}")

def _build_model_from_cfg(best_cfg, input_dim: int, output_dim: int, device: str):
    return FN_Net(
        input_dim=input_dim,
        output_dim=output_dim,
        n_neurons=best_cfg['n_neurons'],
        n_hidden_layers=best_cfg['n_hidden_layers'],
        dropout_rate=best_cfg['dropout_rate'],
    ).to(device)

def _resolve_checkpoint_path(per_t_dir: str, best_ckpt_path: str | None):
    if best_ckpt_path and os.path.exists(best_ckpt_path):
        return best_ckpt_path
    patt = glob.glob(os.path.join(per_t_dir, "*", "checkpoints", "checkpoint_*.pt"))
    if not patt:
        patt = glob.glob(os.path.join(per_t_dir, "*", "checkpoint_*.pt"))
    if patt:
        patt.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return patt[0]
    return None

def _normalize_with_stats(x, mean, std):
    std = np.where(std < 1e-8, 1.0, std)
    return (x - mean) / std

@torch.no_grad()
def _conditional_sample_step_autoreg(model, y_t_norm: torch.Tensor, xprev_norm: torch.Tensor,
                                     Dx: int, Npath: int, device: str) -> np.ndarray:
    z = torch.randn(Npath, Dx, device=device)
    y_rep = y_t_norm.expand(Npath, -1).to(device)
    xprev_rep = xprev_norm.expand(Npath, -1).to(device)
    inp = torch.cat([y_rep, xprev_rep, z], dim=1)
    out = model(inp).detach().cpu().numpy()
    return out

def _write_obs_map(savedir: str, obs_indices, T: int, Npath: int):
    """Write obs_k ↔ rid mapping to Results/obs_map.json for other scripts to read."""
    rid_list = None
    try:
        if os.path.exists(TS_NPZ_PATH):
            ts = np.load(TS_NPZ_PATH, allow_pickle=True)
            if "test_idx" in ts:
                rid_list = [int(ts["test_idx"][k]) for k in obs_indices]
    except Exception:
        pass
    if rid_list is None:
        # fallback: if no test_idx, rid=obs_k (just a placeholder to remind user)
        rid_list = [int(k) for k in obs_indices]
    out = {
        "obs_indices": [int(k) for k in obs_indices],
        "global_rids": [int(r) for r in rid_list],
        "Npath": int(Npath),
        "T": int(T),
        "init_mode": str(EVAL_CFG["init_mode"]),
        "use_teacher_forcing": bool(EVAL_CFG["use_teacher_forcing"]),
    }
    os.makedirs(savedir, exist_ok=True)
    with open(os.path.join(savedir, "obs_map.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("[eval] wrote mapping:", os.path.join(savedir, "obs_map.json"))

# ================= main evaluation flow =================
def _timeseries_evaluate():
    device = Config.DEVICE
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Infer T (count how many best_trial_info for t)
    t_list = []
    for t in range(10000):
        if _find_best_trial_info_path(SAVE_DIR, t) is None:
            break
        t_list.append(t)
    if not t_list:
        raise RuntimeError("No best_trial_info found under Results/.")
    T = len(t_list)
    print(f"[eval] T inferred = {T}")

    # Use the package at t=0 to determine test set size and indices
    pkg0, _ = _resolve_training_npz(SAVE_DIR, t_index=0)
    y_test0 = pkg0['y_test']  # (Ntest, Dy)

    if EVAL_CFG["select_obs_indices"] is not None:
        obs_indices = list(EVAL_CFG["select_obs_indices"])
    else:
        num_cases = int(EVAL_CFG["num_cases"])
        obs_indices = np.random.choice(y_test0.shape[0], size=num_cases, replace=False).tolist()

    Npath = int(EVAL_CFG["Npath"])
    _write_obs_map(SAVE_DIR, obs_indices, T, Npath)  # save mapping

    # Prepare models and statistics for each t
    per_t = []
    for t in range(T):
        info_path = _find_best_trial_info_path(SAVE_DIR, t)
        with open(info_path, "r") as f:
            info = json.load(f)
        best_cfg = info["config"]
        per_t_dir = _dir_t(SAVE_DIR, t)
        ckpt_path = _resolve_checkpoint_path(per_t_dir, info.get("checkpoint_path"))

        pkgt, _ = _resolve_training_npz(SAVE_DIR, t)
        x_mean_t, x_std_t = pkgt['x_sample_mean'], pkgt['x_sample_std']
        y_mean_t, y_std_t = pkgt['y_sample_mean'], pkgt['y_sample_std']
        # Statistics for x_{t-1}: use xprev_mean/std saved in package for t=0; for t>0 use previous time step's x statistics
        if t == 0:
            xprev_mean_t, xprev_std_t = pkgt['xprev_mean'], pkgt['xprev_std']
        else:
            pkg_prev, _ = _resolve_training_npz(SAVE_DIR, t-1)
            xprev_mean_t, xprev_std_t = pkg_prev['x_sample_mean'], pkg_prev['x_sample_std']

        x_dim = pkgt['x_sample'].shape[1]
        y_dim = pkgt['y_sample'].shape[1]
        input_dim = y_dim + x_dim + x_dim
        output_dim = x_dim

        model = _build_model_from_cfg(best_cfg, input_dim, output_dim, device)
        if ckpt_path is None:
            print(f"[eval][t={t}] checkpoint missing, skip this t.")
            per_t.append(None); continue
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model_state_dict"]); model.eval()

        per_t.append(dict(
            model=model,
            x_mean=x_mean_t, x_std=x_std_t,
            y_mean=y_mean_t, y_std=y_std_t,
            xprev_mean=xprev_mean_t, xprev_std=xprev_std_t,
            X_test=pkgt['X_test'],
            y_test=pkgt['y_test'],
            Xprev_test=pkgt.get('Xprev_test', None)  # may not exist
        ))


    # Iterate over selected samples, roll through time steps and save obs_k files
    for idx in obs_indices:
        # Initialize previous time step's x_prev (unnormalized domain)
        init_mode = str(EVAL_CFG["init_mode"]).lower()
        if init_mode == "dataset_mean":
            xprev_unnorm = per_t[0]["xprev_mean"].copy()
        elif init_mode == "truth":
            if per_t[0]["Xprev_test"] is not None and idx < per_t[0]["Xprev_test"].shape[0]:
                xprev_unnorm = per_t[0]["Xprev_test"][idx].copy()
            else:
                print(f"[eval][t=0] Xprev_test missing, fallback to zeros")
                xprev_unnorm = np.zeros_like(per_t[0]["xprev_mean"])
        else:  # "zero"
            xprev_unnorm = np.zeros_like(per_t[0]["xprev_mean"])

        for t in range(T):
            if per_t[t] is None:
                print(f"[eval][t={t}] skip (no model).")
                continue

            model_t = per_t[t]["model"]
            y_test_t = per_t[t]["y_test"]
            if idx >= y_test_t.shape[0]:
                print(f"[eval][t={t}] idx {idx} out of range {y_test_t.shape[0]}, skip.")
                continue

            # teacher forcing：using true value x_{t-1}
            if EVAL_CFG["use_teacher_forcing"] and t > 0:
                Xprev_t = per_t[t]["Xprev_test"]
                if Xprev_t is not None and idx < Xprev_t.shape[0]:
                    xprev_unnorm = Xprev_t[idx].copy()
                else:
                    print(f"[eval][t={t}] Xprev_test missing, fallback to predicted mean.")

            # normalization
            y_t = y_test_t[idx]
            y_t_norm  = _normalize_with_stats(y_t, per_t[t]["y_mean"], per_t[t]["y_std"]).astype(np.float32)[None, :]
            xprev_norm = _normalize_with_stats(xprev_unnorm, per_t[t]["xprev_mean"], per_t[t]["xprev_std"]).astype(np.float32)[None, :]

            # sample Npath paths (normalized domain)
            pred_norm = _conditional_sample_step_autoreg(
                model=model_t,
                y_t_norm=torch.from_numpy(y_t_norm).to(device),
                xprev_norm=torch.from_numpy(xprev_norm).to(device),
                Dx=per_t[t]["x_mean"].shape[0],
                Npath=int(Npath),
                device=device
            )  # (Npath, Dx)

            # denormalization
            x_t = pred_norm * per_t[t]["x_std"] + per_t[t]["x_mean"]  # (Npath, Dx)
            xprev_unnorm = x_t.mean(axis=0)  # autoregressive rolling: mean path

            # save
            out_dir = os.path.join(_dir_t(SAVE_DIR, t), "EnsembleForecasts")
            os.makedirs(out_dir, exist_ok=True)
            fn = os.path.join(out_dir, f"obs_{idx}_t{t}_{Npath}.npy")
            np.save(fn, x_t)
            print(f"[eval][t={t}] saved: {fn} — shape={x_t.shape}")
                        # Optional: plot 1D distribution for a selected dimension (e.g., dim 0)
            try:
                dist_dir = os.path.join(out_dir, "Distributions")
                plot_distribution(
                    dist_dir,
                    per_t[t]["X_test"],
                    x_t,
                    plot_index=0,   # here to plot dimension 0, you can later loop over multiple dimensions
                    inx_obs=idx,
                    case_number=1,
                )
            except Exception as e:
                print(f"[eval][t={t}] plot_distribution failed: {e}")


def evaluate():
    try:
        ray.init(ignore_reinit_error=True)
        mode = "TF" if EVAL_CFG["use_teacher_forcing"] else "AR"
        print(f"[eval] TIME-SERIES mode: {mode} | init={EVAL_CFG['init_mode']}")
        _timeseries_evaluate()
    except Exception as e:
        print(f"Error during evaluation: {str(e)}")
    finally:
        ray.shutdown()

if __name__ == "__main__":
    evaluate()
