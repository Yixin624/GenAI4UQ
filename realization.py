# realization.py — wells timeseries panel (autoregressive-aware; test_idx mapping)
import os, json, glob, re
import numpy as np
import torch
import matplotlib.pyplot as plt
from joblib import load

from config import Config
import ae_dr  # noqa: F401
from models import FN_Net

# ===== Panel parameters =====
REALIZATION_IDX     = 0                 # Global sample index (effective only when no mapping/override)
OBS_IDX_OVERRIDE    = None              # if hope to directly use specified obs_k, e.g., 25, set as int
WELL_IDS_TO_PLOT    = [1,2,3,4,5,6,7,8,9,10]
Npath               = 2000
SHOW_GRAY_PATHS     = True
FIG_PATH            = os.path.join(Config.SAVE_DIRECTORY, "well_realizations_timeseries_panel.png")

# ===== Paths =====
PCA_LIST_PATH   = getattr(Config, "PCA_TIMES_PATH", None)
TIMESERIES_NPZ  = getattr(Config, "TIMESERIES_NPZ", None)
RAW_PT_PATH     = Config.RAW_PRESSURE_PT if Config.TASK == "pressure" else Config.RAW_SAT_PT
RESULTS_DIR     = os.path.join(os.path.abspath(os.path.dirname(__file__)), Config.SAVE_DIRECTORY)
AR_INIT_MODE    = getattr(Config, "AR_INIT_MODE", "zero")

# ========== Utilities ==========
def _load_obs_meta():
    default = {"crop_mode": "topleft", "target_h": 64, "target_w": 128, "obs_points": None}
    if not PCA_LIST_PATH: return default
    meta_path = os.path.join(os.path.dirname(PCA_LIST_PATH), "obs_points.json")
    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)
        out = {
            "crop_mode": str(meta.get("crop_mode", default["crop_mode"])),
            "target_h": int(meta.get("target_h", default["target_h"])),
            "target_w": int(meta.get("target_w", default["target_w"])),
        }
        out["obs_points"] = [(int(y), int(x)) for (y,x) in meta.get("obs_points", [])] if "obs_points" in meta else None
        return out
    except Exception:
        return default

def _to_numpy(obj):
    if isinstance(obj, dict):
        for k in ["data","arr","tensor"]:
            if k in obj: obj = obj[k]; break
        else:
            obj = next(iter(obj.values()))
    if torch.is_tensor(obj):
        obj = obj.detach().cpu().numpy()
    return np.asarray(obj)

def _crop_by_mode(arr, target_hw, mode: str):
    th, tw = target_hw
    N,H,W,T = arr.shape
    if th > H or tw > W: raise ValueError(f"Cannot crop from {(H,W)} to {(th,tw)}.")
    mode = (mode or "topleft").lower()
    if mode == "center":
        h0 = (H - th)//2; w0 = (W - tw)//2
    else:
        h0 = 0; w0 = 0
    return arr[:, h0:h0+th, w0:w0+tw, :]

def _find_best_trial_info_path(savedir: str, t: int):
    for p in [os.path.join(savedir, f"t{t}", "best_trial_info.json"),
              os.path.join(savedir, f"best_trial_info_t{t}.json")]:
        if os.path.exists(p): return p
    return None

def _resolve_training_npz(savedir: str, t: int):
    info_p = _find_best_trial_info_path(savedir, t)
    if info_p:
        with open(info_p, "r") as f:
            info = json.load(f)
        dp = info.get("data_path")
        if dp and os.path.exists(dp):
            return np.load(dp, allow_pickle=True), dp
    cands = glob.glob(os.path.join(savedir, f"t{t}", "*", "training_data.npz"))
    if cands:
        cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return np.load(cands[0], allow_pickle=True), cands[0]
    return None, None

def _resolve_checkpoint_path(savedir: str, t: int, hint: str | None):
    if hint and os.path.exists(hint): return hint
    globbed = glob.glob(os.path.join(savedir, f"t{t}", "*", "checkpoints", "checkpoint_*.pt"))
    if not globbed:
        globbed = glob.glob(os.path.join(savedir, f"t{t}", "*", "checkpoint_*.pt"))
    if globbed:
        globbed.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return globbed[0]
    return None

def _build_model_from_info(best_info, x_dim, y_dim, device, ckpt_path):
    cfg = best_info["config"]
    state = torch.load(ckpt_path, map_location=device)
    input_dim = state.get("input_dim")
    output_dim = state.get("output_dim", x_dim)
    if input_dim is None:
        w0 = state["model_state_dict"].get("model.0.weight")
        input_dim = int(w0.shape[1]) if isinstance(w0, torch.Tensor) else (y_dim + x_dim + x_dim)
    model = FN_Net(
        input_dim=input_dim, output_dim=output_dim,
        n_neurons=cfg["n_neurons"], n_hidden_layers=cfg["n_hidden_layers"],
        dropout_rate=cfg["dropout_rate"],
    ).to(device)
    model.load_state_dict(state["model_state_dict"]); model.eval()
    return model, input_dim

def _try_load_saved_latents(results_dir, t, obs_k: int | None):
    if obs_k is None: return None, None
    ens_dir = os.path.join(results_dir, f"t{t}", "EnsembleForecasts")
    if not os.path.isdir(ens_dir): return None, None
    cands = glob.glob(os.path.join(ens_dir, f"obs_{obs_k}_t{t}_*.npy"))
    if not cands: return None, None
    def _n_from(fn):
        m = re.search(rf"obs_{obs_k}_t{t}_(\d+)\.npy", os.path.basename(fn))
        return int(m.group(1)) if m else -1
    cands.sort(key=_n_from, reverse=True)
    lat = np.load(cands[0])
    return lat, cands[0]

# ========== Main process ==========
def main():
    device = Config.DEVICE
    savedir = RESULTS_DIR
    os.makedirs(savedir, exist_ok=True)

    # timeseries package (use test_idx for mapping)
    ts_npz = np.load(TIMESERIES_NPZ)
    test_idx = ts_npz.get("test_idx", None)

    # Cropping + ground truth
    meta = _load_obs_meta()
    raw = _to_numpy(torch.load(RAW_PT_PATH))
    raw = _crop_by_mode(raw, (meta["target_h"], meta["target_w"]), meta["crop_mode"])
    N,H,W,T = raw.shape
    print(f"[data] RAW (cropped) = {raw.shape}")

    # AE/PCA list
    pkg = load(PCA_LIST_PATH)
    pca_list = pkg["pca_list"]
    X_all, Y_all = ts_npz["X_all"], ts_npz["Y_all"]
    _, _, Dx = X_all.shape
    _, _, Dy = Y_all.shape

    # Determine obs_k and rid
    obs_k = None
    rid_to_plot = REALIZATION_IDX
    if OBS_IDX_OVERRIDE is not None:
        obs_k = int(OBS_IDX_OVERRIDE)
        if test_idx is None or obs_k < 0 or obs_k >= len(test_idx):
            raise ValueError(f"OBS_IDX_OVERRIDE={obs_k} out of range or missing test_idx")
        rid_to_plot = int(test_idx[obs_k])
        print(f"[map] use OBS_IDX_OVERRIDE={obs_k} -> global rid={rid_to_plot}")
    else:
        if os.path.exists(os.path.join(savedir, "obs_map.json")):
            mp = json.load(open(os.path.join(savedir, "obs_map.json"), "r"))
            if mp.get("obs_indices"):
                obs_k = int(mp["obs_indices"][0])
                g = mp.get("global_rids", None)
                rid_to_plot = int(g[0]) if (g and len(g) > 0) else (int(test_idx[obs_k]) if test_idx is not None else obs_k)
                print(f"[map] using obs_{obs_k} -> rid={rid_to_plot}")
        elif test_idx is not None:
            hits = np.where(test_idx == REALIZATION_IDX)[0]
            if len(hits) > 0:
                obs_k = int(hits[0]); rid_to_plot = REALIZATION_IDX
                print(f"[map] global rid={REALIZATION_IDX} in test set -> obs_{obs_k}")
            else:
                print(f"[map] global rid={REALIZATION_IDX} not in test set, cannot directly reuse disk ensembles.")

    # Observation well coordinates
    if meta.get("obs_points"):
        obs_pts = meta["obs_points"]
    else:
        k_total = int(getattr(Config, "SAT_OBS_K", 10))
        k_fps = max(1, k_total - 2)
        rng = np.random.RandomState(42)
        all_pts = np.array([(i,j) for i in range(H) for j in range(W)])
        chosen = [all_pts[rng.choice(len(all_pts))]]
        for _ in range(k_fps-1):
            d = np.min([((all_pts-c)**2).sum(1) for c in chosen], axis=0)
            chosen.append(all_pts[np.argmax(d)])
        fps_pts = [tuple(p) for p in chosen]
        obs_pts = fps_pts + [(0, W//2), (H-1, W//2)]
    for wid in WELL_IDS_TO_PLOT:
        assert 1 <= wid <= len(obs_pts)

    # True value time series
    y_true_ts = {wid: raw[rid_to_plot, obs_pts[wid-1][0], obs_pts[wid-1][1], :] for wid in WELL_IDS_TO_PLOT}

    # Prediction: prioritize reading obs_k's ensembles; if none, compute autoregressively
    preds_each_well = {wid: np.zeros((Npath, T), dtype=np.float32) for wid in WELL_IDS_TO_PLOT}
    have_saved_any = False
    if obs_k is not None:
        for t in range(T):
            latents, src = _try_load_saved_latents(savedir, t, obs_k)
            if latents is None:
                continue
            have_saved_any = True
            field = pca_list[t].inverse_transform(latents).reshape(latents.shape[0], H, W)
            for wid, (yy, xx) in enumerate(obs_pts, start=1):
                if wid in preds_each_well:
                    preds_each_well[wid][:, t] = field[:, yy, xx]

    if not have_saved_any:
        print("[info] no saved ensembles usable — running autoregressive rollout.")
        # Collect models and statistics
        per_t = []
        for t in range(T):
            info_p = _find_best_trial_info_path(savedir, t)
            if info_p is None:
                per_t.append(None); continue
            with open(info_p, "r") as f:
                best_info = json.load(f)
            ckpt_path = _resolve_checkpoint_path(savedir, t, best_info.get("checkpoint_path"))
            if ckpt_path is None:
                per_t.append(None); continue
            pkgt, _ = _resolve_training_npz(savedir, t)
            if pkgt is None:
                per_t.append(None); continue
            if t == 0:
                xprev_mean, xprev_std = pkgt["xprev_mean"], pkgt["xprev_std"]
            else:
                xprev_mean, xprev_std = pkgt["x_sample_mean"], pkgt["x_sample_std"]
            per_t.append(dict(
                best_info=best_info, ckpt=ckpt_path,
                y_mean=pkgt["y_sample_mean"], y_std=pkgt["y_sample_std"],
                x_mean=pkgt["x_sample_mean"], x_std=pkgt["x_sample_std"],
                xprev_mean=xprev_mean, xprev_std=xprev_std
            ))

        x_prev_paths = np.zeros((Npath, Dx), dtype=np.float32)  # Unnormalized domain
        for t in range(T):
            st = per_t[t]
            if st is None: continue
            model_t, input_dim = _build_model_from_info(st["best_info"], Dx, Dy, device, st["ckpt"])

            y_t = Y_all[rid_to_plot, t, :]
            y_std_safe = np.where(st["y_std"] < 1e-8, 1.0, st["y_std"])
            xprev_std_safe = np.where(st["xprev_std"] < 1e-8, 1.0, st["xprev_std"])
            y_rep   = np.tile(((y_t - st["y_mean"]) / y_std_safe).astype(np.float32)[None, :], (Npath, 1))
            xprev_n = ((x_prev_paths - st["xprev_mean"]) / xprev_std_safe).astype(np.float32)
            z_t     = np.random.randn(Npath, Dx).astype(np.float32)

            if input_dim == Dy + Dx:
                inp_np = np.hstack([y_rep, z_t])
            else:
                inp_np = np.hstack([y_rep, xprev_n, z_t])

            with torch.no_grad():
                pred_norm = model_t(torch.from_numpy(inp_np).to(device)).cpu().numpy()
            x_t = pred_norm * st["x_std"] + st["x_mean"]
            x_prev_paths = x_t.copy()

            field = pca_list[t].inverse_transform(x_t).reshape(Npath, H, W)
            for wid, (yy, xx) in enumerate(obs_pts, start=1):
                if wid in preds_each_well:
                    preds_each_well[wid][:, t] = field[:, yy, xx]

    # Plotting
    pred_mean_each_well = {wid: preds_each_well[wid].mean(axis=0) for wid in WELL_IDS_TO_PLOT}
    n_rows = len(WELL_IDS_TO_PLOT)
    fig, axes = plt.subplots(n_rows, 1, figsize=(7.6, 2.9*n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]
    time_axis = np.arange(T)

    for i, wid in enumerate(WELL_IDS_TO_PLOT):
        ax = axes[i]

        # 1) First plot gray ensembles (bottom layer)
        if SHOW_GRAY_PATHS:
            ax.plot(
                time_axis, preds_each_well[wid].T,
                color='0.80', linewidth=0.6, alpha=0.35, zorder=1
            )

        # 2) Then plot blue prediction mean (middle layer)
        ax.plot(
            time_axis, pred_mean_each_well[wid],
            color='blue', linewidth=1.8, label='Prediction mean', zorder=2
        )

        # 3) Finally plot red true values (top layer)
        ax.plot(
            time_axis, y_true_ts[wid],
            color='red', linewidth=2.2, label='True', zorder=3
        )


        ax.set_ylabel(f"Well {wid}")
        ax.grid(True, alpha=0.3)
        if i == 0:
            # Ensure legend order is True first
            handles, labels = ax.get_legend_handles_labels()
            order = [labels.index('True'), labels.index('Prediction mean')]
            ax.legend([handles[j] for j in order], [labels[j] for j in order], frameon=False)

    axes[-1].set_xlabel("Time step")
    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"[OK] Saved panel: {FIG_PATH}")

if __name__ == "__main__":
    main()
