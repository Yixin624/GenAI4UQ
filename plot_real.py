# plot_real.py — timeseries field triplets (obs_k-aware; autoregressive fallback)
import os, json, glob, re
import numpy as np
import torch
import matplotlib.pyplot as plt
from joblib import load

from config import Config
import ae_dr  # noqa: F401
from models import FN_Net

# ===== hyperparameters =====
# If you only want to plot the first few samples in the mapping, set an integer; None means plot all mapped samples
MAX_PAIRS_TO_PLOT = None
CMAP_FIELD = "viridis"
CMAP_ERR   = "coolwarm"
DPI        = 200
Npath_FALLBACK = 2000   # number of paths used in on-the-fly computation
FIG_TITLE_SRC = True    # Whether to include source file/on-the-fly computation in figure title

# ===== paths (all from Config) =====
PCA_LIST_PATH   = getattr(Config, "PCA_TIMES_PATH", None)
TIMESERIES_NPZ  = getattr(Config, "TIMESERIES_NPZ", None)
RAW_PT_PATH     = Config.RAW_PRESSURE_PT if Config.TASK == "pressure" else Config.RAW_SAT_PT
SAVE_ROOT       = os.path.join(os.path.abspath(os.path.dirname(__file__)), Config.SAVE_DIRECTORY)

AR_INIT_MODE = getattr(Config, "AR_INIT_MODE", "zero")  # "zero" | "dataset_mean"

# ========== utilities ==========
def _load_obs_meta():
    """Load cropping and well location info from prep's obs_points.json"""
    default = {"crop_mode": "topleft", "target_h": 64, "target_w": 128, "obs_points": None}
    if not PCA_LIST_PATH:
        return default
    meta_path = os.path.join(os.path.dirname(PCA_LIST_PATH), "obs_points.json")
    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)
        out = {
            "crop_mode": str(meta.get("crop_mode", default["crop_mode"])),
            "target_h": int(meta.get("target_h", default["target_h"])),
            "target_w": int(meta.get("target_w", default["target_w"])),
        }
        if "obs_points" in meta and isinstance(meta["obs_points"], list):
            out["obs_points"] = [(int(y), int(x)) for (y, x) in meta["obs_points"]]
        else:
            out["obs_points"] = None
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
    if th > H or tw > W:
        raise ValueError(f"Cannot crop from {(H,W)} to {(th,tw)}.")
    mode = (mode or "topleft").lower()
    if mode == "center":
        h0 = (H - th)//2; w0 = (W - tw)//2
    else:
        h0 = 0; w0 = 0
    return arr[:, h0:h0+th, w0:w0+tw, :]

def _dir_t(savedir: str, t: int): return os.path.join(savedir, f"t{t}")

def _find_best_trial_info_path(savedir: str, t_index: int):
    for p in [os.path.join(_dir_t(savedir, t_index), "best_trial_info.json"),
              os.path.join(savedir, f"best_trial_info_t{t_index}.json")]:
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
    return None, None

def _resolve_checkpoint_path(savedir: str, t: int, hint: str | None):
    if hint and os.path.exists(hint):
        return hint
    patt = glob.glob(os.path.join(_dir_t(savedir, t), "*", "checkpoints", "checkpoint_*.pt"))
    if not patt:
        patt = glob.glob(os.path.join(_dir_t(savedir, t), "*", "checkpoint_*.pt"))
    if patt:
        patt.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return patt[0]
    return None

def _build_model_from_info(best_info, x_dim, y_dim, device, ckpt_path):
    """Infer input_dim from the first layer weights/meta info of the checkpoint, compatible with versions with/without x_prev"""
    cfg   = best_info["config"]
    state = torch.load(ckpt_path, map_location=device)
    input_dim  = state.get("input_dim", None)
    output_dim = state.get("output_dim", x_dim)
    if input_dim is None:
        w0 = state["model_state_dict"].get("model.0.weight", None)
        if isinstance(w0, torch.Tensor):
            input_dim = int(w0.shape[1])
        else:
            input_dim = y_dim + x_dim + x_dim
    model = FN_Net(
        input_dim=input_dim, output_dim=output_dim,
        n_neurons=cfg["n_neurons"], n_hidden_layers=cfg["n_hidden_layers"],
        dropout_rate=cfg["dropout_rate"],
    ).to(device)
    model.load_state_dict(state["model_state_dict"]); model.eval()
    return model, input_dim

def _try_load_saved_latents_by_obs(results_dir, t, obs_k):
    """Load ensembles by obs_k; return (latents, path) or (None,None)"""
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

def _read_obs_map_or_scan(savedir: str, ts_npz_path: str | None):
    """Return [(obs_k, rid), ...]"""
    pairs = []
    map_json = os.path.join(savedir, "obs_map.json")
    if os.path.exists(map_json):
        try:
            mp = json.load(open(map_json, "r"))
            obs_list = mp.get("obs_indices", [])
            rids = mp.get("global_rids", None)
            if rids is None and ts_npz_path and os.path.exists(ts_npz_path):
                ts = np.load(ts_npz_path)
                if "test_idx" in ts:
                    test_idx = ts["test_idx"]
                    rids = [int(test_idx[k]) for k in obs_list]
            if rids is None:
                rids = obs_list
            return [(int(k), int(r)) for k, r in zip(obs_list, rids)]
        except Exception as e:
            print(f"[map] warn: bad obs_map.json: {e}")
    # Scan disk
    obs_set = set()
    for td in glob.glob(os.path.join(savedir, "t*", "EnsembleForecasts")):
        for fn in os.listdir(td):
            m = re.match(r"obs_(\d+)_t\d+_\d+\.npy$", fn)
            if m: obs_set.add(int(m.group(1)))
    obs_list = sorted(obs_set)
    # Map to rid
    if ts_npz_path and os.path.exists(ts_npz_path):
        try:
            ts = np.load(ts_npz_path)
            if "test_idx" in ts:
                return [(k, int(ts["test_idx"][k])) for k in obs_list]
        except Exception as e:
            print(f"[map] warn: fail to read TS_NPZ_PATH for mapping: {e}")
    print("[map] fallback: use rid=obs_k (may not match ground truth)")
    return [(k, k) for k in obs_list]

# ========== main flow ==========
def main():
    device = Config.DEVICE
    os.makedirs(SAVE_ROOT, exist_ok=True)

    # 1) Crop and ground truth
    meta = _load_obs_meta()
    raw = _to_numpy(torch.load(RAW_PT_PATH))
    raw = _crop_by_mode(raw, (meta["target_h"], meta["target_w"]), meta["crop_mode"])
    N,H,W,T = raw.shape
    print(f"[data] RAW(cropped) = {raw.shape} | crop_mode={meta['crop_mode']}")

    # 2) Load AE/PCA assets + timeseries package (get Dx,Dy)
    if not (os.path.exists(PCA_LIST_PATH) and os.path.exists(TIMESERIES_NPZ)):
        raise FileNotFoundError("Missing PCA_LIST_PATH or TIMESERIES_NPZ")
    pkg = load(PCA_LIST_PATH)
    pca_list = pkg.get("pca_list", None)
    assert pca_list is not None and len(pca_list) >= T
    ts_npz = np.load(TIMESERIES_NPZ)
    X_all, Y_all = ts_npz["X_all"], ts_npz["Y_all"]
    _, _, Dx = X_all.shape
    _, _, Dy = Y_all.shape

    # 3) Determine (obs_k, rid) pairs
    pairs = _read_obs_map_or_scan(SAVE_ROOT, TIMESERIES_NPZ)
    if MAX_PAIRS_TO_PLOT is not None:
        pairs = pairs[:int(MAX_PAIRS_TO_PLOT)]
    if not pairs:
        raise RuntimeError("No available obs_k / rid mapping; run Evaluation.py first.")
    print(f"[map] pairs = {pairs}")

    # 4) Preload models and statistics for each t (for on-the-fly computation)
    per_t = []
    for t in range(T):
        info_p = _find_best_trial_info_path(SAVE_ROOT, t)
        if info_p is None:
            per_t.append(None); print(f"[warn] t={t} missing best_trial_info"); continue
        with open(info_p, "r") as f:
            best_info = json.load(f)
        ckpt = _resolve_checkpoint_path(SAVE_ROOT, t, best_info.get("checkpoint_path"))
        if ckpt is None:
            per_t.append(None); print(f"[warn] t={t} missing checkpoint"); continue
        pkgt, _ = _resolve_training_npz(SAVE_ROOT, t)
        if pkgt is None:
            per_t.append(None); print(f"[warn] t={t} missing training_data.npz"); continue

        # Statistics
        y_mean_t, y_std_t = pkgt["y_sample_mean"], pkgt["y_sample_std"]
        x_mean_t, x_std_t = pkgt["x_sample_mean"], pkgt["x_sample_std"]
        if t == 0:
            xprev_mean_t, xprev_std_t = pkgt["xprev_mean"], pkgt["xprev_std"]
        else:
            xprev_mean_t, xprev_std_t = x_mean_t, x_std_t

        per_t.append(dict(best_info=best_info, ckpt=ckpt,
                          y_mean=y_mean_t, y_std=y_std_t,
                          x_mean=x_mean_t, x_std=x_std_t,
                          xprev_mean=xprev_mean_t, xprev_std=xprev_std_t))

    # 5) Plot for each (obs_k, rid)
    for (obs_k, rid) in pairs:
        print(f"\n==== obs_{obs_k} (rid {rid}) ====")

        # Try to load ensembles for all t; if any is missing, compute the entire sequence on-the-fly and save
        have_all = True
        latents_by_t = {}
        for t in range(T):
            arr, src = _try_load_saved_latents_by_obs(SAVE_ROOT, t, obs_k)
            if arr is None:
                have_all = False; break
            latents_by_t[t] = arr

        if not have_all:
            print("[info] Some/all ensembles missing, computing autoregressively on-the-fly and saving.")
            # Initialize x_prev (in unnormalized domain)
            if AR_INIT_MODE == "dataset_mean":
                x_prev_paths = per_t[0]["xprev_mean"].copy()[None, :].repeat(Npath_FALLBACK, axis=0)
            else:
                x_prev_paths = np.zeros((Npath_FALLBACK, Dx), dtype=np.float32)

            for t in range(T):
                st = per_t[t]
                if st is None:
                    print(f"[warn] t={t} 缺资产，跳过")
                    continue
                model_t, input_dim = _build_model_from_info(st["best_info"], Dx, Dy, device=Config.DEVICE, ckpt_path=st["ckpt"])
                y_t = Y_all[rid, t, :]
                y_std_safe     = np.where(st["y_std"]     < 1e-8, 1.0, st["y_std"])
                xprev_std_safe = np.where(st["xprev_std"] < 1e-8, 1.0, st["xprev_std"])
                y_rep   = np.tile(((y_t - st["y_mean"]) / y_std_safe).astype(np.float32)[None, :], (Npath_FALLBACK, 1))
                xprev_n = ((x_prev_paths - st["xprev_mean"]) / xprev_std_safe).astype(np.float32)
                z_t     = np.random.randn(Npath_FALLBACK, Dx).astype(np.float32)
                if input_dim == Dy + Dx:
                    inp_np = np.hstack([y_rep, z_t])
                else:
                    inp_np = np.hstack([y_rep, xprev_n, z_t])
                with torch.no_grad():
                    pred_norm = model_t(torch.from_numpy(inp_np).to(Config.DEVICE)).cpu().numpy()
                x_t = pred_norm * st["x_std"] + st["x_mean"]
                x_prev_paths = x_t.copy()

                # Save in Evaluation same format
                out_dir = os.path.join(_dir_t(SAVE_ROOT, t), "EnsembleForecasts")
                os.makedirs(out_dir, exist_ok=True)
                fn = os.path.join(out_dir, f"obs_{obs_k}_t{t}_{Npath_FALLBACK}.npy")
                np.save(fn, x_t)
                latents_by_t[t] = x_t
                print(f"[save] {fn}  shape={x_t.shape}")

        # Plot triptych for each t
        for t in range(T):
            x_t = latents_by_t.get(t, None)
            if x_t is None:
                print(f"[skip] t={t} no latents")
                continue
            field_stack = pca_list[t].inverse_transform(x_t).reshape(len(x_t), H, W)
            pred_mean = field_stack.mean(axis=0)
            true_field = raw[rid, :, :, t]
            err = pred_mean - true_field

            vmin = float(min(true_field.min(), pred_mean.min()))
            vmax = float(max(true_field.max(), pred_mean.max()))
            err_absmax = float(np.max(np.abs(err)))
            rmse = float(np.sqrt(np.mean((pred_mean - true_field) ** 2)))
            mae  = float(np.mean(np.abs(pred_mean - true_field)))

            out_dir = _dir_t(SAVE_ROOT, t)
            os.makedirs(out_dir, exist_ok=True)
            fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
            im0 = axes[0].imshow(true_field, cmap=CMAP_FIELD, vmin=vmin, vmax=vmax)
            axes[0].set_title("True"); plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
            im1 = axes[1].imshow(pred_mean, cmap=CMAP_FIELD, vmin=vmin, vmax=vmax)
            axes[1].set_title("Prediction mean"); plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
            im2 = axes[2].imshow(err, cmap=CMAP_ERR, vmin=-err_absmax, vmax=err_absmax)
            axes[2].set_title(f"Error (RMSE={rmse:.3f}, MAE={mae:.3f})"); plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
            for ax in axes: ax.axis("off")

            title_extra = ""
            if FIG_TITLE_SRC:
                title_extra = " | cached" if have_all else f" | AR-{Npath_FALLBACK}"
            plt.suptitle(f"t={t} | obs_{obs_k} (rid {rid}){title_extra}")
            plt.tight_layout(rect=[0, 0, 1, 0.92])

            out_png = os.path.join(out_dir, f"panel_obs{obs_k}_rid{rid}.png")
            plt.savefig(out_png, dpi=DPI, bbox_inches="tight"); plt.close()
            print(f"[OK] saved {out_png}")

    print("\n[done] All done.")

if __name__ == "__main__":
    main()
