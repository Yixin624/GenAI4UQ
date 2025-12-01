# plot_metrics.py — metrics from saved ensembles (obs_k-aware; fallback NaN)
import os, json, glob, re
import numpy as np
import torch
import matplotlib.pyplot as plt
from joblib import load

from config import Config
import ae_dr  # noqa: F401

# ===== can be tuned =====
DPI = 200

# ===== paths =====
BASE_DIR      = os.path.abspath(os.path.dirname(__file__))
SAVE_ROOT     = os.path.join(BASE_DIR, Config.SAVE_DIRECTORY)
PCA_LIST_PATH = getattr(Config, "PCA_TIMES_PATH", None)
TS_NPZ_PATH   = getattr(Config, "TIMESERIES_NPZ", None)
RAW_PT_PATH   = os.path.join(BASE_DIR, Config.RAW_PRESSURE_PT if Config.TASK == "pressure" else Config.RAW_SAT_PT)

# ---------- utils ----------
def _dir_t(savedir: str, t: int): return os.path.join(savedir, f"t{t}")

def _load_crop_meta():
    default = {"crop_mode": "topleft", "target_h": 64, "target_w": 128}
    if not PCA_LIST_PATH:
        pass  # typo guard
    if not PCA_LIST_PATH:
        return default
    meta_path = os.path.join(os.path.dirname(PCA_LIST_PATH), "obs_points.json")
    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)
        return {
            "crop_mode": str(meta.get("crop_mode", default["crop_mode"])),
            "target_h": int(meta.get("target_h", default["target_h"])),
            "target_w": int(meta.get("target_w", default["target_w"])),
        }
    except Exception:
        return default

def _to_numpy(obj):
    if isinstance(obj, dict):
        for k in ["data","arr","tensor"]:
            if k in obj: obj = obj[k]; break
        else:
            obj = next(iter(obj.values()))
    if torch.is_tensor(obj): obj = obj.detach().cpu().numpy()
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

def _read_obs_map_or_scan(savedir: str, ts_npz_path: str | None):
    """Return [(obs_k, rid), ...], prefer reading obs_map.json; otherwise scan disk and map using test_idx."""
    map_json = os.path.join(savedir, "obs_map.json")
    if os.path.exists(map_json):
        try:
            mp = json.load(open(map_json, "r"))
            obs_list = [int(x) for x in mp.get("obs_indices", [])]
            rids = mp.get("global_rids", None)
            if rids is None and ts_npz_path and os.path.exists(ts_npz_path):
                ts = np.load(ts_npz_path, allow_pickle=True)
                if "test_idx" in ts:
                    rids = [int(ts["test_idx"][k]) for k in obs_list]
            if rids is None: rids = obs_list
            return [(k, int(r)) for k, r in zip(obs_list, rids)]
        except Exception as e:
            print(f"[map] warn: bad obs_map.json: {e}")

    obs_set = set()
    for td in glob.glob(os.path.join(savedir, "t*", "EnsembleForecasts")):
        for fn in os.listdir(td):
            m = re.match(r"obs_(\d+)_t\d+_\d+\.npy$", fn)
            if m: obs_set.add(int(m.group(1)))
    obs_list = sorted(obs_set)
    if ts_npz_path and os.path.exists(ts_npz_path):
        try:
            ts = np.load(ts_npz_path, allow_pickle=True)
            if "test_idx" in ts:
                return [(k, int(ts["test_idx"][k])) for k in obs_list]
        except Exception as e:
            print(f"[map] warn: ts_npz mapping failed: {e}")
    print("[map] fallback rid=obs_k")
    return [(k, k) for k in obs_list]

def _pick_latest_ens(path_dir, obs_k, t):
    cands = glob.glob(os.path.join(path_dir, f"obs_{obs_k}_t{t}_*.npy"))
    if not cands: return None
    def _n_from(fn):
        m = re.search(rf"obs_{obs_k}_t{t}_(\d+)\.npy", os.path.basename(fn))
        return int(m.group(1)) if m else -1
    cands.sort(key=_n_from, reverse=True)
    return cands[0]

def _r2_2d(y_true, y_pred):
    y = y_true.ravel(); yhat = y_pred.ravel()
    ss_res = np.sum((yhat - y) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - (ss_res / ss_tot if ss_tot > 0 else np.nan)

# ================= main flow =================
def main():
    os.makedirs(SAVE_ROOT, exist_ok=True)

    # crop + ground truth
    crop_meta = _load_crop_meta()
    raw = _to_numpy(torch.load(RAW_PT_PATH))
    raw = _crop_by_mode(raw, (crop_meta["target_h"], crop_meta["target_w"]), crop_meta["crop_mode"])
    N,H,W,T = raw.shape

    # AE/PCA 资产
    if not (os.path.exists(PCA_LIST_PATH) and os.path.exists(TS_NPZ_PATH)):
        raise FileNotFoundError("Missing PCA_LIST_PATH or TIMESERIES_NPZ")
    pkg = load(PCA_LIST_PATH)
    pca_list = pkg["pca_list"]

    # 读取 obs_k ↔ rid 列表
    pairs = _read_obs_map_or_scan(SAVE_ROOT, TS_NPZ_PATH)
    if not pairs:
        raise RuntimeError("No obs_k available for plotting; run Evaluation.py to generate ensembles first.")
    print(f"[map] using pairs: {pairs}")

    # compute RMSE / R2
    rmse_all = []
    r2_all   = []
    labels   = []

    for (obs_k, rid) in pairs:
        labels.append(f"obs_{obs_k} (rid {rid})")
        rmse = np.full(T, np.nan, dtype=np.float32)
        r2   = np.full(T, np.nan, dtype=np.float32)

        for t in range(T):
            ens_dir = os.path.join(SAVE_ROOT, f"t{t}", "EnsembleForecasts")
            latest = _pick_latest_ens(ens_dir, obs_k, t)
            if latest is None:
                print(f"[warn] missing ensemble: obs_{obs_k}, t={t}")
                continue
            latents = np.load(latest)                       # (Npath, Dx)
            field_stack = pca_list[t].inverse_transform(latents).reshape(latents.shape[0], H, W)
            pred_mean = field_stack.mean(axis=0)
            true_field = raw[rid, :, :, t]
            rmse[t] = float(np.sqrt(np.mean((pred_mean - true_field) ** 2)))
            r2[t]   = float(_r2_2d(true_field, pred_mean))

        rmse_all.append(rmse)
        r2_all.append(r2)

    rmse_all = np.stack(rmse_all, axis=0)  # (M,T)
    r2_all   = np.stack(r2_all, axis=0)

    # save values
    np.save(os.path.join(SAVE_ROOT, "rmse_timeseries.npy"), rmse_all)
    np.save(os.path.join(SAVE_ROOT, "r2_timeseries.npy"),   r2_all)

    # plot
    t_axis = np.arange(T)
    plt.figure(figsize=(11,4.2))
    plt.subplot(1,2,1)
    for i, lab in enumerate(labels):
        plt.plot(t_axis, rmse_all[i], label=lab, linewidth=1.6)
    plt.xlabel("Time step"); plt.ylabel("RMSE"); plt.grid(True, alpha=0.3); plt.legend(frameon=False)

    plt.subplot(1,2,2)
    for i, lab in enumerate(labels):
        plt.plot(t_axis, r2_all[i], label=lab, linewidth=1.6)
    plt.xlabel("Time step"); plt.ylabel(r"$R^2$"); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(SAVE_ROOT, "timeseries_metrics.png")
    plt.savefig(fig_path, dpi=DPI, bbox_inches="tight"); plt.close()
    print(f"[OK] saved figure: {fig_path}")

if __name__ == "__main__":
    main()
