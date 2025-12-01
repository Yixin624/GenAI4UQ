# pressure_ae_prep.py — timeseries AE prep (生成 X_all / Y_all + “pca_list”包装为 DRWrapper)
import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from joblib import dump
import matplotlib.pyplot as plt
import contextlib

from config import Config
from ae_dr import AutoEncoder, DRWrapper  

# ====== default (can be changed as needed or moved to Config)======
N_PC         = getattr(Config, "SAT_PCA_N_COMPONENTS", 20)  # AE latent dimension
DO_CROP      = True
CROP_MODE    = "topleft"            # "center" | "topleft"
TARGET_H     = 64
TARGET_W     = 128
TEST_RATIO   = 0.1
SEED         = 42
SCALE_METHOD = "minmax"          # "standard" | "minmax" | "none"
N_SUB = getattr(Config, "N_SUB", None)   
T_SUB = getattr(Config, "T_SUB", None)   

AE_EPOCHS    = 100#40
AE_BATCH     = 64
AE_LR        = 1e-3
AE_WD        = 1e-5
EARLY_STOP_PATIENCE = 6
USE_MIXED_PRECISION = False  # Only effective on CUDA

# ====== Paths unified using Config, made absolute relative to current script ======
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
RAW_PT_PATH = os.path.join(BASE_DIR, Config.RAW_PRESSURE_PT if Config.TASK == "pressure" else Config.RAW_SAT_PT)
TS_NPZ_PATH = os.path.join(BASE_DIR, Config.TIMESERIES_NPZ)       # Output npz
PCA_PACK_PATH = os.path.join(BASE_DIR, Config.PCA_TIMES_PATH)     # Output joblib
SAVE_ROOT = os.path.dirname(TS_NPZ_PATH)
RESULTS_ROOT = os.path.dirname(PCA_PACK_PATH)
FIG_DIR = os.path.join(RESULTS_ROOT, "recon_fig_times")

def make_dir(p): os.makedirs(p, exist_ok=True)

def to_numpy_from_pt(obj):
    if isinstance(obj, dict):
        for k in ["data", "arr", "tensor"]:
            if k in obj:
                obj = obj[k]; break
        else:
            obj = next(iter(obj.values()))
    if torch.is_tensor(obj):
        obj = obj.detach().cpu().numpy()
    return np.asarray(obj)

def normalize_to_NHWT(arr):
    """Normalize to (N,H,W,T)."""
    if arr.ndim == 4:
        # Common two types: (N,H,W,T) or (N,T,H,W)
        if arr.shape[-1] <= 256 and arr.shape[-1] != arr.shape[-2]:
            return arr
        if arr.shape[1] <= 256 and arr.shape[1] not in (arr.shape[2], arr.shape[3]):
            return np.transpose(arr, (0, 2, 3, 1))
        raise ValueError(f"Ambiguous 4D layout: {arr.shape}")
    elif arr.ndim == 3:
        return arr[..., None]  # (N,H,W) -> (N,H,W,1)
    else:
        raise ValueError(f"Unsupported ndim {arr.ndim}")

def crop_hw(arr, target_h=64, target_w=128, mode="center"):
    N,H,W,T = arr.shape
    if H < target_h or W < target_w:
        raise ValueError(f"Cannot crop from {(H,W)} to {(target_h,target_w)}.")
    if mode == "center":
        h0 = (H - target_h)//2; w0 = (W - target_w)//2
        return arr[:, h0:h0+target_h, w0:w0+target_w, :]
    elif mode == "topleft":
        return arr[:, :target_h, :target_w, :]
    else:
        raise ValueError(f"Unknown CROP_MODE: {mode}")

def farthest_point_sampling(H, W, k_fps=8, seed=42):
    rng = np.random.RandomState(seed)
    all_pts = np.array([(i,j) for i in range(H) for j in range(W)])
    chosen = [all_pts[rng.choice(len(all_pts))]]
    for _ in range(k_fps-1):
        d = np.min([((all_pts-c)**2).sum(1) for c in chosen], axis=0)
        chosen.append(all_pts[np.argmax(d)])
    return [tuple(p) for p in chosen]

def get_obs_points(H, W, k_total=10, seed=42):
    # Config.SAT_OBS_K = K_FPS + 2
    k_fps = max(1, int(k_total) - 2)
    fps_pts = farthest_point_sampling(H, W, k_fps, seed)
    return fps_pts + [(0, W//2), (H-1, W//2)]  # Midpoints of top and bottom boundaries

def plot_scree(evr, fig_path):
    x = np.arange(1, len(evr)+1); cum = np.cumsum(evr)
    plt.figure(figsize=(8,4))
    plt.plot(x, evr, marker='o', label='Explained variance ratio')
    plt.plot(x, cum, marker='.', label='Cumulative explained variance')
    plt.xlabel('PC'); plt.ylabel('Variance Ratio'); plt.grid(alpha=0.3); plt.legend()
    plt.tight_layout(); plt.savefig(fig_path, dpi=200); plt.close()

def plot_triplet(orig_2d_stack, recon_2d_stack, idx, fig_path):
    img = orig_2d_stack[idx]; rec = recon_2d_stack[idx]; err = img - rec
    vmin, vmax = img.min(), img.max()
    e_lim = max(abs(err.min()), abs(err.max()))
    fig, axes = plt.subplots(1,3, figsize=(12,4))
    im1 = axes[0].imshow(img, cmap='viridis', vmin=vmin, vmax=vmax, aspect='auto')
    axes[0].set_title('Original'); plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    im2 = axes[1].imshow(rec, cmap='viridis', vmin=vmin, vmax=vmax, aspect='auto')
    axes[1].set_title('Reconstruction'); plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    im3 = axes[2].imshow(err, cmap='RdBu', vmin=-e_lim, vmax=e_lim, aspect='auto')
    axes[2].set_title('Error'); plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
    for ax in axes: ax.set_xlabel('X'); ax.set_ylabel('Y')
    plt.tight_layout(); plt.savefig(fig_path, dpi=200); plt.close()

class EarlyStop:
    def __init__(self, patience=6, min_delta=1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.count = 0
    def step(self, val):
        if self.best is None or val < self.best - self.min_delta:
            self.best = val
            self.count = 0
            return False
        self.count += 1
        return self.count >= self.patience

def set_seeds(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_ae_one_t(frame_all_scaled, train_idx, H, W, latent_dim, device):
    """
    frame_all_scaled: (N, H*W)
    Returns: Z_all (N, latent_dim), decoder_cpu
    """
    X_all = frame_all_scaled.reshape(-1, H, W).astype(np.float32)
    Xtr   = X_all[train_idx]
    dl_tr = DataLoader(TensorDataset(torch.from_numpy(Xtr)), batch_size=AE_BATCH, shuffle=True, drop_last=False)

    model = AutoEncoder(latent_dim).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=AE_LR, weight_decay=AE_WD)
    sch   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=AE_EPOCHS)

    use_amp = USE_MIXED_PRECISION and (torch.cuda.is_available() and str(device).startswith("cuda"))
    scaler = (torch.amp.GradScaler('cuda', enabled=use_amp) if use_amp else None)

    early = EarlyStop(patience=EARLY_STOP_PATIENCE)

    # -------- Training --------
    for ep in range(AE_EPOCHS):
        model.train()
        ep_loss = 0.0
        for (xb,) in dl_tr:
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            ctx = torch.amp.autocast('cuda', enabled=use_amp) if use_amp else contextlib.nullcontext()
            with ctx:
                x_hat = model(xb)  # Your AutoEncoder.forward only returns reconstruction
                mse = F.mse_loss(x_hat, xb)
                # TV is more reasonable on reconstruction; revert to xb if original behavior is desired
                tv  = (x_hat[:,1:,:]-x_hat[:,:-1,:]).abs().mean() + (x_hat[:,:,1:]-x_hat[:,:,:-1]).abs().mean()
                feat = F.mse_loss(
                    F.avg_pool2d(x_hat.unsqueeze(1), 4),
                    F.avg_pool2d(xb.unsqueeze(1),    4)
                )
                loss = mse + 0.001*tv + 0.01 * feat
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            ep_loss += loss.item()
        sch.step()
        avg = ep_loss/max(1,len(dl_tr))
        # No separate val set here; use train average loss for early stopping
        if early.step(avg):
            break

    # -------- Encode all Z_all --------
    model.eval()
    Z_all = []
    dl_all = DataLoader(TensorDataset(torch.from_numpy(X_all)), batch_size=AE_BATCH, shuffle=False)
    with torch.no_grad():
        for (xb,) in dl_all:
            xb = xb.to(device)
            z, _ = model.encoder(xb)   # New interface: encoder returns (z, None)
            Z_all.append(z.detach().cpu().numpy())
    Z_all = np.concatenate(Z_all, axis=0)

    decoder_cpu = model.decoder.to('cpu').eval()  # New attribute name
    return Z_all, decoder_cpu

def main():
    set_seeds(SEED)
    make_dir(SAVE_ROOT); make_dir(RESULTS_ROOT); make_dir(FIG_DIR)

    # 1) Load & normalize shape
    pres_any = torch.load(RAW_PT_PATH)
    pres = to_numpy_from_pt(pres_any)
    pres = normalize_to_NHWT(pres)      # -> (N,H,W,T)
    if DO_CROP:
        pres = crop_hw(pres, TARGET_H, TARGET_W, CROP_MODE)
    N, H, W, T = pres.shape
    print(f"[data] RAW(cropped) = {pres.shape}")

    N_orig, T_orig = N, T
    if (N_SUB is not None) and (N_SUB > 0) and (N_SUB < N):
        rng_sub = np.random.default_rng(SEED + 1)
        sub_idx = rng_sub.choice(N, size=int(N_SUB), replace=False)
        pres = pres[sub_idx, :, :, :]
        N = pres.shape[0]
        print(f"[subset] Using N_SUB={N} of original N={N_orig}")

    if (T_SUB is not None) and (T_SUB > 0) and (T_SUB < T):
        pres = pres[:, :, :, :int(T_SUB)]
        T = pres.shape[3]
        print(f"[subset] Using T_SUB={T} of original T={T_orig}")

    if not np.isfinite(pres).all():
        raise ValueError("Found NaN/Inf in raw field data.")

    # 2) Observation wells (consistent with training/evaluation: K = SAT_OBS_K)
    K_total = getattr(Config, "SAT_OBS_K", 10)  # = K_FPS + 2
    obs_pts = get_obs_points(H, W, k_total=K_total, seed=SEED)
    K = len(obs_pts)

    # 3) Train/test split (shared across all t)
    idx = np.arange(N)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    n_test = max(1, int(TEST_RATIO * N))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    print(f"[split] train={len(train_idx)}, test={len(test_idx)}")

    # 4) Construct Y_all (directly take well pixel values)  
    Y_all = np.zeros((N, T, K), dtype=np.float32)
    for t in range(T):
        for k, (yy, xx) in enumerate(obs_pts):
            Y_all[:, t, k] = pres[:, yy, xx, t]

    # 5) Per time step: fit scaler + train AE (only on train) + encode all -> X_all
    X_all = np.zeros((N, T, N_PC), dtype=np.float32)
    scaler_list = []
    pca_list = []  # Here store DRWrapper(decoder+inverse_scale)

    device = Config.DEVICE

    for t in range(T):
        frame_2d = pres[:, :, :, t]               # (N, H, W)
        X_hw_all = frame_2d.reshape(N * H, W)     # (N*H, W)

        # Select rows corresponding to training samples (each sample occupies consecutive H rows)
        rows_train = np.concatenate([np.arange(i*H, (i+1)*H) for i in train_idx])

        if SCALE_METHOD == "standard":
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler(with_mean=True, with_std=True)
        elif SCALE_METHOD == "minmax":
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler(feature_range=(0,1))
        elif SCALE_METHOD == "none":
            scaler = None
        else:
            raise ValueError("Unknown SCALE_METHOD")

        if scaler is not None:
            X_hw_train_scaled = scaler.fit_transform(X_hw_all[rows_train])
            X_hw_all_scaled   = scaler.transform(X_hw_all)
        else:
            X_hw_all_scaled = X_hw_all

        # Reshape back to (N, H*W) to feed into AE
        frame_all_scaled = X_hw_all_scaled.reshape(N, H * W)

        # Train AE (on train only), then encode all
        Z_all, decoder_cpu = train_ae_one_t(
            frame_all_scaled=frame_all_scaled,
            train_idx=train_idx,
            H=H, W=W, latent_dim=N_PC, device=device
        )
        X_all[:, t, :] = Z_all.astype(np.float32)

        # Inverse transform wrapper aligned with PCA interface
        dr = DRWrapper(decoder=decoder_cpu, n_components=N_PC, scaler=scaler, H=H, W=W, device='cpu')
        scaler_list.append(scaler)
        pca_list.append(dr)

        # Select a few frames for reconstruction quality check & dummy scree plot (AE has no explained variance ratio, placeholder here)
        if t in (0,T//2, T-1):
            Z_sel = Z_all[:min(64, N)]
            rec_flat = dr.inverse_transform(Z_sel).reshape(-1, H, W)
            plot_triplet(
                pres[:, :, :, t], rec_flat, idx=rng.integers(low=0, high=min(len(rec_flat), N)),
                fig_path=os.path.join(FIG_DIR, f"ae_triplet_t{t}.png")
            )
            # evr_dummy = np.ones(N_PC, dtype=np.float32) / N_PC
            # plot_scree(evr_dummy, os.path.join(FIG_DIR, f"scree_t{t}.png"))

        print(f"[t={t}] AE done: latent_dim={N_PC}")

    # 6) Save assets (strictly use target paths from Config)
    make_dir(os.path.dirname(TS_NPZ_PATH))
    make_dir(os.path.dirname(PCA_PACK_PATH))

    np.savez(
        TS_NPZ_PATH,
        X_all=X_all,
        Y_all=Y_all,
        train_idx=train_idx,
        test_idx=test_idx,
        H=H, W=W, T=T,
        target_h=TARGET_H, target_w=TARGET_W,
        crop_mode=CROP_MODE
    )
    print("[DONE] Saved timeseries package:", TS_NPZ_PATH, X_all.shape, Y_all.shape)

    dump({"pca_list": pca_list, "scaler_list": scaler_list}, PCA_PACK_PATH)
    print("[DONE] Saved AE decoders (as pca_list)/Scaler lists:", PCA_PACK_PATH)

    # 7) Observation point metadata
    obs_meta_path = os.path.join(RESULTS_ROOT, "obs_points.json")
    with open(obs_meta_path, "w") as f:
        json.dump({
            "H": int(H), "W": int(W),
            "target_h": int(TARGET_H), "target_w": int(TARGET_W),
            "crop_mode": CROP_MODE,
            "k_total": int(K),  # = SAT_OBS_K
            "seed": int(SEED),
            "obs_points": [(int(y), int(x)) for (y,x) in obs_pts]
        }, f, indent=2)
    print("[DONE] Saved obs points to:", obs_meta_path)
    print(f"[DONE] Figures saved under: {FIG_DIR}")

if __name__ == "__main__":
    main()

