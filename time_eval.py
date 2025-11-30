import os
import numpy as np
import torch
from joblib import load

from config import Config
from AE_field import ImprovedAutoencoder   
from visualization import (
    compute_rmse_r2,
    plot_rmse_r2_time,
    extract_well_timeseries,
    plot_well_ensembles,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def decode_ensemble(latent_ensemble, test_field_norm, ae_model, scaler):
    ae_model.eval()
    with torch.no_grad():
        x = torch.from_numpy(test_field_norm).float().to(DEVICE)      # (1,H,W)
        _, skips = ae_model.encoder(x)

        z = torch.from_numpy(latent_ensemble).float().to(DEVICE)      # (N_ens, latent_dim)
        preds = []
        for k in range(z.shape[0]):
            rec = ae_model.decoder(z[k:k+1], skips)                   # (1,1,H,W) or1,H,W)
            preds.append(rec.cpu().numpy())
        preds = np.concatenate(preds, axis=0)                         # (N_ens, H, W) or (N_ens,1,H,W)
        if preds.ndim == 4:   # (N_ens,1,H,W)
            preds = preds[:, 0]

    H, W = preds.shape[-2:]
    preds_flat = preds.reshape(-1, W)
    preds_inv = scaler.inverse_transform(preds_flat)
    preds_inv = preds_inv.reshape(-1, H, W)
    return preds_inv


def main():
    raw = torch.load("Dataset/dP_train_u.pt").numpy()[:, :64, :128, :]
    # raw: (N_real, H, W, T)
    N_real, H, W, T = raw.shape
    assert T == Config.N_TIMESTEPS

    obs_indices = Config.OBS_INDICES          # [8,12,49]
    sel_true = raw[obs_indices]               # (N_sel, H, W, T)
    pressure_true = sel_true.transpose(0, 3, 1, 2)   # (N_sel, T, H, W)

    scaler = load("Results/scaler.joblib")

    sel_true_flat = sel_true.transpose(0, 3, 1, 2).reshape(-1, W)   # (N_sel*T*H, W)
    sel_true_norm_flat = scaler.transform(sel_true_flat)
    sel_true_norm = sel_true_norm_flat.reshape(len(obs_indices), T, H, W)

    ae = ImprovedAutoencoder(latent_dim=20).to(DEVICE)
    ckpt = torch.load("Results/best_checkpoint_pres.pth", map_location=DEVICE)
    ae.load_state_dict(ckpt["model_state_dict"])
    print("AE loaded.")

    Npath = 2000
    N_sel = len(obs_indices)
    pressure_ens = np.zeros((N_sel, T, Npath, H, W), dtype=np.float32)

    for t in range(T):
        print(f"\nDecoding timestep t = {t} ...")
        ensemble_dir = os.path.join(f"Results/t{t:02d}", "EnsembleForecasts")

        for j, obs_idx in enumerate(obs_indices):
            latent_path = os.path.join(
                ensemble_dir,
                f"obs_{obs_idx}_{Npath}_ensemble_predictions_case_{j+1}.npy"
            )
            if not os.path.exists(latent_path):
                raise FileNotFoundError(latent_path)

            latent_ensemble = np.load(latent_path)    # (Npath, latent_dim)
            test_field_norm = sel_true_norm[j, t][None, ...]   # (1,H,W)

            preds = decode_ensemble(latent_ensemble, test_field_norm, ae, scaler)
            pressure_ens[j, t] = preds

    os.makedirs("Results/TimeEval", exist_ok=True)
    rmse, r2 = compute_rmse_r2(pressure_true, pressure_ens)
    plot_rmse_r2_time("Results/TimeEval", rmse, r2, dt=1.0)

    wells = [(10, 20), (20, 40), (40, 80), (50, 100)]   # well location
    true_wells, ens_wells = extract_well_timeseries(pressure_true, pressure_ens, wells)
    print("true_wells shape:", true_wells.shape)
    print("ens_wells shape :", ens_wells.shape)

    plot_well_ensembles("Results/TimeEval", true_wells, ens_wells, wells)

    print("Time-series RMSE/R2 and well ensemble plots saved in Results/TimeEval")

    # Example: compute ensemble std at a specific well and realization
    i = 1          # realization 2
    w = 0          # well 1

    # ens_wells.shape = (3, 4, 24, 2000)
    ens = ens_wells[i, w]          # (24, 2000)
    std_per_t = ens.std(axis=1)    # (24,)

    print("ensemble std per timestep:", std_per_t)
    print("max std:", std_per_t.max())
    print("min std:", std_per_t.min())


if __name__ == "__main__":
    main()
