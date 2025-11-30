import os
import numpy as np
import torch
from joblib import load

from config import Config
# from AE_field import ImprovedAutoencoder   
from visualization import (
    compute_rmse_r2,
    plot_rmse_r2_time,
    extract_well_timeseries,
    plot_well_ensembles,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def decode_ensemble_pca(latent_ensemble, pca):
    """
    latent_ensemble: (N_ens, latent_dim)
    return: (N_ens, H, W)
    """
    flat = pca.inverse_transform(latent_ensemble)  # (N_ens, H*W)
    H, W = 64, 128
    return flat.reshape(-1, H, W)


def main():
    raw = torch.load("Dataset/sg_train_u.pt").numpy()[:, :64, :128, :]
    # raw: (N_real, H, W, T)
    N_real, H, W, T = raw.shape
    assert T == Config.N_TIMESTEPS

    obs_indices = Config.OBS_INDICES          # [8,12,49]
    sel_true = raw[obs_indices]               # (N_sel, H, W, T)
    pressure_true = sel_true.transpose(0, 3, 1, 2)   # (N_sel, T, H, W)

    pca = load("Results/sat_pca.joblib")

    Npath = 2000
    N_sel = len(obs_indices)
    pressure_ens = np.zeros((N_sel, T, Npath, H, W), dtype=np.float32)

    for t in range(T):
        ensemble_dir = os.path.join(f"Results/t{t:02d}", "EnsembleForecasts")
        print(f"\nDecoding timestep t = {t} ...")

        for j, obs_idx in enumerate(obs_indices):
            latent_path = os.path.join(
                ensemble_dir,
                f"obs_{obs_idx}_{Npath}_ensemble_predictions_case_{j+1}.npy"
            )
            latent_ensemble = np.load(latent_path)       # (Npath, latent_dim)

            preds = decode_ensemble_pca(latent_ensemble, pca)
            pressure_ens[j, t] = preds

    os.makedirs("Results/TimeEval_Sat", exist_ok=True)
    rmse, r2 = compute_rmse_r2(pressure_true, pressure_ens)
    plot_rmse_r2_time("Results/TimeEval_Sat", rmse, r2, dt=1.0)

    wells = [(10, 20), (20, 40), (40, 80), (50, 100)]
    true_wells, ens_wells = extract_well_timeseries(pressure_true, pressure_ens, wells)
    plot_well_ensembles("Results/TimeEval_Sat", true_wells, ens_wells, wells)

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
