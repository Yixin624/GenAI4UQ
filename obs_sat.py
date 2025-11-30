# obs_prep.py
import os
import numpy as np
import torch

def build_timewise_observation(data_phys, n_obs_y=20, obs_x_index=0):
    """
    from original physical field extract observation:
    - data_phys: (N, H, W, T)，unnormalized pressure difference/pressure
    - at y direction take n_obs_y points, at column x=obs_x_index, once per timestep
    returns:
        obs : (N, T, n_obs_y)
        obs_flat : (N, T * n_obs_y)
    """
    N, H, W, T = data_phys.shape
    y_idx = np.linspace(0, H - 1, n_obs_y, dtype=int)
    # (N,H,W,T) -> (N, T, n_obs_y)
    obs = data_phys[:, y_idx, obs_x_index, :]      # (N, n_obs_y, T)
    obs = np.transpose(obs, (0, 2, 1))   
    obs_flat = obs.reshape(N, T * n_obs_y)
    return obs, obs_flat

def main(
    pt_path="Dataset/sg_train_u.pt",
    H_crop=64,
    W_crop=128,
    n_obs_y=10,
    obs_x_index=0,
):
    print("Loading physical data for observation prep...")
    raw = torch.load(pt_path, map_location="cpu").numpy()
    data_phys = raw[:, :H_crop, :W_crop, :]     
    N, H, W, T = data_phys.shape
    print(f"data_phys shape: {data_phys.shape}")

    obs, obs_flat = build_timewise_observation(
        data_phys,
        n_obs_y=n_obs_y,
        obs_x_index=obs_x_index,
    )

    out_dir = "Dataset/Co2_Saturation"
    os.makedirs(out_dir, exist_ok=True)

    obs_allsteps = obs_flat.reshape(N * T, n_obs_y)   
    np.save(os.path.join(out_dir, "sat_observation_allsteps.npy"), obs_allsteps)
    for t in range(T):
        np.save(
            os.path.join(out_dir, f"sat_observation_t{t:02d}.npy"),
            obs[:, t, :],      # (N,n_obs_y)
        )

    print("Done.")
    print(f"sat_observation_allsteps.npy shape: {obs_allsteps.shape}")  # (N*T,{n_obs_y})
    print(f"Saved per-time-step obs files to {out_dir}")

if __name__ == "__main__":
    main()

