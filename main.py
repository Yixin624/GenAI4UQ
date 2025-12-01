# main.py — timeseries-only HPO
import os
import json
import numpy as np
import torch
import ray
from ray import tune
from ray.tune.schedulers import ASHAScheduler

from config import Config
from utils import make_folder
from visualization import plot_loss, evaluate_and_plot
from train_model import train_model
from data import DataModule
from models import FN_Net



def _should_resume() -> bool:
    if hasattr(Config, "RESUME"):
        if isinstance(Config.RESUME, bool):
            return Config.RESUME
        if isinstance(Config.RESUME, str):
            return Config.RESUME.lower() in {"1", "true", "yes"}
    env = os.environ.get("RESUME", "")
    return env.lower() in {"1", "true", "yes"}

def main():
    print(f"Using device: {Config.DEVICE}")
    num_gpus = torch.cuda.device_count()
    ray.init(num_gpus=num_gpus or None, dashboard_port=8265, ignore_reinit_error=True)

    torch.manual_seed(Config.RANDOM_SEED["torch"])
    np.random.seed(Config.RANDOM_SEED["numpy"])

    current_dir = os.path.abspath(os.path.dirname(__file__))
    storage_path = os.path.join(current_dir, getattr(Config, "RAY_STORAGE_DIR", "ray_results"))
    savedir = os.path.join(current_dir, Config.SAVE_DIRECTORY)
    make_folder(savedir)

    resume_flag = _should_resume()

    print("[main] Running TIME-SERIES mode (TIME_SERIES=True)")

    T_full = int(getattr(Config, "N_TIMESTEPS", 24))
    T_sub = getattr(Config, "T_SUB", None)
    if T_sub is not None and T_sub > 0 and T_sub < T_full:
        T = int(T_sub)
        print(f"[main] Using T_SUB={T} instead of full N_TIMESTEPS={T_full}")
    else:
        T = T_full
        print(f"[main] Using full N_TIMESTEPS={T_full} (no valid T_SUB)")

    search_space = {
        **Config.HP_SEARCH_CONFIG,
        "t_index": tune.grid_search(list(range(T))),
    }


    scheduler = ASHAScheduler(
        metric="val_loss",
        mode="min",
        max_t=Config.HP_SEARCH_CONFIG["max_epochs"],
        grace_period=10,
        reduction_factor=2,
    )

    run_params = {
        "name": "nn_tuning_ts",
        "checkpoint_score_attr": "min-val_loss",
        "verbose": 1,
        "storage_path": storage_path,
        "scheduler": scheduler,
        "num_samples": Config.NUM_SAMPLES,
        "resume": "AUTO" if resume_flag else False,
    }
    if Config.RESOURCES_PER_TRIAL is not None:
        run_params["resources_per_trial"] = Config.RESOURCES_PER_TRIAL

    analysis = tune.run(train_model, config=search_space, **run_params)

    all_best = []
    for t in range(T):
        per_t_savedir = os.path.join(savedir, f"t{t}")
        make_folder(per_t_savedir)

        trials_t = [
            tr for tr in analysis.trials
            if tr.status == "TERMINATED" and tr.config.get("t_index") == t
        ]
        if not trials_t:
            print(f"[warn] No finished trial for t={t}")
            continue

        def _safe_val(tr):
            v = tr.last_result.get("val_loss", None)
            return float("inf") if v is None else v

        best_t = min(trials_t, key=_safe_val)

        tr_hist = best_t.last_result.get("train_loss_history")
        va_hist = best_t.last_result.get("val_loss_history")
        if tr_hist and va_hist:
            plot_loss(per_t_savedir, tr_hist, va_hist)
            print(f"[t={t}] Loss history plot saved to {per_t_savedir}/loss_history.png")

        best_trial_info_t = {
            "t_index": t,
            "config": best_t.config,
            "checkpoint_path": best_t.last_result.get("checkpoint_path"),
            "data_path": best_t.last_result.get("data_path"),
            "trial_name": best_t.last_result.get("trial_name"),
            "final_train_loss": best_t.last_result.get("train_loss"),
            "final_val_loss": best_t.last_result.get("val_loss"),
            "train_loss_history": tr_hist,
            "val_loss_history": va_hist,
        }
        per_t_path = os.path.join(per_t_savedir, "best_trial_info.json")
        with open(per_t_path, "w") as f:
            json.dump(best_trial_info_t, f, indent=4)
        print(f"[t={t}] Saved: {per_t_path}")



        # Optional: evaluate best model on its validation set and plot R² parity / bar charts
        data_path = best_trial_info_t.get("data_path")
        ckpt_path = best_trial_info_t.get("checkpoint_path")
        if data_path and ckpt_path and os.path.exists(data_path) and os.path.exists(ckpt_path):
            try:
                # 1) Load this trial's npz training package
                pkg = np.load(data_path, allow_pickle=True)
                xTrain = pkg["xTrain"]
                yTrain = pkg["yTrain"]

                # 2) Use the same DataModule as training to split into train / val loader
                data_module = DataModule(Config)
                _, val_loader = data_module.prepare_dataloaders(
                    xTrain, yTrain, batch_size=best_trial_info_t["config"]["batch_size"]
                )

                # 3) Rebuild FN_Net structure (dimensions and hyperparameters exactly match this trial)
                input_dim = yTrain.shape[1]
                output_dim = xTrain.shape[1]
                cfg_t = best_trial_info_t["config"]
                model = FN_Net(
                    input_dim=input_dim,
                    output_dim=output_dim,
                    n_neurons=cfg_t["n_neurons"],
                    n_hidden_layers=cfg_t["n_hidden_layers"],
                    dropout_rate=cfg_t["dropout_rate"],
                ).to(Config.DEVICE)

                # 4) Load best checkpoint weights
                state = torch.load(ckpt_path, map_location=Config.DEVICE)
                model.load_state_dict(state["model_state_dict"])

                # 5) call evaluate_and_plot plot R² / parity / bar
                r2_dir = os.path.join(per_t_savedir, "val_r2_plots")
                evaluate_and_plot(r2_dir, val_loader, model)
                print(f"[t={t}] Validation R² plots saved to {r2_dir}")
            except Exception as e:
                print(f"[t={t}] Skipping evaluate_and_plot due to error: {e}")
        else:
            print(f"[t={t}] Skipping evaluate_and_plot (missing data or checkpoint).")


        all_best.append(best_trial_info_t)

    meta_path = os.path.join(savedir, "best_trials_timeseries.json")
    with open(meta_path, "w") as f:
        json.dump({"items": all_best}, f, indent=4)
    print(f"\n[main] Timeseries meta saved to: {meta_path}")

    return None, None

if __name__ == "__main__":
    main()
