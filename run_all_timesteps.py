# run_all_timesteps.py
import os
import ray

from config import Config
from main import main as run_tune          
from Evaluation import evaluate            

def run_all_timesteps():
    current_dir = os.path.abspath(os.path.dirname(__file__))

    for t in range(Config.N_TIMESTEPS):
        print(f"\n============================")
        print(f"  Running time step t = {t}")
        print(f"============================")

        Config.X_SAMPLE_PATH = f'Dataset/Co2_Pressure/pre_latent_t{t:02d}.npy'
        Config.Y_SAMPLE_PATH = f'Dataset/Co2_Pressure/pre_observation_t{t:02d}.npy'

        Config.SAVE_DIRECTORY = f'Results/t{t:02d}'

        best_trial, best_checkpoint = run_tune()

        evaluate()
        ray.shutdown()

    print("\nAll time steps finished.")

if __name__ == "__main__":
    run_all_timesteps()
