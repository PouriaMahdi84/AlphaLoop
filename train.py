from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback
import os

from data_utils  import get_data
from trading_env import TradingEnv

def main():
    df    = get_data("AAPL.csv")
    split = int(len(df) * 0.8)
    df_train = df.iloc[:split].reset_index(drop=True)
    df_test  = df.iloc[split:].reset_index(drop=True)

    train_env = DummyVecEnv([lambda: TradingEnv(df_train)])
    eval_env  = DummyVecEnv([lambda: TradingEnv(df_test)])

    os.makedirs("models/best", exist_ok=True)

    model = PPO(
        policy          = "MlpPolicy",
        env             = train_env,
        learning_rate   = 3e-4,
        n_steps         = 512,
        batch_size      = 64,
        n_epochs        = 10,
        gamma           = 0.95,
        ent_coef        = 0.01,
        verbose         = 1,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path = "models/best/",
        eval_freq            = 10_000,
        n_eval_episodes      = 5,
        deterministic        = True,
        verbose              = 1,
    )

    model.learn(total_timesteps=200_000, callback=eval_cb)
    model.save("models/best/best_model")
    print("✓ Training complete. Model saved.")

if __name__ == "__main__":
    main()