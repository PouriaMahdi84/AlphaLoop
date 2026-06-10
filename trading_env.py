import numpy as np
import gymnasium as gym
from gymnasium import spaces


class TradingEnv(gym.Env):
    def __init__(self, df, initial_balance=10_000):
        super().__init__()
        self.df              = df.copy().reset_index(drop=True)
        self.initial_balance = initial_balance
        self.feature_cols    = ["Close", "Volume", "SMA_10", "SMA_50", "RSI", "Return"]

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(len(self.feature_cols),), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)  # 0=Hold, 1=Buy, 2=Sell

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.balance      = float(self.initial_balance)
        self.shares_held  = 0
        self.net_worth    = float(self.initial_balance)
        self.prev_worth   = float(self.initial_balance)
        return self._get_obs(), {}

    def _get_obs(self):
        row = self.df.loc[self.current_step, self.feature_cols].values.astype(np.float32)
        return np.clip(row / (np.abs(row) + 1e-8), -10, 10)

    def step(self, action):
        price = float(self.df.loc[self.current_step, "Close"])

        if action == 1 and self.balance >= price:       # Buy
            shares_to_buy     = int(self.balance // price)
            self.shares_held += shares_to_buy
            self.balance     -= shares_to_buy * price

        elif action == 2 and self.shares_held > 0:      # Sell
            self.balance     += self.shares_held * price
            self.shares_held  = 0

        self.net_worth  = self.balance + self.shares_held * price
        reward          = self.net_worth - self.prev_worth
        self.prev_worth = self.net_worth

        self.current_step += 1
        done = self.current_step >= len(self.df) - 1

        return self._get_obs(), reward, done, False, {
            "net_worth":   self.net_worth,
            "balance":     self.balance,
            "shares_held": self.shares_held,
        }