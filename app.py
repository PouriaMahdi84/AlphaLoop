import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from stable_baselines3 import PPO

from data_utils  import get_data
from trading_env import TradingEnv

# Page settings
st.set_page_config(
    page_title = "RL Trading Agent",
    page_icon  = "📈",
    layout     = "wide"
)

st.title("📈 RL Trading Agent — Backtest Dashboard")
st.caption("PPO agent trained on AAPL historical data vs Buy & Hold baseline")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    initial_balance = st.number_input("Initial Balance ($)", value=10_000, step=1000)
    test_split      = st.slider("Test Split %", min_value=10, max_value=40, value=20)
    model_path      = st.text_input("Model Path", value="models/best/best_model")
    run_btn         = st.button("▶ Run Backtest", use_container_width=True)

# Helper functions
@st.cache_data
def load_data():
    return get_data("AAPL.csv")

def compute_metrics(values, initial):
    values     = np.array(values)
    total_ret  = (values[-1] - initial) / initial * 100
    daily_ret  = np.diff(values) / (values[:-1] + 1e-8)
    sharpe     = (np.mean(daily_ret) / (np.std(daily_ret) + 1e-8)) * np.sqrt(252)
    peak       = np.maximum.accumulate(values)
    max_dd     = ((values - peak) / (peak + 1e-8)).min() * 100
    return {
        "Final Value ($)":  round(float(values[-1]), 2),
        "Total Return (%)": round(float(total_ret),  2),
        "Sharpe Ratio":     round(float(sharpe),     3),
        "Max Drawdown (%)": round(float(max_dd),     2),
    }

def run_backtest(model, df_test, initial):
    env      = TradingEnv(df_test, initial_balance=initial)
    obs, _   = env.reset()
    done     = False
    values   = [initial]
    actions  = []
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(action)
        values.append(info["net_worth"])
        actions.append(int(action))
    return values, actions

def buy_and_hold(df_test, initial):
    prices = df_test["Close"].values
    shares = initial // prices[0]
    cash   = initial - shares * prices[0]
    return list(shares * prices + cash)

# Backtest execution
df = load_data()
split     = int(len(df) * (1 - test_split / 100))
df_test   = df.iloc[split:].reset_index(drop=True)

if run_btn:
    with st.spinner("Running backtest..."):
        try:
            model          = PPO.load(model_path)
            agent_vals, actions = run_backtest(model, df_test, initial_balance)
            bh_vals        = buy_and_hold(df_test, initial_balance)
            agent_metrics  = compute_metrics(agent_vals,  initial_balance)
            bh_metrics     = compute_metrics(bh_vals,     initial_balance)

            # Metric Cards
            st.subheader("📊 Results")
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**🤖 PPO Agent**")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Final Value",    f"${agent_metrics['Final Value ($)']:,.0f}")
                c2.metric("Total Return",   f"{agent_metrics['Total Return (%)']:.1f}%")
                c3.metric("Sharpe Ratio",   f"{agent_metrics['Sharpe Ratio']:.2f}")
                c4.metric("Max Drawdown",   f"{agent_metrics['Max Drawdown (%)']:.1f}%")

            with col2:
                st.markdown("**📌 Buy & Hold**")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Final Value",    f"${bh_metrics['Final Value ($)']:,.0f}")
                c2.metric("Total Return",   f"{bh_metrics['Total Return (%)']:.1f}%")
                c3.metric("Sharpe Ratio",   f"{bh_metrics['Sharpe Ratio']:.2f}")
                c4.metric("Max Drawdown",   f"{bh_metrics['Max Drawdown (%)']:.1f}%")

            # Chart 1: Portfolio
            fig = make_subplots(
                rows=3, cols=1,
                shared_xaxes=True,
                row_heights=[0.5, 0.3, 0.2],
                subplot_titles=["Portfolio Value", "AAPL Price + Trades", "Drawdown %"]
            )

            days = list(range(len(agent_vals)))

            fig.add_trace(go.Scatter(
                x=days, y=agent_vals,
                name="PPO Agent", line=dict(color="#5B4ACF", width=2)
            ), row=1, col=1)

            fig.add_trace(go.Scatter(
                x=list(range(len(bh_vals))), y=bh_vals,
                name="Buy & Hold",
                line=dict(color="#E8593C", width=2, dash="dash")
            ), row=1, col=1)

            # Chart 2: Price + trades
            prices   = df_test["Close"].values[:len(actions)]
            buy_idx  = [i for i, a in enumerate(actions) if a == 1]
            sell_idx = [i for i, a in enumerate(actions) if a == 2]

            fig.add_trace(go.Scatter(
                x=list(range(len(prices))), y=prices,
                name="Price", line=dict(color="#378ADD", width=1.5)
            ), row=2, col=1)

            if buy_idx:
                fig.add_trace(go.Scatter(
                    x=buy_idx, y=prices[buy_idx],
                    mode="markers", name="Buy",
                    marker=dict(symbol="triangle-up", size=10, color="green")
                ), row=2, col=1)

            if sell_idx:
                fig.add_trace(go.Scatter(
                    x=sell_idx, y=prices[sell_idx],
                    mode="markers", name="Sell",
                    marker=dict(symbol="triangle-down", size=10, color="red")
                ), row=2, col=1)

            # Chart 3: Drawdown
            vals  = np.array(agent_vals)
            peak  = np.maximum.accumulate(vals)
            dd    = (vals - peak) / (peak + 1e-8) * 100

            fig.add_trace(go.Scatter(
                x=days, y=dd,
                fill="tozeroy", name="Drawdown",
                line=dict(color="#E8593C", width=1),
                fillcolor="rgba(232,89,60,0.2)"
            ), row=3, col=1)

            fig.update_layout(
                height=700, showlegend=True,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

            # Trade Summary
            st.subheader("🔢 Trade Summary")
            t1, t2, t3 = st.columns(3)
            t1.metric("Buy  actions",  actions.count(1))
            t2.metric("Sell actions",  actions.count(2))
            t3.metric("Hold actions",  actions.count(0))

        except Exception as e:
            st.error(f"خطا: {e}")
else:
    st.info("From the sidebar **Run Backtest** Click")