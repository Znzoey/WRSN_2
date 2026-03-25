# -*- coding: utf-8 -*-
"""
训练结果可视化（无Director版本）
用法: python visualization/show_result.py
"""
import os
import sys
import glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

try:
    import matplotlib.pyplot as plt
    _HAS_PLOT = True
except ImportError:
    _HAS_PLOT = False
    print("[警告] matplotlib 未安装，无法绘图")


def show_result(model_path: str = "", n_episodes: int = 20):
    """加载模型并运行评估，可选绘图。"""
    import torch
    from wrsn_env            import WRSNEnv
    from agents.mappo_network import MAPPOAgent

    env    = WRSNEnv(max_steps=2000)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    agent  = MAPPOAgent(
        obs_dim=env.obs_dim, action_dim=env.action_dim,
        num_agents=env.num_agents, device=device
    )

    if not model_path:
        files = glob.glob("models/mappo_wrsn_*.pt")
        model_path = max(files) if files else ""
    if model_path:
        agent.load(model_path)
    else:
        print("[警告] 未找到模型，使用随机策略")

    miss_rates, utils, rewards = [], [], []
    for ep in range(n_episodes):
        obs, info = env.reset()
        mask = info.get('action_mask', None)
        done = False; ep_r = []
        while not done:
            with torch.no_grad():
                acts, _ = agent.select_actions(obs, deterministic=True, action_mask=mask)
            obs, rews, dones, truncated, info = env.step(acts)
            mask = info.get('action_mask', None)
            ep_r.append(float(rews.mean()))
            done = bool(dones[0]) or truncated
        miss_rates.append(info.get('miss_rate', 0.0))
        utils.append(info.get('uav_utilization', 0.0))
        rewards.append(float(np.mean(ep_r)))
        print(f"  Episode {ep+1:2d}: miss_rate={miss_rates[-1]:.4f}  "
              f"uav_util={utils[-1]:.4f}  reward={rewards[-1]:.4f}")

    print(f"\n汇总（{n_episodes} episodes）:")
    print(f"  平均漏检率:  {np.mean(miss_rates):.4f} ± {np.std(miss_rates):.4f}")
    print(f"  UAV利用率:   {np.mean(utils):.4f} ± {np.std(utils):.4f}")
    print(f"  平均奖励:    {np.mean(rewards):.4f} ± {np.std(rewards):.4f}")

    if _HAS_PLOT:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].bar(range(1, n_episodes + 1), miss_rates)
        axes[0].set_title("POI 漏检率"); axes[0].set_xlabel("Episode")
        axes[1].bar(range(1, n_episodes + 1), utils)
        axes[1].set_title("UAV 能量利用率"); axes[1].set_xlabel("Episode")
        axes[2].plot(range(1, n_episodes + 1), rewards, marker='o')
        axes[2].set_title("Episode 累积奖励"); axes[2].set_xlabel("Episode")
        plt.tight_layout()
        plt.savefig("result.png", dpi=150)
        print("\n  [*] 图表已保存: result.png")
        plt.show()


if __name__ == "__main__":
    show_result()
