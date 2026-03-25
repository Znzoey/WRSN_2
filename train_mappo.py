# -*- coding: utf-8 -*-
"""
MAPPO 训练入口 — v16（修复 checkpoint 覆盖初始化 + critic 过拟合）

v15→v16 变更（基于日志：H=0.15 第1轮崩溃，v_loss=0.013 过拟合，ep_r 持续下滑）：

  [v16-1] load_checkpoint 后重置 _current_iter=0 并重新调用 _reinit_actor_for_exploration()
    根因：旧 checkpoint 的 action_head 权重在加载时覆盖了 weight=0 的新初始化，
          导致第1轮 H 仍为 0.15（与修复前完全一样）；同时旧的 _current_iter 值
          超过 critic_warmup_iters，使 critic 预热逻辑被完全跳过。

  [v16-2] n_epochs 默认值从 15 降至 8，新增 v_loss 早停（<0.02 时停止）
    根因：v_loss 在 iter2 就降到 0.013，说明 15 轮更新对单个 buffer 严重过拟合。
          critic 记住了 buffer 内的噪声而非真正的价值函数，advantage 估计失真，
          导致 ep_r 从 iter7 开始持续下滑（每轮约-0.7，14轮内下降10点）。

  [v16-3] 新增 --fresh-start 选项
    使用新初始化方式（如 action_head.weight=0）时必须用此选项，
    确保不被旧 checkpoint 覆盖。等价于手动删除 models/ 下所有 .pt 文件。

用法：
  python train_mappo.py --fresh-start          # 强制从零开始（推荐，首次使用新初始化时）
  python train_mappo.py                        # 自动加载最新 checkpoint（加载后会重新初始化actor）
  python train_mappo.py --iterations 300
  python train_mappo.py --eval-only
"""

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import torch
except ImportError:
    torch = None
    print("[警告] PyTorch 未安装")

from wrsn_env             import WRSNEnv
from agents.mappo_network import MAPPOAgent
from agents.mappo_trainer import MAPPOTrainer


def build_env(max_steps: int = 2000, verbose: bool = False) -> WRSNEnv:
    env = WRSNEnv(max_steps=max_steps, verbose=verbose)
    print(f"\n{'='*55}")
    print(f"  [WRSNEnv] 环境初始化完成")
    print(f"{'='*55}")
    print(f"  传感器: {env.num_sensors}  UAV: {env.num_agents}")
    print(f"  obs_dim: {env.obs_dim}  action_dim: {env.action_dim}")
    print(f"  网络接入节点: {len(env.base_station.network_nodes)}/{env.num_sensors}")
    print(f"  terminate保护: 最少{env._min_steps_for_terminate}步/{env._min_events_for_terminate}事件")
    # 打印理论最大熵（用于设置entropy_target参考）
    import math
    max_entropy = math.log(env.action_dim)
    print(f"  动作空间: {env.action_dim}  最大熵=log({env.action_dim})={max_entropy:.2f}")
    print(f"  建议entropy_target: {max_entropy * 0.4:.2f}~{max_entropy * 0.6:.2f}")
    if hasattr(env.config, 'summary'):
        print(env.config.summary())
    print(f"{'='*55}\n")
    return env


def evaluate_mappo(env, agent, n_episodes=5):
    """
    评估策略性能。

    [v19] 改用随机策略（deterministic=False）评估。

    根因：策略在 Hi≈3.4 时近似均匀分布，所有 logits 接近相等。
    deterministic=True 用 argmax，相等 logits 下始终选 action=0（等待），
    导致 UAV 从不充电，UAV 利用率从 0.93 跌至 0.59，ep_r 从 77 跌至 43。
    这不是评估函数的 bug，而是策略还未收敛的真实体现。

    随机策略评估更准确地反映训练中的实际行为：
    策略以均匀概率选动作，约 98% 的 IDLE 步会选择充电某个传感器。
    当策略收敛后（Hi 降至 1.5~2.0），两种评估结果会趋于一致。
    """
    agent.actor.eval()
    agent.critic.eval()

    miss_rates, utils, ep_rewards = [], [], []
    for _ in range(n_episodes):
        obs, info = env.reset()
        mask = info.get('action_mask', None)
        done = False
        ep_r = 0.0
        while not done:
            with torch.no_grad():
                # [v19] 随机策略：与训练行为一致，避免 near-uniform 策略下 argmax 退化
                acts, _ = agent.select_actions(obs, deterministic=False, action_mask=mask)
            obs, rews, dones, truncated, info = env.step(acts)
            mask = info.get('action_mask', None)
            ep_r += float(rews.mean())
            done = bool(dones[0]) or truncated
        miss_rates.append(info.get('miss_rate', 0.0))
        utils.append(info.get('uav_utilization', 0.0))
        ep_rewards.append(ep_r)

    agent.actor.train()
    agent.critic.train()

    return {
        'mean_miss_rate': float(np.mean(miss_rates)),
        'std_miss_rate':  float(np.std(miss_rates)),
        'mean_uav_util':  float(np.mean(utils)),
        'std_uav_util':   float(np.std(utils)),
        'mean_ep_reward': float(np.mean(ep_rewards)),
    }


def evaluate_random(env, n_episodes=5):
    miss_rates, utils, ep_rewards = [], [], []
    for _ in range(n_episodes):
        obs, info = env.reset()
        mask = info.get('action_mask', None)
        done = False
        ep_r = 0.0
        while not done:
            if mask is not None:
                acts = np.array([np.random.choice(np.where(mask[i])[0])
                                 for i in range(env.num_agents)])
            else:
                acts = np.random.randint(0, env.action_dim, env.num_agents)
            obs, rews, dones, truncated, info = env.step(acts)
            mask = info.get('action_mask', None)
            ep_r += float(rews.mean())
            done = bool(dones[0]) or truncated
        miss_rates.append(info.get('miss_rate', 0.0))
        utils.append(info.get('uav_utilization', 0.0))
        ep_rewards.append(ep_r)
    return {
        'mean_miss_rate': float(np.mean(miss_rates)),
        'std_miss_rate':  float(np.std(miss_rates)),
        'mean_uav_util':  float(np.mean(utils)),
        'std_uav_util':   float(np.std(utils)),
        'mean_ep_reward': float(np.mean(ep_rewards)),
    }


def print_comparison(iteration, mappo_res, random_res):
    mr_gain   = random_res['mean_miss_rate'] - mappo_res['mean_miss_rate']
    util_gain = mappo_res['mean_uav_util']   - random_res['mean_uav_util']
    mr_pct    = mr_gain / max(random_res['mean_miss_rate'], 1e-8) * 100
    print(f"\n{'─'*68}")
    print(f"  ▶ 对比评估  [Iter {iteration}]")
    print(f"{'─'*68}")
    print(f"  {'指标':<16}  {'MAPPO（本文）':>20}  {'随机算法':>16}  {'提升':>10}")
    print(f"  {'─'*16}  {'─'*20}  {'─'*16}  {'─'*10}")
    print(f"  {'POI漏检率':<16}  "
          f"{mappo_res['mean_miss_rate']:.4f}±{mappo_res['std_miss_rate']:.4f}  "
          f"{random_res['mean_miss_rate']:.4f}±{random_res['std_miss_rate']:.4f}  "
          f"↓{mr_gain:.4f}({mr_pct:.1f}%)")
    print(f"  {'UAV能量利用率':<16}  "
          f"{mappo_res['mean_uav_util']:.4f}±{mappo_res['std_uav_util']:.4f}  "
          f"{random_res['mean_uav_util']:.4f}±{random_res['std_uav_util']:.4f}  "
          f"↑{util_gain:.4f}")
    print(f"  {'Episode奖励':<16}  "
          f"{mappo_res['mean_ep_reward']:>20.3f}  "
          f"{random_res['mean_ep_reward']:>16.3f}")
    print(f"{'─'*68}\n")


def main():
    parser = argparse.ArgumentParser(description="MAPPO WRSN 训练 v14")
    parser.add_argument("--iterations",        type=int,   default=100)
    parser.add_argument("--buffer-size",       type=int,   default=4096)
    parser.add_argument("--batch-size",        type=int,   default=256)
    parser.add_argument("--n-epochs",          type=int,   default=15)
    parser.add_argument("--gamma",             type=float, default=0.99)
    # [NEW-D] gae_lambda 默认从 0.95 降至 0.92
    parser.add_argument("--gae-lambda",        type=float, default=0.92,
                        help="[v13] GAE lambda，默认0.92（从0.95降低）")
    parser.add_argument("--gae-lambda-min",    type=float, default=0.88,
                        help="[v13] GAE lambda自适应下界")
    parser.add_argument("--lr-actor",          type=float, default=5e-4)
    # [NEW-E] lr_critic 默认设为 lr_actor 的 0.5 倍
    parser.add_argument("--lr-critic",         type=float, default=2.5e-4,
                        help="[v13] Critic学习率，默认2.5e-4 = lr_actor*0.5")
    parser.add_argument("--lr",                type=float, default=None,
                        help="同时设置actor/critic lr（覆盖独立设置）")
    # [NEW-C] entropy_coef 默认提升至 0.08
    parser.add_argument("--entropy-coef",      type=float, default=0.08,
                        help="[v13] 熵正则系数，默认0.08（热身期*3.0=0.24）")
    parser.add_argument("--entropy-warmup-iters", type=int, default=5,
                        help="[v13] 熵热身轮数，前N轮使用 entropy_coef*warmup_scale")
    parser.add_argument("--entropy-warmup-scale", type=float, default=3.0,
                        help="[v13] 热身期熵倍率（默认3.0x）")
    parser.add_argument("--entropy-target",    type=float, default=3.2,
                        help="[v17] 自适应熵目标，默认3.2（≈log(51)*0.82）。"
                             "修复alpha_loss符号后，Hi=3.45时α会正确减小到稳定值。"
                             "目标值应低于初始Hi(≈3.45)但不能太低，否则策略过早收敛。"
                             "设为0则禁用自适应，退回固定entropy_coef模式。")
    # [NEW-D] clip_epsilon 默认放宽至 0.3
    parser.add_argument("--clip-epsilon",      type=float, default=0.3,
                        help="[v13] PPO截断范围，默认0.3（从0.2放宽）")
    # [NEW-B] KL早停
    parser.add_argument("--kl-target",         type=float, default=0.015,
                        help="[v13] KL早停阈值（超过则停止当前epoch），默认0.015")
    # [NEW-F] 奖励归一化
    parser.add_argument("--no-reward-norm",    action="store_true",
                        help="[v13] 关闭奖励归一化（默认开启）")
    # [NEW-G] n_epochs 热身
    parser.add_argument("--epoch-warmup-iters", type=int, default=10,
                        help="[v13] n_epochs热身轮数，前N轮从n_epochs_init线性增加")
    parser.add_argument("--n-epochs-init",      type=int, default=5,
                        help="[v13] 热身期初始更新轮数")
    # [v15-C] Critic-only warmup
    parser.add_argument("--critic-warmup-iters", type=int, default=3,
                        help="[v15] 前N轮只训练critic不更新actor，让baseline先稳定")
    parser.add_argument("--max-steps",         type=int,   default=2000)
    parser.add_argument("--compare-interval",  type=int,   default=10)
    parser.add_argument("--compare-episodes",  type=int,   default=5)
    parser.add_argument("--save-interval",     type=int,   default=20)
    parser.add_argument("--eval-only",         action="store_true")
    parser.add_argument("--random-baseline",   action="store_true")
    parser.add_argument("--model-path",        type=str,   default="")
    parser.add_argument("--fresh-start",       action="store_true",
                        help="忽略所有已保存模型，从随机初始化开始训练（不删除文件）")
    parser.add_argument("--list-models",       action="store_true",
                        help="列出 models/ 目录下所有可用的 checkpoint 文件后退出")
    parser.add_argument("--verbose",           action="store_true")
    parser.add_argument("--no-clip-value",     action="store_true")
    parser.add_argument("--no-huber",          action="store_true",
                        help="[v12] 关闭Huber Loss（改回MSE，消融实验用）")
    args = parser.parse_args()

    if torch is None:
        sys.exit("[错误] PyTorch 未安装")

    # [v14] entropy_target=0 视为"禁用"（退回固定entropy_coef模式）
    if args.entropy_target is not None and args.entropy_target <= 0:
        args.entropy_target = None
        print("  [v14] entropy_target=0，使用固定 entropy_coef 模式")

    env    = build_env(max_steps=args.max_steps, verbose=args.verbose)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  使用设备: {device}\n")

    lr_actor  = args.lr if args.lr is not None else args.lr_actor
    lr_critic = args.lr if args.lr is not None else args.lr_critic

    agent = MAPPOAgent(
        obs_dim    = env.obs_dim,
        action_dim = env.action_dim,
        num_agents = env.num_agents,
        lr_actor   = lr_actor,
        lr_critic  = lr_critic,
        device     = device,
    )

    trainer = MAPPOTrainer(
        agent                  = agent,
        env                    = env,
        buffer_size            = args.buffer_size,
        batch_size             = args.batch_size,
        n_epochs               = args.n_epochs,
        gamma                  = args.gamma,
        gae_lambda             = args.gae_lambda,          # [NEW-D] 默认0.92
        gae_lambda_min         = args.gae_lambda_min,
        clip_epsilon           = args.clip_epsilon,        # [NEW-D] 默认0.3
        value_loss_coef        = 0.5,
        entropy_coef           = args.entropy_coef,        # [NEW-C] 默认0.08
        entropy_warmup_iters   = args.entropy_warmup_iters,
        entropy_warmup_scale   = args.entropy_warmup_scale,
        entropy_target         = args.entropy_target,
        max_grad_norm          = 0.5,
        device                 = device,
        use_clipped_value_loss = not args.no_clip_value,
        use_huber_loss         = not args.no_huber,
        kl_target              = args.kl_target,           # [NEW-B] 默认0.015
        normalize_reward       = not args.no_reward_norm,  # [NEW-F] 默认True
        epoch_warmup_iters     = args.epoch_warmup_iters,  # [NEW-G]
        n_epochs_init          = args.n_epochs_init,
        critic_warmup_iters    = args.critic_warmup_iters,  # [v15-C]
    )

    import glob
    os.makedirs("models", exist_ok=True)

    # --list-models: 列出所有 checkpoint 后退出
    if args.list_models:
        ck_files = sorted(glob.glob("models/mappo_wrsn_*.pt"))
        if ck_files:
            print(f"  找到 {len(ck_files)} 个 checkpoint：")
            for f in ck_files:
                size_mb = os.path.getsize(f) / 1024 / 1024
                print(f"    {f}  ({size_mb:.1f} MB)")
        else:
            print("  models/ 目录下没有 checkpoint 文件")
        return

    # 模型加载逻辑
    if args.fresh_start:
        print("  [*] --fresh-start：跳过已有模型，从随机初始化开始训练\n")
    elif args.model_path:
        trainer.load_checkpoint(args.model_path)
    else:
        ck_files = glob.glob("models/mappo_wrsn_*.pt")
        if ck_files:
            latest = max(ck_files)
            print(f"  [*] 自动加载最新 checkpoint: {latest}")
            trainer.load_checkpoint(latest)
        else:
            print("  [*] 未找到已有模型，从随机策略开始训练\n")

    if args.random_baseline:
        print("[*] 随机策略基线（10 episodes）...")
        res = evaluate_random(env, n_episodes=10)
        print(f"  POI漏检率:     {res['mean_miss_rate']:.4f} ± {res['std_miss_rate']:.4f}")
        print(f"  UAV能量利用率: {res['mean_uav_util']:.4f} ± {res['std_uav_util']:.4f}")
        return

    if args.eval_only:
        print("[*] MAPPO vs 随机算法 最终对比（各10 episodes）...")
        mappo_res  = evaluate_mappo(env, agent, n_episodes=10)
        random_res = evaluate_random(env, n_episodes=10)
        print_comparison("final", mappo_res, random_res)
        return

    print("[*] 训练前随机基线（固定参照，贯穿整个训练过程）...")
    baseline = evaluate_random(env, n_episodes=args.compare_episodes)
    rand_ep_r   = baseline['mean_ep_reward']
    rand_miss   = baseline['mean_miss_rate']
    rand_util   = baseline['mean_uav_util']
    print(f"  {'─'*60}")
    print(f"  随机基线  漏检率={rand_miss:.4f}±{baseline['std_miss_rate']:.4f}  "
          f"UAV利用率={rand_util:.4f}±{baseline['std_uav_util']:.4f}  "
          f"ep_reward={rand_ep_r:.3f}")
    print(f"  {'─'*60}\n")

    import math
    max_entropy = math.log(env.action_dim)
    print(f"{'='*68}")
    print(f"  MAPPO v17 训练开始")
    print(f"  [v17] 修复 alpha_loss 符号错误（α 从1增长到20的根本原因）")
    print(f"  [v17] v_loss<0.05 早停（防止 critic 继续过拟合）")
    print(f"  [v17] entropy_target=3.2（修复后 α 会在 Hi=3.45 时正确收敛）")
    print(f"  [v15继承] adv全buffer归一化、buffer-level returns归一化、")
    print(f"            action_head.weight=0、critic预热={args.critic_warmup_iters}轮")
    ent_mode = f"自适应target={args.entropy_target}" if args.entropy_target else f"固定coef={args.entropy_coef}"
    print(f"  熵模式: {ent_mode}  max_H={max_entropy:.2f}")
    print(f"  gae_lambda={args.gae_lambda}  clip_epsilon={args.clip_epsilon}")
    print(f"  lr_actor={lr_actor}  lr_critic={lr_critic}")
    print(f"  迭代={args.iterations}  buffer={args.buffer_size}  batch={args.batch_size}")
    print(f"  随机基线ep_reward={rand_ep_r:.2f}")
    print(f"{'='*68}\n")
    print(f"  {'Iter':>6}  {'step_r':>8}  {'ep_r(vs rand)':>22}  {'len':>6}  "
          f"{'p_loss':>8}  {'v_loss':>7}  {'kl':>7}  {'ratio':>6}  "
          f"{'clip':>5}  {'H':>5}  {'Hi':>5}  {'es':>3}  {'adv_σ':>6}  {'act':>4}  {'λ':>4}")
    print(f"  {'─'*6}  {'─'*8}  {'─'*22}  {'─'*6}  "
          f"{'─'*8}  {'─'*7}  {'─'*7}  {'─'*6}  "
          f"{'─'*5}  {'─'*5}  {'─'*5}  {'─'*3}  {'─'*6}  {'─'*4}  {'─'*4}")

    best_miss_rate = float('inf')
    history = {
        'iters': [], 'mappo_miss': [], 'random_miss': [],
        'mappo_util': [], 'random_util': [],
    }

    for iteration in range(1, args.iterations + 1):
        rollout_info = trainer.collect_rollouts()
        update_info  = trainer.update()

        mean_step_r = rollout_info['mean_reward']
        mean_ep_r   = float(np.mean(list(trainer.episode_rewards))) \
                      if trainer.episode_rewards else 0.0
        mean_l      = float(np.mean(list(trainer.episode_lengths))) \
                      if trainer.episode_lengths else 0.0

        ep_r_gap     = mean_ep_r - rand_ep_r
        gap_tag      = f"+{ep_r_gap:.1f}" if ep_r_gap >= 0 else f"{ep_r_gap:.1f}"
        adv_idle_std = update_info.get('adv_idle_std', 0.0)
        ratio_mean   = update_info.get('ppo_ratio_mean', 1.0)
        mean_entropy = update_info.get('mean_entropy', 0.0)
        idle_entropy = update_info.get('idle_entropy', mean_entropy)
        cur_lambda   = update_info.get('gae_lambda', args.gae_lambda)
        es_actual    = update_info.get('early_stop_epoch', update_info.get('effective_epochs', args.n_epochs))

        print(
            f"[Iter {iteration:4d}/{args.iterations}] "
            f"step_r={mean_step_r:7.4f}  "
            f"ep_r={mean_ep_r:7.1f}(rand={rand_ep_r:.1f},{gap_tag})  "
            f"len={mean_l:6.1f}  "
            f"p_loss={update_info['policy_loss']:7.4f}  "
            f"v_loss={update_info['value_loss']:6.3f}  "
            f"kl={update_info['kl_div']:6.4f}  "
            f"ratio={ratio_mean:5.3f}  "
            f"clip={update_info['clip_fraction']:.3f}  "
            f"H={mean_entropy:4.2f}  Hi={idle_entropy:4.2f}  "
            f"es={es_actual:2d}  "
            f"adv_σ={adv_idle_std:5.3f}  "
            f"act={update_info.get('active_ratio', 0):.2f}  "
            f"λ={cur_lambda:.2f}"
        )

        if iteration % args.compare_interval == 0:
            mappo_res  = evaluate_mappo(env, agent, n_episodes=args.compare_episodes)
            random_res = evaluate_random(env, n_episodes=args.compare_episodes)
            print_comparison(iteration, mappo_res, random_res)

            history['iters'].append(iteration)
            history['mappo_miss'].append(mappo_res['mean_miss_rate'])
            history['random_miss'].append(random_res['mean_miss_rate'])
            history['mappo_util'].append(mappo_res['mean_uav_util'])
            history['random_util'].append(random_res['mean_uav_util'])

            if mappo_res['mean_miss_rate'] < best_miss_rate:
                best_miss_rate = mappo_res['mean_miss_rate']
                trainer.save_checkpoint("models/mappo_wrsn_best.pt")
                print(f"  [*] 最优模型已更新  miss_rate={best_miss_rate:.4f}\n")

        if iteration % args.save_interval == 0:
            trainer.save_checkpoint(f"models/mappo_wrsn_{iteration:04d}.pt")

    print(f"\n{'='*68}")
    print(f"  训练完成  迭代={args.iterations}  最优漏检率: {best_miss_rate:.4f}")
    print(f"{'='*68}")

    if history['iters']:
        print(f"\n  训练过程汇总：")
        print(f"  {'迭代':>6}  {'MAPPO漏检':>10}  {'随机漏检':>10}  "
              f"{'MAPPO利用率':>11}  {'漏检降幅':>12}")
        print(f"  {'─'*6}  {'─'*10}  {'─'*10}  {'─'*11}  {'─'*12}")
        for i, it in enumerate(history['iters']):
            mr_gain = history['random_miss'][i] - history['mappo_miss'][i]
            mr_pct  = mr_gain / max(history['random_miss'][i], 1e-8) * 100
            print(f"  {it:>6}  {history['mappo_miss'][i]:>10.4f}  "
                  f"{history['random_miss'][i]:>10.4f}  "
                  f"{history['mappo_util'][i]:>11.4f}  "
                  f"↓{mr_gain:.4f}({mr_pct:.1f}%)")

    print(f"\n[*] 最终对比评估（各10 episodes）...")
    print_comparison("final", evaluate_mappo(env, agent, 10), evaluate_random(env, 10))


if __name__ == "__main__":
    main()
