"""
MAPPO Trainer — v13（崩溃恢复 + 全量七项修复）

v12→v13 修复说明
================

【日志诊断】 收到 v12 训练日志，发现三个同时出现的危险信号：
  H=0.15（第1轮）迅速降到 0.11，clip=0.755，ratio=1.1~1.18。
  这三个症状组合的根本原因是：策略在第1次迭代就已经崩溃（坍缩成确定性分布），
  导致存储的 old_log_prob 极端偏低，后续 ratio = exp(new-old) 爆炸，
  clip 完全失控（75% 样本被截断），有效梯度信号极少，训练无法收敛。

[NEW-A ] 修复动作头初始化——策略过早坍缩的根本原因
  根因：原始代码 action_head 用 gain=0.01 的正交初始化。
        gain 过小导致 logits 在训练初期就接近 0，softmax 后得到均匀分布 → 熵高。
        但一旦第一次梯度更新（即使很小）推动 logits，
        LayerNorm 的 scale 参数会放大差异，导致分布瞬间尖锐化，熵崩到 0.15。
  修复：在 MAPPOAgent.__init__() 中，在网络创建后立即调用 _reinit_actor_for_exploration()。
        该函数将 action_head 偏置初始化为 log(1/action_dim)（使初始分布接近均匀），
        并将所有 LayerNorm.weight 从 1.0 设为 0.5，降低 LayerNorm 放大效应。
        目标：初始 H ≈ 3.0（接近 log(51)=3.93 的 75%），给训练足够的探索空间。
  影响文件：mappo_network.py（新增方法）+ mappo_trainer.py（trainer 初始化时调用）

[NEW-B ] KL 早停机制（防止策略单轮突变）
  根因：clip=0.755 说明 PPO clip 根本无法约束策略步长，
        需要额外一道防线：若单轮更新导致 KL 超阈值，立即终止该 epoch。
  修复：update() 中每个 epoch 结束后检查平均 KL。
        若 mean_kl > kl_target（默认 0.015），停止剩余 epoch，记录 early_stop_epoch。
        early_stop_epoch < n_epochs 是策略更新过激的诊断信号，会显示在日志中。
  参数：kl_target=0.015（对应 clip_epsilon=0.3 的合理 KL 上限）

[NEW-C ] entropy_coef 提升至 0.08 + 热身机制
  根因：0.05 在初始 H=0.15 的情况下完全无法对抗策略坍缩。
        H 目标应在 log(51)*0.5 ≈ 2.0 左右。
  修复：默认 entropy_coef=0.08。
        新增 entropy_warmup_iters 参数（默认 5）：
          前 warmup_iters 轮使用 entropy_coef * warmup_scale（默认 3.0x = 0.24），
          之后退回 entropy_coef=0.08，形成"早期强探索、后期精调"的课程式策略。

[NEW-D ] gae_lambda 降至 0.92，clip_epsilon 放宽至 0.3
  根因：H 极低 → advantage 方差虽然 adv_σ≈1.2 看起来正常，
        但实际上 95%+ 的样本是非 IDLE 步，真正的 IDLE 步 advantage 可能方差更大。
        lambda=0.95 依赖长时序，在早期策略不稳定时容易引入高方差。
        clip_epsilon=0.2 对于 ratio≈1.1 的情况过小，导致有效梯度被严重截断。
  修复：gae_lambda 默认从 0.95 降至 0.92；clip_epsilon 默认从 0.2 升至 0.3。

[NEW-E ] Critic 学习率降至 Actor 的 0.5 倍（独立 lr 控制）
  根因：v_loss 从 1.007 快速下降到 0.622，说明 critic 收敛速度远快于 actor。
        critic 过快收敛会导致 actor 基于过于稳定的 baseline 更新，
        失去对环境变化的适应性；且 critic 可能过拟合当前 batch 的 returns。
  修复：lr_critic 默认设为 lr_actor * 0.5（即 2.5e-4），独立控制。
        train_mappo.py 中 --lr-critic 默认值跟随此比例。

[NEW-F ] 奖励归一化（running mean/std，per-step 归一化）
  根因：step_r ≈ 0.21 量级本身不算问题，但如果单个 episode 内奖励波动剧烈，
        会导致 advantage 估计不稳定（GAE 对量级很敏感）。
  修复：新增 normalize_reward=True 选项（默认开启）。
        使用 RunningMeanStd 跟踪奖励 running mean/std，
        在 add() 时对奖励做 (r - mean) / (std + 1e-8) 归一化。
        注意：只归一化奖励，不归一化 returns（避免 BUG-3 重犯）。

[NEW-G ] n_epochs 线性热身（前期少更新，避免早期过拟合）
  根因：n_epochs=15 在初始策略极差时，每轮 buffer 上做 15 次更新
        会导致在同一批次数据上过拟合，加速策略坍缩。
  修复：新增 epoch_warmup_iters（默认 10）：
          前 warmup 轮使用 n_epochs_init（默认 5），之后逐渐增加到 n_epochs（默认 15）。
          warmup 期间更新轮数 = max(n_epochs_init, int(n_epochs * iter/warmup_iters))。

[继承v12] IDLE-only actor loss（FIX-2）、ratio IDLE专用统计（FIX-3）
[继承v12] Huber Loss（FIX-4）、GAE lambda自适应（FIX-5）、train/eval模式切换（FIX-6）
[继承v11] advantage仅用IDLE步归一化（Fix-2）
[继承v10] returns保持原始尺度（BUG-1+3修复）
"""
# (docstring end — actual code follows)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = nn = F = None

import numpy as np
from typing import Dict, Optional
from collections import deque


# ══════════════════════════════════════════════════════════════════════════
# RunningMeanStd — 奖励归一化辅助（[NEW-F]）
# ══════════════════════════════════════════════════════════════════════════

class RunningMeanStd:
    """
    [NEW-F] 奖励 running mean/std 跟踪器（Welford online algorithm）。
    用于 per-step 奖励归一化，稳定 GAE advantage 估计。
    """
    def __init__(self, shape=()):
        self.mean  = np.zeros(shape, dtype=np.float64)
        self.var   = np.ones(shape,  dtype=np.float64)
        self.count = 1e-4   # 避免除零，初始化为小正数

    def update(self, x: np.ndarray):
        batch_mean = np.mean(x)
        batch_var  = np.var(x)
        batch_count = x.size
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta      = batch_mean - self.mean
        tot_count  = self.count + batch_count
        new_mean   = self.mean + delta * batch_count / tot_count
        m_a        = self.var * self.count
        m_b        = batch_var * batch_count
        m2         = m_a + m_b + delta ** 2 * self.count * batch_count / tot_count
        self.mean  = new_mean
        self.var   = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / (np.sqrt(self.var) + 1e-8)


# ══════════════════════════════════════════════════════════════════════════
# RolloutBuffer — v13（支持归一化奖励注入）
# ══════════════════════════════════════════════════════════════════════════

class RolloutBuffer:
    """
    经验回放缓冲区（v11，v12无修改）。

    字段：
      values_raw:   critic原始尺度输出，用于GAE
      values_norm:  同values_raw（保留字段兼容性）
      returns_norm: 原始尺度returns（命名保留兼容性，v10后实际未归一化）
      advantages:   buffer级归一化后的advantages（仅IDLE步统计参数）
    """

    def __init__(self, buffer_size: int, num_agents: int, obs_dim: int, action_dim: int):
        self.buffer_size = buffer_size
        self.num_agents  = num_agents
        self.obs_dim     = obs_dim
        self.action_dim  = action_dim
        self.clear()

    def clear(self):
        self.observations  = []
        self.global_obs    = []
        self.actions       = []
        self.rewards       = []
        self.values_raw    = []
        self.values_norm   = []
        self.log_probs     = []
        self.dones         = []
        self.action_masks  = []
        self.active_mask   = []   # [T, A] bool，True=该步该UAV为IDLE
        self.returns_norm  = None
        self.advantages    = None
        self.ptr           = 0

    def add(self, obs, global_obs, action, reward,
            value_raw, value_norm, log_prob, done, action_mask, active_mask):
        self.observations.append(obs.copy())
        self.global_obs.append(global_obs.copy())
        self.actions.append(action.copy())
        self.rewards.append(reward.copy())
        self.values_raw.append(value_raw.copy())
        self.values_norm.append(value_norm.copy())
        self.log_probs.append(log_prob.copy())
        self.dones.append(done.copy())
        self.action_masks.append(action_mask.copy())
        self.active_mask.append(active_mask.copy())
        self.ptr += 1

    def compute_returns_and_advantages(self, last_values_raw, gamma=0.99, gae_lambda=0.95):
        """
        GAE 计算 — v15 修复版。

        [v15-A 修复] advantage 归一化改回全 buffer 统计，废弃 IDLE-only 统计。

        根因诊断：
          日志显示 adv_σ = 9~13，远高于归一化后应有的 ~1.0。
          原 Fix-2 逻辑：只用 IDLE 步（act≈0.05）的 advantage 计算 mean/std，
          再用这个 std 归一化全 buffer。
          问题：4096 步中 IDLE 步约 200 个，样本极少，方差估计极不稳定（std 忽大忽小）；
          用不稳定的 std 做分母，使 advantage 归一化后仍量级巨大（9~13），
          而不是期望的 ±1 左右，直接导致 actor loss 不可控。

        修复：
          使用全 buffer 的 advantage 做 mean/std 归一化（标准 PPO 做法）。
          非 IDLE 步的 advantage 也参与统计，样本量从 ~200 升至 ~8000+，
          统计稳定，归一化后 adv_σ 回到 ~1.0。
          actor loss 仍然只用 IDLE 步（FIX-2 保持不变），只是归一化参数改了。

        adv_idle_std 诊断字段：现在改为报告归一化后 IDLE 步的实际标准差（应接近1）。
        """
        rewards    = np.array(self.rewards,    dtype=np.float32)  # [T, A]
        values_raw = np.array(self.values_raw, dtype=np.float32)  # [T, A]
        dones      = np.array(self.dones,      dtype=np.float32)
        T          = len(rewards)

        # GAE（原始尺度）
        advantage_raw = np.zeros_like(rewards)
        last_gae      = np.zeros(self.num_agents, dtype=np.float32)

        for t in reversed(range(T)):
            next_val = last_values_raw if t == T - 1 else values_raw[t + 1]
            delta    = rewards[t] + gamma * next_val * (1 - dones[t]) - values_raw[t]
            last_gae = delta + gamma * gae_lambda * (1 - dones[t]) * last_gae
            advantage_raw[t] = last_gae

        # returns 保持原始尺度
        returns_raw = advantage_raw + values_raw
        self.returns_norm = returns_raw   # 命名保留兼容性

        # [v15-B] returns 归一化（buffer 级，稳定 critic 学习目标）
        # 在 returns 计算完成后做一次性 buffer 级归一化，等价于奖励归一化，
        # 但完全稳定（只用当前 buffer 的统计量，不依赖 running stats）。
        # 注意：advantages 已独立归一化，此处只归一化 returns（critic 目标）。
        ret_mean = float(returns_raw.mean())
        ret_std  = float(returns_raw.std()) + 1e-5
        self.returns_norm = (returns_raw - ret_mean) / ret_std

        # [v15-A] 全 buffer 归一化（稳定统计，解决 adv_σ=9~13 问题）
        adv_mean = float(advantage_raw.mean())
        adv_std  = float(advantage_raw.std()) + 1e-5
        self.advantages = (advantage_raw - adv_mean) / adv_std

        # 诊断字段：报告归一化后 IDLE 步的实际 std（应接近 1.0）
        active_mask = np.array(self.active_mask, dtype=bool)  # [T, A]
        idle_advs_normed = self.advantages[active_mask]
        self.adv_idle_mean  = adv_mean
        self.adv_idle_std   = float(idle_advs_normed.std()) if len(idle_advs_normed) > 1 else 1.0
        self.adv_idle_count = int(active_mask.sum())

    def get_batches(self, batch_size: int):
        """生成mini-batch（v11逻辑不变）。"""
        T = len(self.observations)
        A = self.num_agents

        obs   = np.array(self.observations, dtype=np.float32).reshape(T, A, self.obs_dim)
        gobs  = np.array(self.global_obs,   dtype=np.float32)
        acts  = np.array(self.actions,      dtype=np.int64  ).reshape(T, A)
        lps   = np.array(self.log_probs,    dtype=np.float32).reshape(T, A)
        vals  = np.array(self.values_norm,  dtype=np.float32).reshape(T, A)
        rets  = self.returns_norm.reshape(T, A).astype(np.float32)
        advs  = self.advantages.reshape(T, A).astype(np.float32)
        masks    = np.array(self.action_masks, dtype=bool).reshape(T, A, self.action_dim)
        act_mask = np.array(self.active_mask,   dtype=bool).reshape(T, A)

        t_steps = max(1, batch_size // A)
        idx     = np.random.permutation(T)

        for s in range(0, T, t_steps):
            b = idx[s: s + t_steps]
            B = len(b) * A
            yield {
                'observations':  torch.FloatTensor(obs[b].reshape(B, self.obs_dim)),
                'global_obs':    torch.FloatTensor(gobs[b]),
                'actions':       torch.LongTensor( acts[b].reshape(B)),
                'old_log_probs': torch.FloatTensor(lps[b].reshape(B)),
                'old_values':    torch.FloatTensor(vals[b].reshape(B)),
                'returns':       torch.FloatTensor(rets[b].reshape(B)),
                'advantages':    torch.FloatTensor(advs[b].reshape(B)),
                'action_masks':  torch.BoolTensor( masks[b].reshape(B, self.action_dim)),
                'active_mask':   torch.BoolTensor( act_mask[b].reshape(B)),
            }


# ══════════════════════════════════════════════════════════════════════════
# MAPPOTrainer — v12
# ══════════════════════════════════════════════════════════════════════════

class MAPPOTrainer:
    """
    MAPPO Trainer v13。

    新增参数（v13）：
      entropy_coef:       0.08（从0.05上调，配合热身机制）
      entropy_warmup_iters: 5，前N轮使用 entropy_coef * warmup_scale 强探索
      entropy_warmup_scale: 3.0，热身期熵系数倍率（默认 0.08*3=0.24）
      kl_target:          0.015，KL早停阈值（超过则停止当前 epoch）
      gae_lambda:         0.92（从0.95降低，减少高方差）
      clip_epsilon:       0.3（从0.2放宽，允许更大步长）
      normalize_reward:   True，per-step 奖励归一化（RunningMeanStd）
      epoch_warmup_iters: 10，前N轮 n_epochs 从少到多线性增加
      n_epochs_init:      5，epoch_warmup 期间的初始更新轮数
    """

    def __init__(
        self,
        agent,
        env,
        buffer_size:            int   = 2048,
        batch_size:             int   = 256,
        # [v16] n_epochs 从 15 降至 8：v_loss 第2轮就到 0.013，15轮严重过拟合
        n_epochs:               int   = 8,
        gamma:                  float = 0.99,
        # [NEW-D] gae_lambda 默认从 0.95 降至 0.92
        gae_lambda:             float = 0.92,
        # [NEW-D] clip_epsilon 默认从 0.2 放宽至 0.3
        clip_epsilon:           float = 0.3,
        value_loss_coef:        float = 0.5,
        # [NEW-C] entropy_coef 从 0.05 提升至 0.08
        entropy_coef:           float = 0.08,
        max_grad_norm:          float = 0.5,
        device:                 str   = 'cpu',
        use_value_norm:         bool  = False,
        use_clipped_value_loss: bool  = True,
        # [NEW-C] 熵热身：前 warmup_iters 轮使用 entropy_coef * warmup_scale
        entropy_warmup_iters:   int   = 5,
        entropy_warmup_scale:   float = 3.0,
        # [v12继承] 自适应熵正则（entropy_target不为None时启用）
        entropy_target:         Optional[float] = None,
        # [FIX-4继承] Huber Loss
        # [v14修复] delta 从 10.0 降至 1.0：
        #   v13 开启了奖励归一化(normalize_reward=True)，归一化后 returns 量级约 ±2~5。
        #   delta=10.0 时误差几乎不超过 delta，Huber 退化为 MSE，失去鲁棒性。
        #   delta=1.0 时：|误差|>1 的样本使用线性梯度，有效抑制早期大误差冲击。
        use_huber_loss:         bool  = True,
        huber_delta:            float = 1.0,
        # [FIX-5继承] GAE lambda自适应下界
        gae_lambda_min:         float = 0.88,
        # [NEW-B] KL早停阈值
        kl_target:              float = 0.015,
        # [NEW-F] 奖励归一化
        normalize_reward:       bool  = True,
        # [NEW-G] n_epochs 热身
        epoch_warmup_iters:     int   = 10,
        n_epochs_init:          int   = 5,
        # [v15-C] Critic-only warmup：前 N 轮只训练 critic，不更新 actor
        # 使 critic 先建立合理的 baseline，再让 actor 开始学习，防止策略在随机 baseline 下崩溃
        critic_warmup_iters:    int   = 3,
        # 签名兼容性（旧参数，忽略）
        normalize_reward_legacy: bool = False,
    ):
        self.agent                  = agent
        self.env                    = env
        self.buffer_size            = buffer_size
        self.batch_size             = batch_size
        self.n_epochs               = n_epochs
        self.gamma                  = gamma
        self.gae_lambda             = gae_lambda
        self._gae_lambda_init       = gae_lambda
        self.gae_lambda_min         = gae_lambda_min
        self.clip_epsilon           = clip_epsilon
        self.value_loss_coef        = value_loss_coef
        self.entropy_coef           = entropy_coef
        self._entropy_coef_base     = entropy_coef     # [NEW-C] 热身结束后恢复此值
        self.entropy_warmup_iters   = entropy_warmup_iters
        self.entropy_warmup_scale   = entropy_warmup_scale
        self.entropy_target         = entropy_target
        self.max_grad_norm          = max_grad_norm
        self.device                 = device
        self.use_clipped_value_loss = use_clipped_value_loss
        self.use_huber_loss         = use_huber_loss
        self.huber_delta            = huber_delta
        self.kl_target              = kl_target        # [NEW-B]
        self.normalize_reward       = normalize_reward  # [NEW-F]
        self.epoch_warmup_iters     = epoch_warmup_iters  # [NEW-G]
        self.n_epochs_init          = n_epochs_init       # [NEW-G]
        self.critic_warmup_iters    = critic_warmup_iters  # [v15-C]
        self._current_iter          = 0                # 当前迭代计数，供热身使用

        # [FIX-5] 自适应GAE lambda状态
        self._high_var_count  = 0
        self._low_var_count   = 0
        self._lambda_reduced  = False

        # [NEW-F] 奖励归一化器
        self._reward_rms = RunningMeanStd() if normalize_reward else None

        # [NEW-B] KL早停状态（诊断用）
        self._last_early_stop_epoch = n_epochs   # 上次实际执行的epoch数

        # [v18] 自适应熵正则已移除（经历三次 bug：度量值错→符号错→无上界）
        # 改用固定 entropy_coef，简单可靠。
        # entropy_target 参数保留签名兼容性，但不再使用。
        self._log_entropy_coef  = None
        self._entropy_optimizer = None
        if entropy_target is not None:
            print(f"[v18] 注意：entropy_target={entropy_target} 已忽略，"
                  f"使用固定 entropy_coef={entropy_coef}")
        eff = entropy_coef * entropy_warmup_scale
        print(f"[v18] 固定熵系数: {entropy_coef}  "
              f"热身前{entropy_warmup_iters}轮={eff:.3f}  "
              f"KL早停={kl_target}  critic预热={critic_warmup_iters}轮")

        if use_value_norm:
            print("[v13] 注意：use_value_norm已忽略。")

        self.buffer = RolloutBuffer(
            buffer_size, agent.num_agents, agent.obs_dim, agent.action_dim
        )

        self.episode_rewards = deque(maxlen=100)
        self.episode_lengths = deque(maxlen=100)
        self.last_actor_grad_norm  = 0.0
        self.last_critic_grad_norm = 0.0

        self._obs:       Optional[np.ndarray] = None
        self._mask:      Optional[np.ndarray] = None
        self._ep_reward: float = 0.0
        self._ep_len:    int   = 0

    # ──────────────────────────────────────────────────────────────────────
    # Rollout采集
    # ──────────────────────────────────────────────────────────────────────

    def collect_rollouts(self) -> Dict:
        self.buffer.clear()
        self._current_iter += 1

        # [NEW-C] 热身期熵系数：前 warmup_iters 轮使用更大的 entropy_coef
        if self._log_entropy_coef is None:   # 固定模式才热身
            if self._current_iter <= self.entropy_warmup_iters:
                self.entropy_coef = self._entropy_coef_base * self.entropy_warmup_scale
            else:
                self.entropy_coef = self._entropy_coef_base

        # [FIX-6] 采集时显式切换到train模式
        self.agent.actor.train()
        self.agent.critic.train()

        if self._obs is None:
            obs, info = self.env.reset()
            self._mask = info.get('action_mask',
                                  np.ones((self.env.num_agents, self.env.action_dim), dtype=bool))
            self._obs       = obs
            self._ep_reward = 0.0
            self._ep_len    = 0

        obs  = self._obs
        mask = self._mask

        ep_reward = self._ep_reward
        ep_len    = self._ep_len
        raw_rwds  = []

        for _ in range(self.buffer_size):
            with torch.no_grad():
                # [FIX-1] 采集时用非确定性（stochastic）策略，保证探索
                actions, log_probs = self.agent.select_actions(
                    obs, deterministic=False, action_mask=mask
                )
                obs_t      = torch.FloatTensor(obs).to(self.device)
                global_obs = obs_t.reshape(1, -1)
                val = self.agent.critic(global_obs).item()

            values_raw  = np.full(self.agent.num_agents, val, dtype=np.float32)
            values_norm = values_raw
            global_obs_np = obs.reshape(-1)

            pre_step_uav_statuses = {u.uav_id: u.current_status for u in self.env.uavs}
            active = np.array(
                [pre_step_uav_statuses.get(i + 1, 'IDLE') == 'IDLE'
                 for i in range(self.agent.num_agents)], dtype=bool)

            next_obs, rewards, dones, truncated, info = self.env.step(actions)
            next_mask = info.get('action_mask',
                                 np.ones((self.env.num_agents, self.env.action_dim), dtype=bool))
            executed = info.get('executed_actions', actions)

            # [v15-B] 不再做 per-step 奖励归一化（RunningMeanStd 早期不稳定）
            # 根因：RunningMeanStd 初始 count=1e-4，前几轮 mean/std 极不稳定，
            #        归一化后的奖励方差远大于原始奖励，导致 returns 跨度异常（v_loss=5.8）。
            # 改为存储原始奖励，在 compute_returns_and_advantages 末尾对 returns 归一化。
            rewards_stored = rewards  # 始终存原始奖励

            step_r = float(rewards.mean())   # 日志用原始奖励（可读性）
            raw_rwds.append(step_r)
            ep_reward += step_r
            ep_len    += 1

            self.buffer.add(obs, global_obs_np, executed, rewards_stored,
                            values_raw, values_norm, log_probs, dones, mask, active)
            obs  = next_obs
            mask = next_mask

            if dones[0] or truncated:
                self.episode_rewards.append(ep_reward)
                self.episode_lengths.append(ep_len)
                next_obs, info = self.env.reset()
                next_mask = info.get('action_mask',
                                np.ones((self.env.num_agents, self.env.action_dim), dtype=bool))
                obs  = next_obs
                mask = next_mask
                ep_reward = 0.0
                ep_len    = 0

        self._obs       = obs
        self._mask      = mask
        self._ep_reward = ep_reward
        self._ep_len    = ep_len

        if ep_len > 0:
            self.episode_rewards.append(ep_reward)
            self.episode_lengths.append(ep_len)

        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).to(self.device)
            gobs  = obs_t.reshape(1, -1)
            lv    = self.agent.critic(gobs).item()
        last_values_raw = np.full(self.agent.num_agents, lv, dtype=np.float32)

        self.buffer.compute_returns_and_advantages(last_values_raw, self.gamma, self.gae_lambda)

        return {
            'mean_reward': float(np.mean(raw_rwds)) if raw_rwds else 0.0,
            'mean_length': float(np.mean(self.episode_lengths)) if self.episode_lengths else 0.0,
        }

    # ──────────────────────────────────────────────────────────────────────
    # Critic loss（[FIX-4] Huber Loss）
    # ──────────────────────────────────────────────────────────────────────

    def _calc_value_loss(self, values, old_values, returns_norm):
        """
        Huber Loss（默认开启）。
        [v14修复] delta 从 10.0 降至 1.0：奖励归一化后 returns 量级约 ±2~5，
        delta=1.0 对 |误差|>1 的样本使用线性梯度，有效抑制早期大误差冲击。
        delta=10.0 时误差几乎不超过 delta，Huber 退化为 MSE，鲁棒性消失。
        """
        if self.use_clipped_value_loss:
            value_pred_clipped = (
                old_values +
                (values - old_values).clamp(-self.clip_epsilon, self.clip_epsilon)
            )
            if self.use_huber_loss:
                # [FIX-4] Huber代替MSE
                loss_unclipped = F.huber_loss(values, returns_norm,
                                              reduction='none', delta=self.huber_delta)
                loss_clipped   = F.huber_loss(value_pred_clipped, returns_norm,
                                              reduction='none', delta=self.huber_delta)
            else:
                loss_unclipped = (returns_norm - values).pow(2)
                loss_clipped   = (returns_norm - value_pred_clipped).pow(2)
            loss = torch.max(loss_unclipped, loss_clipped).mean()
        else:
            if self.use_huber_loss:
                loss = F.huber_loss(values, returns_norm, delta=self.huber_delta)
            else:
                loss = nn.functional.mse_loss(values, returns_norm)
        return loss

    # ──────────────────────────────────────────────────────────────────────
    # [FIX-5] GAE lambda自适应调整
    # ──────────────────────────────────────────────────────────────────────

    def _adapt_gae_lambda(self, adv_idle_std: float):
        """
        根据 advantage 标准差自适应调整 gae_lambda。

        [v14修复] 原始阈值 adv_idle_std > 3.0 从未触发（日志显示 adv_σ 约 1.2~1.5）。
        修改：
          - 高方差触发阈值：3.0 → 1.8，连续次数：3 → 2
          - 低方差恢复阈值：1.5（不变），连续次数：3 → 2
        触发逻辑：
          adv_idle_std > 1.8 连续2次 → gae_lambda 降至 gae_lambda_min，减少长时序依赖
          adv_idle_std < 1.5 连续2次 → 恢复 _gae_lambda_init
        """
        if adv_idle_std > 1.8:
            self._high_var_count += 1
            self._low_var_count   = 0
        elif adv_idle_std < 1.5:
            self._low_var_count  += 1
            self._high_var_count  = 0
        else:
            self._high_var_count = 0
            self._low_var_count  = 0

        if self._high_var_count >= 2 and not self._lambda_reduced:
            self.gae_lambda      = self.gae_lambda_min
            self._lambda_reduced = True
            print(f"  [v14] adv_std连续高方差→gae_lambda降至{self.gae_lambda:.2f}")

        if self._low_var_count >= 2 and self._lambda_reduced:
            self.gae_lambda      = self._gae_lambda_init
            self._lambda_reduced = False
            print(f"  [v14] adv_std平稳→gae_lambda恢复至{self.gae_lambda:.2f}")

    # ──────────────────────────────────────────────────────────────────────
    # PPO更新（[FIX-2] actor loss只用IDLE步 + [FIX-3] ratio分组统计）
    # ──────────────────────────────────────────────────────────────────────

    def update(self) -> Dict:
        """
        v15 更新：
          [v15-C] critic-only warmup：前 critic_warmup_iters 轮跳过 actor 更新，
                  让 critic 先建立合理的 baseline（V(s)≈实际returns），再让 actor 学习。
                  避免第1轮 baseline=0 时 advantage 信号完全随机，导致策略崩溃。
          [v15-A/B] advantage 和 returns 归一化已在 buffer 中修复。
          [NEW-B继承] KL 早停。
          [NEW-G继承] n_epochs 热身。
          [FIX-2继承] actor loss 仅用 IDLE 步。
        """
        # [v15-C] critic-only warmup：前几轮只训练 critic
        critic_only = (self._current_iter <= self.critic_warmup_iters)
        if critic_only:
            print(f"  [v15] critic-only warmup (iter {self._current_iter}/{self.critic_warmup_iters})")

        # [NEW-G] n_epochs 热身：前 epoch_warmup_iters 轮线性增加更新轮数
        if self._current_iter <= self.epoch_warmup_iters:
            frac = self._current_iter / max(1, self.epoch_warmup_iters)
            effective_epochs = max(self.n_epochs_init,
                                   int(self.n_epochs * frac))
        else:
            effective_epochs = self.n_epochs

        p_losses, v_losses, e_losses, kls_per_batch = [], [], [], []
        actor_gnorms, critic_gnorms                  = [], []
        all_ratios_idle  = []
        all_ratios_all   = []
        clip_counts_idle = []
        clip_counts_all  = []
        mean_entropies   = []   # 全体步entropy（日志显示用）
        idle_entropies   = []   # IDLE步entropy（entropy_target对比用）
        actual_epochs_run = 0

        for epoch_idx in range(effective_epochs):
            epoch_kls = []

            for batch in self.buffer.get_batches(self.batch_size):
                obs      = batch['observations'].to(self.device)
                gobs     = batch['global_obs'].to(self.device)
                acts     = batch['actions'].to(self.device)
                old_lp   = batch['old_log_probs'].to(self.device)
                old_vals = batch['old_values'].to(self.device)
                rets     = batch['returns'].to(self.device)
                advs     = batch['advantages'].to(self.device)
                masks_b  = batch['action_masks'].to(self.device)
                act_m    = batch['active_mask'].to(self.device)  # [B]

                # [FIX-6] 更新时确保train模式
                self.agent.actor.train()
                self.agent.critic.train()

                values, log_probs, entropy = self.agent.evaluate_actions(
                    obs, acts, action_masks=masks_b, global_obs_batch=gobs
                )
                values = values.squeeze(-1)

                # [v16] 熵监控：区分全部步和IDLE步
                # 非IDLE步的mask只有action0合法，entropy天然接近0，
                # 会把mean_entropy拉低到0.13~0.15，使entropy_target失效。
                # 正确做法：entropy_target对比IDLE步的entropy（有意义的探索指标）。
                mean_entropies.append(float(entropy.mean().item()))  # 全体（日志用）
                if act_m.any():
                    idle_entropy_mean = float(entropy[act_m].mean().item())
                else:
                    idle_entropy_mean = float(entropy.mean().item())
                idle_entropies.append(idle_entropy_mean)

                # [FIX-3] ratio 分组统计
                with torch.no_grad():
                    ratio_det = torch.exp(log_probs.detach() - old_lp)
                    all_ratios_all.extend(ratio_det.cpu().numpy().tolist())
                    clip_all = ((ratio_det < 1 - self.clip_epsilon) |
                                (ratio_det > 1 + self.clip_epsilon)).float().mean().item()
                    clip_counts_all.append(clip_all)
                    if act_m.any():
                        ratio_idle_vals = ratio_det[act_m]
                        all_ratios_idle.extend(ratio_idle_vals.cpu().numpy().tolist())
                        clip_idle = ((ratio_idle_vals < 1 - self.clip_epsilon) |
                                     (ratio_idle_vals > 1 + self.clip_epsilon)).float().mean().item()
                        clip_counts_idle.append(clip_idle)

                # [FIX-2] Actor loss：仅 IDLE 步参与（critic_only 期间跳过）
                if not critic_only:
                    ratio  = torch.exp(log_probs - old_lp)
                    if act_m.any():
                        ratio_idle  = ratio[act_m]
                        advs_idle   = advs[act_m]
                        s1 = ratio_idle * advs_idle
                        s2 = torch.clamp(ratio_idle,
                                         1 - self.clip_epsilon,
                                         1 + self.clip_epsilon) * advs_idle
                        p_loss = -torch.min(s1, s2).mean()
                    else:
                        s1 = ratio * advs
                        s2 = torch.clamp(ratio, 1-self.clip_epsilon, 1+self.clip_epsilon) * advs
                        p_loss = -torch.min(s1, s2).mean()

                    # [v18] 固定熵正则，只对IDLE步计算（排除非IDLE步entropy≈0的干扰）
                    if act_m.any():
                        e_loss = -entropy[act_m].mean()
                    else:
                        e_loss = -entropy.mean()

                    actor_loss = p_loss + self.entropy_coef * e_loss

                    self.agent.actor_optimizer.zero_grad()
                    actor_loss.backward()
                    ag = nn.utils.clip_grad_norm_(self.agent.actor.parameters(), self.max_grad_norm)
                    self.agent.actor_optimizer.step()
                    actor_gnorms.append(float(ag))
                    p_losses.append(p_loss.item())
                    e_losses.append(e_loss.item())
                else:
                    # critic-only 期间：不更新 actor，p_loss/e_loss 填 0 占位
                    p_losses.append(0.0)
                    e_losses.append(0.0)

                # Critic loss（[FIX-4] Huber）
                v_loss      = self._calc_value_loss(values, old_vals, rets)
                critic_loss = self.value_loss_coef * v_loss

                self.agent.critic_optimizer.zero_grad()
                critic_loss.backward()
                cg = nn.utils.clip_grad_norm_(self.agent.critic.parameters(), self.max_grad_norm)
                self.agent.critic_optimizer.step()
                critic_gnorms.append(float(cg))

                with torch.no_grad():
                    kl = (old_lp - log_probs).mean().item()
                epoch_kls.append(kl)

                v_losses.append(v_loss.item())
                kls_per_batch.append(kl)

            actual_epochs_run = epoch_idx + 1

            # KL 早停：epoch 结束后检查平均 KL，超阈值停止防止策略突变
            mean_epoch_kl = float(np.mean(epoch_kls)) if epoch_kls else 0.0
            if abs(mean_epoch_kl) > self.kl_target:
                self._last_early_stop_epoch = actual_epochs_run
                break

            # [v19] 移除 v_loss 早停。
            # 根因：v_loss 在 iter3 就降到 0.02，触发早停后 actor 只更新 3 轮，
            # 策略几乎不动（clip=0.07），Hi 无法从 3.47 降到收敛区间 1.5~2.0。
            # v_loss 低是 returns 归一化后的正常现象（目标量级 ±1），不代表过拟合。
        else:
            self._last_early_stop_epoch = effective_epochs

        def _m(lst): return float(np.mean(lst)) if lst else 0.0

        self.last_actor_grad_norm  = _m(actor_gnorms)
        self.last_critic_grad_norm = _m(critic_gnorms)

        # [FIX-5] 自适应GAE lambda
        adv_idle_std = getattr(self.buffer, 'adv_idle_std', 1.0)
        self._adapt_gae_lambda(adv_idle_std)

        ratios_idle_arr = np.array(all_ratios_idle) if all_ratios_idle else np.array([1.0])
        ratios_all_arr  = np.array(all_ratios_all)  if all_ratios_all  else np.array([1.0])

        return {
            'policy_loss':        _m(p_losses),
            'value_loss':         _m(v_losses),
            'entropy_loss':       _m(e_losses),
            'kl_div':             _m(kls_per_batch),
            'actor_grad_norm':    self.last_actor_grad_norm,
            'critic_grad_norm':   self.last_critic_grad_norm,
            'ppo_ratio_mean':     float(ratios_idle_arr.mean()),
            'ppo_ratio_max':      float(ratios_idle_arr.max()),
            'ppo_ratio_min':      float(ratios_idle_arr.min()),
            'ppo_ratio_all_mean': float(ratios_all_arr.mean()),
            'clip_fraction':      _m(clip_counts_idle) if clip_counts_idle else _m(clip_counts_all),
            # 熵诊断：H=全体步，Hi=IDLE步（有意义的探索指标）
            'mean_entropy':       _m(mean_entropies),
            'idle_entropy':       _m(idle_entropies),
            'entropy_coef':       self.entropy_coef,   # 固定值，日志参考
            'adv_mean':           float(self.buffer.advantages.mean()),
            'adv_std':            float(self.buffer.advantages.std()),
            'adv_idle_mean':      getattr(self.buffer, 'adv_idle_mean',  0.0),
            'adv_idle_std':       getattr(self.buffer, 'adv_idle_std',   0.0),
            'adv_idle_count':     getattr(self.buffer, 'adv_idle_count', 0),
            'active_ratio':       float(np.array(self.buffer.active_mask).mean()),
            'gae_lambda':         self.gae_lambda,
            'early_stop_epoch':   self._last_early_stop_epoch,
            'effective_epochs':   effective_epochs,
        }

    # ──────────────────────────────────────────────────────────────────────
    # Checkpoint
    # ──────────────────────────────────────────────────────────────────────

    def save_checkpoint(self, path: str):
        ck = {
            'actor':            self.agent.actor.state_dict(),
            'critic':           self.agent.critic.state_dict(),
            'actor_optimizer':  self.agent.actor_optimizer.state_dict(),
            'critic_optimizer': self.agent.critic_optimizer.state_dict(),
            'current_iter':     self._current_iter,
        }
        torch.save(ck, path)
        print(f"[*] Checkpoint saved → {path}")

    def load_checkpoint(self, path: str):
        try:
            try:
                import torch.serialization as _ts
                _safe = getattr(_ts, 'safe_globals', None)
                if _safe is not None:
                    import numpy as _np
                    _globals = [_np.float64, _np.float32, _np.int64]
                    if hasattr(_np, 'core') and hasattr(_np.core, 'multiarray'):
                        _globals.append(_np.core.multiarray.scalar)
                    with _safe(_globals):
                        ck = torch.load(path, map_location=self.device, weights_only=True)
                else:
                    ck = torch.load(path, map_location=self.device, weights_only=True)
            except Exception:
                ck = torch.load(path, map_location=self.device, weights_only=False)

            self.agent.actor.load_state_dict(ck['actor'])
            self.agent.critic.load_state_dict(ck['critic'])
            self.agent.actor_optimizer.load_state_dict(ck['actor_optimizer'])
            self.agent.critic_optimizer.load_state_dict(ck['critic_optimizer'])
            self._current_iter = ck.get('current_iter', 0)
            print(f"[*] Checkpoint loaded ← {path}")
        except RuntimeError as e:
            print(f"[!] Load failed (size mismatch): {e}")
        except Exception as e:
            print(f"[!] Load failed: {e}")
