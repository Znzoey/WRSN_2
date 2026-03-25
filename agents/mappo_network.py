"""
MAPPO Actor-Critic Network — v3 (action masking support)

Changes vs v2:
  - ActorNetwork accepts action_mask: logits[invalid] = -1e10 before softmax
  - obs_dim adapts to new 8-feature-per-sensor observation layout
  - evaluate() method for PPO update with mask support
"""

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
    _ModuleBase = nn.Module
except ImportError:
    torch = nn = F = None
    _TORCH_AVAILABLE = False
    _ModuleBase = object

import numpy as np
from typing import Tuple, Optional, TYPE_CHECKING
if TYPE_CHECKING:
    import torch as _torch_typing


class ActorNetwork(_ModuleBase):
    """Decentralised actor with optional action masking."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim);   self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim); self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim); self.ln3 = nn.LayerNorm(hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.ln4 = nn.LayerNorm(hidden_dim // 2)
        self.action_head = nn.Linear(hidden_dim // 2, action_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.action_head.weight, gain=0.01)

    def forward(self, obs):
        x = F.relu(self.ln1(self.fc1(obs)))
        x = F.relu(self.ln2(self.fc2(x)))
        x = F.relu(self.ln3(self.fc3(x)))
        x = F.relu(self.ln4(self.fc4(x)))
        return self.action_head(x)

    def _apply_mask(self, logits, action_mask):
        """action_mask: bool tensor, True=valid. Invalid → -1e10."""
        if action_mask is None:
            return logits
        return logits + (1.0 - action_mask.float()) * (-1e10)

    def sample_action(self, obs, deterministic=False, action_mask=None):
        logits  = self._apply_mask(self.forward(obs), action_mask)
        probs   = F.softmax(logits, dim=-1)
        action  = torch.argmax(probs, dim=-1) if deterministic else \
                  torch.distributions.Categorical(probs).sample()
        lp_all  = F.log_softmax(logits, dim=-1)
        log_prob = lp_all.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return action, log_prob

    def evaluate(self, obs, actions, action_mask=None):
        logits   = self._apply_mask(self.forward(obs), action_mask)
        probs    = F.softmax(logits, dim=-1)
        lp_all   = F.log_softmax(logits, dim=-1)
        log_prob = lp_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        entropy  = -(probs * lp_all).sum(dim=-1)
        return log_prob, entropy


class CriticNetwork(_ModuleBase):
    """
    Centralised critic — joint obs of all agents.

    [v16] hidden_dim 从 512 降至 128。
    根因：1,077,249 参数 vs 4096 buffer 样本 = 263倍过拟合。
    4层512维网络在1轮 PPO 更新后就能记住所有样本的精确 returns，
    导致 v_loss→0、advantage→0、actor 梯度消失。
    改为 hidden=128：参数量约 130K，容量/样本比≈32，合理范围内。
    """

    def __init__(self, total_obs_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(total_obs_dim, hidden_dim); self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim);    self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim);    self.ln3 = nn.LayerNorm(hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.ln4 = nn.LayerNorm(hidden_dim // 2)
        self.value_head = nn.Linear(hidden_dim // 2, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def forward(self, global_obs):
        x = F.relu(self.ln1(self.fc1(global_obs)))
        x = F.relu(self.ln2(self.fc2(x)))
        x = F.relu(self.ln3(self.fc3(x)))
        x = F.relu(self.ln4(self.fc4(x)))
        return self.value_head(x)


class MAPPOAgent:
    """
    MAPPO: decentralised actor + centralised critic + action masking.

    v13新增：_reinit_actor_for_exploration()
      解决策略在第1轮更新后立即坍缩（H: 3.9→0.15）的问题。
      根因：action_head 的 gain=0.01 使初始 logits≈0，LayerNorm 放大效应
            在第一次梯度更新后迅速使分布尖锐化。
      修复：偏置初始化为 log(1/action_dim)，LayerNorm.weight 从1.0缩放至0.5，
            使初始熵≈log(action_dim)*0.8，给训练充足的探索空间。
    """

    def __init__(self, obs_dim, action_dim, num_agents,
                 lr_actor=1e-3, lr_critic=1e-3, device='cpu'):
        self.obs_dim        = obs_dim
        self.action_dim     = action_dim
        self.num_agents     = num_agents
        self.device         = device
        self.global_obs_dim = obs_dim * num_agents

        self.actor  = ActorNetwork(obs_dim, action_dim).to(device)
        self.critic = CriticNetwork(self.global_obs_dim).to(device)

        # [NEW-A v13] 修复策略坍缩：重新初始化 action_head，使初始分布接近均匀
        self._reinit_actor_for_exploration()

        # eps=1e-5（比默认1e-8更大，在梯度极小区域仍能有效更新）
        self.actor_optimizer  = torch.optim.Adam(
            self.actor.parameters(),  lr=lr_actor,  eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=lr_critic, eps=1e-5)

        print(f"[MAPPOAgent v13] obs={obs_dim}  global_obs={self.global_obs_dim}  "
              f"act={action_dim}  agents={num_agents}")
        print(f"  Actor  params: {sum(p.numel() for p in self.actor.parameters()):,}"
              f"  lr={lr_actor}  eps=1e-5")
        print(f"  Critic params: {sum(p.numel() for p in self.critic.parameters()):,}"
              f"  lr={lr_critic}  eps=1e-5")
        print(f"  [NEW-A] Actor head re-init for exploration "
              f"(LayerNorm.weight→0.5, bias→log(1/{action_dim}))")

    def _reinit_actor_for_exploration(self):
        """
        [NEW-A v13] 修复初始策略坍缩。

        问题：原始 gain=0.01 正交初始化 + LayerNorm 组合：
          - gain=0.01 使 logits≈0，softmax→均匀分布，初始 H≈log(N)。✓ 看起来正常
          - 但第一次反向传播时，任何一个方向的梯度都会在 LayerNorm 的 scale=1.0 下被放大，
            使某个动作的 logit 急剧增大，softmax 尖锐化，H瞬间从3.9→0.15。✗

        修复方案 v15（加强版）：
          v13 方案（LayerNorm.weight=0.5 + bias=log(1/N)）在实际训练中无效，
          日志显示第1轮 H 仍为 0.15，说明第一次前向传播后策略就已经坍缩。

          根本问题：LayerNorm 之后是 ReLU，ReLU 会使激活稀疏，
          某些神经元的输出绝对值虽然被 LayerNorm 约束了，
          但 action_head 的输入已经是很不均匀的激活，
          即使 weight 很小，激活差异也会被 softmax 放大。

          v15 方案（更彻底）：
          1. action_head.weight = 全 0（logits 恒为 0，softmax = 均匀分布，H = log(N)）
             这是唯一能保证初始 H = max_entropy 的做法。
          2. action_head.bias = 全 0（配合 weight=0）
          3. 所有 LayerNorm.weight = 0.3（进一步压低放大效应）
          4. 依赖 critic_warmup_iters（在 MAPPOTrainer 中实现）：
             前 N 轮不更新 actor，只训练 critic，
             使 critic 先有合理的 baseline 再让 actor 开始学习。

        目标效果：初始 H = log(action_dim) ≈ 3.93，前10轮缓慢下降至 2.0+ 后再收敛。
        """
        import math
        # [v15] action_head weight 全 0 → logits 恒 0 → softmax 均匀 → H = log(N)
        nn.init.constant_(self.actor.action_head.weight, 0.0)
        nn.init.constant_(self.actor.action_head.bias,   0.0)

        # 降低所有 LayerNorm 的 weight（scale），减小放大效应
        for m in self.actor.modules():
            if isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 0.3)   # 从0.5进一步降至0.3
                nn.init.constant_(m.bias,   0.0)

    def select_actions(self, observations, deterministic=False, action_mask=None):
        """
        observations: [A, obs_dim]
        action_mask:  [A, action_dim] bool numpy array  (optional)
        """
        obs_t = torch.FloatTensor(observations).to(self.device)
        with torch.no_grad():
            acts, lps = [], []
            for i in range(self.num_agents):
                mask_i = (torch.BoolTensor(action_mask[i:i+1]).to(self.device)
                          if action_mask is not None else None)
                a, lp = self.actor.sample_action(obs_t[i:i+1], deterministic, mask_i)
                acts.append(a.item()); lps.append(lp.item())
        return np.array(acts), np.array(lps)

    def evaluate_actions(self, observations, actions, action_masks=None,
                         global_obs_batch=None):
        """
        observations:     [B, obs_dim]      — 每个 agent 各自的观测，B = T * A
        actions:          [B]
        action_masks:     [B, action_dim]   — 可选
        global_obs_batch: [T, A * obs_dim]  — 每个时间步的全局观测（由 buffer 直接提供）
                          必须显式传入，不再从随机打乱的 observations 重建，
                          否则打乱的时间步顺序导致 global_obs 错乱，v_loss 周期震荡。

        若 global_obs_batch 为 None（向后兼容），退回旧逻辑（仅在未打乱时正确）。
        """
        log_probs, entropy = self.actor.evaluate(observations, actions, action_masks)

        if global_obs_batch is not None:
            # 正确路径：T 个时间步的 global_obs，每步广播给 A 个 agent
            values_T = self.critic(global_obs_batch).squeeze(-1)   # [T]
            values   = values_T.repeat_interleave(self.num_agents)  # [T*A]
        else:
            # 向后兼容（obs 未打乱时才正确，勿在 mini-batch 训练中依赖）
            B = observations.shape[0]
            T = B // self.num_agents
            global_obs = observations.reshape(T, self.num_agents * self.obs_dim)
            values_T   = self.critic(global_obs).squeeze(-1)
            values     = values_T.repeat_interleave(self.num_agents)

        return values.unsqueeze(-1), log_probs, entropy

    def save(self, path: str):
        torch.save({
            'actor': self.actor.state_dict(), 'critic': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
        }, path)
        print(f"[*] Model saved → {path}")

    def load(self, path: str):
        try:
            try:
                import numpy as np
                import torch.serialization as _ts
                _safe = getattr(_ts, 'safe_globals', None)
                if _safe is not None:
                    with _safe([np.float64, np.float32, np.int64]):
                        ck = torch.load(path, map_location=self.device, weights_only=True)
                else:
                    ck = torch.load(path, map_location=self.device, weights_only=True)
            except Exception:
                ck = torch.load(path, map_location=self.device, weights_only=False)
            self.actor.load_state_dict(ck['actor'])
            self.critic.load_state_dict(ck['critic'])
            self.actor_optimizer.load_state_dict(ck['actor_optimizer'])
            self.critic_optimizer.load_state_dict(ck['critic_optimizer'])
            print(f"[*] Model loaded ← {path}")
        except RuntimeError as e:
            print(f"[!] Load failed (size mismatch, using random policy): {e}")
        except Exception as e:
            print(f"[!] Load failed: {e}")
