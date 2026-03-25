# -*- coding: utf-8 -*-
"""
WRSN 强化学习环境（无Director框架版本）
========================================

Paper objective (Section 2):
  min  θ·MR(T) − (1−θ)·UAV_utilization

修复记录
========
[Fix P0-3 🔴 严重] 步进顺序导致奖励因果双延迟
  旧顺序：base_station.step() → sensor.step() → uav.step()
  问题：base_station在sensor之前step，本帧sensor产生的missed events
        要等下一帧才计入奖励；UAV起飞效果也延迟一帧。
        双重时序延迟破坏GAE的因果关系建模。
  新顺序：sensor.step() → uav.step() → base_station.step()
        先产生物理事件，UAV响应，最后结算奖励，因果顺序正确。

[Fix P0-3 🔴 严重] _is_terminated过于激进导致episode极短
  旧条件：total_events > 50 AND miss_rate > 0.8
  问题：20节点×0.1POI率 → 约25步就满足total_events>50条件，
        训练早期UAV不充电 → miss_rate极高 → episode约25步就结束。
        Buffer充满大量极短episode，GAE bootstrap严重失真。
  新条件：
    (1) 超半数节点死亡（不变）
    (2) miss_rate > 0.8 需至少经过 min_steps_for_terminate 步（默认200步），
        且total_events > max(50, num_sensors * poi_rate * 100) 才允许terminate。

[Fix P1 🟠 重要] Action mask与冲突消解不一致导致actor梯度污染
  旧问题：两个IDLE UAV可对同一传感器得到mask=True，step时后序UAV动作被
          强制置0，但buffer中存的是MAPPO选出的原始动作，策略-执行不匹配。
  修复：冲突消解后将实际执行的actions通过info['executed_actions']返回，
        trainer使用executed_actions存入buffer（需配合mappo_trainer.py修复）。

[Fix P1 🟠 重要] uav_statuses加入info供trainer构建active_mask
  info中新增 'uav_statuses'（旧代码已有），供mappo_trainer.py的Fix 2使用。

Observation layout (per UAV, obs_dim = 6 + 4*(K-1) + 8*N):
  [0:6]           own: x, y, energy, IDLE, FLYING, CHARGING
  [6:6+4*(K-1)]   other UAVs: x, y, energy, is_busy
  per sensor (8): energy_ratio, alive, being_charged, requested,
                  route_available, dist_to_this_uav (norm), x_norm, y_norm

Action space: 0=wait, 1..N = fly to sensor i
"""

import math
import random
import numpy as np
from typing import List, Tuple, Dict, Optional, Any

from core.wrsn_configure import WRSNConfigure
from actors.sensor_node  import SensorNode
from actors.uav          import UAV
from actors.base_station import BaseStation


class WRSNEnv:
    """WRSN 强化学习环境（Gym-style 接口，无 Director 依赖）。"""

    @staticmethod
    def calc_obs_dim(num_agents: int, num_sensors: int) -> int:
        """obs_dim = 6 (own) + 4*(K-1) (other UAVs) + 8*N (sensors)"""
        return 6 + 4 * (num_agents - 1) + 8 * num_sensors

    def __init__(self, config: Optional[WRSNConfigure] = None, max_steps: int = 2000,
                 verbose: bool = False):
        self.config    = config or WRSNConfigure()
        self.max_steps = max_steps
        self.verbose   = verbose

        self.num_sensors = self.config.num_sensors
        self.num_agents  = self.config.num_uavs
        self.obs_dim     = WRSNEnv.calc_obs_dim(self.num_agents, self.num_sensors)
        self.action_dim  = self.num_sensors + 1

        # Fix P0-3: terminate提前保护的最小步数
        # 至少经过此步数后才允许miss_rate触发terminate
        poi_rate    = getattr(self.config, 'poi_arrival_rate', 0.1)
        # 需要累积足够多的POI事件（至少10倍节点数），才有统计意义
        self._min_steps_for_terminate = max(
            200,
            int(10 * self.num_sensors / max(poi_rate * self.num_sensors, 1e-6))
        )
        # terminate所需的最小total_events数（统计意义上的可靠阈值）
        self._min_events_for_terminate = max(
            200,
            int(self.num_sensors * poi_rate * 100)
        )

        # ── 构建组件 ─────────────────────────────────────────────────────
        self.sensors: List[SensorNode] = [
            SensorNode(self.config) for _ in range(self.num_sensors)
        ]
        for i, s in enumerate(self.sensors):
            s.node_id = i + 1

        self.uavs: List[UAV] = [
            UAV(self.config, uav_id=i + 1) for i in range(self.num_agents)
        ]
        for i, u in enumerate(self.uavs):
            u.instance_index = i
            u.sensors        = self.sensors
            u.all_uavs       = self.uavs

        self.base_station = BaseStation(self.config)
        self.base_station.sensors = self.sensors
        self.base_station.uavs    = self.uavs

        for u in self.uavs:
            u.base_station = self.base_station

        # 初始化传感器位置并构建网络拓扑
        self._place_sensors()
        self.base_station.build_network_topology()

        self._step_count = 0
        self._frame      = 0

    # ── 初始化工具 ────────────────────────────────────────────────────────
    def _place_sensors(self):
        for s in self.sensors:
            s.x = random.uniform(0, self.config.area_width)
            s.y = random.uniform(0, self.config.area_height)
            # 在感知范围内随机生成 POI（数量 0~3）
            num_poi = random.randint(0, 3)
            s.poi_positions = []
            for _ in range(num_poi):
                angle = random.uniform(0, 2 * math.pi)
                r = random.uniform(0, self.config.sensor_sensing_range)
                s.poi_positions.append((s.x + r * math.cos(angle),
                                        s.y + r * math.sin(angle)))
            s.num_poi = num_poi

    # ── Gym-style 接口 ────────────────────────────────────────────────────

    def reset(self) -> Tuple[np.ndarray, Dict]:
        """重置 episode：重新放置传感器，重置所有状态。"""
        self._step_count = 0
        self._frame      = 0

        # 重置基站统计
        self.base_station.reset_episode()

        if self.verbose:
            print(f"\n{'─' * 58}")
            print(f"  Episode 开始  (max_steps={self.max_steps})")
            print(f"{'─' * 58}")

        # 重置传感器
        threshold = self.config.get_sensor_charge_threshold()
        self._place_sensors()
        for s in self.sensors:
            s.energy             = min(random.uniform(500.0, 1000.0), s.max_energy)
            s.energy_ratio       = s.energy / s.max_energy  # [BUG-4修复] 同步energy_ratio，避免obs中出现旧episode残留值
            s.is_alive           = True
            s.is_being_charged   = False
            s.charge_requested   = s.energy / s.max_energy < threshold
            s.charging_uav_id    = None
            s.total_death_time   = 0.0
            s.current_status     = "ACTIVE"
            s.child_ids          = []
            s.parent_id          = None
            s.is_connected       = False
            s.hop_count_to_base  = int(1e9)
            s.route_available    = True
            s.reset_poi_stats()

        # 重置基站拓扑（位置重新随机后需重建）
        self.base_station.network_nodes.clear()
        self.base_station.node_hop_distance.clear()
        self.base_station.node_info_cache.clear()
        for s in self.sensors:
            self.base_station.node_hop_distance[s.node_id] = int(1e9)
            self.base_station.node_info_cache[s.node_id]   = {}
        self.base_station.build_network_topology()

        # 重置 UAV
        for u in self.uavs:
            u.x                     = self.config.base_station_x
            u.y                     = self.config.base_station_y
            u.energy                = self.config.uav_max_energy
            u.current_status        = "IDLE"
            u.target_node_id        = None
            u.charge_timer          = 0.0
            u.is_busy               = False
            u.total_charge_energy   = 0.0
            u.total_flight_energy = 0.0   
            u.total_energy_used     = 0.0
            u.total_nodes_charged   = 0
            u.total_charge_time     = 0.0
            u.current_charge_elapsed = 0.0
            u._pending_action       = None
            u.energy_ratio          = 1.0

        obs  = self._build_observations()
        mask = self._build_action_masks()
        # reset时所有UAV均为IDLE
        uav_statuses = {u.uav_id: u.current_status for u in self.uavs}
        return obs, {'action_mask': mask, 'uav_statuses': uav_statuses}

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, Dict]:
        """
        推进一步仿真。

        修复后步进顺序（Fix P0-3）：
          1. 注入MAPPO动作 + 冲突消解
          2. SensorNode.step()：能耗 + POI事件（先产生物理事件）
          3. UAV.step()：     飞行 / 充电（对当前传感器状态响应）
          4. BaseStation.step()：路由更新 + 奖励结算（基于本帧完整物理状态）
          5. 读取奖励、终止条件、下一帧观测

        返回info中新增：
          executed_actions: [A] int，冲突消解后实际执行的动作（Fix P1）
          uav_statuses:     {uav_id: status}（供trainer构建active_mask）
        """
        assert len(actions) == self.num_agents
        self._step_count += 1
        self._frame      += 1

        # 1. 注入 MAPPO 动作
        for idx, uav in enumerate(self.uavs):
            uav._pending_action = int(actions[idx])

        # 冲突消解：按UAV序号优先级去重，后序UAV若与前序选同一节点则降级为等待
        # UAV 认领节点后立即从基站请求池移除，后续 mask 中该节点不再可选
        # Fix P1: 记录消解后的实际执行动作（返回给trainer存入buffer）
        claimed: set = set()
        executed_actions = actions.copy()
        for i, uav in enumerate(self.uavs):
            act = uav._pending_action
            if act is not None and act > 0:
                node_id = self.sensors[act - 1].node_id
                if node_id in claimed:
                    uav._pending_action  = 0
                    executed_actions[i]  = 0     # 记录实际执行为等待
                else:
                    claimed.add(node_id)
                    # 认领成功：立即从请求池移除，其他 UAV 本轮及后续步中不再看到该节点
                    self.base_station.claim_request(node_id, uav.uav_id)

        # ── 记录步前快照（verbose日志用）────────────────────────────────
        if self.verbose:
            _prev_charged = {u.uav_id: u.total_nodes_charged for u in self.uavs}
            _prev_target  = {u.uav_id: u.target_node_id      for u in self.uavs}
            _prev_status  = {u.uav_id: u.current_status      for u in self.uavs}
            _prev_e       = {s.node_id: s.energy              for s in self.sensors}

        # 2. 传感器步（Fix P0-3：先产生物理事件）
        for s in self.sensors:
            s.step()

        # 3. UAV步（Fix P0-3：对本帧传感器状态响应）
        for u in self.uavs:
            u.step()

        # 4. 基站步（Fix P0-3：基于本帧完整物理状态结算奖励，因果正确）
        self.base_station.step(self._frame)

        # 5. 清除 pending action
        for u in self.uavs:
            u._pending_action = None

        # ── 充电动作日志输出 ─────────────────────────────────────────────
        if self.verbose:
            for u in self.uavs:
                if (u.current_status == 'FLYING'
                        and u.target_node_id is not None
                        and _prev_status[u.uav_id] == 'IDLE'):
                    s = next((s for s in self.sensors if s.node_id == u.target_node_id), None)
                    e_pct = s.energy / s.max_energy * 100 if s else 0
                    print(f"[时刻 {self._step_count:>5}]  UAV-{u.uav_id} 起飞 → 节点 {u.target_node_id:>2}"
                          f"  (节点电量 {e_pct:.1f}%)")
                if u.total_nodes_charged > _prev_charged[u.uav_id]:
                    tid = _prev_target[u.uav_id]
                    if tid is not None:
                        s = next((s for s in self.sensors if s.node_id == tid), None)
                        charged = s.energy - _prev_e.get(tid, 0) if s else 0
                        e_pct   = s.energy / s.max_energy * 100 if s else 0
                        print(f"[时刻 {self._step_count:>5}]  UAV-{u.uav_id} 完成充电 节点 {tid:>2}"
                              f"  充电量 {charged:+.1f} J"
                              f"  节点电量 {s.energy:.1f} J ({e_pct:.1f}%)")

        # 6. 奖励（已由 BaseStation.step() 写入 current_reward）
        rewards = np.full(self.num_agents,
                          float(self.base_station.current_reward),
                          dtype=np.float32)

        # 7. 终止判断（Fix P0-3：防止过早terminate）
        terminated = self._is_terminated()
        truncated  = (self._step_count >= self.max_steps)
        done_flag  = terminated or truncated
        dones      = np.full(self.num_agents, done_flag, dtype=np.float32)

        # 8. 下一帧观测 + 动作掩码
        next_obs = self._build_observations()
        mask     = self._build_action_masks()
        info     = self._collect_info()
        info['action_mask']       = mask
        info['executed_actions']  = executed_actions   # Fix P1
        # uav_statuses已在_collect_info中

        return next_obs, rewards, dones, truncated, info

    # ── 动作掩码 ──────────────────────────────────────────────────────────

    def get_action_mask(self) -> np.ndarray:
        return self._build_action_masks()

    def _build_action_masks(self) -> np.ndarray:
        """
        [num_agents, action_dim] bool，True = 合法动作。
        action 0（等待）始终合法。
        action s+1 合法条件：
          - 节点在基站的 charge_request_pool 中（已发出充电请求且未被认领）
          - 节点未正在被充电（is_being_charged=False）
          - 节点未被飞行中/充电中的 UAV 占用
          - 本 UAV 处于 IDLE 且能量足够完成飞行+充电

        以请求池为唯一授权来源，UAV 认领后节点即从池中移除（见 step() 冲突消解），
        后续 mask 构建时该节点自动消失，从根源杜绝多 UAV 争抢同一节点。
        """
        pool = self.base_station.charge_request_pool   # 当前有效请求池

        mask       = np.zeros((self.num_agents, self.action_dim), dtype=bool)
        mask[:, 0] = True   # action 0（等待）始终合法

        # 已被飞行中/充电中 UAV 占用的节点（已认领，不再出现在池中，此处双重保险）
        targeted: set = set()
        for uav in self.uavs:
            if uav.current_status in ("FLYING", "CHARGING") and uav.target_node_id:
                targeted.add(uav.target_node_id)

        for ui, uav in enumerate(self.uavs):
            if uav.current_status != "IDLE":
                continue
            for si, sensor in enumerate(self.sensors):
                # 核心条件：节点必须在请求池中
                if sensor.node_id not in pool:
                    continue
                if sensor.is_being_charged or sensor.node_id in targeted:
                    continue
                dist     = self._dist(uav.x, uav.y, sensor.x, sensor.y)
                flight_e = dist * self.config.uav_energy_per_meter
                charge_e = self.config.get_charge_time() * self.config.uav_charging_power
                if uav.energy >= flight_e + charge_e:
                    mask[ui, si + 1] = True

        return mask

    # ── 观测构建 ──────────────────────────────────────────────────────────

    def _build_observations(self) -> np.ndarray:
        W = self.config.area_width
        H = self.config.area_height
        D = math.sqrt(W * W + H * H)

        obs_list = []
        for uav in self.uavs:
            obs = [
                uav.x / W,
                uav.y / H,
                uav.energy / uav.max_energy,
                1.0 if uav.current_status == 'IDLE'     else 0.0,
                1.0 if uav.current_status == 'FLYING'   else 0.0,
                1.0 if uav.current_status == 'CHARGING' else 0.0,
            ]
            for other in self.uavs:
                if other is uav:
                    continue
                obs.extend([
                    other.x / W,
                    other.y / H,
                    other.energy / other.max_energy,
                    1.0 if other.current_status != 'IDLE' else 0.0,
                ])
            for sensor in self.sensors:
                dist_norm = self._dist(uav.x, uav.y, sensor.x, sensor.y) / D
                obs.extend([
                    sensor.energy / sensor.max_energy,
                    1.0 if getattr(sensor, 'is_alive',         True)  else 0.0,
                    1.0 if getattr(sensor, 'is_being_charged', False) else 0.0,
                    1.0 if getattr(sensor, 'charge_requested', False) else 0.0,
                    1.0 if getattr(sensor, 'route_available',  True)  else 0.0,
                    dist_norm,
                    sensor.x / W,
                    sensor.y / H,
                ])
            obs_list.append(obs)

        return np.array(obs_list, dtype=np.float32)

    # ── 终止判断 ──────────────────────────────────────────────────────────

    def _is_terminated(self) -> bool:
        """
        Fix P0-3: 加入最小步数保护，防止训练早期episode极短。

        终止条件：
          (1) 超过半数节点死亡（严重网络崩溃，立即终止）
          (2) miss_rate > 0.8 AND 已运行足够步数 AND 已积累足够POI事件
              -- 同时满足三个条件才终止，避免统计误判
        """
        # 条件1：超半数节点死亡
        dead_count = sum(1 for s in self.sensors if not s.is_alive)
        if dead_count > self.num_sensors // 2:
            return True

        # 条件2：高漏检率（加入步数和事件数双重保护）
        if self._step_count < self._min_steps_for_terminate:
            return False   # 训练早期，无论miss_rate多高都不提前终止

        total_events = sum(getattr(s, 'total_poi_events', 0) for s in self.sensors)
        if total_events < self._min_events_for_terminate:
            return False   # 事件数不足，无统计意义

        total_missed = (
            sum(getattr(s, 'missed_dead',  0) for s in self.sensors) +
            sum(getattr(s, 'missed_route', 0) for s in self.sensors)
        )
        if total_missed / total_events > 0.8:
            return True

        return False

    # ── Info 收集 ─────────────────────────────────────────────────────────

    def _collect_info(self) -> Dict:
        dead_nodes     = [s.node_id for s in self.sensors if not s.is_alive]
        requesting     = [s.node_id for s in self.sensors if s.charge_requested]
        no_route       = [s.node_id for s in self.sensors
                          if s.is_alive and not getattr(s, 'route_available', True)]
        total_events   = sum(getattr(s, 'total_poi_events', 0) for s in self.sensors)
        total_miss_d   = sum(getattr(s, 'missed_dead',      0) for s in self.sensors)
        total_miss_r   = sum(getattr(s, 'missed_route',     0) for s in self.sensors)
        miss_rate      = (total_miss_d + total_miss_r) / max(1, total_events)
        charge_total   = sum(getattr(u, 'total_charge_energy', 0.0) for u in self.uavs)
        used_total     = sum(getattr(u, 'total_energy_used',   0.0) for u in self.uavs)
        uav_util       = charge_total / max(0.1, used_total)
        return {
            'step':             self._step_count,
            'dead_nodes':       dead_nodes,
            'dead_count':       len(dead_nodes),
            'no_route_nodes':   no_route,
            'requesting_nodes': requesting,
            'uav_statuses':     {u.uav_id: u.current_status for u in self.uavs},
            'total_poi_events': total_events,
            'missed_dead':      total_miss_d,
            'missed_route':     total_miss_r,
            'miss_rate':        round(miss_rate,      4),
            'uav_utilization':  round(min(uav_util, 1.0), 4),
        }

    # ── 工具 ──────────────────────────────────────────────────────────────

    @staticmethod
    def _dist(x1, y1, x2, y2) -> float:
        return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
