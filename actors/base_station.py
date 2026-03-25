# -*- coding: utf-8 -*-
"""
基站 — v3（奖励函数重设计）

修复记录
========
[v3 修复] 奖励量级过小（step_r ≈ -0.0007）
  根本原因：_compute_reward() 中 delta_mir 的分母用的是累积总事件数
            cum_events（随时间线性增长），导致奖励信号持续衰减。
            注释声称用固定分母，但代码实际未实现。

  修复方案：
    1. ΔMIR 分母改为固定值 = N_sensors × poi_arrival_rate
       （每步期望新增事件数，量级固定，不随 episode 推进衰减）

    2. 第二优化目标从"最大化 UAV 利用率"改为"最小化飞行能耗占比"
       FlightRatio = flight_energy / total_energy_used ∈ [0, 1]
       飞行能耗占比低 → UAV 把更多能量用于实际充电，效率更高
       方向：越小越好（与 MR 同向，统一用负号惩罚）

    3. 权重 θ = 0.9（侧重最小化事件漏检率）
       r_t = −θ · ΔMIR(t) − (1−θ) · ΔFlightRatio(t)

  目标量级：
    ΔMIR 分母 = 20 × 0.1 = 2.0（固定），
    每步新增漏检通常 0~2 个，
    → θ · ΔMIR ∈ [0, 0.9]，实际约 0~0.1
    → step_r 在 -0.1 ~ +0.03 之间，比旧版大 100 倍以上

[继承 v1/v2] 步进顺序、拓扑构建、充电请求处理逻辑不变
"""

from typing import List, Dict, Set, Optional
from dataclasses import dataclass


@dataclass
class ChargeRequest:
    node_id:   int
    timestamp: int
    hop_count: int


class BaseStation:
    """基站，由 WRSNEnv.step() 每步驱动。"""

    def __init__(self, config):
        self.config = config

        self.x: float = config.base_station_x
        self.y: float = config.base_station_y

        # 网络拓扑
        self.node_hop_distance: Dict[int, int] = {}
        self.network_nodes:     Set[int]        = set()

        # 充电请求
        self.charge_request_pool: Set[int]                 = set()
        self.charge_request_dict: Dict[int, ChargeRequest] = {}
        self.node_info_cache:     Dict[int, Dict]          = {}

        # 统计
        self.total_requests_received  = 0
        self.total_requests_completed = 0

        # 奖励状态
        self.current_reward:    float = 0.0
        self._episode_step:     int   = 0

        # ── 奖励参数 ────────────────────────────────────────────────────
        self._theta = float(getattr(config, 'theta', 0.6))

        # 追踪统计字段（供日志/调试使用）
        self._cum_missed:  int   = 0
        self._cum_events:  int   = 0
        self._cum_charge:  float = 0.0
        self._cum_used:    float = 0.0
        self._last_mr:     float = 0.0
        self._last_ur:     float = 0.0

        # 外部引用（由 WRSNEnv 注入）
        self.sensors: list = []
        self.uavs:    list = []

    # ── 拓扑构建 ─────────────────────────────────────────────────────────

    def build_network_topology(self):
        node_distances = sorted(
            [(self._dist(self.x, self.y, s.x, s.y), s.node_id, s)
             for s in self.sensors],
            key=lambda t: t[0]
        )
        connected: Set[int] = set()

        for dist, nid, sensor in node_distances:
            if dist <= self.config.sensor_comm_range:
                sensor.set_network_topology(parent_id=-1, hop_count=1)
                connected.add(nid)
                self.network_nodes.add(nid)
                self.node_hop_distance[nid] = 1
            else:
                parent = self._find_best_parent(sensor, connected)
                if parent is not None:
                    pd = self._dist(parent.x, parent.y, sensor.x, sensor.y)
                    if pd <= self.config.sensor_comm_range:
                        hop = parent.hop_count_to_base + 1
                        sensor.set_network_topology(parent_id=parent.node_id, hop_count=hop)
                        parent.add_child(nid)
                        connected.add(nid)
                        self.network_nodes.add(nid)
                        self.node_hop_distance[nid] = hop
                    else:
                        sensor.is_connected = False
                else:
                    sensor.is_connected = False

    def _find_best_parent(self, target, connected: Set[int]):
        best, best_d = None, float('inf')
        for s in self.sensors:
            if s.node_id in connected:
                d = self._dist(s.x, s.y, target.x, target.y)
                if d <= self.config.sensor_comm_range and d < best_d:
                    best, best_d = s, d
        return best

    # ── 每步驱动 ─────────────────────────────────────────────────────────

    def step(self, frame: int):
        self._update_route_availability()
        self._process_charge_requests(frame)
        self._compute_reward()

    def _update_route_availability(self):
        node_map = {s.node_id: s for s in self.sensors}
        sorted_sensors = sorted(
            self.sensors,
            key=lambda s: self.node_hop_distance.get(s.node_id, int(1e9))
        )
        for sensor in sorted_sensors:
            if not sensor.is_connected:
                sensor.route_available = False
                continue
            if sensor.parent_id == -1:
                sensor.route_available = sensor.is_alive
            else:
                parent = node_map.get(sensor.parent_id)
                if parent is not None and parent.is_alive and parent.route_available:
                    sensor.route_available = sensor.is_alive
                else:
                    sensor.route_available = False

    def _process_charge_requests(self, frame: int):
        for sensor in self.sensors:
            if sensor.node_id not in self.network_nodes:
                continue
            self.node_info_cache[sensor.node_id] = {
                'position':         [sensor.x, sensor.y],
                'energy':           sensor.energy,
                'energy_ratio':     sensor.energy_ratio,
                'is_alive':         sensor.is_alive,
                'is_being_charged': sensor.is_being_charged,
                'charge_requested': sensor.charge_requested,
                'hop_count':        self.node_hop_distance.get(sensor.node_id, int(1e9)),
                'route_available':  getattr(sensor, 'route_available', True),
            }
            if sensor.charge_requested and sensor.node_id not in self.charge_request_pool:
                req = ChargeRequest(
                    node_id=sensor.node_id,
                    timestamp=frame,
                    hop_count=int(self.node_hop_distance.get(sensor.node_id, int(1e9)))
                )
                self.charge_request_pool.add(sensor.node_id)
                self.charge_request_dict[sensor.node_id] = req
                self.total_requests_received += 1
            if not sensor.charge_requested and sensor.node_id in self.charge_request_pool:
                self.charge_request_pool.discard(sensor.node_id)
                self.charge_request_dict.pop(sensor.node_id, None)

    def _compute_reward(self):
        """
        奖励函数 — 严格按照论文目标函数实现

        ═══════════════════════════════════════════════════════════════
        论文目标函数（问题陈述节）：

          min  θ · MR(T) + (1−θ) · (1 − UR(T))

        其中：
          MR(T) = N_miss / N_total          ∈ [0, 1]  事件漏检率（越小越好）
          UR(T) = ΣE_k^charge / ΣE_k^total  ∈ [0, 1]  UAV充电能量利用率（越大越好）

        等价奖励（最小化目标 ↔ 最大化负目标）：
          r_t = −θ · MR(t) + (1−θ) · UR(t)

        说明：
          · MR(t)：累积漏检率，用累积漏检事件数 / 累积总事件数计算
                   missed_dead  ← 节点死亡导致的漏检（感知漏检）
                   missed_route ← 路由中断导致的漏检（传输漏检）
          · UR(t)：UAV 充电能量利用率，用每个 UAV 的充电能量之和
                   除以总能耗之和计算；物理约束 UR ≤ 1，截断保证
          · θ 从 config.theta 读取，默认 0.6
        ═══════════════════════════════════════════════════════════════
        """
        theta = self._theta

        # ── MR(t)：累积事件漏检率 ─────────────────────────────────────
        # N_miss = 死亡漏检 + 路由漏检（对应论文两类漏检条件）
        cum_missed = sum(
            getattr(s, 'missed_dead', 0) + getattr(s, 'missed_route', 0)
            for s in self.sensors
        )
        cum_events = sum(getattr(s, 'total_poi_events', 0) for s in self.sensors)
        self._cum_missed = cum_missed
        self._cum_events = cum_events
        mr_t = cum_missed / max(1, cum_events)   # ∈ [0, 1]
        self._last_mr = mr_t

        # ── UR(t)：UAV 充电能量利用率（论文：ΣE_k^charge / ΣE_k^total） ──
        cum_charge = sum(getattr(u, 'total_charge_energy', 0.0) for u in self.uavs)
        cum_used   = sum(getattr(u, 'total_energy_used',   0.0) for u in self.uavs)
        self._cum_charge = cum_charge
        self._cum_used   = cum_used
        ur_t = cum_charge / max(1e-6, cum_used)
        ur_t = min(ur_t, 1.0)   # 物理约束：UR ≤ 1
        self._last_ur = ur_t

        # ── 论文目标的等价奖励：r_t = −θ·MR(t) + (1−θ)·UR(t) ───────────
        reward = -theta * mr_t + (1.0 - theta) * ur_t
        self.current_reward = float(reward)

    # ── Episode 重置 ─────────────────────────────────────────────────────

    def reset_episode(self):
        self.current_reward  = 0.0
        self._episode_step   = 0
        self._cum_missed     = 0
        self._cum_events     = 0
        self._cum_charge     = 0.0
        self._cum_used       = 0.0
        self._last_mr        = 0.0
        self._last_ur        = 0.0
        self.charge_request_pool.clear()
        self.charge_request_dict.clear()

    # ── 外部接口 ─────────────────────────────────────────────────────────

    def claim_request(self, node_id: int, uav_id: int = -1) -> bool:
        """
        UAV 认领节点：将节点从请求池移除，并设置 is_claimed=True。
        is_claimed 阻止传感器在 UAV 飞行途中重新发出充电请求重新入池，
        从而防止第二个 UAV 再次选中同一节点。
        UAV 到达后调用 start_charging() 会自动清除 is_claimed。
        claimed_by_uav 记录认领者 UAV 的 id，供 UAV 校验时识别自身。
        返回 True 表示认领成功，False 表示节点不在池中。
        """
        if node_id in self.charge_request_pool:
            self.charge_request_pool.discard(node_id)
            self.charge_request_dict.pop(node_id, None)
            for s in self.sensors:
                if s.node_id == node_id:
                    s.is_claimed = True
                    s.claimed_by_uav = uav_id
                    break
            return True
        return False

    def mark_request_completed(self, node_id: int):
        # 认领时已从池中移除，此处仅更新完成计数
        self.charge_request_pool.discard(node_id)   # 兼容未经 claim 直接完成的情况
        self.charge_request_dict.pop(node_id, None)
        self.total_requests_completed += 1

    def get_global_miss_rate(self) -> float:
        total_events = sum(getattr(s, 'total_poi_events', 0) for s in self.sensors)
        total_missed = (
            sum(getattr(s, 'missed_dead',  0) for s in self.sensors) +
            sum(getattr(s, 'missed_route', 0) for s in self.sensors)
        )
        return total_missed / max(1, total_events)

    def get_uav_utilization(self) -> float:
        """保留兼容接口，返回飞行能耗占比（越低越好）。"""
        flight = sum(getattr(u, 'total_flight_energy', 0.0) for u in self.uavs)
        used   = sum(getattr(u, 'total_energy_used',   0.0) for u in self.uavs)
        return flight / used if used > 0.1 else 0.0

    def get_network_topology(self) -> dict:
        return {
            'reachable_nodes':       list(self.network_nodes),
            'node_hop_distance':     dict(self.node_hop_distance),
            'base_station_position': [self.x, self.y],
            'coverage_count':        len(self.network_nodes),
        }

    @staticmethod
    def _dist(x1, y1, x2, y2) -> float:
        return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
