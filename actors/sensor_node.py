# -*- coding: utf-8 -*-
"""
传感器节点

物理逻辑：
  - 每步消耗能量（sensing + tx + rx）
  - 泊松到达的 POI 事件：存活+路由可达→上报，否则漏检
  - 能量耗尽→死亡；充电完成→复活

漏检率指标：
  miss_rate = (missed_dead + missed_route) / total_poi_events

"""

import random
import numpy as np
from typing import List, Optional


class SensorNode:
    """传感器节点，物理状态由 WRSNEnv 每步驱动。"""

    def __init__(self, config):
        self.config = config

        # 标识
        self.node_id: int = 0

        # 位置（由环境 reset 时随机初始化）
        self.x: float = 0.0
        self.y: float = 0.0

        # 能量
        self.energy: float      = config.sensor_max_energy
        self.max_energy: float  = config.sensor_max_energy

        # 功耗参数
        self.sensing_power      = config.sensor_sensing_power
        self.transmission_power = config.sensor_transmission_power
        self.reception_power    = config.sensor_reception_power

        # 状态标志
        self.is_alive: bool          = True
        self.is_being_charged: bool  = False
        self.charge_requested: bool  = False
        self.is_claimed: bool        = False   # UAV已认领但尚未到达，期间不重新入池
        self.claimed_by_uav: int     = -1      # 认领者UAV的id，供校验时识别
        self.charging_uav_id         = None
        self.current_status: str     = "ACTIVE"   # ACTIVE / CHARGING / DEAD

        # 网络拓扑
        self.parent_id: Optional[int]   = None
        self.child_ids: List[int]        = []
        self.is_connected: bool          = False
        self.hop_count_to_base: int      = int(1e9)
        self.route_available: bool       = True

        # 统计
        self.total_death_time: float     = 0.0
        self.total_energy_consumed: float = 0.0
        self.times_charged: int          = 0
        self.energy_ratio: float         = 1.0

        # POI 事件统计
        self.total_poi_events: int  = 0
        self.reported_events: int   = 0
        self.missed_dead: int       = 0
        self.missed_route: int      = 0

        # POI 到达率
        self._poi_rate: float = config.poi_arrival_rate

        # POI 位置数量（由 WRSNEnv._place_sensors() 注入；此处给默认值防止 AttributeError）
        self.num_poi: int = 0
        self.poi_positions: list = []

    # ── 每步驱动方法（由 WRSNEnv.step() 调用）────────────────────────────

    def step(self):
        """推进一步：消耗能量 + POI事件 + 充电请求检查。"""
        if self.current_status == "DEAD":
            self._step_dead()
        elif self.current_status == "CHARGING":
            pass   # 充电状态：等待 UAV 调用 finish_charging
        else:
            self._step_active()

    def _step_active(self):
        """存活帧：能耗 + POI + 充电请求。"""
        # 能量消耗
        if not self.is_being_charged:
            e = self.sensing_power
            if self.is_connected:
                e += self.transmission_power + self.reception_power * len(self.child_ids)
            self.energy -= e
            self.total_energy_consumed += e
            self.energy = max(0.0, self.energy)
            self.energy_ratio = self.energy / self.max_energy

            if self.energy <= 0:
                self.is_alive    = False
                self.current_status = "DEAD"

        # sensor_node.py _step_active() POI 事件部分替换为：
        for _ in range(self.num_poi):
            if random.random() < self._poi_rate:
                self.total_poi_events += 1
                if self.route_available:
                    self.reported_events += 1
                else:
                    self.missed_route += 1

        # 充电请求：已被认领的节点不重新发出请求，避免被第二个 UAV 再次选中
        threshold = self.config.get_sensor_charge_threshold()
        if not self.charge_requested and not self.is_being_charged and not self.is_claimed:
            if self.energy / self.max_energy < threshold:
                self.charge_requested = True

    def _step_dead(self):
        """
        死亡帧：累计死亡时间 + 死亡漏检。

        Fix P2: 维护energy_ratio（DEAD帧energy=0，ratio=0），
        确保obs中显示的energy_ratio与实际状态一致。
        """
        self.total_death_time += 1.0
        # Fix P2: 同步energy_ratio（死亡时energy已为0）
        self.energy_ratio = self.energy / self.max_energy

        if not self.charge_requested and not self.is_being_charged:
            self.charge_requested = True
        if random.random() < self._poi_rate:
            self.total_poi_events += 1
            self.missed_dead += 1

    # ── 充电接口（由 UAV 调用）──────────────────────────────────────────

    def start_charging(self, uav_id: int) -> bool:
        if self.is_being_charged:
            return False
        self.is_being_charged = True
        self.is_claimed       = False   # UAV已到达，认领状态解除
        self.claimed_by_uav   = -1
        self.charging_uav_id  = uav_id
        self.current_status   = "CHARGING"
        return True

    def finish_charging(self, energy_charged: float):
        self.energy         = min(self.max_energy, self.energy + energy_charged)
        self.energy_ratio   = self.energy / self.max_energy
        self.times_charged  += 1
        self.is_alive        = True
        self.is_being_charged = False
        self.charge_requested = False
        self.charging_uav_id  = None
        self.current_status   = "ACTIVE"

    # ── 网络拓扑设置 ────────────────────────────────────────────────────

    def set_network_topology(self, parent_id: int, hop_count: int):
        self.parent_id           = parent_id
        self.hop_count_to_base   = hop_count
        self.is_connected        = True
        self.route_available     = True

    def add_child(self, child_id: int):
        if child_id not in self.child_ids:
            self.child_ids.append(child_id)

    # ── 统计 / 辅助 ─────────────────────────────────────────────────────

    @property
    def miss_rate(self) -> float:
        if self.total_poi_events == 0:
            return 0.0
        return (self.missed_dead + self.missed_route) / self.total_poi_events

    def reset_poi_stats(self):
        self.total_poi_events = 0
        self.reported_events  = 0
        self.missed_dead      = 0
        self.missed_route     = 0
        self.route_available  = True
        self.is_claimed       = False
        self.claimed_by_uav   = -1

    def get_position(self):
        return np.array([self.x, self.y])

    def get_state_dict(self) -> dict:
        return {
            'node_id':          self.node_id,
            'position':         [self.x, self.y],
            'energy':           self.energy,
            'energy_ratio':     self.energy_ratio,
            'is_alive':         self.is_alive,
            'is_being_charged': self.is_being_charged,
            'charge_requested': self.charge_requested,
            'total_death_time': self.total_death_time,
            'parent_id':        self.parent_id,
            'child_count':      len(self.child_ids),
            'total_poi_events': self.total_poi_events,
            'reported_events':  self.reported_events,
            'missed_dead':      self.missed_dead,
            'missed_route':     self.missed_route,
            'miss_rate':        self.miss_rate,
            'route_available':  self.route_available,
        }
