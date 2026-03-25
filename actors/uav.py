# -*- coding: utf-8 -*-
"""
UAV（无Director框架版本）

运行模式：
  - 训练模式：WRSNEnv.step() 在每帧调用前注入 _pending_action，
    UAV.step() 直接读取执行，动作由 MAPPO 外部决定。
  - 纯仿真模式：_pending_action 为 None，UAV 自主调用 MAPPO 网络决策。

状态机：IDLE → FLYING → CHARGING → IDLE
"""

import math
import numpy as np
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from actors.sensor_node import SensorNode


class UAV:
    """无Director框架的UAV，每步由 step() 驱动。"""

    def __init__(self, config, uav_id: int = -1):
        self.config   = config
        self.uav_id   = uav_id
        self.instance_index: int = -1

        # 位置
        self.x: float = config.base_station_x
        self.y: float = config.base_station_y

        # 能量
        self.energy:     float = config.uav_max_energy
        self.max_energy: float = config.uav_max_energy
        self.energy_ratio: float = 1.0

        # 飞行参数
        self.flight_speed:         float = config.uav_flight_speed
        self.energy_per_meter:     float = config.uav_energy_per_meter
        self.charging_power:       float = config.uav_charging_power
        self.charging_efficiency:  float = config.uav_charging_efficiency

        # 状态机
        self.current_status:  str           = "IDLE"    # IDLE / FLYING / CHARGING
        self.is_busy:         bool          = False
        self.target_node_id:  Optional[int] = None
        self.charge_timer:    float         = 0.0

        # 统计
        self.total_distance:      float = 0.0
        self.total_nodes_charged: int   = 0
        self.total_charge_time:   float = 0.0
        self.total_charge_energy: float = 0.0   # 向节点充入的总能量(J)
        self.total_flight_energy: float = 0.0   # 飞行消耗的能量（不含充电悬停）
        self.total_energy_used:   float = 0.0   # UAV 自身消耗的总能量(J)
        self.current_charge_elapsed: float = 0.0

        # 日志字段
        self.last_action:          int          = 0
        self.last_target_node_id:  Optional[int] = None

        # 外部引用（由 WRSNEnv 注入）
        self.sensors:      List   = []
        self.all_uavs:     List   = []
        self.base_station          = None

        # MAPPO 接口
        self._pending_action:   Optional[int] = None
        self._mappo_agent                     = None

    # ── 主驱动（每步由 WRSNEnv 调用）────────────────────────────────────

    def step(self):
        """推进一步：根据当前状态执行动作。"""
        if self.current_status == "IDLE":
            self._step_idle()
        elif self.current_status == "FLYING":
            self._step_flying()
        elif self.current_status == "CHARGING":
            self._step_charging()

    # ── IDLE 步 ──────────────────────────────────────────────────────────

    def _step_idle(self):
        """IDLE：读取 _pending_action 或自主决策，选择充电目标。"""
        if self._pending_action is not None:
            action_val = self._pending_action
        elif self._mappo_agent is not None:
            obs = self._build_observations()
            acts, _ = self._mappo_agent.select_actions(obs, deterministic=True)
            action_val = int(acts[self.instance_index])
        else:
            return   # 无策略，本步空闲

        self.last_action         = action_val
        self.last_target_node_id = None

        # action 0 = 等待
        if action_val == 0 or action_val > len(self.sensors):
            return

        target = self.sensors[action_val - 1]
        self.last_target_node_id = target.node_id

        # 有效性校验：
        # 1. 节点必须已发出充电请求（charge_requested=True）
        # 2. 节点必须在基站网络拓扑中（过滤未入网节点）
        # 3. 节点未在被充电中
        # 4. 如果节点已被认领（is_claimed），只允许认领者（本UAV）通过
        #    claim_request() 在同帧早于 uav.step() 执行，会设置 is_claimed=True
        #    并从请求池移除。通过 claimed_by_uav 识别认领者自身并放行。
        if not target.charge_requested:
            return
        if self.base_station is not None:
            if target.node_id not in self.base_station.network_nodes:
                return
        if target.is_being_charged:
            return
        if target.is_claimed and getattr(target, 'claimed_by_uav', -1) != self.uav_id:
            return

        dist        = self._dist(self.x, self.y, target.x, target.y)
        flight_e    = dist * self.energy_per_meter
        charge_e    = self.config.get_charge_time() * self.charging_power
        if self.energy < flight_e + charge_e:
            return

        self._start_flying_to(target)

    # ── FLYING 步 ────────────────────────────────────────────────────────

    def _step_flying(self):
        """FLYING：向目标节点前进一步。"""
        target = self._find_sensor(self.target_node_id)
        if target is None:
            self._reset_to_idle()
            return

        dist        = self._dist(self.x, self.y, target.x, target.y)
        step_dist   = min(dist, self.flight_speed)
        energy_cost = step_dist * self.energy_per_meter

        self.energy           -= energy_cost
        self.total_distance   += step_dist
        self.total_energy_used += energy_cost
        self.total_flight_energy += energy_cost
        self.energy_ratio      = self.energy / self.max_energy

        if step_dist >= dist:
            self.x = target.x
            self.y = target.y
            self._arrive_at(target)
        else:
            dx = (target.x - self.x) / dist
            dy = (target.y - self.y) / dist
            self.x += dx * step_dist
            self.y += dy * step_dist
        
    # ── CHARGING 步 ──────────────────────────────────────────────────────

    def _step_charging(self):
        """CHARGING：对节点充电，倒计时完毕后完成。"""
        self.charge_timer         -= 1.0
        self.current_charge_elapsed += 1.0

        energy_cost = self.charging_power
        self.energy           -= energy_cost
        self.total_energy_used += energy_cost
        self.energy_ratio      = self.energy / self.max_energy

        if self.charge_timer <= 0:
            self._finish_charging()

    # ── 状态转移辅助 ─────────────────────────────────────────────────────

    def _start_flying_to(self, target):
        self.target_node_id  = target.node_id
        self.is_busy         = True
        self.current_status  = "FLYING"

    def _arrive_at(self, target):
        if target.start_charging(self.uav_id):
            self.charge_timer   = self.config.get_charge_time()
            self.current_status = "CHARGING"
        else:
            self._reset_to_idle()

    def _finish_charging(self):
        target = self._find_sensor(self.target_node_id)
        if target is not None:
            energy_charged          = target.max_energy - target.energy
            target.finish_charging(energy_charged)
            self.total_charge_energy  += energy_charged
            self.total_nodes_charged  += 1
            self.total_charge_time    += self.config.get_charge_time()
            if self.base_station is not None:
                self.base_station.mark_request_completed(self.target_node_id)

        self._reset_to_idle()

    def _reset_to_idle(self):
        self.current_status        = "IDLE"
        self.is_busy               = False
        self.target_node_id        = None
        self.charge_timer          = 0.0
        self.current_charge_elapsed = 0.0

    # ── MAPPO 观测构建（纯仿真模式用）──────────────────────────────────

    def _build_observations(self) -> np.ndarray:
        W = self.config.area_width
        H = self.config.area_height
        observations = []
        for uav in self.all_uavs:
            obs = [
                uav.x / W, uav.y / H, uav.energy / uav.max_energy,
                1.0 if uav.current_status == 'IDLE'     else 0.0,
                1.0 if uav.current_status == 'FLYING'   else 0.0,
                1.0 if uav.current_status == 'CHARGING' else 0.0,
            ]
            for other in self.all_uavs:
                if other is uav:
                    continue
                obs.extend([
                    other.x / W, other.y / H,
                    other.energy / other.max_energy,
                    1.0 if other.current_status != 'IDLE' else 0.0,
                ])
            for sensor in self.sensors:
                dist = self._dist(uav.x, uav.y, sensor.x, sensor.y)
                D    = math.sqrt(W * W + H * H)
                obs.extend([
                    sensor.energy / sensor.max_energy,
                    1.0 if sensor.is_alive         else 0.0,
                    1.0 if sensor.is_being_charged else 0.0,
                    1.0 if sensor.charge_requested else 0.0,
                    1.0 if getattr(sensor, 'route_available', True) else 0.0,
                    dist / D,
                    sensor.x / W,
                    sensor.y / H,
                ])
            observations.append(obs)
        return np.array(observations, dtype=np.float32)

    # ── 工具 ────────────────────────────────────────────────────────────

    def _find_sensor(self, node_id):
        for s in self.sensors:
            if s.node_id == node_id:
                return s
        return None

    @staticmethod
    def _dist(x1, y1, x2, y2) -> float:
        return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    def get_state_dict(self) -> dict:
        return {
            'uav_id':            self.uav_id,
            'position':          [self.x, self.y],
            'energy':            self.energy,
            'energy_ratio':      self.energy_ratio,
            'status':            self.current_status,
            'is_busy':           self.is_busy,
            'target_node_id':    self.target_node_id,
            'total_nodes_charged': self.total_nodes_charged,
            'last_action':       self.last_action,
            'last_target_node_id': self.last_target_node_id,
        }
