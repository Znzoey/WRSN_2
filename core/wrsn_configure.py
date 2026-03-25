# -*- coding: utf-8 -*-
"""
WRSN 仿真配置类 — v2（新增 reward_scale）

修复记录
========
[Root Cause 2] 新增 reward_scale 参数
  旧版奖励量级约 1e-3（step_r ≈ -0.001），太小导致：
    1. GAE advantages接近0，actor梯度信号微弱
    2. ValueNorm初期方差估计不准（样本太少时var≈0，归一化失效）
    3. v_loss第1轮=76（returns量级≈-1，但ValueNorm归一化后误差极大）
  
  reward_scale=1.0时（配合固定分母delta_mr）：
    step_r范围约 [-0.7, +0.3]（正常无漏检约0，偶发漏检约-0.05）
    这是合理的RL奖励量级，ValueNorm可以正常工作。
  
  如需更强信号可设 reward_scale=2.0~5.0。

[继承 v1] theta, idle_penalty_coef, 去除Director依赖
"""


class WRSNConfigure:
    """WRSN 仿真配置（无Director依赖，纯Python类）。"""

    def __init__(self):
        # ==================== 网络规模 ====================
        self.num_sensors = 50
        self.num_uavs    = 2
        self.area_width  = 300.0
        self.area_height = 300.0

        # ==================== 基站位置 ====================
        self.base_station_x = 150.0
        self.base_station_y = 150.0

        # ==================== 传感器节点参数 ====================
        self.sensor_max_energy         = 1080.0
        self.sensor_sensing_range      = 20.0
        self.sensor_comm_range         = 200.0
        self.sensor_sensing_power      = 1.0
        self.sensor_transmission_power = 2.0
        self.sensor_reception_power    = 1.0
        self.sensor_charge_threshold   = 0.7

        # POI 事件参数
        self.poi_arrival_rate = 0.1   # 每帧每节点产生事件的概率

        # ==================== UAV参数 ====================
        self.uav_max_energy          = 100000.0
        self.uav_flight_speed        = 10.0
        self.uav_charging_power      = 50.0
        self.uav_charging_efficiency = 0.9
        self.uav_energy_per_meter    = 2.0
        self.uav_hover_power         = 100.0
        self.uav_swap_threshold      = 0.2

        # ==================== 奖励函数参数 ====================
        # 论文目标函数权重θ
        self.theta = 0.7

        # idle惩罚系数（有充电请求未响应且UAV空闲时）
        self.idle_penalty_coef = 0.5   # 放大到与r_miss量级相当，有效惩罚不充电

        # Root Cause 2修复：奖励幅度缩放
        self.reward_scale = 1.0

        # 充电完成即时奖励：直接激励正确充电行为
        # 每完成1次充电给+bonus，量级应与若干步漏检惩罚相当
        # 建议 = theta × (1/num_sensors) / poi_rate = 0.7 × 0.05 / 0.1 = 0.35
        self.charge_bonus_coef = 0.35

    # ── Getter方法 ────────────────────────────────────────────────────

    def get_sensor_charge_threshold(self) -> float:
        return self.sensor_charge_threshold

    def get_uav_swap_threshold(self) -> float:
        return self.uav_swap_threshold

    def get_charge_time(self) -> float:
        """充电时间（步数）= 充满能量所需时间"""
        charge_energy = self.sensor_max_energy * (1.0 - self.sensor_charge_threshold)
        charge_power  = self.uav_charging_power * self.uav_charging_efficiency
        return charge_energy / charge_power

    def get_num_sensors(self) -> int:
        return self.num_sensors

    def get_num_uavs(self) -> int:
        return self.num_uavs

    def summary(self) -> str:
        ct  = self.get_charge_time()
        poi_norm = self.num_sensors * self.poi_arrival_rate
        return '\n'.join([
            f"{'='*52}",
            f"  WRSNConfigure v2",
            f"{'='*52}",
            f"  网络:       {self.num_sensors}节点  {self.num_uavs}UAV  {self.area_width}×{self.area_height}m",
            f"  能耗:       sensing={self.sensor_sensing_power}W  tx={self.sensor_transmission_power}W  rx={self.sensor_reception_power}W",
            f"  充电:       {self.uav_charging_power}W×{self.uav_charging_efficiency}  → {ct:.1f}步/次",
            f"  飞行:       速度={self.uav_flight_speed}m/步  能耗={self.uav_energy_per_meter}J/m",
            f"  POI率:      {self.poi_arrival_rate}/步/节点  期望总事件={poi_norm:.1f}/步",
            f"  充电阈值:   {self.sensor_charge_threshold*100:.0f}%",
            f"  θ:          {self.theta}  (MR权重={self.theta}, util权重={1-self.theta:.1f})",
            f"  reward_scale: {self.reward_scale}  → step_r量级≈[{-0.7*self.reward_scale:.2f}, +{0.3*self.reward_scale:.2f}]",
            f"  idle惩罚:   {self.idle_penalty_coef}  (量级≈r_miss的{self.idle_penalty_coef/0.35:.0%})",
            f"  充电奖励:   +{self.charge_bonus_coef}/次充电完成",
            f"  奖励归一化分母: {poi_norm:.1f} (固定，不随时间衰减)",
            f"{'='*52}",
        ])
