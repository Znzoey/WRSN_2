# WRSN-MAPPO（无Director框架版本）

## 项目结构

```
WRSN_clean/
├── core/
│   └── wrsn_configure.py       # 仿真参数配置
├── actors/
│   ├── sensor_node.py          # 传感器节点（纯Python）
│   ├── uav.py                  # UAV 无人机（纯Python）
│   └── base_station.py         # 基站（纯Python）
├── agents/
│   ├── mappo_network.py        # MAPPO Actor-Critic 网络
│   └── mappo_trainer.py        # MAPPO 训练器（Rollout + PPO 更新）
├── visualization/
│   └── show_result.py          # 评估结果可视化
├── models/                     # 训练模型保存目录（自动创建）
├── wrsn_env.py                 # RL 环境（Gym-style，无Director）
└── train_mappo.py              # 训练入口
```

## 相比原版的主要改动

| 改动项 | 原版（Director） | 新版（无Director） |
|--------|-----------------|-------------------|
| 框架依赖 | `director.*` 全套注解框架 | **无任何外部框架依赖** |
| 仿真驱动 | `SimulationContext.step_once()` 通过反射调用 `@action` | `WRSNEnv.step()` 直接调用各对象的 `step()` 方法 |
| Actor 定义 | `@actor / @action / @init / @configure` 等装饰器 | 普通 Python 类，`__init__` + `step()` |
| 依赖注入 | `@actor_autowired` 自动注入 | 构造时或 `reset()` 时手动赋值 |
| 帧计数 | `system_frame` 类变量 | `WRSNEnv._frame` 计数器 |
| 启动方式 | `DirectorApplication.run(WRSNSimulationApplication)` | `python train_mappo.py` |

## 使用方法

### 安装依赖
```bash
pip install torch numpy
# 可选：matplotlib（用于可视化）
pip install matplotlib
```

### 训练
```bash
python train_mappo.py                      # 默认 200 次迭代
python train_mappo.py --iterations 500     # 指定迭代次数
python train_mappo.py --lr 1e-4 --batch-size 512
```

### 查看随机基线
```bash
python train_mappo.py --random-baseline
```

### 评估已训练模型
```bash
python train_mappo.py --eval-only
python train_mappo.py --eval-only --model-path models/mappo_wrsn_best.pt
```

### 可视化结果
```bash
python visualization/show_result.py
```

## 物理仿真说明

每步（step）执行顺序：
1. **BaseStation.step()**：更新路由可达性 → 维护充电请求池 → 计算即时奖励
2. **SensorNode.step()**（每个节点）：消耗能量 → 生成POI事件 → 发出充电请求
3. **UAV.step()**（每架无人机）：读取注入的动作 → 飞行/充电

奖励函数：
```
r_t = -(Δmissed_dead + Δmissed_route)   ∈ (-∞, 0]
```
无漏检时奖励为 0，最大化奖励 ≡ 最小化 POI 事件漏检数。
