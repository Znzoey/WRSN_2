# -*- coding: utf-8 -*-
"""
WRSN 实时可视化服务器
====================
启动方式：
    python vis_server.py                  # 仿真模式（随机策略，无需模型）
    python vis_server.py --mappo          # MAPPO 策略模式（需已有模型）
    python vis_server.py --port 8765      # 指定端口

浏览器打开 visualization/wrsn_dashboard.html 即可实时查看。

依赖：
    pip install websockets
"""

import asyncio
import json
import os
import sys
import glob
import argparse
import numpy as np
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import websockets


from wrsn_env import WRSNEnv

# ════════════════════════════════════════════════════════════
#  全局仿真状态
# ════════════════════════════════════════════════════════════

sim_state = {
    "running": False,
    "speed":   1,          # 每次推送之间跑几步
    "episode": 1,
    "use_mappo": False,
}

env    = None
agent  = None
obs    = None
mask   = None

# 上一次充电完成事件（用于增量推送日志）
last_charges = {}   # uav_id -> nodesCharged count
charge_events = []  # 积累的新充电事件，每帧清空后推送

# ════════════════════════════════════════════════════════════
#  序列化仿真状态 → JSON
# ════════════════════════════════════════════════════════════

def build_full_state() -> dict:
    """把 env 内所有对象序列化成前端可用的 JSON dict。"""
    sensors_data = []
    for s in env.sensors:
        sensors_data.append({
            "id":            s.node_id,
            "x":             round(s.x, 1),
            "y":             round(s.y, 1),
            "energy":        round(s.energy, 2),
            "maxEnergy":     s.max_energy,
            "energyRatio":   round(s.energy / s.max_energy, 4),
            "alive":         s.is_alive,
            "beingCharged":  s.is_being_charged,
            "chargeRequested": s.charge_requested,
            "routeAvailable":  getattr(s, "route_available", True),
            "parentId":      s.parent_id,
            "childIds":      list(s.child_ids),
            "connected":     s.is_connected,
            "hopCount":      s.hop_count_to_base if s.hop_count_to_base < 1e8 else -1,
            "totalPoiEvents": getattr(s, "total_poi_events", 0),
            "missedDead":    getattr(s, "missed_dead", 0),
            "missedRoute":   getattr(s, "missed_route", 0),
        })

    uavs_data = []
    for u in env.uavs:
        uavs_data.append({
            "id":            u.uav_id,
            "x":             round(u.x, 2),
            "y":             round(u.y, 2),
            "energy":        round(u.energy, 1),
            "maxEnergy":     u.max_energy,
            "energyRatio":   round(u.energy / u.max_energy, 4),
            "status":        u.current_status,
            "targetId":      u.target_node_id,
            "nodesCharged":  u.total_nodes_charged,
            "totalChargeE":  round(u.total_charge_energy, 1),
            "totalUsedE":    round(u.total_energy_used, 1),
        })

    bs = env.base_station
    metrics = {
        "step":            env._step_count,
        "episode":         sim_state["episode"],
        "missRate":        round(
            (sum(getattr(s,"missed_dead",0)+getattr(s,"missed_route",0) for s in env.sensors)
             / max(1, sum(getattr(s,"total_poi_events",0) for s in env.sensors))), 4),
        "uavUtilization":  round(
            min(sum(u.total_charge_energy for u in env.uavs)
                / max(0.1, sum(u.total_energy_used for u in env.uavs)), 1.0), 4),
        "totalPoiEvents":  sum(getattr(s,"total_poi_events",0) for s in env.sensors),
        "missedDead":      sum(getattr(s,"missed_dead",0) for s in env.sensors),
        "missedRoute":     sum(getattr(s,"missed_route",0) for s in env.sensors),
        "deadCount":       sum(1 for s in env.sensors if not s.is_alive),
        "totalCharges":    sum(u.total_nodes_charged for u in env.uavs),
        "baseX":           bs.x,
        "baseY":           bs.y,
        "areaW":           env.config.area_width,
        "areaH":           env.config.area_height,
    }

    events = list(charge_events)
    charge_events.clear()

    return {
        "type":     "state",
        "sensors":  sensors_data,
        "uavs":     uavs_data,
        "metrics":  metrics,
        "events":   events,
    }

# ════════════════════════════════════════════════════════════
#  仿真推进逻辑
# ════════════════════════════════════════════════════════════

def _step_once():
    """推进一步仿真，选动作（MAPPO 或随机），收集充电事件。"""
    global obs, mask

    # 记录充电前的状态（用于检测新完成事件）
    prev_charged = {u.uav_id: u.total_nodes_charged for u in env.uavs}
    prev_target  = {u.uav_id: u.target_node_id      for u in env.uavs}
    prev_e       = {s.node_id: s.energy              for s in env.sensors}

    # 选动作
    if sim_state["use_mappo"] and agent is not None:
        import torch
        with torch.no_grad():
            actions, _ = agent.select_actions(obs, deterministic=True, action_mask=mask)
    else:
        # 随机合法动作
        if mask is not None:
            actions = np.array([
                np.random.choice(np.where(mask[i])[0])
                for i in range(env.num_agents)
            ])
        else:
            actions = np.array([
                np.random.randint(0, env.action_dim)
                for _ in range(env.num_agents)
            ])

    obs, rewards, dones, truncated, info = env.step(actions)
    mask = info.get("action_mask", None)

    # 检测本步新完成的充电事件
    for u in env.uavs:
        if u.total_nodes_charged > prev_charged[u.uav_id]:
            tid = prev_target[u.uav_id]
            if tid is not None:
                s = next((s for s in env.sensors if s.node_id == tid), None)
                delta = round(s.energy - prev_e.get(tid, 0), 1) if s else 0
                charge_events.append({
                    "step":      env._step_count,
                    "uavId":     u.uav_id,
                    "nodeId":    tid,
                    "energyAfter": round(s.energy if s else 0, 1),
                    "chargeAmount": delta,
                    "type":      "charge_done",
                })

    # 检测飞行出发（status 变为 FLYING）
    for u in env.uavs:
        if u.current_status == "FLYING" and u.target_node_id is not None:
            if prev_target[u.uav_id] != u.target_node_id:
                s = next((s for s in env.sensors if s.node_id == u.target_node_id), None)
                charge_events.append({
                    "step":   env._step_count,
                    "uavId":  u.uav_id,
                    "nodeId": u.target_node_id,
                    "nodeEnergyRatio": round(s.energy / s.max_energy, 3) if s else 0,
                    "type":   "fly_start",
                })

    done = bool(dones[0]) or truncated
    return done

def reset_env():
    """重置环境，返回初始 obs/mask。"""
    global obs, mask, last_charges
    o, info = env.reset()
    obs  = o
    mask = info.get("action_mask", None)
    last_charges = {u.uav_id: 0 for u in env.uavs}
    charge_events.clear()

# ════════════════════════════════════════════════════════════
#  WebSocket 处理
# ════════════════════════════════════════════════════════════

connected_clients = set()

async def handler(websocket):
    connected_clients.add(websocket)
    print(f"[WS] 客户端连接: {websocket.remote_address}  当前连接数: {len(connected_clients)}")
    try:
        # 发送初始完整状态
        await websocket.send(json.dumps(build_full_state()))

        async for raw in websocket:
            try:
                msg = json.loads(raw)
                cmd = msg.get("cmd")

                if cmd == "start":
                    sim_state["running"] = True
                    print("[SIM] 仿真开始运行")

                elif cmd == "pause":
                    sim_state["running"] = False
                    print("[SIM] 仿真暂停")

                elif cmd == "reset":
                    sim_state["running"] = False
                    sim_state["episode"] += 1
                    reset_env()
                    state = build_full_state()
                    state["type"] = "reset"
                    await broadcast(json.dumps(state))
                    print(f"[SIM] 环境重置，Episode {sim_state['episode']}")

                elif cmd == "set_speed":
                    sim_state["speed"] = max(1, min(50, int(msg.get("value", 1))))
                    print(f"[SIM] 速度设为 {sim_state['speed']}×")

            except json.JSONDecodeError:
                pass

    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        connected_clients.discard(websocket)
        print(f"[WS] 客户端断开  剩余连接: {len(connected_clients)}")


async def broadcast(data: str):
    if not connected_clients:
        return
    await asyncio.gather(
        *[c.send(data) for c in list(connected_clients)],
        return_exceptions=True
    )


async def sim_loop():
    """后台协程：每 50ms 推进仿真若干步，向所有客户端广播状态。"""
    global sim_state
    while True:
        await asyncio.sleep(0.05)   # 20 FPS 推送频率
        if not sim_state["running"] or not connected_clients:
            continue

        steps = sim_state["speed"]
        done  = False
        for _ in range(steps):
            done = _step_once()
            if done:
                sim_state["episode"] += 1
                reset_env()
                charge_events.append({
                    "step": 0, "type": "episode_reset",
                    "episode": sim_state["episode"]
                })
                break

        await broadcast(json.dumps(build_full_state()))


# ════════════════════════════════════════════════════════════
#  入口
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="WRSN 实时可视化 WebSocket 服务器")
    parser.add_argument("--port",  type=int, default=8765)
    parser.add_argument("--mappo", action="store_true", help="使用 MAPPO 模型（需有 models/ 目录）")
    parser.add_argument("--model", type=str, default="", help="指定模型路径")
    args = parser.parse_args()

    global env, agent, obs, mask

    # ── 初始化环境
    print("[*] 初始化仿真环境...")
    env = WRSNEnv(max_steps=2000)
    print(f"    传感器: {env.num_sensors}  UAV: {env.num_agents}  "
          f"obs_dim: {env.obs_dim}  action_dim: {env.action_dim}")

    # ── 加载 MAPPO 模型（可选）
    if args.mappo:
        try:
            import torch
            from agents.mappo_network import MAPPOAgent
            agent = MAPPOAgent(
                obs_dim=env.obs_dim, action_dim=env.action_dim,
                num_agents=env.num_agents, device="cpu"
            )
            model_path = args.model
            if not model_path:
                files = glob.glob("models/mappo_wrsn_*.pt")
                model_path = max(files) if files else ""
            if model_path:
                agent.load(model_path)
                sim_state["use_mappo"] = True
                print(f"    MAPPO 模型已加载: {model_path}")
            else:
                print("    [警告] 未找到模型，使用随机策略")
        except ImportError:
            print("    [警告] PyTorch 未安装，使用随机策略")

    # ── 初始化 obs/mask
    reset_env()

    # ── 启动 WebSocket 服务
    print(f"\n[*] WebSocket 服务器启动于 ws://localhost:{args.port}")
    print(f"    请在浏览器打开: visualization/wrsn_dashboard.html")
    print(f"    策略: {'MAPPO' if sim_state['use_mappo'] else '随机'}\n")

    async def serve():
        async with websockets.serve(handler, "localhost", args.port):
            await sim_loop()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
