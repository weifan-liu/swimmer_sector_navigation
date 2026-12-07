"""Gymnasium environment for waveform-controlled swimmer navigation."""

from pathlib import Path
import csv
import uuid
from time import perf_counter

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional

from swimmer2d import Swimmer2DSimulator, Swimmer2DParams


TIME_REFERENCE = 375.0


def cosine_observation_indices(total_nodes, observed_nodes):
    if observed_nodes == 4:
        return np.array([0, total_nodes // 4, 3 * total_nodes // 4, total_nodes - 1])
    return np.rint(np.linspace(0, total_nodes - 1, observed_nodes)).astype(int)


class Swimmer2DEnv(gym.Env):
    metadata = {"render.modes": ["human"], "render_fps": 30}

    def __init__(self,
                 target=(4.0, 0.0),
                 amp_grid=None,
                 sigma_grid=None,
                 alpha_grid=None,
                 directions=(-1, 1),
                 max_steps: int = 600,
                 params: Optional[Swimmer2DParams] = None,
                 success_radius: float = 0.3,
                 phase_shift: float = 0.0,
                 random_init_direction: bool = False,  # 新增：随机 s_sign
                 random_init_heading: bool = False,  # 新增：随机整体朝向
                 init_heading: Optional[float] = None,
                 length_log=None,
                 length_stage: str = "episode",
                 legacy_observation: bool = False,
                 observation_node_count=None
                 ):
        # default_params = Swimmer2DParams(
        #     S_T=2e4,  # 增加张力刚度
        #     S_C=1e3,  # 增加弯曲刚度
        #     dt=1e-4,
        # )
        super().__init__()
        # self.sim = Swimmer2DSimulator(params or default_params)
        self.sim = Swimmer2DSimulator(params if params is not None else Swimmer2DParams())
        self.target = np.array(target, dtype=float)
        self.max_steps = int(max_steps)

        self.success_radius = float(success_radius)

        # Discrete action grid (Amp × sigma × s_sign)
        self.amp_grid = np.array(amp_grid, dtype=float) if amp_grid is not None else np.linspace(0.05, 0.15, 5)
        self.sigma_grid = np.array(sigma_grid, dtype=float) if sigma_grid is not None else 2 * np.pi * np.array(
            [2, 3, 4])
        self.alpha_grid = np.array(alpha_grid, dtype=float) if alpha_grid is not None else np.array(
            [-0.02, 0, 0.02])
        self.directions = np.array(directions, dtype=int)

        self.action_table = [
            (float(a), float(s), int(d), float(al))
            for a in self.amp_grid
            for s in self.sigma_grid
            for d in self.directions
            for al in self.alpha_grid
        ]
        self.action_space = spaces.Discrete(len(self.action_table))

        self.legacy_observation = legacy_observation
        self.cosine_observation = False
        self.normalized_time_observation = False
        self.log_episodes = True
        if legacy_observation:
            n = self.sim.p.N
            self.obs_indices = np.unique([0, n // 4, 3 * n // 4, n - 1])
            high = np.array([np.inf] * (2 + 2 * len(self.obs_indices)) + [1.] * 3,
                            dtype=np.float32)
            self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        else:
            n = self.sim.p.N
            count = n if observation_node_count is None else observation_node_count
            if not 2 <= count <= n:
                raise ValueError("Observation node count must be between 2 and N")
            self.obs_indices = np.rint(np.linspace(0, n - 1, count)).astype(int)
            obs_dim = 2 * count + 3
            self.observation_space = spaces.Box(
                -np.inf, np.inf, shape=(obs_dim,), dtype=np.float32
            )

        self.steps = 0
        self.last_dist = None
        self.length_log = Path(length_log) if length_log is not None else (
            Path("length_logs_45d") / f"episode_lengths_{uuid.uuid4().hex}.csv"
        )
        self.length_stage = length_stage
        self.trajectory_dir = None
        self._length_active = False

        self.random_init_direction = bool(random_init_direction)
        self.random_init_heading = bool(random_init_heading)
        self.init_heading = init_heading

    def use_cosine_observation(self, observed_nodes):
        self.cosine_observation = True
        self.normalized_time_observation = False
        self.obs_indices = cosine_observation_indices(self.sim.p.N, observed_nodes)
        limits = np.full(2 * len(self.obs_indices) + 3, np.inf, dtype=np.float32)
        limits[-1] = 1.0
        self.observation_space = spaces.Box(-limits, limits, dtype=np.float32)

    def use_normalized_time_observation(self, observed_nodes):
        self.cosine_observation = False
        self.normalized_time_observation = True
        self.obs_indices = cosine_observation_indices(self.sim.p.N, observed_nodes)
        high = np.full(2 * len(self.obs_indices) + 3, np.inf, dtype=np.float32)
        low = -high
        low[-1] = 0.0
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

    def _obs(self, center, t):
        if self.normalized_time_observation:
            return np.concatenate((
                self.sim.X[:, self.obs_indices].T.ravel(),
                self.target - center,
                [t / TIME_REFERENCE],
            )).astype(np.float32)
        if self.cosine_observation:
            phase = (self.sim.sigma * t) % (2 * np.pi)
            return np.concatenate((
                self.sim.X[:, self.obs_indices].T.ravel(),
                self.target - center, [np.cos(phase)],
            )).astype(np.float32)
        if self.legacy_observation:
            phase = (self.sim.sigma * t) % (2 * np.pi)
            return np.concatenate((
                center, self.sim.X[:, self.obs_indices].T.ravel(),
                [np.sin(phase), np.cos(phase), phase / (2 * np.pi)],
            )).astype(np.float32)
        # Interleaved node coordinates, physical time, then goal displacement.
        return np.concatenate((self.sim.X[:, self.obs_indices].T.ravel(), [t], self.target - center)).astype(
            np.float32
        )

    def _record_length(self, length):
        if np.isfinite(length):
            self._length_min = min(self._length_min, length)
            self._length_max = max(self._length_max, length)
            self._length_samples += 1

    def _record_trajectory_frame(self, center, time):
        if self.trajectory_dir is not None:
            self._trajectory_times.append(time)
            self._trajectory_centers.append(center.copy())
            self._trajectory_nodes.append(self.sim.X.T.copy())

    def _save_trajectory(self, status):
        directory = self.trajectory_dir
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"episode_{self._ep:05d}.npz"
        action_ids = np.asarray(self._trajectory_actions, dtype=np.int64)
        if len(action_ids) + 1 != len(self._trajectory_nodes):
            raise RuntimeError("Trajectory frames and actions are out of sync.")
        action_params = np.asarray(self.action_table, dtype=np.float64)[action_ids]
        with path.with_suffix(".tmp").open("wb") as output:
            np.savez_compressed(
                output,
                episode=self._ep,
                stage=self.length_stage,
                status=status,
                decision_step=np.arange(self.steps + 1),
                time=self._trajectory_times,
                center=self._trajectory_centers,
                nodes=self._trajectory_nodes,
                action_id=action_ids,
                action_params=action_params,
                action_param_names=np.array(["amplitude", "sigma", "wave_sign", "alpha"]),
                target=self.target,
                episode_return=self._episode_return,
            )
        path.with_suffix(".tmp").replace(path)

    def _finish_length_episode(self, status):
        if not self._length_active:
            return None
        self._length_active = False
        if not self.steps:
            return None
        if self.trajectory_dir is not None:
            self._save_trajectory(status)
        initial, lower, upper = self._length_initial, self._length_min, self._length_max
        row = dict(
            stage=self.length_stage, episode=self._ep, status=status,
            episode_wall_s=perf_counter() - self._episode_started_at,
            simulation_wall_s=self._episode_simulation_wall_s,
            target_x=float(self.target[0]), target_y=float(self.target[1]),
            eta=self.sim.p.eta, decision_steps=self.steps, samples=self._length_samples,
            episode_return=self._episode_return,
            **self._integration_stats,
            initial_length=initial, min_length=lower, max_length=upper,
            max_abs_change_pct=100 * max(upper - initial, initial - lower) / initial,
            peak_to_peak_pct=100 * (upper - lower) / initial,
        )
        self.length_log.parent.mkdir(parents=True, exist_ok=True)
        with self.length_log.open("a+", newline="", encoding="utf-8") as output:
            output.seek(0, 2)
            writer = csv.DictWriter(output, fieldnames=row)
            if output.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        return row

    def close(self):
        self._finish_length_episode("partial")
        super().close()

    def reset(self, *, seed: Optional[int] = None, options=None):
        self._finish_length_episode("partial")
        self._episode_started_at = perf_counter()
        self._episode_return = 0.0
        self._episode_simulation_wall_s = 0.0
        super().reset(seed=seed)

        # 1) 随机波向（不改变中心）
        s0 = None
        if self.random_init_direction:
            s0 = int(self.np_random.choice(self.directions))  # {-1,+1}

        self.sim.reset(s_sign=s0)  # 原来是 self.sim.reset() 固定用默认 +1
        # 2) 随机整体朝向（绕中心旋转，保持位置不变）
        if self.init_heading is not None:
            self.sim.rotate(float(self.init_heading))
        elif self.random_init_heading:
            theta = float(self.np_random.uniform(0.0, 2 * np.pi))
            self.sim.rotate(theta)

        radius = (options or {}).get("initial_center_radius", 0.0)
        if radius:
            # Uniform by area: the squared distance is uniform on [0, radius²].
            angle = self.np_random.uniform(0.0, 2.0 * np.pi)
            distance = radius * np.sqrt(self.np_random.random())
            offset = distance * np.array([np.cos(angle), np.sin(angle)])
            self.sim.X += offset[:, None]

        # 3) 之后再取 center/初始化距离并打印
        center = self.sim.center()
        self.last_center = center.copy()
        self.steps = 0
        self.last_dist = float(np.linalg.norm(center - self.target))

        if self.log_episodes:
            print(f"[Episode {getattr(self, '_ep', 0) + 1:04d}] "
                  f"center=({center[0]:.3f}, {center[1]:.3f})  "
                  f"target=({self.target[0]:.3f}, {self.target[1]:.3f})")
        self._ep = getattr(self, '_ep', 0) + 1

        initial = self.sim.length()
        self._length_initial = self._length_min = self._length_max = initial
        self._integration_stats = dict(
            accepted_substeps=0, rejected_substeps=0, rhs_evaluations=0,
            min_substep_dt=float("inf"), max_substep_dt=0.0,
        )
        self._length_samples = 1
        self._length_active = True
        if self.trajectory_dir is not None:
            self._trajectory_times = []
            self._trajectory_centers = []
            self._trajectory_nodes = []
            self._trajectory_actions = []
            self._record_trajectory_frame(center, self.sim.t)
        obs = self._obs(center, self.sim.t)
        return obs, {}

    def exclude_episode_pause(self, seconds):
        if self._length_active:
            self._episode_started_at += seconds

    def step(self, action: int, *, record_physics=None):
        action_id = int(action)
        Amp, sigma, s_sign, alpha = self.action_table[action_id]

        self.sim.set_params(Amp, sigma, s_sign, alpha)
        simulation_started = perf_counter()
        center, t = self.sim.step(record_length=self._record_length,
                                  record_physics=record_physics)
        self._episode_simulation_wall_s += perf_counter() - simulation_started
        step_stats = self.sim.integration_stats
        for key in ("accepted_substeps", "rejected_substeps", "rhs_evaluations"):
            self._integration_stats[key] += step_stats[key]
        self._integration_stats["min_substep_dt"] = min(
            self._integration_stats["min_substep_dt"], step_stats["min_substep_dt"])
        self._integration_stats["max_substep_dt"] = max(
            self._integration_stats["max_substep_dt"], step_stats["max_substep_dt"])
        self.steps += 1
        if self.trajectory_dir is not None:
            self._trajectory_actions.append(action_id)
        self._record_trajectory_frame(center, t)

        if (not np.all(np.isfinite(center))) or (not np.isfinite(t)):
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            self._episode_return -= 100.0
            info = {"center": center, "time": t, "bad_transition": True, "success": False,
                    "length_stats": self._finish_length_episode("bad_transition")}
            return obs, -100.0, True, False, info

        # 奖励函数
        dist = float(np.linalg.norm(center - self.target))
        progress = self.last_dist - dist  # 距离变近多少

        # 1) 距离进展奖励：靠近更奖励，远离惩罚
        scale_fwd = 80.0
        scale_bwd = 40.0
        base = scale_fwd * progress if progress > 0 else -scale_bwd * abs(progress)

        # 2) 方向奖励：这一小步是否朝向目标
        eps = 1e-8
        delta = center - self.last_center  # 本步位移方向
        goal_vec = self.target - self.last_center  # 从上一步指向目标的方向

        nd = float(np.linalg.norm(delta))
        ng = float(np.linalg.norm(goal_vec))

        # 如果两个向量都不是零，就算它们夹角的余弦值
        if nd > 1e-6 and ng > 1e-6:
            cos_sim = float(np.dot(delta, goal_vec) / (nd * ng + eps))  # [-1, 1]
            dir_reward = 0.5 * cos_sim  # 方向奖励权重
        else:
            dir_reward = 0.0

        # 3) 临近目标额外奖励
        target_reward = 5.0 * (1.0 - dist) if dist < 1.0 else 0.0

        reward = base + dir_reward + target_reward

        # 更新缓存
        self.last_dist = dist
        self.last_center = center.copy()

        # 成功与终止
        # success = (abs(center[0] - self.target[0]) < 0.2) and (abs(center[1] - self.target[1]) < 0.2)
        success = dist < self.success_radius
        terminated = success
        truncated = self.steps >= self.max_steps

        if success:
            reward += 100.0
        self._episode_return += reward
        done = success or (self.steps >= self.max_steps)

        if done and self.log_episodes:
            print(f"[Episode {self._ep:04d} END] center=({center[0]:.3f}, {center[1]:.3f}), "
                  f"steps={self.steps}, success={success}")

        obs = self._obs(center, t)
        info = {
            "center": center.copy(),
            "time": t,
            "success": success,
            "tip": self.sim.X[:, -1].copy(),
            "shape": self.sim.X.copy(),
            "alpha": float(self.sim.alpha)
        }
        if done:
            info["length_stats"] = self._finish_length_episode(
                "success" if success else "time_limit"
            )
        return obs, float(reward), bool(terminated), bool(truncated), info



    # Optional, lightweight rendering helper (matplotlib usage expected by caller)
    def render(self):
        pass
