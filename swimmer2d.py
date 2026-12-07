"""Planar filament swimmer simulator with adaptive integration."""

import numpy as np
from dataclasses import dataclass
from scipy.integrate import solve_ivp

from filament_mechanics import initial_axial_derivative
from swimmer_adaptive import (
    DT_MAX, DT_MIN, LENGTH_TOL, POSITION_TOL, Dynamics, integrate,
)


@dataclass
class Swimmer2DParams:
    S_T: float = 75.0      # 切向刚度
    S_C: float = 0.05      # 法向刚度
    L: float = 1.0         # 总长度
    Amp: float = 0.08       # 曲率振幅
    sigma: float = 8*np.pi # 曲率频率
    s_sign: int = 1        # 波方向
    N: int = 21            # 离散点数
    dt: float = 1e-4       # 时间步长
    T: float = 0.3         # 总仿真时间
    alpha: float = 0.0
    eta: float = 1.0
    decision_duration: float | None = 0.5
    position_tol: float = POSITION_TOL
    length_tol: float = LENGTH_TOL
    dt_min: float = DT_MIN
    dt_max: float = DT_MAX


class Swimmer2DSimulator:
    def __init__(self, params: Swimmer2DParams = Swimmer2DParams()):
        self.p = params
        for name in ("eta", "dt", "dt_min", "dt_max", "position_tol", "length_tol"):
            value = getattr(params, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not params.dt_min <= params.dt <= params.dt_max:
            raise ValueError("Require dt_min <= initial dt <= dt_max")
        if params.decision_duration is not None and (
                not np.isfinite(params.decision_duration) or params.decision_duration <= 0):
            raise ValueError("decision_duration must be finite and positive")
        self.s = np.linspace(0, self.p.L, self.p.N)

        self.Amp = self.p.Amp
        self.sigma = self.p.sigma
        self.s_sign = self.p.s_sign
        self.alpha = self.p.alpha

        lam = 2 * np.pi / self.p.L

        sol = solve_ivp(
            initial_axial_derivative, [0, self.p.L], [0.0], t_eval=self.s, args=(lam, self.Amp)
        )
        self.X = np.zeros((2, self.p.N))
        self.X[0, :] = sol.y[0]  # x(s)
        self.X[1, :] = self.Amp * np.sin(lam * self.s)  # y(s)

        self.t = 0.0

    def reset(self, Amp0=None, sigma0=None, s_sign=None,alpha0=None):
        # 1) 确定本次重置使用的参数：None -> 默认；否则用传入值
        self.Amp = float(self.p.Amp if Amp0 is None else Amp0)
        self.sigma = float(self.p.sigma if sigma0 is None else sigma0)
        s_raw = self.p.s_sign if s_sign is None else s_sign
        self.s_sign = int(np.sign(s_raw)) if s_raw != 0 else 1
        if alpha0 is not None:
            self.alpha = float(alpha0)
        else:
            self.alpha = float(self.p.alpha)

        # 2) x(s) 由 solve_ivp 得到，y(s)=Amp*sin(lam*s)
        lam = 2 * np.pi / self.p.L
        sol = solve_ivp(
            initial_axial_derivative, [0, self.p.L], [0.0], t_eval=self.s, args=(lam, self.Amp)
        )
        self.X = np.zeros((2, self.p.N))
        self.X[0, :] = sol.y[0]  # x(s)
        self.X[1, :] = self.Amp * np.sin(lam * self.s)  # y(s)

        # 3) 重置时间
        self.t = 0.0

        # c = self.center()
        # print(f"[sim.reset] Amp={self.Amp}, sigma={self.sigma}, s_sign={self.s_sign}, center=({c[0]:.6f}, {c[1]:.6f})")

        return self.center()

    def center(self):
        return np.mean(self.X, axis=1)

    def rotate(self, theta: float):
        """绕当前中心旋转整条微泳体，保持中心不变"""
        c = self.center().reshape(2, 1)
        R = np.array([[np.cos(theta), -np.sin(theta)],
                      [np.sin(theta), np.cos(theta)]], dtype=float)
        self.X = (R @ (self.X - c)) + c

    def set_params(self, Amp, sigma, s_sign=1,alpha=None):
        self.Amp = float(Amp)
        self.sigma = float(sigma)
        self.s_sign = int(np.sign(s_sign)) if s_sign != 0 else 1
        if alpha is not None:
            self.alpha = float(alpha)

    def length(self):
        return float(np.linalg.norm(np.diff(self.X, axis=1), axis=0).sum())

    def step(self, record_length=None, record_physics=None):
        p = self.p
        ds = p.L / (p.N - 1)
        dynamics = Dynamics(self.s, ds, (2/3) * ds, 2 * np.pi / p.L,
                            p.S_T, p.S_C, self.Amp, self.sigma,
                            self.s_sign, self.alpha, p.eta)
        # Legacy factories without an explicit decision duration used 1,000 * dt.
        duration = p.decision_duration if p.decision_duration is not None else 1000 * p.dt
        end = self.t + duration
        x, t, lengths, samples, rejected, evaluations, min_h, max_h = integrate(
            self.X, self.t, end, p.dt, p.dt_min, p.dt_max,
            p.position_tol, p.length_tol, dynamics, record_physics is not None,
        )
        if t != end or not lengths:
            raise RuntimeError(
                f"Adaptive integration failed at t={t:.9g} before t={end:.9g} "
                f"(action: A={self.Amp:g}, sigma={self.sigma:g}, "
                f"direction={self.s_sign}, alpha={self.alpha:g}, dt_min={p.dt_min:g})."
            )
        self.X, self.t = x, t
        self.integration_stats = dict(
            accepted_substeps=len(lengths), rejected_substeps=rejected,
            rhs_evaluations=evaluations, min_substep_dt=min_h, max_substep_dt=max_h,
        )
        if record_length is not None:
            for length in lengths:
                record_length(float(length))
        if record_physics is not None:
            for shape, time, power in samples:
                record_physics(shape, time, power, False)
        return self.center(), self.t
