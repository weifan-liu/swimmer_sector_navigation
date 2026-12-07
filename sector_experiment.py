"""Train source initializations and evaluate swimmer navigation policies."""

import argparse
import copy
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
import json
from dataclasses import asdict
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import StopTrainingOnMaxEpisodes
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from env_swimmer2d import TIME_REFERENCE, cosine_observation_indices
from swimmer_adaptive import DT_MIN, DT_MAX, HAS_NUMBA, LENGTH_TOL, POSITION_TOL, SOLVER
from physical_metrics import PhysicalMetrics, append_metrics
from navigation_tasks import make_navigation_env
from policy_networks import (
    MLPFeatureExtractor, fastkan_policy_kwargs, parameter_matched_mlp_width,
)
from source_tasks import (
    SourceTrainingConfig, ViscositySourceTrainingConfig, make_source_task_env,
    sample_source_task_pool,
)

SOURCE_WORKERS = 4
DECISION_DURATION = 0.5
DEFAULT_TEST_EPISODES = 20
TEST_CENTER_RADIUS = 0.1
OBSERVATION_VERSION = "full21_goal_normalized_time_v1"
STANDARD_TRANSFER_METHODS = ("reptile_ppo", "multitask_ppo")
REPTILE_PARALLEL_METHODS = ("reptile_fastkan", "reptile_mlp", "reptile_ppo")
MULTITASK_METHODS = ("multitask_fastkan", "multitask_mlp", "multitask_ppo")
PARALLEL_METHODS = (*MULTITASK_METHODS, *REPTILE_PARALLEL_METHODS)
FULL_TRANSFER_METHODS = ("reptile_actor_critic", *STANDARD_TRANSFER_METHODS)
MLP_EXTRACTOR_METHODS = ("random_mlp", "multitask_mlp", "reptile_mlp")

DQN_METHOD = "random_vanilla_dqn"
METHODS = ("random_fastkan", "random_mlp", "random_vanilla_ppo", DQN_METHOD,
           *REPTILE_PARALLEL_METHODS, "reptile_actor_critic", *MULTITASK_METHODS)
DQN_SETTINGS = dict(
    learning_rate=1e-4, buffer_size=100_000, learning_starts=1_000,
    train_freq=4, gradient_steps=1, target_update_interval=1_000, tau=1.0,
    exploration_initial_eps=1.0, exploration_final_eps=0.05, exploration_fraction=0.2,
)


def make_source_env(cfg, task, log, stage, args, out):
    kwargs = {"eta": task[2]} if len(task) == 3 else {}
    env = make_source_task_env(tuple(task[:2]), cfg.env_max_steps, observation_node_count=args.observation_nodes,
                                      amplitude=args.amplitude, dt=args.dt,
                                      decision_duration=DECISION_DURATION, **kwargs)
    env.use_normalized_time_observation(args.observation_nodes)
    env.log_episodes = False
    env.length_log = log
    env.length_stage = stage
    env.trajectory_dir = out / "trajectories" / stage
    return env


class RolloutTiming:
    rollout_wall_s = 0.0
    update_wall_s = 0.0

    @property
    def ppo_update_wall_s(self):
        return self.update_wall_s

    def collect_rollouts(self, *args, **kwargs):
        started = perf_counter()
        result = super().collect_rollouts(*args, **kwargs)
        self.rollout_wall_s += perf_counter() - started
        return result

    def train(self, *args, **kwargs):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = perf_counter()
        super().train(*args, **kwargs)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.update_wall_s += perf_counter() - started


class TimedPPO(RolloutTiming, PPO):
    pass


class TimedDQN(RolloutTiming, DQN):
    pass


def model_filename(algorithm, observation_dim):
    return f"adapted_{algorithm}_{observation_dim}d"


def build_ppo_model(env, cfg, args, policy_kwargs, seed, adaptation=False):
    return TimedPPO(
        "MlpPolicy", env, policy_kwargs=policy_kwargs, seed=seed, device=args.device,
        n_steps=args.adapt_rollout_steps if adaptation else cfg.inner_rollout_steps,
        n_epochs=args.adapt_epochs if adaptation else cfg.n_epochs,
        batch_size=cfg.batch_size, learning_rate=cfg.learning_rate,
        gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef, vf_coef=cfg.vf_coef, max_grad_norm=cfg.max_grad_norm,
    )


def build_source_task_schedule(cfg, pool):
    rng = random.Random(cfg.seed)
    return [rng.sample(pool, cfg.meta_batch_size) for _ in range(cfg.meta_iters)]


def reptile_update(module, adapted, beta):
    # PPO has no running-statistic buffers in these architectures.
    # Only learnable parameters participate, including both policy heads when requested.
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if parameter.requires_grad:
                mean = torch.stack([state[name] for state in adapted]).mean(dim=0)
                parameter.lerp_(mean.to(parameter.device), beta)


def source_env_args(args, out, iteration, index, task):
    stage = f"source_{iteration:03d}_{index + 1:02d}"
    log = out / "source_worker_lengths" / f"{stage}.csv"
    return task, log, stage, args, out


def learn_source(model, budget, *, reset_num_timesteps):
    updates = 0

    def count_step(optimizer, args, kwargs):
        nonlocal updates
        updates += 1

    before = 0 if reset_num_timesteps else model.num_timesteps
    with model.policy.optimizer.register_step_post_hook(count_step):
        model.learn(budget, reset_num_timesteps=reset_num_timesteps)
    steps = model.num_timesteps - before
    if steps != budget:
        raise RuntimeError(f"Expected {budget} source transitions, collected {steps}")
    return steps, updates


def train_reptile_task(cfg, args, policy_kwargs, policy_start, seed, factory_args, full_policy=False):
    # Each spawned process owns its environment, policy, and Adam state.
    torch.set_num_threads(1)
    started = perf_counter()
    env = DummyVecEnv([partial(make_source_env, cfg, *factory_args)])
    try:
        model = build_ppo_model(env, cfg, args, policy_kwargs, seed)
        model.policy.load_state_dict(
            {key: torch.from_numpy(value) for key, value in policy_start.items()}, strict=True
        )
        steps, updates = learn_source(model, args.source_steps_per_task, reset_num_timesteps=True)
        module = model.policy if full_policy else model.policy.features_extractor
        state = {key: p.detach().cpu().numpy().copy()
                 for key, p in module.named_parameters()
                 if p.requires_grad}
    finally:
        env.close()
    return state, steps, updates, dict(worker_wall_s=perf_counter() - started,
                                       rollout_wall_s=model.rollout_wall_s,
                                       ppo_update_wall_s=model.ppo_update_wall_s)


def merge_worker_lengths(out):
    with (out / "episode_lengths.csv").open("w", encoding="utf-8", newline="") as output:
        wrote_header = False
        for path in sorted((out / "source_worker_lengths").glob("*.csv")):
            with path.open(encoding="utf-8", newline="") as source:
                header = source.readline()
                if not wrote_header:
                    output.write(header)
                    wrote_header = True
                output.writelines(source)


def train_parallel_source(method, model, cfg, args, schedule, out, policy_kwargs):
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    torch.set_num_threads(1)

    total_steps = total_updates = 0
    rounds = []
    print(f"[source] {method}: {SOURCE_WORKERS} CPU workers, {len(schedule)} rounds", flush=True)
    with (ProcessPoolExecutor(max_workers=SOURCE_WORKERS, mp_context=mp.get_context("spawn"))
          if method in REPTILE_PARALLEL_METHODS else nullcontext()) as executor:
        for iteration, tasks in enumerate(schedule, 1):
            round_started = perf_counter()
            jobs = [source_env_args(args, out, iteration, index, task)
                    for index, task in enumerate(tasks)]
            seed = cfg.seed + iteration * 100
            if method in MULTITASK_METHODS:
                rollout_before, update_before = model.rollout_wall_s, model.ppo_update_wall_s
                env = SubprocVecEnv([partial(make_source_env, cfg, *job) for job in jobs],
                                    start_method="spawn")
                try:
                    model.set_env(env, force_reset=True)
                    env.seed(seed)
                    steps, updates = learn_source(
                        model, SOURCE_WORKERS * args.source_steps_per_task,
                        reset_num_timesteps=False,
                    )
                finally:
                    env.close()
                timing = dict(rollout_wall_s=model.rollout_wall_s - rollout_before,
                              ppo_update_wall_s=model.ppo_update_wall_s - update_before)
            else:
                policy_start = {key: value.detach().cpu().numpy().copy()
                                for key, value in model.policy.state_dict().items()}
                dispatch_started = perf_counter()
                futures = [executor.submit(train_reptile_task, cfg, args, policy_kwargs,
                                           policy_start, seed + index, job,
                                           method in FULL_TRANSFER_METHODS)
                           for index, job in enumerate(jobs)]
                results = [future.result() for future in futures]
                aggregation_started = perf_counter()
                module = (model.policy if method in FULL_TRANSFER_METHODS
                          else model.policy.features_extractor)
                reptile_update(module,
                               [{key: torch.from_numpy(value) for key, value in state.items()}
                                for state, _, _, _ in results], cfg.meta_beta)
                timing = dict(
                    parallel_inner_wall_s=aggregation_started - dispatch_started,
                    reptile_aggregation_wall_s=perf_counter() - aggregation_started,
                    workers=[dict(task_index=index + 1, **result[3])
                             for index, result in enumerate(results)],
                )
                steps = sum(result[1] for result in results)
                updates = sum(result[2] for result in results)

            expected_updates = steps // cfg.batch_size * cfg.n_epochs
            if updates != expected_updates:
                raise RuntimeError(f"Expected {expected_updates} PPO minibatch updates, got {updates}")
            total_steps += steps
            total_updates += updates
            rounds.append(dict(iteration=iteration, environment_steps=steps,
                               optimizer_steps=updates, first_worker_seed=seed,
                               round_wall_s=perf_counter() - round_started, **timing))
            (out / "source_round_timing.json").write_text(
                json.dumps(rounds, indent=2), encoding="utf-8"
            )
            print(f"[source] block {iteration}/{len(schedule)}, "
                  f"environment steps={total_steps}, PPO optimizer steps={total_updates}, "
                  f"round wall={rounds[-1]['round_wall_s']:.2f}s", flush=True)
    merge_worker_lengths(out)
    return dict(source_environment_steps=total_steps, source_optimizer_steps=total_updates,
                source_rounds=rounds)


def train_full_reptile_source(model, cfg, args, schedule, out, policy_kwargs):
    """Preserve the serial inner-loop protocol for the full-network baseline."""
    steps = 0
    rounds = []
    for iteration, tasks in enumerate(schedule, 1):
        round_started = perf_counter()
        policy_start = copy.deepcopy(model.policy.state_dict())
        adapted = []
        workers = []
        for index, task in enumerate(tasks):
            task_started = perf_counter()
            stage = f"source_{iteration:03d}_{index + 1:02d}"
            factory = partial(make_source_env, cfg, task, out / "episode_lengths.csv",
                              stage, args, out)
            env = DummyVecEnv([factory])
            try:
                task_model = build_ppo_model(env, cfg, args, policy_kwargs,
                                        cfg.seed + iteration * 100 + index)
                task_model.policy.load_state_dict(policy_start, strict=True)
                task_model.learn(args.source_steps_per_task)
                adapted.append({key: p.detach().cpu().clone()
                                for key, p in task_model.policy.named_parameters()
                                if p.requires_grad})
                steps += task_model.num_timesteps
            finally:
                env.close()
            workers.append(dict(task_index=index + 1, worker_wall_s=perf_counter() - task_started,
                                rollout_wall_s=task_model.rollout_wall_s,
                                ppo_update_wall_s=task_model.ppo_update_wall_s))
        aggregation_started = perf_counter()
        reptile_update(model.policy, adapted, cfg.meta_beta)
        rounds.append(dict(iteration=iteration, round_wall_s=perf_counter() - round_started,
                           reptile_aggregation_wall_s=perf_counter() - aggregation_started,
                           workers=workers))
        (out / "source_round_timing.json").write_text(
            json.dumps(rounds, indent=2), encoding="utf-8"
        )
        print(f"[source] block {iteration}/{len(schedule)}, environment steps={steps}")
    return dict(source_environment_steps=steps, source_rounds=rounds)


def transfer_scope(method):
    if method in STANDARD_TRANSFER_METHODS:
        return "vanilla_actor_critic"
    if method in FULL_TRANSFER_METHODS:
        return "actor_critic"
    if method in MLP_EXTRACTOR_METHODS:
        return "mlp"
    return "fastkan"


def train_initialization(method, cfg, args, pool, schedule, out, policy_kwargs):
    factory = partial(make_source_env, cfg, pool[0], out / "episode_lengths.csv",
                      "source_init", args, out)
    n_envs = SOURCE_WORKERS if method in MULTITASK_METHODS else 1
    env = DummyVecEnv([factory] * n_envs)
    try:
        parallel = method in PARALLEL_METHODS
        # The joint learner and the independent inner learners all use CPU.
        source_args = copy.copy(args)
        if parallel:
            source_args.device = "cpu"
            torch.set_num_threads(1)
        model = build_ppo_model(env, cfg, source_args, policy_kwargs, cfg.seed)
        if parallel:
            stats = train_parallel_source(method, model, cfg, source_args,
                                          schedule, out, policy_kwargs)
        else:
            stats = train_full_reptile_source(model, cfg, args, schedule, out, policy_kwargs)
        scope = transfer_scope(method)
        scopes = (scope,)
        if method == "multitask_fastkan":
            # Export both transfer variants from the same jointly trained policy.
            scopes = ("fastkan", "actor_critic")
        exports = {}
        for export_scope in scopes:
            module = (model.policy if export_scope in ("actor_critic", "vanilla_actor_critic")
                      else model.policy.features_extractor)
            filename = f"{export_scope}_init_normalized_time_{args.observation_dim}d.pth"
            state = {key: value.detach().cpu() for key, value in module.state_dict().items()}
            torch.save(dict(state_dict=state, observation=OBSERVATION_VERSION,
                            amplitude=args.amplitude, dt=args.dt, solver=SOLVER,
                            observation_nodes=args.observation_nodes, num_grids=args.num_grids,
                            scope=export_scope, source_method=method, source_seed=cfg.seed,
                            observation_time_reference=TIME_REFERENCE),
                       out / filename)
            exports[export_scope] = filename
            if export_scope == scope:
                selected_state = state
        stats["init_exports"] = exports
        return selected_state, exports[scope], stats
    finally:
        env.close()


def evaluate_policy(model, make_env, episodes, seed, start_steps, metrics_path=None, *, deterministic=False, center_radius=TEST_CENTER_RADIUS):
    from stable_baselines3.common.utils import check_for_correct_spaces
    started = perf_counter()
    rewards, successes, lengths = [], [], []
    env = make_env(f"evaluation_at_{start_steps}")
    try:
        check_for_correct_spaces(env, model.observation_space, model.action_space)
        for episode in range(episodes):
            obs, _ = env.reset(
                seed=seed + episode, options={"initial_center_radius": center_radius},
            )
            total = 0.0
            metrics = (PhysicalMetrics(env.sim.X, env.sim.t)
                       if metrics_path is not None else None)
            while True:
                action, _ = model.predict(obs, deterministic=deterministic)
                if metrics is None:
                    obs, reward, terminated, truncated, info = env.step(int(action.item()))
                else:
                    obs, reward, terminated, truncated, info = env.step(
                        int(action.item()), record_physics=metrics.substep,
                    )
                    metrics.finish_decision()
                total += reward
                if terminated or truncated:
                    rewards.append(total)
                    successes.append(info["success"])
                    lengths.append(env.steps)
                    if metrics is not None:
                        episode_stats = info["length_stats"]
                        append_metrics(metrics_path, dict(
                            adaptation_steps=start_steps,
                            evaluation_episode=episode + 1,
                            evaluation_seed=seed + episode,
                            episode_return=total,
                            observation_nodes=len(env.obs_indices),
                            termination=episode_stats["status"],
                            success=int(info["success"]),
                            decision_steps=env.steps,
                            arrival_time=env.sim.t if info["success"] else None,
                            **{key: episode_stats[key] for key in (
                                "episode_wall_s", "simulation_wall_s",
                                "initial_length", "min_length", "max_length",
                                "max_abs_change_pct", "peak_to_peak_pct",
                                "accepted_substeps", "rejected_substeps", "rhs_evaluations",
                                "min_substep_dt", "max_substep_dt",
                            )},
                            **metrics.result(),
                        ))
                    break
    finally:
        env.close()
    return dict(
        adaptation_steps=start_steps, evaluation_wall_s=perf_counter() - started, mean_reward=float(np.mean(rewards)),
        evaluation_episodes=len(successes), successes=sum(bool(x) for x in successes),
        success_rate=float(np.mean(successes)), mean_episode_steps=float(np.mean(lengths)),
    )


def target_env_factory(args, out):
    def make_target_env(stage):
        env = make_navigation_env(
            testing=False, init_heading=np.deg2rad(args.heading_deg), eta=args.target_eta,
            observation_node_count=args.observation_nodes, amplitude=args.amplitude,
            dt=args.dt, decision_duration=DECISION_DURATION,
        )
        env.use_normalized_time_observation(args.observation_nodes)
        if stage.startswith("evaluation") and args.eval_random_heading:
            env.init_heading = None
            env.random_init_heading = True
        env.target = np.array(args.target, dtype=float)
        env.max_steps = args.target_max_steps
        env.length_log = out / "episode_lengths.csv"
        env.length_stage = stage
        env.trajectory_dir = out / "trajectories" / stage
        if getattr(args, "sector_width_deg", None) is not None:
            from sector_navigation import use_sector_targets

            use_sector_targets(env, args)
        return env

    return make_target_env


def run_final_evaluation(model, args, out, steps):
    torch.manual_seed(args.eval_seed)
    row = evaluate_policy(
        model, target_env_factory(args, out), args.final_test_episodes,
        args.eval_seed, steps, metrics_path=out / "final_test_physical_metrics.csv",
        deterministic=isinstance(model, DQN),
        center_radius=getattr(args, "test_center_radius", TEST_CENTER_RADIUS),
    )
    (out / "final_test_metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print("[final test]", row, flush=True)
    return row


class SaveOnEpisodeMilestones(StopTrainingOnMaxEpisodes):
    def __init__(self, episodes, interval, out):
        super().__init__(max_episodes=episodes)
        self.interval = interval
        self.out = out
        self.save_wall_s = 0.0

    def _on_step(self):
        previous = self.n_episodes
        keep_training = super()._on_step()
        if self.interval and self.n_episodes != previous and self.n_episodes % self.interval == 0:
            started = perf_counter()
            algorithm = "dqn" if isinstance(self.model, DQN) else "ppo"
            path = self.out / f"{algorithm}_ep{self.n_episodes:04d}_steps{self.num_timesteps}.zip"
            self.model.save(path)
            elapsed = perf_counter() - started
            self.save_wall_s += elapsed
            print(f"[checkpoint] {path}", flush=True)
        return keep_training


def adapt_and_evaluate(method, args, cfg, state, out, policy_kwargs):
    setup_started = perf_counter()
    make_target_env = target_env_factory(args, out)
    env = DummyVecEnv([lambda: make_target_env("adaptation")])
    try:
        if method == DQN_METHOD:
            model = TimedDQN("MlpPolicy", env, seed=args.seed, device=args.device,
                             gamma=cfg.gamma, batch_size=cfg.batch_size, **DQN_SETTINGS)
        else:
            model = build_ppo_model(env, cfg, args, policy_kwargs, args.seed, adaptation=True)
        if state is not None:
            module = (model.policy if method in FULL_TRANSFER_METHODS
                      else model.policy.features_extractor)
            module.load_state_dict(state, strict=True)
        # DQN optimizes the online Q network. Its target network is a separate copy.
        trainable_policy = model.policy.q_net if method == DQN_METHOD else model.policy
        extractor = trainable_policy.features_extractor
        counts = dict(
            extractor_trainable=sum(p.numel() for p in extractor.parameters() if p.requires_grad),
            policy_trainable=sum(p.numel() for p in trainable_policy.parameters() if p.requires_grad),
        )
        print(counts)
        setup_wall_s = perf_counter() - setup_started
        checkpoint_dir = out / "checkpoints"
        if args.save_every_episodes:
            checkpoint_dir.mkdir()
        stop = SaveOnEpisodeMilestones(args.adapt_episodes, args.save_every_episodes, checkpoint_dir)
        learn_started = perf_counter()
        model.learn(args.adapt_episodes * args.target_max_steps, callback=stop)
        learn_wall_s = perf_counter() - learn_started
        if stop.n_episodes != args.adapt_episodes:
            raise RuntimeError(f"Expected {args.adapt_episodes} completed episodes, got {stop.n_episodes}")
        save_started = perf_counter()
        algorithm = "dqn" if method == DQN_METHOD else "ppo"
        model.save(out / model_filename(algorithm, args.observation_dim))
        save_wall_s = perf_counter() - save_started
        env.envs[0].exclude_episode_pause(save_wall_s)
    finally:
        env.close()
    final_test_wall_s = 0.0
    if args.final_test_episodes:
        final_test_wall_s = run_final_evaluation(model, args, out, model.num_timesteps)["evaluation_wall_s"]
    return counts, model.num_timesteps, dict(
        adaptation_setup_wall_s=setup_wall_s, adaptation_train_wall_s=learn_wall_s,
        adaptation_rollout_wall_s=model.rollout_wall_s,
        **{f"adaptation_{algorithm}_update_wall_s": model.update_wall_s},
        adaptation_checkpoint_save_wall_s=save_wall_s + stop.save_wall_s,
        final_test_wall_s=final_test_wall_s,
        evaluation_total_wall_s=final_test_wall_s,
    )


def run_experiment(method, default_eta_tasks=False, *, sector_default=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--observation-nodes", type=int, choices=(21,), default=21)
    parser.add_argument("--seed", type=int, default=42, help="New-task PPO seed")
    parser.add_argument("--source-seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eta-tasks", action="store_true", default=default_eta_tasks)
    parser.add_argument("--meta-iters", type=int)
    parser.add_argument("--meta-batch-size", type=int)
    parser.add_argument("--source-rollout-steps", type=int, default=512)
    parser.add_argument("--source-steps-per-task", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-grids", type=int, default=16)
    parser.add_argument("--target", type=float, nargs=2, default=(-1., -1.5))
    parser.add_argument("--target-eta", type=float, default=1.)
    parser.add_argument("--target-max-steps", type=int, default=750 if sector_default else 500)
    parser.add_argument("--heading-deg", type=float, default=180.)
    parser.add_argument("--adapt-episodes", type=int, default=300 if sector_default else 150)
    parser.add_argument("--save-every-episodes", type=int, default=10,
                        help="Save a model checkpoint every N completed adaptation episodes (0 disables)")
    parser.add_argument("--amplitude", "--A", type=float, default=0.08)
    parser.add_argument("--dt", type=float, default=1e-4, help="Initial trial step size at each decision")
    parser.add_argument("--adapt-rollout-steps", type=int, default=1024)
    parser.add_argument("--adapt-epochs", type=int, default=10)
    parser.add_argument("--final-test-episodes", type=int, default=40 if sector_default else DEFAULT_TEST_EPISODES,
                        help="Evaluation episodes after saving the trained model")
    parser.add_argument("--eval-random-heading", action="store_true")
    parser.add_argument("--eval-seed", type=int, default=10000)
    parser.add_argument("--sector-width-deg", type=float, default=45.0 if sector_default else None)
    parser.add_argument("--sector-radius", type=float, default=2.0)
    parser.add_argument("--test-center-radius", type=float, default=0.0 if sector_default else TEST_CENTER_RADIUS)
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--init", type=Path, help="Adapt from a matching observation-specific weight file")
    if method is None:
        parser.add_argument("--method", required=True, choices=METHODS)
    args = parser.parse_args()
    method = method or args.method
    args.observation_dim = 45
    if args.sector_width_deg is not None and not 0 < args.sector_width_deg <= 360:
        parser.error("--sector-width-deg must be in (0, 360].")
    if not np.isfinite(args.sector_radius) or args.sector_radius <= 0:
        parser.error("--sector-radius must be finite and positive.")
    if not np.isfinite(args.test_center_radius) or args.test_center_radius < 0:
        parser.error("--test-center-radius must be finite and nonnegative.")
    if not DT_MIN <= args.dt <= DT_MAX:
        parser.error(f"--dt must lie in [{DT_MIN:g}, {DT_MAX:g}].")
    # The largest absolute second-harmonic amplitude in the action table is 0.025.
    if not 0 <= args.amplitude < 1 / (2 * np.pi) - 2 * 0.025:
        parser.error("--amplitude must keep the curvature denominator positive for all actions "
                     "(0 <= A < 0.109154943...).")
    config_class = ViscositySourceTrainingConfig if args.eta_tasks else SourceTrainingConfig
    cfg = config_class(seed=args.source_seed, batch_size=args.batch_size)
    cfg.inner_rollout_steps = args.source_rollout_steps
    if args.meta_iters is not None:
        cfg.meta_iters = args.meta_iters
    parallel_source = method in PARALLEL_METHODS and args.init is None
    if parallel_source:
        cfg.meta_batch_size = SOURCE_WORKERS
    if args.meta_batch_size is not None:
        cfg.meta_batch_size = args.meta_batch_size
    if args.source_steps_per_task is None:
        args.source_steps_per_task = cfg.inner_rollout_steps * cfg.inner_max_episodes
    random_init = method.startswith("random_")
    if (min(cfg.inner_rollout_steps, args.adapt_rollout_steps, args.batch_size) < 2
            or cfg.batch_size > min(cfg.inner_rollout_steps, args.adapt_rollout_steps)
            or args.source_steps_per_task <= 0
            or args.source_steps_per_task % cfg.inner_rollout_steps
            or args.adapt_episodes < 1 or min(args.final_test_episodes, args.save_every_episodes) < 0
            or not 1 <= cfg.meta_batch_size <= cfg.task_pool_size or cfg.meta_iters < 1
            or args.num_grids < 2 or args.target_max_steps < 1
            or (args.source_only and (random_init or args.init))
            or (random_init and args.init)):
        parser.error("Use positive rollout/budget settings, rollout-aligned budgets and a "
                     "valid batch/grid size. --init and --source-only require a trained method.")

    if parallel_source and (cfg.meta_batch_size != SOURCE_WORKERS
                            or cfg.inner_rollout_steps % cfg.batch_size):
        parser.error("Parallel source training uses four tasks per round and requires "
                     "--source-rollout-steps divisible by --batch-size.")

    method_dir = f"{method}_normalized_time_n{args.observation_nodes}"
    out = args.out or Path("revision_runs") / method_dir / f"seed{args.seed}"
    if out.exists() and any(out.iterdir()):
        parser.error(f"Use a new output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

    if method in ("random_vanilla_ppo", DQN_METHOD, *STANDARD_TRANSFER_METHODS):
        # Empty kwargs select SB3's standard MlpPolicy architecture.
        policy_kwargs = {}
    else:
        policy_kwargs = fastkan_policy_kwargs()
        policy_kwargs["features_extractor_kwargs"]["num_grids"] = args.num_grids
        if method in MLP_EXTRACTOR_METHODS:
            from ppo_2d_mlp_test import MLPFeatureExtractor, matched_mlp_width
            policy_kwargs["features_extractor_class"] = MLPFeatureExtractor
            policy_kwargs["features_extractor_kwargs"] = dict(
                features_dim=128,
                hidden_dim=parameter_matched_mlp_width(args.observation_dim, num_grids=args.num_grids),
            )

    np.random.seed(cfg.seed)
    pool = sample_source_task_pool(cfg) if not random_init and not args.init else []
    schedule = build_source_task_schedule(cfg, pool) if pool else []
    config = dict(method=method, arguments=vars(args), source_config=asdict(cfg),
                  task_pool=pool, task_schedule=schedule, observation_dim=args.observation_dim,
                  observation_version=OBSERVATION_VERSION, decision_duration=DECISION_DURATION,
                  simulator_backend="numba" if HAS_NUMBA else "python", solver=SOLVER,
                  dt_min=DT_MIN, dt_max=DT_MAX,
                  position_tol_over_nominal_length=POSITION_TOL,
                  length_tol_over_nominal_length=LENGTH_TOL,
                  observation_layout=["node_xy_interleaved",
                                      "goal_minus_center_xy", "normalized_time"],
                  observation_time_reference=TIME_REFERENCE,
                  observation_node_indices=cosine_observation_indices(
                      21, args.observation_nodes
                  ).tolist(),
                  policy_class="MlpPolicy",
                  policy_architecture=("sb3_default_mlp" if method in ("random_vanilla_ppo", DQN_METHOD, *STANDARD_TRANSFER_METHODS)
                                       else "custom_feature_extractor"),
                  policy_extractor_kwargs=policy_kwargs.get("features_extractor_kwargs"))
    config["algorithm"] = "dqn" if method == DQN_METHOD else "ppo"
    config["evaluation"] = dict(deterministic_actions=method == DQN_METHOD,
                                initial_center_radius=args.test_center_radius)
    if method == DQN_METHOD:
        config["dqn_settings"] = dict(DQN_SETTINGS, gamma=cfg.gamma, batch_size=cfg.batch_size)
    if parallel_source:
        config.update(source_workers=SOURCE_WORKERS, source_device="cpu",
                      source_update=("joint_ppo" if method in MULTITASK_METHODS
                                     else "reptile"))
    config_path = out / "experiment_config.json"

    def write_config():
        config_path.write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    write_config()
    run_started = perf_counter()
    timing = dict(source_training_wall_s=0.0, adaptation_train_wall_s=0.0, evaluation_total_wall_s=0.0)
    state = None
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu", weights_only=True)
        scope = transfer_scope(method)
        expected = dict(observation=OBSERVATION_VERSION, observation_nodes=args.observation_nodes,
                        amplitude=args.amplitude, dt=args.dt, solver=SOLVER,
                        num_grids=args.num_grids, scope=scope,
                        observation_time_reference=TIME_REFERENCE)
        if any(checkpoint.get(key) != value for key, value in expected.items()):
            parser.error("--init requires a matching normalized-time checkpoint from this version "
                         "with the same solver, amplitude, dt, observation nodes, grid count, and transfer scope.")
        source_method = checkpoint.get("source_method")
        source_seed = checkpoint.get("source_seed")
        if method in (*STANDARD_TRANSFER_METHODS, "reptile_mlp", "multitask_mlp"):
            if source_method != method:
                parser.error(f"--init must come from source method {method}.")
        if args.sector_width_deg is not None and source_seed not in (None, args.source_seed):
            parser.error("--init checkpoint has a different source seed.")
        if args.sector_width_deg is not None and method in ("reptile_fastkan", "multitask_fastkan"):
            compatible_methods = (None, method)
            if source_method not in compatible_methods:
                parser.error(f"--init must match the source training for {method}.")
        if method == "reptile_actor_critic" and source_method not in (None, method):
            parser.error("Use a full actor-critic export from Reptile.")
        config.update(init_checkpoint=str(args.init), init_source_method=source_method,
                      init_source_seed=checkpoint.get("source_seed"), init_transfer_scope=scope)
        write_config()
        state = checkpoint["state_dict"]
    elif not random_init:
        source_started = perf_counter()
        state, checkpoint, stats = train_initialization(
            method, cfg, args, pool, schedule, out, policy_kwargs
        )
        timing["source_training_wall_s"] = perf_counter() - source_started
        config.update(init_checkpoint=checkpoint, **stats)
        write_config()
    if not args.source_only:
        counts, steps, adaptation_timing = adapt_and_evaluate(method, args, cfg, state, out, policy_kwargs)
        timing.update(adaptation_timing)
        config.update(counts, adaptation_environment_steps=steps,
                      adaptation_episodes=args.adapt_episodes)
    timing["training_total_wall_s"] = timing["source_training_wall_s"] + timing["adaptation_train_wall_s"]
    timing["run_wall_s"] = perf_counter() - run_started
    config["timing"] = timing
    write_config()
    (out / "timing_summary.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print("[timing seconds]", timing, flush=True)


if __name__ == "__main__":
    run_experiment(None)
