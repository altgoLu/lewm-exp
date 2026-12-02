"""Compare Push-T closed-loop outcomes with expert-action open-loop errors."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from time import perf_counter

import hydra
import matplotlib
import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.stats import mannwhitneyu
from sklearn.preprocessing import StandardScaler

import eval as baseline
from infer import DEFAULT_CHECKPOINT, load_model

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent
MAX_EVAL_BATCH_SIZE = 50
CURVES = [f"{metric}_{step}" for metric in ("l2", "cosine") for step in range(1, 6)]
WINDOWS = [f"{metric}_win_{stat}" for metric in ("l2", "cosine") for stat in ("mean", "max")]
FILES = ("per_episode.csv", "summary.json", "openloop_group_curves.png", "openloop_group_boxplots.png")
GROUPS = (("success", True, "#2674a6"), ("failure", False, "#c55338"))


def fit_scalers(dataset, columns):
    scalers = {}
    for key in columns:
        values = dataset.get_col_data(key)
        scaler = StandardScaler().fit(values[~np.isnan(values).any(axis=1)])
        scalers[key] = scaler
        if key != "action":
            scalers[f"goal_{key}"] = scaler
    return scalers


class ExpertTrajectory:
    def __init__(self, dataset, action_scaler, block, horizon):
        self.dataset = dataset
        self.actions = dataset.get_col_data("action")
        self.action_scaler = action_scaler
        col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
        self.episodes = dataset.get_col_data(col)
        self.steps = dataset.get_col_data("step_idx")
        _, inverse = np.unique(self.episodes, return_inverse=True)
        last_steps = np.zeros(inverse.max() + 1, dtype=self.steps.dtype)
        np.maximum.at(last_steps, inverse, self.steps)
        self.remaining = last_steps[inverse] - self.steps
        self.block = block
        self.horizon = horizon

    def select(self, count, seed, goal_offset):
        eligible = np.flatnonzero(self.remaining >= goal_offset)
        if count >= len(eligible):
            raise ValueError(f"Requested {count} starts with only {len(eligible)-1} eligible for official sampling")
        # Match the official evaluator's candidate range and sorted sampling order.
        indices = np.random.default_rng(seed).choice(len(eligible)-1, size=count, replace=False)
        return np.sort(eligible[indices])

    def plans(self, starts):
        offsets = np.arange(self.block * self.horizon)
        raw = self.actions[np.asarray(starts)[..., None] + offsets]
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite expert actions inside a complete window")
        scaled = self.action_scaler.transform(raw.reshape(-1, raw.shape[-1]))
        return torch.as_tensor(scaled, dtype=torch.float32).reshape(*raw.shape[:-2], self.horizon, -1)

    @torch.inference_mode()
    def measure(self, row, model, transform, device, model_history):
        end = self.horizon * self.block
        count = max(0, 1 + (int(self.remaining[row]) - end) // self.block)
        result = dict(window_count=count, complete_window=bool(count))
        if not count:
            return result
        starts = row + np.arange(count) * self.block
        history = min(model_history, 1 + int(self.steps[row]) // self.block)
        first = row - (history - 1) * self.block
        last = starts[-1] + end
        frame_rows = np.arange(first, last + 1, self.block)
        assert np.all(self.episodes[frame_rows] == self.episodes[row])
        # Once per episode, encode each frame shared by the overlapping windows.
        pixels = self.dataset.h5_file["pixels"]
        frames = torch.stack([transform(pixels[int(i)]) for i in frame_rows])
        latents = torch.cat([
            model.encode({"pixels": batch.to(device)[None]})["emb"][0]
            for batch in frames.split(16)
        ])
        history_offsets = np.arange(history)
        histories = torch.stack([latents[i + history_offsets] for i in range(count)])
        truth = torch.stack([latents[i + history:i + history + self.horizon] for i in range(count)])
        plan = self.plans(starts).to(device)
        past_steps = (np.arange(history - 1) - history + 1)[:, None] * self.block + np.arange(self.block)
        past = self.actions[starts[:, None, None] + past_steps]
        if history > 1:
            if not np.isfinite(past).all():
                raise ValueError("Non-finite expert actions inside initial history")
            scaled = self.action_scaler.transform(past.reshape(-1, past.shape[-1]))
            past = torch.as_tensor(scaled, dtype=torch.float32, device=device).reshape(count, history-1, -1)
            plan = torch.cat((past, plan), dim=1)
        embedded = model.action_encoder(plan)
        sequence = histories
        for step in range(self.horizon):
            end_index = history + step
            context = min(end_index, model_history)
            predicted = model.predict(sequence[:, -context:], embedded[:, end_index-context:end_index])[:, -1:]
            sequence = torch.cat((sequence, predicted), dim=1)
        predicted = sequence[:, history:]
        errors = {
            "l2": torch.linalg.vector_norm(predicted-truth, dim=-1),
            "cosine": 1 - torch.nn.functional.cosine_similarity(predicted, truth, dim=-1).clamp(-1, 1),
        }
        for metric, values in errors.items():
            result.update({f"{metric}_{i+1}": value for i, value in enumerate(values[0].tolist())})
            result[f"{metric}_win_mean"] = values[:, -1].mean().item()
            result[f"{metric}_win_max"] = values[:, -1].max().item()
        return result


@torch.inference_mode()
def score_pair(model, info, expert, selected):
    parameter = next(model.parameters())
    candidates = torch.stack((expert.to(parameter), selected.to(parameter)), dim=1)
    inputs = {}
    for key in ("pixels", "goal", "action"):
        value = info[key].to(device=parameter.device)
        if value.is_floating_point():
            value = value.to(dtype=parameter.dtype)
        inputs[key] = value.unsqueeze(1).expand(-1, 2, *value.shape[1:])
    # JEPA's goal embedding broadcasts correctly for one environment at
    # a time, as in the official CEM solver with batch_size=1.
    costs = []
    for index, pair in enumerate(candidates.split(1)):
        episode_inputs = {key: value[index:index + 1] for key, value in inputs.items()}
        costs.append(model.get_cost(episode_inputs, pair))
    return torch.cat(costs, dim=0).cpu().tolist()


def evaluate(cfg, dataset, model, expert_data, selected, process, transform, solver):
    original_solve = solver.solve
    scores = []

    def observe_first_plan(info, init_action=None):
        output = original_solve(info, init_action=init_action)
        if not scores:
            scores.extend(score_pair(model, info, expert_data.plans(selected), output["actions"]))
        return output

    swm = baseline.swm
    world_options = dict(cfg.world, num_envs=len(selected))
    world = swm.World(**world_options, image_shape=(cfg.eval.img_size, cfg.eval.img_size))
    solver.solve = observe_first_plan
    try:
        world.set_policy(swm.policy.WorldModelPolicy(
            solver=solver, config=swm.PlanConfig(**cfg.plan_config),
            process=process, transform={"pixels": transform, "goal": transform},
        ))
        episodes = expert_data.episodes[selected].tolist()
        starts = expert_data.steps[selected].tolist()
        metrics = world.evaluate(
            dataset=dataset, episodes_idx=episodes, start_steps=starts,
            goal_offset=cfg.eval.goal_offset_steps, eval_budget=cfg.eval.eval_budget,
            callables=OmegaConf.to_container(cfg.eval.callables, resolve=True), video=None,
        )
        records = []
        for i, (success, (expert_cost, cem_cost)) in enumerate(zip(metrics["episode_successes"], scores, strict=True)):
            env = world.envs.envs[i].unwrapped
            delta = np.asarray(env._get_obs()) - np.asarray(env.goal_state)
            angle = abs((delta[4] + np.pi) % (2 * np.pi) - np.pi)
            records.append(dict(episode=episodes[i], start_step=starts[i], success=bool(success),
                                position_error=float(np.linalg.norm(delta[:4])), angle_error=float(np.degrees(angle)),
                                expert_cost=expert_cost, cem_cost=cem_cost, scoring_failure=cem_cost < expert_cost))
        return records
    finally:
        solver.solve = original_solve
        world.close()


def evaluate_batches(cfg, dataset, model, expert_data, selected, process, transform, model_history, batch_size):
    # Reuse the seeded solver to carry its random stream across world batches.
    solver = hydra.utils.instantiate(cfg.solver, model=model)
    records, batches = [], []
    total_batches = math.ceil(len(selected) / batch_size)
    for offset in range(0, len(selected), batch_size):
        rows = selected[offset:offset + batch_size]
        number = len(batches) + 1
        started = perf_counter()
        print(f"Batch {number}/{total_batches}: closed loop ({len(rows)} trajectories)", flush=True)
        batch = evaluate(cfg, dataset, model, expert_data, rows, process, transform, solver)
        print(f"Batch {number}/{total_batches}: open loop", flush=True)
        for row, record in zip(rows, batch, strict=True):
            record.update(expert_data.measure(int(row), model, transform, cfg.solver.device, model_history))
        records.extend(batch)
        batches.append(dict(size=len(batch), successes=sum(row["success"] for row in batch),
                            seconds=perf_counter()-started))
        print(f"Batch {number}/{total_batches} complete: {len(records)}/{len(selected)} trajectories", flush=True)
    return records, batches


def values(records, key, success):
    return [row[key] for row in records if row["success"] == success and key in row]


def stats(numbers):
    return dict(n=len(numbers), mean=float(np.mean(numbers)) if numbers else None,
                std=float(np.std(numbers, ddof=1)) if len(numbers) > 1 else None)


def summarize(records, cfg, model_history, seconds):
    tests = {}
    keys = CURVES + WINDOWS + ["position_error", "angle_error", "expert_cost", "cem_cost"]
    for key in keys:
        left, right = (values(records, key, success) for _, success, _ in GROUPS)
        test = mannwhitneyu(left, right, alternative="two-sided") if left and right else None
        tests[key] = dict(success=stats(left), failure=stats(right),
                          u=float(test.statistic) if test else None, p=float(test.pvalue) if test else None)
    proportions = {}
    for name, success, _ in GROUPS:
        group = [r for r in records if r["success"] == success]
        count = sum(r["scoring_failure"] for r in group)
        proportions[name] = dict(n=len(group), count=count, rate=count/len(group) if group else None,
                                 without_complete_window=sum(not r["complete_window"] for r in group))
    return dict(config=OmegaConf.to_container(cfg, resolve=True), elapsed_seconds=seconds,
                angle_unit="degrees", initial_history_max=model_history, number_of_episodes=len(records),
                scoring_failure_definition="CEM final mean plan scored lower squared latent L2 cost than expert plan at step 0; this is a score preference, not proof of causal failure.",
                scoring_failure=proportions, tests=tests, p_values="Two-sided, unadjusted; primary outcomes l2_5 and cosine_5.")


def draw_plots(records, summary, out):
    steps = np.arange(1, 6)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, metric in zip(axes, ("l2", "cosine")):
        for name, _, color in GROUPS:
            points = [summary["tests"][f"{metric}_{step}"][name] for step in steps]
            if not points[0]["n"]:
                continue
            mean = np.array([p["mean"] for p in points])
            std = np.array([p["std"] or 0 for p in points])
            axis.plot(steps, mean, marker="o", color=color, label=f"{name} (n={points[0]['n']})")
            if points[0]["n"] > 1:
                axis.fill_between(steps, mean-std, mean+std, color=color, alpha=.19)
        axis.set(xlabel="Model step", ylabel=f"{metric.upper()} error", xticks=steps)
        axis.legend()
        axis.grid(alpha=.2)
    fig.savefig(out / FILES[2], dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    rng = np.random.default_rng(42)
    for axis, key in zip(axes.flat, ("l2_5", "l2_win_max", "cosine_5", "cosine_win_max")):
        for position, (name, success, color) in enumerate(GROUPS, 1):
            points = values(records, key, success)
            if points:
                axis.boxplot([points], positions=[position], widths=.35, showfliers=False, manage_ticks=False)
                axis.scatter(position+rng.uniform(-.12, .12, len(points)), points, c=color, alpha=.64, s=12)
        axis.set(title=key, xticks=[1, 2], xticklabels=[g[0] for g in GROUPS], xlim=(.5, 2.5))
        axis.grid(axis="y", alpha=.2)
    fig.savefig(out / FILES[3], dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--num_eval", default=50, type=int)
    parser.add_argument("--batch_size", default=MAX_EVAL_BATCH_SIZE, type=int,
                        help="Number of environments per evaluation batch (1–50, default: 50).")
    parser.add_argument("--cem_samples", default=300, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--out_dir", required=True, type=Path)
    args = parser.parse_args()
    if args.num_eval < 1 or args.cem_samples < 10:
        parser.error("--num_eval must be positive and --cem_samples must be at least 10")
    if not 1 <= args.batch_size <= MAX_EVAL_BATCH_SIZE:
        parser.error(f"--batch_size must be between 1 and {MAX_EVAL_BATCH_SIZE}")
    if not args.out_dir.is_dir() or any((args.out_dir / name).exists() for name in FILES):
        parser.error("--out_dir must already exist and contain none of this script's output files")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; enable a GPU runtime or pass --device cpu")
    with hydra.initialize_config_dir(config_dir=str(ROOT / "config/eval"), version_base=None):
        cfg = hydra.compose(config_name="pusht")
    OmegaConf.set_struct(cfg, False)
    cfg.seed = args.seed
    cfg.eval.num_eval = args.num_eval
    cfg.solver.device = args.device
    cfg.solver.num_samples = args.cem_samples
    cfg.solver.topk = math.floor(args.cem_samples * .1)
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    cfg.dataset_file = str(Path(os.environ.get("LEWM_DATASET_FILE", ROOT / "data/pusht/pusht_expert_train.h5")))
    cfg.checkpoint_dir = str(Path(os.environ.get("LEWM_CHECKPOINT_DIR", DEFAULT_CHECKPOINT)))
    cfg.save_video = False
    dataset = baseline.get_dataset(cfg, cfg.eval.dataset_name)
    process = fit_scalers(dataset, cfg.dataset.keys_to_cache)
    expert_data = ExpertTrajectory(dataset, process["action"], cfg.plan_config.action_block, cfg.plan_config.horizon)
    selected = expert_data.select(args.num_eval, args.seed, cfg.eval.goal_offset_steps)
    checkpoint = Path(cfg.checkpoint_dir)
    model_config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    model = load_model(model_config, checkpoint / "weights.pt").to(args.device).eval().requires_grad_(False)
    transform = baseline.img_transform(cfg)
    model_history = model_config["predictor"]["num_frames"]
    started = perf_counter()
    records, batches = evaluate_batches(
        cfg, dataset, model, expert_data, selected, process, transform, model_history, args.batch_size,
    )
    summary = summarize(records, cfg, model_history, perf_counter()-started)
    summary.update(eval_batch_size=args.batch_size, batches=batches)
    with (args.out_dir / FILES[0]).open("x", encoding="utf-8", newline="") as stream:
        fields = [k for k in records[0] if k not in CURVES + WINDOWS] + CURVES + WINDOWS
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    with (args.out_dir / FILES[1]).open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    draw_plots(records, summary, args.out_dir)
    print(f"Saved {len(records)} trajectories to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
