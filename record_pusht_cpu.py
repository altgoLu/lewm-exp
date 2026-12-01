"""Record a CPU-only LeWorldModel Push-T planning demo."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision.transforms import v2


@torch.inference_mode()
def record(args):
    sys.path.insert(0, str(args.project))
    from infer import gym, load_model, spt

    torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(args.seed)
    checkpoint = args.project / ".venv/checkpoints/lewm-pusht"
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    model = load_model(config, checkpoint / "weights.pt")
    size = config["encoder"]["image_size"]
    history_size = config["predictor"]["num_frames"]
    transform = v2.Compose([
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(**spt.data.dataset_stats.ImageNet), v2.Resize((size, size)),
    ])
    env = gym.make("swm/PushT-v1", render_mode="rgb_array")
    frames = []
    try:
        start = np.array([208., 245., 260., 245., np.pi / 2, 0., 0.])
        # Use a short reachable goal from the simulator. This trajectory is
        # used only to generate the goal image, never as a planner candidate.
        env.reset(seed=args.seed, options={"state": start})
        for _ in range(8):
            observation, *_ = env.step(np.array([0.65, 0.0], dtype=np.float32))
        goal_state = observation["state"].copy()
        goal_state[-2:] = 0
        env.reset(seed=args.seed, options={"state": start, "goal_state": goal_state})
        goal_rgb = env.unwrapped._goal.copy()

        def encode(rgb):
            return model.encode({"pixels": transform(rgb)[None, None]})["emb"][0, 0]

        def capture():
            rgb = env.render().copy()
            left = Image.fromarray(rgb).resize((256, 256))
            right = Image.fromarray(goal_rgb).resize((256, 256))
            panel = Image.new("RGB", (512, 282), "#eef1f5")
            panel.paste(left, (0, 26))
            panel.paste(right, (256, 26))
            draw = ImageDraw.Draw(panel)
            draw.text((12, 7), "LeWorldModel rollout", fill="#263240")
            draw.text((268, 7), "Goal", fill="#263240")
            frames.append(panel)
            return rgb

        goal = encode(goal_rgb)
        first = encode(capture())
        history = deque([first] * history_size, maxlen=history_size)
        past = deque([torch.zeros(2).repeat(5) for _ in range(history_size - 1)],
                     maxlen=history_size - 1)
        horizon, samples, elites = 2, 64, 8
        mean = torch.tensor([0.5, 0.0]).repeat(horizon, 1)
        success = False
        for _ in range(args.blocks):
            std = torch.full_like(mean, 0.40)
            fixed = torch.stack(list(past))
            for _ in range(4):
                candidates = (mean + std * torch.randn(
                    samples, horizon, 2, generator=rng)).clamp(-1, 1)
                # Constrain this short demo to a straight pushing lane.
                candidates[..., 0].clamp_(0.25, 0.85)
                candidates[..., 1].clamp_(-0.08, 0.08)
                candidates[0] = mean
                raw = candidates.repeat(1, 1, 5)
                actions = torch.cat((fixed.expand(samples, -1, -1), raw), dim=1)
                # Training-data statistics are unavailable. Approximate raw
                # relative actions by a zero-mean scale of 0.5 per coordinate.
                embedded_actions = model.action_encoder(actions / 0.5)
                state = torch.stack(list(history)).expand(samples, -1, -1)
                for step in range(horizon):
                    pred = model.predict(
                        state, embedded_actions[:, step:step + history_size]
                    )[:, -1:]
                    state = torch.cat((state[:, 1:], pred), dim=1)
                cost = (state[:, -1] - goal).square().mean(dim=-1)
                best = candidates[cost.topk(elites, largest=False).indices]
                mean = best.mean(dim=0)
                std = best.std(dim=0, unbiased=False).clamp_min(0.12)
                action = best[0, 0].clone()
            for _ in range(5):
                _, _, success, truncated, _ = env.step(action.numpy())
                rgb = capture()
                if success or truncated:
                    break
            print(f"Block {len(frames) // 5}: action={action.tolist()}, goal={success}",
                  flush=True)
            if success or truncated:
                break
            history.append(encode(rgb))
            past.append(action.repeat(5))
            mean = torch.cat((mean[1:], torch.tensor([[0.5, 0.0]])), dim=0)
        durations = [100] * len(frames)
        durations[-1] = 1300
        frames[0].save(args.output, save_all=True, append_images=frames[1:],
                       duration=durations, loop=0)
        print(f"Saved {len(frames)} frames to {args.output}; goal reached: {success}")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("D:/LeWorld"))
    parser.add_argument("--output", type=Path, default=Path("pusht-cpu.gif"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--blocks", type=int, default=15)
    record(parser.parse_args())
