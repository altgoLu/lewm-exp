"""Run the pretrained Push-T world model on CPU with simulator frames."""

import argparse
import json
import re
import time
from pathlib import Path

import gymnasium as gym
import stable_pretraining as spt
import stable_worldmodel  # Registers the Push-T environment.
import torch
from hydra.utils import instantiate
from torchvision.transforms import v2

from jepa import JEPA
from module import ARPredictor, Embedder, MLP


DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / ".venv/checkpoints/lewm-pusht"
VIT_PARAMETER_NAMES = {
    "attention.attention.query": "attention.q_proj",
    "attention.attention.key": "attention.k_proj",
    "attention.attention.value": "attention.v_proj",
    "attention.output.dense": "attention.o_proj",
    "intermediate.dense": "mlp.fc1",
    "output.dense": "mlp.fc2",
}


def load_model(config, weights):
    def arguments(name):
        return {key: value for key, value in config[name].items() if key != "_target_"}

    def projector(name):
        options = arguments(name)
        options["norm_fn"] = torch.nn.BatchNorm1d
        return MLP(**options)

    model = JEPA(
        encoder=instantiate(config["encoder"]),
        predictor=ARPredictor(**arguments("predictor")),
        action_encoder=Embedder(**arguments("action_encoder")),
        projector=projector("projector"),
        pred_proj=projector("pred_proj"),
    )
    expected_keys = set(model.state_dict())
    state = torch.load(weights, map_location="cpu", weights_only=True)
    converted = {}
    for key, value in state.items():
        match = re.fullmatch(r"encoder\.encoder\.layer\.(\d+)\.(.+)\.(weight|bias)", key)
        if key not in expected_keys and match:
            layer, name, kind = match.groups()
            key = f"encoder.layers.{layer}.{VIT_PARAMETER_NAMES.get(name, name)}.{kind}"
        if key in converted:
            raise ValueError(f"Duplicate checkpoint parameter: {key}")
        converted[key] = value
    model.load_state_dict(converted, strict=True)
    return model.eval()


def collect_frames(history, size, seed):
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(**spt.data.dataset_stats.ImageNet),
        v2.Resize((size, size)),
    ])
    env = gym.make("swm/PushT-v1", render_mode="rgb_array")
    try:
        env.reset(seed=seed)
        env.action_space.seed(seed)
        frames = [transform(env.render())]
        for _ in range(history - 1):
            for _ in range(5):
                _, _, terminated, truncated, _ = env.step(env.action_space.sample())
                if terminated or truncated:
                    raise RuntimeError("Push-T episode ended before enough frames were collected.")
            frames.append(transform(env.render()))
    finally:
        env.close()
    return torch.stack(frames)[None, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Directory containing config.json and weights.pt.")
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    config_path = options.checkpoint_dir / "config.json"
    weights_path = options.checkpoint_dir / "weights.pt"
    for path in (config_path, weights_path):
        if not path.is_file():
            parser.error(f"Checkpoint file not found: {path}")

    torch.set_num_threads(4)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model = load_model(config, weights_path)
    history = config["predictor"]["num_frames"]
    pixels = collect_frames(history, config["encoder"]["image_size"], options.seed)
    # A zero input in normalized action space tests rollout without dataset statistics.
    actions = torch.zeros(1, 1, history + 2, config["action_encoder"]["input_dim"])
    start = time.perf_counter()
    with torch.inference_mode():
        rollout = model.rollout({"pixels": pixels}, actions, history_size=history)
    elapsed = time.perf_counter() - start
    prediction = rollout["predicted_emb"][:, :, history:]
    expected_shape = (1, 1, 3, config["pred_proj"]["output_dim"])
    if prediction.shape != expected_shape or not torch.isfinite(prediction).all().item():
        raise RuntimeError(f"Invalid model prediction: shape={tuple(prediction.shape)}")
    print(f"Push-T CPU inference: history={history}, prediction={tuple(prediction.shape)}, "
          f"elapsed={elapsed:.3f}s")


if __name__ == "__main__":
    main()
