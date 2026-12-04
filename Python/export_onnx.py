"""Export the trained symmetric PPO actor to a standalone Unity ONNX model.
Run alongside the original networks.py in the existing Python environment.
"""
import argparse
from pathlib import Path
import os
import tempfile

import numpy as np
import torch
from torch import nn
from networks import ActorCritic


class LandingPolicy(nn.Module):
    """[1, 29] observation -> [1, 6] deterministic symmetric actions."""
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, observation):
        action = torch.tanh(self.actor(observation))
        return torch.cat((action, action), dim=-1)


def load_policy(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    expected = dict(algorithm='PPO', obs_size=29, policy_action_size=3,
                    env_action_size=6, action_mapping='symmetric')
    for key, value in expected.items():
        if ckpt.get(key) != value:
            raise ValueError(f'Invalid checkpoint: {key}={ckpt.get(key)!r}; expected {value!r}')
    model = ActorCritic(obs_size=29, action_size=3, hidden_size=128)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()
    if not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise ValueError('Checkpoint contains non-finite parameters')
    return model, LandingPolicy(model.actor).eval(), ckpt


def make_probes():
    generator = torch.Generator().manual_seed(123)
    # Numerical coverage, not an evaluation of the landing environment.
    random_obs = torch.randn(256, 29, generator=generator)
    initial_obs = torch.zeros(41, 29)
    tilt = torch.linspace(-20, 20, 41) * (torch.pi / 180)
    initial_obs[:, 0] = 0.65
    initial_obs[:, 2] = tilt.sin()
    initial_obs[:, 3] = tilt.cos()
    standing_obs = initial_obs.clone()
    standing_obs[:, 0] = 0.5
    standing_obs[:, 25:27] = 1
    standing_obs[:, 27] = torch.linspace(0, 1, 41)
    standing_obs[:, 28] = torch.linspace(0.05, 0.8, 41)
    return torch.cat((torch.zeros(1, 29), random_obs, initial_obs, standing_obs))


@torch.no_grad()
def check_pytorch(model, policy, probes):
    action3, _, _, _ = model.act(probes, deterministic=True)
    expected = torch.cat((action3, action3), dim=-1)
    actual = policy(probes)
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
    return expected.numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('SDLandingPolicy.onnx'))
    args = p.parse_args()
    if args.output.suffix.lower() != '.onnx':
        p.error('--output must have the .onnx extension')
    if not args.checkpoint.is_file():
        p.error(f'Checkpoint not found: {args.checkpoint}')
    if args.output.resolve() == args.checkpoint.resolve():
        p.error('Output must not overwrite the checkpoint')
    import onnx
    import onnxruntime as ort

    torch.set_num_threads(2)
    model, policy, ckpt = load_policy(args.checkpoint)
    probes = make_probes()
    expected = check_pytorch(model, policy, probes)
    print(f'Checkpoint: {args.checkpoint.resolve()}')
    print(f'Total symmetric steps: {ckpt.get("total_steps")}')
    print(f'Source ankle steps: {ckpt.get("config", {}).get("source_ankle_steps")}')
    print('PASS: deterministic PyTorch action and export wrapper agree')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        temp_path = Path(tmp) / 'policy.onnx'
        # Fixed batch size of 1, simple ONNX opset 13 for Unity inference.
        with torch.no_grad():
            torch.onnx.export(policy, torch.zeros(1, 29, dtype=torch.float32),
                              str(temp_path), input_names=['observation'],
                              output_names=['action'], opset_version=13,
                              do_constant_folding=True, dynamo=False)
        graph = onnx.load(str(temp_path))
        onnx.checker.check_model(graph, full_check=True)
        session = ort.InferenceSession(str(temp_path), providers=['CPUExecutionProvider'])
        inputs, outputs = session.get_inputs(), session.get_outputs()
        assert len(inputs) == 1 and inputs[0].name == 'observation'
        assert inputs[0].shape == [1, 29] and inputs[0].type == 'tensor(float)'
        assert len(outputs) == 1 and outputs[0].name == 'action'
        assert outputs[0].shape == [1, 6] and outputs[0].type == 'tensor(float)'
        actual = np.concatenate([session.run(['action'], {'observation': row[None, :]})[0]
                                 for row in probes.numpy()], axis=0)
        if not np.isfinite(actual).all() or np.max(np.abs(actual)) > 1.000001:
            raise RuntimeError('Invalid ONNX actions')
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(actual[:, :3], actual[:, 3:], rtol=0, atol=1e-7)
        print(f'PASS: ONNX Runtime parity on {len(probes)} probe observations')
        print(f'Max absolute error: {np.max(np.abs(actual - expected)):.9g}')
        # Publish only after all validation checks pass.
        os.replace(temp_path, args.output)
    print('Input: observation [1, 29], float32')
    print('Output: action [1, 6], float32')
    print(f'Saved: {args.output.resolve()} ({args.output.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
