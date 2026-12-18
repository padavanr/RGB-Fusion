"""Reproduce the tiny in-between model using synthetic joint trajectories only.

Run with the bundled CPU Python and --write to replace the weights in the
runtime module. No pose files, downloads, project directories or GPU needed.
"""

import argparse
import base64
from pathlib import Path
import textwrap

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'mocap' / 'keyframe_motion.py'


def examples(seed, count):
    """Track a minimum-jerk reach with damped joints of varying inertia.

    Time and displacement are normalized to [0,1]. Adjacent reaches supply
    boundary speeds. Proximal joints start the motion, distal joints follow.
    A moving parent contributes an inertial load to the child.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1., 1., (count, 7))
    x[:, 4:6][rng.random((count, 2)) < .55] = -1.
    x[:, 6][rng.random(count) < .6] = 0.
    phase, mass, duration, distance, start, end, parent = x.T
    start, end = start + 1., end + 1.
    seconds = .5 * 4. ** duration
    frequency = (14. + 13. * seconds) / np.sqrt(1. + .4 * mass)
    # The motor command leads the desired pose, especially during fast,
    # coordinated movements. A late wrist drive still trails the upper arm.
    lead = (.06 - .11 * phase) * (1. + .2 * distance) / (.8 + .6 * seconds)
    lead = np.clip(lead, -.20, .20)
    steps = 96
    trajectory = np.zeros((count, steps + 1))
    position = np.zeros(count)
    velocity = start.copy()
    for i, t in enumerate(np.linspace(0., 1., steps + 1)[1:]):
        u = t + 4. * lead * t * (1. - t)
        # Quintic Hermite drive, including nonzero boundary velocities.
        drive = u**3 * (10. - 15. * u + 6. * u**2)
        drive += start * (u - 6.*u**3 + 8.*u**4 - 3.*u**5)
        drive += end * (-4.*u**3 + 7.*u**4 - 3.*u**5)
        acceleration = frequency**2 * (drive - position) - 1.65 * frequency * velocity
        acceleration -= parent * 60. * t * (1. - t) * (1. - 2. * t)
        velocity += acceleration / steps
        position += np.maximum(0., velocity) / steps
        trajectory[:, i + 1] = position
    trajectory /= trajectory[:, -1:]
    return x, trajectory[:, ::4]


def train():
    import torch
    from torch import nn
    torch.manual_seed(2405)
    torch.set_num_threads(1)
    net = nn.Sequential(nn.Linear(7, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(),
                        nn.Linear(16, 6))
    x, y = [torch.as_tensor(a, dtype=torch.float32) for a in examples(1746, 16384)]
    from mocap.keyframe_motion import _basis
    basis = torch.as_tensor(_basis(np.linspace(0., 1., y.shape[1])), dtype=torch.float32)
    optimizer = torch.optim.Adam(net.parameters(), lr=.008)
    for step in range(2200):
        if step in (1500, 1950):
            optimizer.param_groups[0]['lr'] *= .25
        ids = torch.randint(len(x), (256,))
        batch, reference = x[ids], y[ids]
        # Ordered Bezier controls preserve the exact start and end speeds.
        ends = (1. + batch[:, 4:6]) / 8.
        widths = net(batch).softmax(-1) * (1. - ends.sum(-1, keepdim=True))
        controls = torch.cat((ends[:, :1], widths, ends[:, 1:]), -1).cumsum(-1)
        residual = controls @ basis[:, 1:].T - reference
        loss = residual.square().mean() + 2. * residual.diff().square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return [p.detach().numpy().astype('<f2') for p in net.parameters()]


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from mocap import keyframe_motion as motion
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Embed the validated network in the app')
    args = parser.parse_args()
    params = train()
    payload = base64.b64encode(b''.join(p.tobytes() for p in params)).decode('ascii')
    x, truth = examples(7825, 4096)
    t = np.linspace(0., 1., truth.shape[1])
    prediction = motion._controls(x, motion._decode(payload)) @ motion._basis(t).T
    def error(curve):
        return np.sqrt(np.mean((truth - curve)**2))
    smooth = t*t*(3.-2.*t)
    print(f'Normalized RMS error (4096 held-out synthetic motions): '
          f'trained {error(prediction):.6f}, smoothstep {error(smooth):.6f}')
    if not error(prediction) < .5 * error(smooth):
        raise RuntimeError('Model failed validation')
    if args.write:
        source = RUNTIME.read_text(encoding='utf8')
        before, data = source.split('_WEIGHTS = (\n')
        _, after = data.split('\n)\n', 1)
        block = '\n'.join(f"    '{line}'" for line in textwrap.wrap(payload, width=92))
        RUNTIME.write_bytes((before + '_WEIGHTS = (\n' + block + '\n)\n' + after).encode('utf8'))


if __name__ == '__main__':
    main()
