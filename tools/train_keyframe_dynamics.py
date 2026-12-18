"""Train the lightweight dynamics head on synthetic reaches, turns and steps.

The targets are heuristics from a reduced balance and damped tracking model,
not a motion library. The runtime has no Torch or file dependencies.
"""
import argparse
import base64
from pathlib import Path
import textwrap

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT/'mocap/keyframe_response.py'


def examples(seed, count):
    rng = np.random.default_rng(seed)
    x = rng.random((count, 6))
    x[:, 1:][rng.random((count,5)) < .32] = 0.
    duration, step, horizontal, vertical, reach, turn = x.T
    duration = np.maximum(.15, 1.5*duration)
    # Approximate 90 cm leg, 65 cm extended arm. Smooth acceleration of the
    # centre of mass gives the support offset h*x''/g for a linear pendulum.
    t = np.linspace(0., 1., 81)
    phase = t**3*(10.-15.*t+6.*t**2)
    accel = 60.*t*(1.-t)*(1.-2.*t)
    swing = .9*horizontal+.055*reach+.07*turn+.24*step
    height = .93-.4*vertical
    offset = height*swing/(9.81*duration**2)
    impulse = np.max(np.abs(offset[:,None]*accel),axis=1)
    lead = impulse/(impulse+.13)
    # Fit the lateral drive by minimizing support error plus a regularizer
    # on acceleration. The support polygon is narrow during single stance.
    arc = np.sin(np.pi*t)**4
    dd = 4.*np.pi**2*(3.*np.sin(np.pi*t)**2-4.*arc)
    support = arc - (height/(9.81*duration**2))[:,None]*dd
    stance = arc*(1.+step[:,None])
    load = (support*stance).sum(1)/((support**2).sum(1)+.06*(arc**2).sum())
    balance = np.clip(.25+.72*load+.19*step+.08*turn,0.,1.)
    # Swing clearance increases with the arc of a longer stride. Limit
    # vertical acceleration on very short steps.
    lift = .9*(1.-np.sqrt(1.-(.5*step)**2))+.026*step+.04*vertical
    lift = np.minimum(lift, .018+9.81*(.42*duration)**2/8.)
    lift = np.clip(lift/.12,0.,1.)
    # Follow the shoulder using a critically damped second-order response.
    # Exact constant-target steps avoid numerical blow-up at slow speeds.
    # Arm counter-swing also follows a stepping leg when the pelvis stays
    # in place in both keyed poses.
    target = np.hypot(.65*reach, .33*turn*np.pi)+.32*swing+.14*vertical+.5*step
    rate = 11.+4.*(1.-turn)
    dt = duration/(len(t)-1)
    decay = np.exp(-dt*rate)
    position = np.zeros(count)
    velocity = np.zeros(count)
    lag = np.zeros(count)
    for progress in phase[1:]:
        goal = target*progress
        error = position-goal
        drive = velocity+rate*error
        position = goal+decay*(error+dt*drive)
        velocity = decay*(velocity-rate*dt*drive)
        lag = np.maximum(lag,abs(position-goal))
    inertia = lag/(lag+.105)
    return x, np.column_stack((lead,lift,balance,inertia))


def train():
    import torch
    from torch import nn
    torch.manual_seed(503)
    torch.set_num_threads(1)
    x, y = [torch.as_tensor(a,dtype=torch.float32) for a in examples(1723, 24576)]
    net = nn.Sequential(nn.Linear(6,16), nn.Tanh(), nn.Linear(16,16), nn.Tanh(), nn.Linear(16,4))
    optimizer = torch.optim.Adam(net.parameters(), lr=.008)
    for epoch in range(3200):
        if epoch in (1900,2800):
            optimizer.param_groups[0]['lr'] *= .25
        ids = torch.randint(len(x),(256,))
        loss = (net(x[ids]*2.-1.)-y[ids]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return base64.b64encode(b''.join(p.detach().numpy().astype('<f2').tobytes()
                                     for p in net.parameters())).decode('ascii')


def main():
    import sys
    sys.path.insert(0,str(ROOT))
    from mocap import keyframe_response as model
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    payload = train()
    x, truth = examples(9614,4096)
    result = model._infer(x,model._decode(payload))
    error = np.sqrt(((result-truth)**2).mean(axis=0))
    print('Held-out synthetic RMS, lead / lift / balance / inertia',error)
    if not (error < .05).all():
        raise ValueError('Dynamics fit failed validation.')
    if args.write:
        before, tail = MODULE.read_text(encoding='utf8').split('_WEIGHTS = (\n')
        _, after = tail.split('\n)\n',1)
        block = '\n'.join(f"    '{line}'" for line in textwrap.wrap(payload, width=92))
        MODULE.write_bytes((before+'_WEIGHTS = (\n'+block+'\n)\n'+after).encode('utf8'))


if __name__ == '__main__':
    main()
