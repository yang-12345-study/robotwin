import argparse, json
from pathlib import Path
import cv2
import numpy as np
from candidate_generator import generate
from robotwin_env import TASKS, native, read


def record(path, frames):
    path.mkdir()
    h,w = frames[0][1].shape[:2]
    writer = cv2.VideoWriter(str(path/'clip.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 15, (w,h))
    if not writer.isOpened():
        raise RuntimeError('video encoder unavailable')
    try:
        for i,(_,rgb,_) in enumerate(frames):
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(path/f'{i}.png'), bgr):
                raise OSError(path)
            writer.write(bgr)
    finally:
        writer.release()
    np.savez(path/'states.npz', q=[x[0] for x in frames], success=[x[2] for x in frames])


def collect(task, seed, out, horizon=12, factory=native):
    if horizon < 1:
        raise ValueError('positive horizon required')
    out = Path(out).resolve() / f'{task}_{seed}'
    out.mkdir(parents=True, exist_ok=False)
    e = factory(task, seed)
    frames = []
    def capture():
        frames.append((*read(e), bool(e.check_success())))
    try:
        e._take_picture = capture
        capture()
        e.play_once()
        capture()
        record(out/'expert', frames)
        if not e.plan_success or not frames[-1][2]:
            raise RuntimeError('expert failed, retained episode, no paired labels')
    finally:
        e.close_env()
    # Expert joint samples are proposed targets only. Label actual replays.
    end = next(i for i,x in enumerate(frames) if x[2])
    if end < horizon:
        raise ValueError('choose a shorter window')
    cut = end-horizon
    q = np.stack([x[0] for x in frames])
    candidates = generate(q[cut], q[cut+1:end+1], seed)
    outcomes, executed, prefix = {}, {}, None
    for key, chunk in candidates.items():
        e = factory(task, seed)
        try:
            trace = [(*read(e), bool(e.check_success()))]
            for command in np.vstack([q[1:cut+1], chunk]):
                if e.eval_success or e.take_action_cnt >= e.step_lim:
                    break
                e.take_action(command.copy(), action_type='qpos')
                trace.append((*read(e), bool(e.eval_success)))
            record(out/key, trace)
            if len(trace) <= cut+1 or trace[cut][2]:
                raise RuntimeError('invalid prefix')
            state, image, _ = trace[cut]
            if prefix is None:
                prefix = (state, image)
            elif not np.allclose(prefix[0], state, atol=1e-5, rtol=0) or not np.array_equal(prefix[1], image):
                raise RuntimeError('unmatched reset/replay, exclude from comparisons')
            if not trace[-1][2] and len(trace) < end+1:
                raise RuntimeError('timeout censored the window')
            outcomes[key] = trace[-1][2]
            executed[key] = len(trace)-cut-1
        finally:
            e.close_env()
    data = dict(task=task, seed=seed, cut=cut, horizon=horizon, prefix_targets=q[1:cut+1].tolist(),
                candidates={k:v.tolist() for k,v in candidates.items()}, outcomes=outcomes, executed=executed)
    (out/'case.json').write_text(json.dumps(data), encoding='utf8')
    return out

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=TASKS)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--horizon', type=int, default=12)
    p.add_argument('--out', default='cases')
    a = p.parse_args()
    print(collect(a.task, a.seed, a.out, a.horizon))
