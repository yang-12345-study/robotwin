# Why do most v8(rot 0.3)/v9 policies hover at the pre-grasp point instead of descending?
# Per held-out layout: run the deterministic policy to the end of the episode and record the hover state
# (waypoint, distance / horizontal error to the grasp target, rotation, gripper-bottle contacts, mean |a_z|).
# If it hovers at waypoint 1, take over with a SCRIPTED straight descent to the grasp target (pinocchio IK,
# orientation fixed, through take_action), re-measure the v8 gate, then run the grasp-check tail (close, lift).
# If the scripted descent passes the gate and lifts, the hover pose is a good pre-grasp and the failure is
# the policy not exploring the descent (not a physical block).
# usage: hover_probe.py <out.jsonl> <count> <base_seed> <run_dir> [<run_dir> ...]
# HOVER_VERTICAL=1: the scripted descent only drops in z (no horizontal correction) - tests whether the
# remaining horizontal offset at the hover pose blocks a straight-down descent (fingers hit the bottle).
import os, sys, json, pickle, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from stable_baselines3 import PPO
import phase1_train_v8 as v8
from grasp_check import policy_env, straight, tail, contacts, fp, quiet


def gate(env):
    ee = env._ee_pose()[:3]
    b = fp(env.engine)
    g = b + env.grasp_off
    angle = env._rotation()[1]
    q = env.engine.robot.get_left_arm_jointState() if env._arm() == 'left' else env.engine.robot.get_right_arm_jointState()
    grip = float(q[6])
    dist, horiz = float(np.linalg.norm(ee - g)), float(np.linalg.norm((ee - g)[:2]))
    ok = bool(dist < v8.GRASP_TOL and horiz < v8.HORIZ_TOL and angle < v8.ROT_TOL and grip >= v8.GRIPPER_OPEN)
    return dict(dist=dist, horiz=horiz, rot_deg=float(np.degrees(angle)), gripper=grip, ok=ok,
                disp_xy=float(np.linalg.norm(b[:2] - env.initial_xy)), contacts=contacts(env.engine))


def probe(model, norm, env, seed):
    obs, _ = env.reset(seed=seed)
    e, arm = env.engine, env._arm()
    done = trunc = False
    az, t = [], 0
    while not (done or trunc):
        a, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        obs, _, done, trunc, info = env.step(a)
        t += 1
        if env.waypoint == 1:
            az.append(float(a[2]))
    row = dict(side=arm, reached=bool(info['stage_success']), disturbed=bool(info['disturbed']), steps=t,
               waypoint=int(env.waypoint), steps_at_wp1=len(az),
               mean_action2_at_wp1=float(np.mean(az)) if az else None, hover=gate(env))
    if row['reached'] or env.waypoint != 1 or row['disturbed']:
        return row
    ee = env._ee_pose()[:3]
    drop = (fp(e) + env.grasp_off) - ee
    if os.environ.get('HOVER_VERTICAL') == '1':
        drop[:2] = 0.
    row['scripted_drop'] = drop.tolist()
    row['descent_ik_fails'], row['descent_ik_err'] = straight(e, arm, drop, row['hover']['gripper'])
    row['after_descent'] = gate(env)
    if row['after_descent']['ok']:
        row.update(tail(e, arm, env.initial_height))
    return row


def main():
    out = Path(sys.argv[1]).resolve()
    count, base = int(sys.argv[2]), int(sys.argv[3])
    runs = [str(Path(s).resolve()) for s in sys.argv[4:]]
    models = {}
    for r in runs:
        d = Path(r) / 'phase1'
        models[r] = (PPO.load(d / 'policy.zip', device='cpu'), pickle.load(open(d / 'vecnormalize.pkl', 'rb')),
                     policy_env(r))
    with out.open('a') as f:
        for r in runs:
            done, seed = 0, base
            while done < count:
                t0 = time.time()
                try:
                    row = probe(*models[r], seed)
                except Exception as error:
                    if type(error).__name__ != 'UnStableError':
                        raise
                    seed += 1
                    continue
                row.update(source=Path(r).name, seed=seed, seconds=round(time.time() - t0, 1))
                f.write(json.dumps(row) + '\n')
                f.flush()
                h, a = row['hover'], row.get('after_descent')
                print('ROW', row['source'], seed, row['side'], 'reached', row['reached'], 'wp', row['waypoint'],
                      'hover d %.3f h %.3f rot %.1f c %d az %s' % (h['dist'], h['horiz'], h['rot_deg'], h['contacts'],
                                                                 row['mean_action2_at_wp1']),
                      '| scripted gate', None if a is None else a['ok'],
                      None if a is None else 'd %.3f h %.3f rot %.1f disp %.3f' % (a['dist'], a['horiz'], a['rot_deg'], a['disp_xy']),
                      'lifted', row.get('lifted'), flush=True)
                done += 1
                seed += 1
    for env in {id(m[2]): m[2] for m in models.values()}.values():
        env.close()


if __name__ == '__main__':
    main()
