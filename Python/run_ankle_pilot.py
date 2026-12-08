"""Development-only ankle pilot. Does not access held-out test seeds."""
import argparse
import csv
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import experiment_runner as r
import train_ppo_ankle_50hz as ankle
import train_ppo_symmetric_50hz as sym

HERE = Path(__file__).resolve().parent

def ankle_batch(args, folder, cfg, steps, resume=None):
    marker = folder / 'complete.json'
    if marker.exists():
        record = r.read_json(marker)
        result = folder / record['checkpoint']
        if r.sha(result) != record['sha256']:
            raise RuntimeError('Completed checkpoint changed')
        return result
    r.start_batch(folder)
    opts = SimpleNamespace(seed=cfg['seed'], steps=steps, resume=resume,
        initial_std=.15, rollout=2048, epochs=5, minibatch=128, snapshot_every=10,
        standing_time=cfg['standing_time'], max_episode_time=8,
        env=str(args.env), time_scale=args.time_scale, no_graphics=not args.graphics,
        unity_config=cfg, unity_applied_file='applied.json')
    start = time.perf_counter()
    with r.connected(args, folder, cfg) as env:
        r.set_seed(cfg['seed'])
        result = ankle.train(opts, env, root=folder)
    if not result.is_file():
        raise RuntimeError('Training incomplete; preserve the batch before retrying')
    c = torch.load(result, map_location='cpu', weights_only=True)
    target = steps + (int(torch.load(resume,map_location='cpu',weights_only=True)['total_steps']) if resume else 0)
    if c['total_steps'] != target or c['seed'] != cfg['seed'] or c['action_mapping'] != 'ankle_only':
        raise RuntimeError('Checkpoint mismatch')
    r.write_json(marker, dict(checkpoint=result.relative_to(folder).as_posix(),sha256=r.sha(result),total_steps=target,elapsed_seconds=time.perf_counter()-start))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env',type=Path,required=True)
    p.add_argument('--root',type=Path,default=HERE.parent/'diagnostics'/'ankle_pilot_v1')
    p.add_argument('--time-scale',type=float,default=20.)
    p.add_argument('--graphics',action='store_true')
    args=p.parse_args();args.env=args.env.resolve();args.root=args.root.resolve()
    if not args.env.is_file(): p.error('Missing training exe')
    if not np.isfinite(args.time_scale) or args.time_scale<=0: p.error('Invalid time scale')
    r.set_seed(42);ankle.self_test();sym.self_test()
    args.root.mkdir(parents=True,exist_ok=True)
    protocol=dict(version='ankle-pilot-v1',training_seed=42,phases=[dict(steps=30000,tilt=5),dict(steps=100000,tilt=5)],standing=1,rollout=2048,initial_std=.15,gamma=ankle.GAMMA,gae_lambda=ankle.GAE_LAMBDA,eval_seed=9005,eval_tilts=[5,10],eval_episodes=100,build_sha256=r.build_hash(args.env),code_sha256={n:r.sha(HERE/n) for n in ('run_ankle_pilot.py','train_ppo_ankle_50hz.py','train_ppo_symmetric_50hz.py','experiment_runner.py','environment.py','networks.py')},time_scale=args.time_scale,graphics=args.graphics,python=sys.version,torch=str(torch.__version__),numpy=np.__version__)
    manifest=args.root/'protocol.json'
    if manifest.exists():
        if r.read_json(manifest)!=protocol: raise RuntimeError('Pilot protocol changed; choose a new root')
    else: r.write_json(manifest,protocol)
    cfg=r.config(42,tilt=5,standing=1)
    a=ankle_batch(args,args.root/'ankle30k',cfg,30000)
    b=ankle_batch(args,args.root/'ankle130k',cfg,100000,resume=a)
    # A deterministic symmetric wrapper exactly preserves ankle-only actions.
    # No PPO training here; this checkpoint is just for existing checked evaluator.
    r.set_seed(42)
    proxy=args.root/'ankle_eval_proxy.pt'
    marker=args.root/'ankle_eval_proxy.json'
    if marker.exists():
        record=r.read_json(marker)
        if record != dict(source_sha256=r.sha(b),proxy_sha256=r.sha(proxy)):
            raise RuntimeError('Proxy checkpoint changed')
    else:
        model=sym.make_model(.15)
        source_steps=sym.load_ankle(b,model,.08)
        opts=SimpleNamespace(seed=42,initial_std=.15,source_ankle_steps=source_steps,source_ankle_checkpoint=str(b),evaluation_proxy_only=True)
        sym.save_checkpoint(proxy,model,torch.optim.Adam(model.parameters(),lr=sym.LR),opts,0,0)
        r.write_json(marker,dict(source_sha256=r.sha(b),proxy_sha256=r.sha(proxy)))
    # Check deterministic mapping again using the saved checkpoint.
    old=ankle.make_model(.15);old.load_state_dict(torch.load(b,map_location='cpu',weights_only=True)['model_state_dict']);new=r.load_policy(proxy)
    with torch.no_grad():
        x=torch.randn(64,29);a=old.act(x,deterministic=True)[0];c=new.act(x,deterministic=True)[0]
        torch.testing.assert_close(c[:,2],a[:,0],atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(c[:,:2],torch.zeros_like(c[:,:2]))
    for tilt in (5,10):
        result=r.eval_batch(args,args.root/f'eval_tilt{tilt}_1sec',r.config(9005,tilt=tilt,standing=1),100,'ppo',proxy)
        print(f'PILOT +/-{tilt}deg: {result}',flush=True)
    print('ANKLE CHECKPOINT:',b,flush=True)
    print('PILOT DONE:',args.root,flush=True)

if __name__=='__main__': main()
