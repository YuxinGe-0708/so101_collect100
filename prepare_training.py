"""Run with the A100 training Python; converts a copy, keeping the source untouched."""
import argparse
import json
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repo-id',default='gyx/so101_pick_bowl_real100_20fps')
    p.add_argument('--expected-episodes',type=int,default=100)
    a=p.parse_args();source=a.source.resolve();output=a.output.resolve()
    if source==output or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError('Source and output must be separate folders')
    # The official converter can replace sibling _old/_v30 folders: require fresh paths.
    for path in (output,output.with_name(output.name+'_old'),output.with_name(output.name+'_v30')):
        if path.exists():raise FileExistsError(f'Choose a new output folder: {path}')
    info=json.loads((source/'meta/info.json').read_text())
    if info['total_episodes']!=a.expected_episodes:
        raise ValueError(f'Expected {a.expected_episodes} saved episodes, found {info["total_episodes"]}')
    for index in range(info['total_episodes']):
        record=json.loads((source/f'quality/episode_{index:06d}.json').read_text(encoding='utf-8'))
        assert record['human_confirmed_success'] and record['quality']['passed'] and record['status']=='verified'
    from lerobot.scripts.convert_dataset_v21_to_v30 import convert_dataset
    shutil.copytree(source,output)
    convert_dataset(a.repo_id,root=output,push_to_hub=False)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset=LeRobotDataset(a.repo_id,root=output,video_backend='pyav')
    first=dataset[0]
    keys=('observation.state','action','observation.images.base_0_rgb','observation.images.left_wrist_0_rgb')
    for key in keys:
        if key not in first:raise ValueError('Training sample lacks '+key)
    if tuple(first['action'].shape)!=(6,):raise ValueError('Expected six-dimensional actions')
    result={'source_preserved':str(source),'training_root':str(output),'episodes':dataset.num_episodes,
            'frames':dataset.num_frames,'training_sample_shapes':{k:list(first[k].shape) for k in keys},
            'sample_decode_verified':True,
            'next_step':'Split by whole original episodes; recompute normalization from training split before PI05 fine-tuning.'}
    (output/'TRAINING_HANDOFF.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
