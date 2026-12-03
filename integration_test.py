"""Synthetic recording/file-format QA; no motors, cameras, or GPU inference."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from collect_so101 import open_dataset, verify_episode, write_json
from quality_core import CAMERAS, EpisodeQuality
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--training-python',default=sys.executable);a=p.parse_args()
    base=a.output.resolve();base.mkdir(parents=True,exist_ok=False)
    c={'fps':30,'width':640,'height':480,'task':'Pick the cube and place it into the bowl.',
       'leader_id':'synthetic_leader','follower_id':'synthetic_follower','dataset_repo_id':'gyx/synthetic_format_qa',
       'dataset_root':str(base/'raw'),'target_episodes':2}
    ds=open_dataset(c);ds.stop_image_writer()
    ds=open_dataset(c)  # Resume before any accepted recording.
    assert ds.num_episodes==0
    # Write and discard an unsaved take before recording a good episode.
    def frame(i):
        yy,xx=np.mgrid[:c['height'],:c['width']]
        image=np.stack([(xx+i)%255,(yy*3+i)%255,np.full_like(xx,i%255)],axis=-1).astype(np.uint8)
        return {'observation.state':np.array([0,1,2,3,4,20],np.float32),
                'action':np.array([1,2,3,4,5,30],np.float32),
                **{'observation.images.'+name:image.copy() for name in CAMERAS}}
    ds.add_frame(frame(0),task=c['task']);ds._wait_image_writer();ds.clear_episode_buffer()
    assert ds.num_episodes==0
    for index in range(2):
        q=EpisodeQuality()
        for i in range(100):
            ds.add_frame(frame(i+index),task=c['task'])
            q.add(100+i/30,100+i/30+.001,[0,1,2,3,4,20],[1,2,3,4,5,30],{name:i for name in CAMERAS})
        assert q.report()['passed']
        ds.save_episode()
        assets=verify_episode(ds.root,ds.meta.info,index,100)
        write_json(ds.root/f'quality/episode_{index:06d}.json',{'human_confirmed_success':True,
            'status':'verified','quality':q.report(),'asset_verification':assets})
        ds.stop_image_writer();ds=open_dataset(c)
        assert ds.num_episodes==index+1
    ds.stop_image_writer()
    # This child imports the actual training environment, not the vendor snapshot.
    subprocess.run([a.training_python,str(Path(__file__).with_name('prepare_training.py')),
        '--source',str(base/'raw'),'--output',str(base/'train'),
        '--repo-id',c['dataset_repo_id'],'--expected-episodes','2'],check=True)
    report={'synthetic_only':True,'physical_hardware_used':False,'empty_resume_passed':True,
            'discard_and_resume_passed':True,'recorded_episodes':2,'video_and_parquet_frames':200,'resolution':[640,480],
            'server_v3_conversion_and_image_decode_passed':True}
    write_json(base/'integration_result.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
