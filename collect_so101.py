"""SO-ARM101 leader/follower demonstration collection, manufacturer LeRobot 0.3.4."""
from __future__ import annotations

import argparse
from datetime import datetime
import functools
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import zlib

BASE = Path(__file__).resolve().parent
# Support double-click launch of a Conda environment on Windows without activating a shell.
_dll_directory = None
if sys.platform=='win32':
    library=Path(sys.prefix)/'Library'
    if (library/'bin').is_dir():
        os.environ['PATH']=str(library/'bin')+os.pathsep+os.environ.get('PATH','')
        _dll_directory=os.add_dll_directory(str(library/'bin'))
    for key,folder in [('TCL_LIBRARY','tcl8.6'),('TK_LIBRARY','tk8.6')]:
        if (library/'lib'/folder).is_dir():os.environ[key]=str(library/'lib'/folder)
sys.path.insert(0, str(BASE/'lerobot/src'))
from quality_core import CAMERAS, JOINTS, EpisodeQuality, target_reached


def read_settings():
    return json.loads((BASE/'settings.json').read_text(encoding='utf-8-sig'))


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def configure():
    from serial.tools import list_ports
    c = read_settings()
    print('\nDetected serial ports:')
    for p in list_ports.comports():
        print(f'  {p.device}: {p.description}')
    def ask(name, default):
        return input(f'{name} [{default}]: ').strip() or str(default)
    c['leader_port'] = ask('Leader COM port', c['leader_port'] or 'COM22').upper()
    c['follower_port'] = ask('Follower COM port', c['follower_port'] or 'COM8').upper()
    if c['leader_port'] == c['follower_port']:
        raise ValueError('Leader and follower must use different COM ports')
    c['front_camera'] = int(ask('Front camera index', c['front_camera']))
    c['wrist_camera'] = int(ask('Wrist camera index', c['wrist_camera']))
    if c['front_camera'] == c['wrist_camera']:
        raise ValueError('Front and wrist cameras must use different indices')
    c['dataset_root'] = ask('Dataset folder', c['dataset_root'])
    write_json(BASE/'settings.json', c)
    print('Saved settings.json. Next: 02_calibrate.cmd')


def build_devices(c, cameras=True):
    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    if not c['leader_port'] or not c['follower_port']:
        raise ValueError('Run 01_configure.cmd first')
    camera_configs = {}
    if cameras:
        for name, index in zip(CAMERAS, (c['front_camera'], c['wrist_camera'])):
            camera_configs[name] = OpenCVCameraConfig(index_or_path=int(index), fps=c.get('camera_fps',c['fps']),
                                                      width=c['width'], height=c['height'])
    follower = SO101Follower(SO101FollowerConfig(port=c['follower_port'], id=c['follower_id'],
        calibration_dir=BASE/'calibration/follower', cameras=camera_configs, use_degrees=False))
    leader = SO101Leader(SO101LeaderConfig(port=c['leader_port'], id=c['leader_id'],
        calibration_dir=BASE/'calibration/leader', use_degrees=False))
    return follower, leader


def disconnect_device(device):
    """Release the local serial handle even when the USB connection has failed."""
    bus=device.bus
    try:
        if bus.is_connected:bus.disconnect()
    except Exception as error:
        logging.warning('Device disconnect failed; closing local serial handle: %s',error)
    finally:
        handler=bus.port_handler
        serial_port=getattr(handler,'ser',None)
        try:
            if serial_port is not None and serial_port.is_open:serial_port.close()
        except Exception as error:
            logging.warning('Serial handle close failed: %s',error)
        handler.is_open=False
        handler.is_using=False


def calibrate(which):
    from serial import SerialException
    follower, leader = build_devices(read_settings(), cameras=False)
    devices = [('LEADER',leader), ('FOLLOWER',follower)]
    for name, device in devices:
        if which != 'both' and name.lower() != which:
            continue
        print(f'\n=== {name} CALIBRATION ===')
        try:
            device.connect(calibrate=False)
            device.calibrate()
        except SerialException as error:
            details=BASE/'calibration/last_error.txt'
            details.parent.mkdir(parents=True,exist_ok=True)
            details.write_text(traceback.format_exc(),encoding='utf-8')
            print(f'\n{name} serial communication failed on {device.config.port}: {error}')
            print('Close this window, reconnect the arm USB cable, then run 02_calibrate.cmd again.')
            print(f'Details saved to {details}')
            raise SystemExit(1) from None
        finally:
            disconnect_device(device)
    print('\nCalibration finished. Files saved in calibration/. Next: 03_collect.cmd')


def feature_schema(c):
    return {'observation.state': {'dtype':'float32','shape':(6,), 'names':[x+'.pos' for x in JOINTS]},
            'action': {'dtype':'float32','shape':(6,), 'names':[x+'.pos' for x in JOINTS]},
            **{'observation.images.'+name: {'dtype':'video','shape':(c['height'],c['width'],3),
                                          'names':['height','width','channels']} for name in CAMERAS}}


def compatible(c, recorded):
    fields = ('task','fps','width','height','leader_id','follower_id','dataset_repo_id')
    for field in fields:
        if c[field] != recorded[field]:
            raise ValueError(f'Existing dataset differs in {field}; select a new dataset folder')


def open_dataset(c):
    import lerobot.datasets.lerobot_dataset as module
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    # H.264 is widely playable on Windows; CRF 18 preserves small object detail.
    module.encode_video_frames = functools.partial(module.encode_video_frames, vcodec='h264', crf=18, g=15)
    root = Path(c['dataset_root']).expanduser().resolve()
    schema = feature_schema(c)
    if (root/'meta/info.json').exists():
        if not (root/'quality/collection_config.json').exists():
            raise ValueError('Dataset was not created by this collector; select a new folder')
        compatible(c, json.loads((root/'quality/collection_config.json').read_text(encoding='utf-8')))
        from lerobot.datasets.utils import load_info
        info = load_info(root)  # Restores JSON feature shapes as tuples for vendor validation.
        for journal in (root/'quality').glob('pending_*.json'):
            if json.loads(journal.read_text(encoding='utf-8')).get('status')!='completed':
                raise ValueError(f'Previous save was interrupted: {journal.name}. Keep the data folder for repair; do not overwrite it.')
        for k,v in schema.items():
            observed=info['features'][k]
            if observed['dtype']!=v['dtype'] or tuple(observed['shape'])!=tuple(v['shape']):
                raise ValueError('Dataset feature mismatch: '+k)
        if info['total_episodes']:
            # Metadata completeness is checked before recording resumes.
            for i in range(info['total_episodes']):
                p=root/f'quality/episode_{i:06d}.json'
                if not p.exists() or not json.loads(p.read_text())['quality']['passed']:
                    raise ValueError(f'Episode {i} has no verified quality record. Run 04_audit.cmd.')
            ds = LeRobotDataset(c['dataset_repo_id'], root=root, video_backend='pyav')
            ds.start_image_writer(num_processes=0, num_threads=8)
        else:
            # The vendor loader assumes at least one Parquet file. Reopen an empty
            # recording without deleting its directory or downloading from the Hub.
            meta=LeRobotDatasetMetadata.__new__(LeRobotDatasetMetadata)
            meta.root=root;meta.repo_id=c['dataset_repo_id'];meta.revision=module.CODEBASE_VERSION
            meta.info=info;meta.tasks={};meta.task_to_task_index={};meta.episodes={}
            meta.episodes_stats={};meta.stats={}
            ds=LeRobotDataset.__new__(LeRobotDataset)
            ds.meta=meta;ds.repo_id=meta.repo_id;ds.root=root;ds.revision=None;ds.tolerance_s=1e-4
            ds.image_writer=None;ds.batch_encoding_size=1;ds.episodes_since_last_encoding=0
            ds.episodes=None;ds.hf_dataset=ds.create_hf_dataset();ds.image_transforms=None
            ds.delta_timestamps=None;ds.delta_indices=None;ds.episode_data_index=None;ds.video_backend='pyav'
            ds.episode_buffer=ds.create_episode_buffer();ds.start_image_writer(0,8)
    else:
        ds = LeRobotDataset.create(c['dataset_repo_id'], fps=c['fps'], root=root, robot_type='so101_follower',
            features=schema, use_videos=True, image_writer_processes=0, image_writer_threads=8, video_backend='pyav')
        write_json(root/'quality/collection_config.json', c)
    return ds


def verify_episode(root, info, index, expected_frames):
    import av
    import numpy as np
    import pyarrow.parquet as pq
    root=Path(root)
    values={'episode_index':index, 'episode_chunk':index//info['chunks_size']}
    parquet=root/info['data_path'].format(**values)
    table=pq.read_table(parquet)
    if table.num_rows!=expected_frames:
        raise ValueError(f'Parquet frame count mismatch: {index}')
    if table['frame_index'].to_pylist()!=list(range(expected_frames)):
        raise ValueError(f'Frame sequence mismatch: {index}')
    if table['episode_index'].to_pylist()!=[index]*expected_frames:
        raise ValueError(f'Episode identifiers mismatch: {index}')
    if not np.allclose(table['timestamp'].to_numpy(),np.arange(expected_frames)/info['fps'],atol=1e-4):
        raise ValueError(f'Timestamp sequence mismatch: {index}')
    for key in ('observation.state','action'):
        vector=np.asarray(table[key].to_pylist())
        if vector.shape!=(expected_frames,6) or not np.isfinite(vector).all():
            raise ValueError(f'Invalid {key}: {index}')
    videos={}
    for key in ('observation.images.'+n for n in CAMERAS):
        p=root/info['video_path'].format(video_key=key,**values)
        count=0
        with av.open(str(p)) as container:
            for frame in container.decode(video=0):
                if (frame.height,frame.width,3)!=tuple(info['features'][key]['shape']):
                    raise ValueError(f'Video resolution mismatch: {key}')
                count+=1
        if count!=expected_frames:
            raise ValueError(f'Video frame count mismatch: {key} {count}!={expected_frames}')
        videos[key]={'frames':count,'bytes':p.stat().st_size}
    return {'parquet_frames':expected_frames,'videos':videos}


class Collector:
    def __init__(self,c,follower,leader,dataset):
        import tkinter as tk
        from tkinter import ttk
        self.tk=tk;self.c=c;self.follower=follower;self.leader=leader;self.ds=dataset
        self.mode='ready';self.quality=EpisodeQuality(fps=c['fps']);self.closed=False
        self.started=0.;self.next_tick=time.perf_counter();self.last_preview=0.;self.last_status=0.
        self.root=tk.Tk();self.root.title('SO101 示范采集 / 目标 100 条')
        self.message=tk.StringVar(value='摆好物体与起始姿态，按空格开始；主臂现在控制从臂。')
        self.status=tk.StringVar()
        ttk.Label(self.root,textvariable=self.status,font=('Microsoft YaHei',13)).pack(padx=12,pady=8)
        images=ttk.Frame(self.root);images.pack();self.image_labels={}
        for name,label in zip(CAMERAS,('前置 / base_0_rgb','腕部 / left_wrist_0_rgb')):
            panel=ttk.Frame(images);panel.pack(side='left',padx=6)
            ttk.Label(panel,text=label).pack();view=ttk.Label(panel);view.pack();self.image_labels[name]=view
        ttk.Label(self.root,textvariable=self.message,wraplength=920).pack(padx=12,pady=12)
        buttons=ttk.Frame(self.root);buttons.pack(pady=10)
        for text,command in [('空格 开始/结束',self.toggle),('S 成功并保存',self.save),('R 丢弃重录',self.discard),('Q 退出',self.close)]:
            ttk.Button(buttons,text=text,command=command,takefocus=False).pack(side='left',padx=5)
        for key,fn in [('<space>',self.toggle),('s',self.save),('S',self.save),
                       ('r',self.discard),('R',self.discard),('q',self.close),('Q',self.close)]:
            self.root.bind(key,lambda e,f=fn:(f(),'break')[-1])
        self.root.protocol('WM_DELETE_WINDOW',self.close)
        self.root.focus_set()
        self.root.after(1,self.tick)

    def toggle(self):
        if target_reached(self.ds.num_episodes,self.c['target_episodes']):return
        if self.mode=='ready':
            self.quality=EpisodeQuality(fps=self.c['fps']);self.started=time.perf_counter();self.mode='recording'
            self.next_tick=time.perf_counter()
            self.message.set('正在录制。完成放碗并松开、稳定约2秒后按 S 保存；失败按 R 丢弃。')
        elif self.mode=='recording':
            self.mode='review';self.message.set('录制已结束：确认成功按 S 保存，失败或动作不好按 R 丢弃。复位动作不会录入。')

    def discard(self):
        if self.mode not in ('recording','review'):return
        self.ds._wait_image_writer()  # Finish queued PNG writes before removing this unsaved take.
        self.ds.clear_episode_buffer()
        with (self.ds.root/'quality/discarded_attempts.jsonl').open('a',encoding='utf-8') as out:
            out.write(json.dumps({'time':datetime.now().isoformat(),'next_episode':self.ds.num_episodes,
                                  'quality':self.quality.report()},ensure_ascii=False)+'\n')
        self.mode='ready';self.quality=EpisodeQuality(fps=self.c['fps'])
        self.message.set('已丢弃，不计入100条。复位后按空格重新录制。')

    def save(self):
        if self.mode not in ('recording','review'):return
        self.mode='review';report=self.quality.report()
        if not report['passed']:
            self.message.set('当前条数据质量不通过，按 R 重录：'+'; '.join(report['reasons']))
            self.update_status()
            return
        index=self.ds.num_episodes;self.mode='saving'
        self.message.set('正在编码并核对两路视频，请等待保存完成……');self.root.update_idletasks()
        try:
            # A pending record makes interrupted/partial saves explicit on the next audit.
            record={'episode_index':index,'saved_at':datetime.now().isoformat(),'human_confirmed_success':True,
                    'task':self.c['task'],'quality':report,'timing':self.quality.frames,'status':'saving'}
            write_json(self.ds.root/f'quality/pending_{index:06d}.json',record)
            self.ds.save_episode()
            record['asset_verification']=verify_episode(self.ds.root,self.ds.meta.info,index,report['frames'])
            record['status']='verified'
            write_json(self.ds.root/f'quality/episode_{index:06d}.json',record)
            # Keep the pending journal as an audit trail; its completed field avoids ambiguity.
            write_json(self.ds.root/f'quality/pending_{index:06d}.json',{'status':'completed','episode_index':index})
            self.mode='ready';self.quality=EpisodeQuality(fps=self.c['fps'])
            if target_reached(self.ds.num_episodes,self.c['target_episodes']):
                self.message.set(f'已完成 {self.ds.num_episodes} 条，每条视频与动作均已核对。按 Q 退出。')
            else:self.message.set(f'已保存 {self.ds.num_episodes}/{self.c["target_episodes"]} 条。复位后按空格继续。')
        except Exception:
            self.fail()
        self.next_tick=time.perf_counter()+1/self.c['fps']

    def preview(self,obs):
        from PIL import Image,ImageTk
        for name in CAMERAS:
            image=Image.fromarray(obs[name]);image.thumbnail((448,336))
            photo=ImageTk.PhotoImage(image)
            self.image_labels[name].configure(image=photo);self.image_labels[name].image=photo

    def update_status(self):
        report=self.quality.report()
        self.status.set(f'已保存 {self.ds.num_episodes}/{self.c["target_episodes"]} | {self.mode} | '
                        f'{report["frames"]} 帧 | 实际 {report["actual_duration_s"]:.1f}秒 | '
                        f'{report["effective_fps"]:.1f}/{self.c["fps"]} FPS')

    def tick(self):
        if self.closed:return
        import numpy as np
        now=time.perf_counter()
        if now<self.next_tick:
            self.root.after(max(1,int((self.next_tick-now)*1000)),self.tick);return
        try:
            observation_time=time.perf_counter();obs=read_current_observation(self.follower)
            requested=self.leader.get_action()
            command_time=time.perf_counter();sent=self.follower.send_action(requested)
            for name in CAMERAS:
                if obs[name].shape!=(self.c['height'],self.c['width'],3) or obs[name].dtype!=np.uint8:
                    raise ValueError(f'Camera {name} must deliver RGB uint8 {self.c["width"]}x{self.c["height"]}')
            if self.mode=='recording':
                state=np.array([obs[j+'.pos'] for j in JOINTS],dtype=np.float32)
                action=np.array([sent[j+'.pos'] for j in JOINTS],dtype=np.float32)
                signatures={name:zlib.crc32(obs[name][::8,::8].copy().tobytes()) for name in CAMERAS}
                self.quality.add(observation_time,command_time,state.tolist(),action.tolist(),signatures)
                frame={'observation.state':state,'action':action,
                       **{'observation.images.'+name:obs[name] for name in CAMERAS}}
                self.ds.add_frame(frame,task=self.c['task'])
                if time.perf_counter()-self.started>=self.c['maximum_episode_seconds']:self.toggle()
            if now-self.last_preview>=1/self.c.get('preview_fps',5):
                self.preview(obs);self.last_preview=now
            if now-self.last_status>=.20:
                self.update_status()
                self.last_status=now
        except Exception:
            self.fail();return
        self.next_tick+=1/self.c['fps']
        # Do not create a burst of catch-up commands after a slow camera frame.
        if self.next_tick<time.perf_counter():self.next_tick=time.perf_counter()
        self.root.after(max(1,int((self.next_tick-time.perf_counter())*1000)),self.tick)

    def fail(self):
        from tkinter import messagebox
        error=traceback.format_exc();print(error)
        (self.ds.root/'quality/last_error.txt').write_text(error,encoding='utf-8')
        messagebox.showerror('采集停止',error[-1600:]+'\n已保存的示范保留。',parent=self.root)
        self.close()

    def close(self):
        if self.closed:return
        self.closed=True
        self.root.destroy()


def read_current_observation(follower):
    """Read measured joints and recent camera frames without serial frame waits."""
    positions=follower.bus.sync_read('Present_Position')
    observation={name+'.pos':value for name,value in positions.items()}
    for name,camera in follower.cameras.items():
        observation[name]=camera.read_latest(max_age_ms=150)
    return observation


def collect():
    c=read_settings()
    info_path=Path(c['dataset_root'])/'meta/info.json'
    if info_path.exists():
        info=json.loads(info_path.read_text())
        if target_reached(info['total_episodes'],c['target_episodes']):
            print(f'Target already reached: {info["total_episodes"]}/{c["target_episodes"]}. Run 04_audit.cmd for final verification.')
            return
    follower,leader=build_devices(c)
    dataset=None
    try:
        try:
            follower.connect()
        except ConnectionError as error:
            if 'OpenCVCamera(' not in str(error):raise
            print(f'Camera initialization failed: {error}')
            print('Calibration is retained. Put the two cameras on separate computer USB ports,')
            print('then run 05_find_cameras.cmd to check both streams together. Do not recalibrate for this camera error.')
            raise SystemExit(1) from None
        leader.connect()
        dataset=open_dataset(c)
        backup=dataset.root/'quality/calibration';backup.mkdir(parents=True,exist_ok=True)
        for name,device in [('leader',leader),('follower',follower)]:
            source=Path(device.calibration_fpath)
            destination=backup/f'{name}.json'
            if source.exists():
                if destination.exists() and json.loads(source.read_text())!=json.loads(destination.read_text()):
                    raise ValueError(f'{name} calibration changed. Use the original calibration or a new dataset folder.')
                shutil.copyfile(source,destination)
        app=Collector(c,follower,leader,dataset);app.root.mainloop()
    finally:
        if dataset is not None:
            dataset._wait_image_writer()
            if dataset.episode_buffer and dataset.episode_buffer.get('size',0)>0:
                dataset.clear_episode_buffer()
            dataset.stop_image_writer()
        for device in (follower,leader):
            disconnect_device(device)
        for camera in getattr(follower,'cameras',{}).values():
            if camera.is_connected:camera.disconnect()


def audit():
    c=read_settings();root=Path(c['dataset_root']).resolve()
    info=json.loads((root/'meta/info.json').read_text());results=[]
    pending=[p.name for p in (root/'quality').glob('pending_*.json')
             if json.loads(p.read_text(encoding='utf-8')).get('status')!='completed']
    if pending:
        write_json(root/'quality/dataset_audit.json',{'passed':False,'incomplete_saves':pending})
        raise ValueError('Interrupted save detected; retain the data for repair: '+', '.join(pending))
    for index in range(info['total_episodes']):
        record=json.loads((root/f'quality/episode_{index:06d}.json').read_text(encoding='utf-8'))
        assert record['human_confirmed_success'] and record['quality']['passed']
        assets=verify_episode(root,info,index,record['quality']['frames'])
        results.append({'episode_index':index,'passed':True,**assets})
        print(f'Verified {index+1}/{info["total_episodes"]}',flush=True)
    assert sum(x['parquet_frames'] for x in results)==info['total_frames']
    write_json(root/'quality/dataset_audit.json',{'passed':True,'episodes':len(results),'frames':info['total_frames'],
        'target_episodes':c['target_episodes'],'target_reached':target_reached(len(results),c['target_episodes']),
        'format':info['codebase_version'],'episodes_detail':results})
    print(f'Completed: {len(results)} episodes / {info["total_frames"]} frames. Original data is ready for server conversion.')


def preview_selected_cameras():
    """Verify simultaneous streams from configured cameras; never enumerate other devices."""
    from PIL import Image
    from lerobot.cameras.opencv import OpenCVCamera
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    c=read_settings()
    output=BASE/'outputs/selected_cameras'
    output.mkdir(parents=True,exist_ok=True)
    cameras={}
    report={'configured_indices':{'front':int(c['front_camera']),'arm':int(c['wrist_camera'])},
            'simultaneous_streams':False,'builtin_camera_opened':False}
    try:
        for role,field in [('front','front_camera'),('arm','wrist_camera')]:
            index=int(c[field])
            print(f'Opening {role} camera {index}; both cameras will remain open...',flush=True)
            camera=OpenCVCamera(OpenCVCameraConfig(index_or_path=index,fps=c.get('camera_fps',c['fps']),
                width=c['width'],height=c['height']))
            cameras[role]=camera
            camera.connect()
        frames={};started=time.perf_counter()
        for _ in range(c['fps']):
            for role,camera in cameras.items():frames[role]=camera.async_read()
        report.update(simultaneous_streams=True,frame_pairs=c['fps'],
                      elapsed_s=time.perf_counter()-started)
        for role,camera in cameras.items():
            index=camera.index_or_path
            path=output/f'opencv_{index}_{role}.png'
            Image.fromarray(frames[role]).save(path)
            print(f'Saved {role}: {path}',flush=True)
        write_json(output/'camera_status.json',report)
        print('Both configured cameras streamed together successfully. No other camera indices were opened.')
    except Exception as error:
        report['error']=str(error);write_json(output/'camera_status.json',report)
        print(f'Dual-camera stream failed: {error}')
        print('If both cameras share a USB hub, connect them to separate USB ports on the computer.')
        print('Previous preview images are not proof of simultaneous capture. Motor calibration is unchanged.')
        raise SystemExit(1) from None
    finally:
        for camera in cameras.values():
            if camera.is_connected:camera.disconnect()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['configure','calibrate','collect','audit','cameras'])
    parser.add_argument('--arm',choices=['both','leader','follower'],default='both');a=parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if a.command=='configure':configure()
    elif a.command=='calibrate':calibrate(a.arm)
    elif a.command=='collect':collect()
    elif a.command=='audit':audit()
    else:preview_selected_cameras()


if __name__=='__main__':main()
