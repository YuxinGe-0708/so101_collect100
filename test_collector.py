"""Offline tests. These never open a serial port or physical camera."""
import tempfile
from pathlib import Path
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch, PropertyMock

from quality_core import CAMERAS, EpisodeQuality, JOINTS, target_reached
from collect_so101 import Collector, compatible, disconnect_device


def good_quality():
    q=EpisodeQuality()
    for i in range(100):
        q.add(10+i/30,10+i/30+.002,[0]*6,[1,2,3,4,5,50],{n:i for n in CAMERAS})
    return q


class DataQualityTests(unittest.TestCase):
    def test_20fps_checks_actual_rate(self):
        for actual_rate,expected in [(19.5,True),(15,False)]:
            q=EpisodeQuality(fps=20)
            for i in range(100):
                q.add(i/actual_rate,i/actual_rate+.001,[0]*6,[0]*6,{name:i for name in CAMERAS})
            self.assertEqual(q.report()['passed'],expected)

    def test_cached_camera_frame_is_recent_and_does_not_wait(self):
        import numpy as np
        from lerobot.cameras.opencv import OpenCVCamera,OpenCVCameraConfig
        camera=OpenCVCamera(OpenCVCameraConfig(index_or_path=1,fps=30,width=640,height=480))
        camera.thread=Mock();camera.thread.is_alive.return_value=True
        camera.latest_frame=np.zeros((480,640,3),np.uint8)
        camera.latest_frame_time=time.perf_counter()
        with patch.object(OpenCVCamera,'is_connected',new_callable=PropertyMock,return_value=True):
            self.assertIs(camera.read_latest(),camera.latest_frame)
            camera.latest_frame_time=time.perf_counter()-.3
            with self.assertRaises(TimeoutError):camera.read_latest(max_age_ms=150)

    def test_failed_disconnect_still_closes_local_handle(self):
        serial_port=Mock(is_open=True)
        handler=SimpleNamespace(ser=serial_port,is_open=True,is_using=True)
        bus=SimpleNamespace(is_connected=True,port_handler=handler,
                            disconnect=Mock(side_effect=OSError('USB handle unavailable')))
        disconnect_device(SimpleNamespace(bus=bus))
        serial_port.close.assert_called_once()
        self.assertFalse(handler.is_open)
        self.assertFalse(handler.is_using)

    def test_cleanup_does_not_replace_original_failure(self):
        handler=SimpleNamespace(ser=Mock(is_open=True),is_open=True,is_using=True)
        bus=SimpleNamespace(is_connected=True,port_handler=handler,
                            disconnect=Mock(side_effect=OSError('cleanup failed')))
        with self.assertRaisesRegex(ValueError,'original failure'):
            try:raise ValueError('original failure')
            finally:disconnect_device(SimpleNamespace(bus=bus))

    def test_good_sequence(self):
        q=good_quality();r=q.report()
        self.assertTrue(r['passed']);self.assertAlmostEqual(r['effective_fps'],30)
        self.assertEqual(r['frames'],100)

    def test_slow_rate_rejected(self):
        q=EpisodeQuality()
        for i in range(100):q.add(i/20,i/20+.001,[0]*6,[0]*6,{n:i for n in CAMERAS})
        self.assertFalse(q.report()['passed'])

    def test_long_gap_rejected_even_if_average_rate_high(self):
        q=EpisodeQuality()
        for i in range(100):
            t=i/30+(0 if i<50 else .2)
            q.add(t,t+.001,[0]*6,[0]*6,{n:i for n in CAMERAS})
        self.assertGreater(q.report()['effective_fps'],27)
        self.assertFalse(q.report()['passed'])

    def test_invalid_action_not_counted(self):
        q=EpisodeQuality()
        with self.assertRaises(ValueError):q.add(0,.01,[0]*6,[0,0,0,0,0,float('nan')],{n:1 for n in CAMERAS})
        self.assertEqual(len(q.frames),0)

    def test_unchanging_camera_rejected(self):
        q=EpisodeQuality()
        for i in range(100):q.add(i/30,i/30+.001,[0]*6,[0]*6,{CAMERAS[0]:1,CAMERAS[1]:i})
        self.assertFalse(q.report()['passed'])

    def test_target_counts_saved_episodes(self):
        self.assertFalse(target_reached(99,100));self.assertTrue(target_reached(100,100))

    def test_changed_task_cannot_resume(self):
        c=dict.fromkeys(('task','fps','width','height','leader_id','follower_id','dataset_repo_id'),'same')
        old=c.copy();old['task']='other'
        with self.assertRaises(ValueError):compatible(c,old)

    def test_records_sent_target_separately_from_measured_state(self):
        import numpy as np
        app=Collector.__new__(Collector);now=time.perf_counter()
        app.closed=False;app.mode='recording';app.next_tick=now-1;app.last_preview=now;app.last_status=now
        app.started=now;app.c={'fps':30,'height':24,'width':32,'maximum_episode_seconds':45,'task':'pick'}
        obs={j+'.pos':i for i,j in enumerate(JOINTS)}
        obs.update({name:np.zeros((24,32,3),dtype=np.uint8) for name in CAMERAS})
        sent={j+'.pos':10+i for i,j in enumerate(JOINTS)}
        app.follower=SimpleNamespace(
            bus=SimpleNamespace(sync_read=lambda name:{j:i for i,j in enumerate(JOINTS)}),
            cameras={name:SimpleNamespace(read_latest=lambda **kw:obs[CAMERAS[0]]) for name in CAMERAS},
            send_action=lambda action:sent)
        app.leader=SimpleNamespace(get_action=lambda:{j+'.pos':30+i for i,j in enumerate(JOINTS)})
        app.quality=EpisodeQuality();app.ds=Mock();app.root=Mock()
        app.tick()
        frame=app.ds.add_frame.call_args.args[0]
        np.testing.assert_array_equal(frame['action'],[10,11,12,13,14,15])
        np.testing.assert_array_equal(frame['observation.state'],[0,1,2,3,4,5])

    def test_discard_waits_for_writer_and_keeps_saved_count(self):
        with tempfile.TemporaryDirectory() as directory:
            app=Collector.__new__(Collector);app.mode='review';app.quality=good_quality();app.c={'fps':30}
            root=Path(directory);(root/'quality').mkdir()
            app.ds=Mock(root=root,num_episodes=7);app.message=Mock()
            app.discard()
            self.assertEqual(app.ds.num_episodes,7)
            self.assertEqual(app.ds.mock_calls[:2],[unittest.mock.call._wait_image_writer(),unittest.mock.call.clear_episode_buffer()])


if __name__=='__main__':unittest.main()
