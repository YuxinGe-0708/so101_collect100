"""Small, hardware-independent data-quality checks for demonstrations."""
from dataclasses import dataclass, field
import math
import statistics

JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
CAMERAS = ('base_0_rgb', 'left_wrist_0_rgb')


@dataclass
class EpisodeQuality:
    fps: int = 30
    minimum_seconds: float = 3.0
    minimum_fps_ratio: float = .90
    maximum_gap_s: float = .15
    frames: list = field(default_factory=list)
    previous_images: dict = field(default_factory=dict)
    changed_images: dict = field(default_factory=lambda: {name: 0 for name in CAMERAS})

    def add(self, observation_time, command_time, state, action, image_signatures):
        if len(state) != 6 or len(action) != 6:
            raise ValueError('Expected six measured joints and six commanded targets')
        if not all(math.isfinite(float(x)) for x in (*state, *action)):
            raise ValueError('Non-finite joint/action data')
        for i, x in enumerate(action):
            lower = 0 if i == 5 else -100
            if not lower - .5 <= x <= 100.5:
                raise ValueError(f'Command outside calibrated motor units: {JOINTS[i]}={x:.2f}')
        if command_time < observation_time:
            raise ValueError('Command timestamp precedes observation')
        if self.frames and observation_time <= self.frames[-1]['observation_monotonic_s']:
            raise ValueError('Observation clock is not increasing')
        for name in CAMERAS:
            signature = image_signatures[name]
            if name in self.previous_images and signature != self.previous_images[name]:
                self.changed_images[name] += 1
            self.previous_images[name] = signature
        self.frames.append({'observation_monotonic_s': observation_time,
                            'command_monotonic_s': command_time,
                            'command_delay_s': command_time-observation_time})

    def report(self):
        n = len(self.frames)
        gaps = [b['observation_monotonic_s']-a['observation_monotonic_s']
                for a,b in zip(self.frames,self.frames[1:])]
        elapsed = sum(gaps)
        effective_fps = (n-1)/elapsed if elapsed > 0 else 0.
        reasons = []
        if n < math.ceil(self.minimum_seconds*self.fps):
            reasons.append(f'Only {n} frames; need at least {math.ceil(self.minimum_seconds*self.fps)}')
        if effective_fps < self.fps*self.minimum_fps_ratio:
            reasons.append(f'Actual acquisition rate {effective_fps:.1f} < {self.fps*self.minimum_fps_ratio:.1f} FPS')
        if gaps and max(gaps) > self.maximum_gap_s:
            reasons.append(f'Acquisition gap {max(gaps):.3f}s > {self.maximum_gap_s:.3f}s')
        for name, changes in self.changed_images.items():
            if n > 1 and changes == 0:
                reasons.append(f'Camera image never changed: {name}')
        return {'passed': not reasons, 'reasons': reasons, 'frames': n,
                'nominal_duration_s': n/self.fps, 'actual_duration_s': elapsed,
                'effective_fps': effective_fps, 'maximum_frame_gap_s': max(gaps,default=0),
                'mean_command_delay_s': statistics.mean([x['command_delay_s'] for x in self.frames]) if n else 0,
                'changed_camera_frames': dict(self.changed_images)}


def target_reached(saved, target):
    return saved >= target
