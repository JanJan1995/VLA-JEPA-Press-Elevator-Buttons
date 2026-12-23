"""Bounded asynchronous RGB/telemetry recorder; never queries robot devices."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import threading
import time
import uuid
import numpy as np
from PIL import Image


def snapshot(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k): snapshot(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [snapshot(v) for v in value]
    if isinstance(value, Path): return str(value)
    return value


class RunTrace:
    def __init__(self, settings, *, metadata=None):
        options=settings.get('logging',{})
        self.enabled=options.get('enabled',False)
        self.path=None;self._error=None;self._closed=False;self._sequence=0
        if type(self.enabled) is not bool:raise ValueError('logging.enabled must be boolean')
        if not self.enabled:return
        size=options.get('queue_size',64)
        if type(size) is not int or not 1<=size<=256:raise ValueError('logging.queue_size must be 1..256')
        self.path=Path(options.get('root','logs/runs')).expanduser()/(
            datetime.now().strftime('%Y%m%d_%H%M%S')+f'_{os.getpid()}_'+uuid.uuid4().hex[:8])
        (self.path/'images').mkdir(parents=True,exist_ok=False)
        files=['runtime.py','interactive.py','sdk_adapter.py','control.py','contract.py','compatibility.py','config.py','keyboard_control.py','trajectory.py','home_motion.py','press_assist.py','completion.py','client.py','console.py','yolo_completion.py','floor_tasks.json','action_postprocess.py','snag_relief.py']
        code={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in files if Path(__file__).with_name(name).is_file()}
        manifest={'schema_version':1,'config':settings,'server':metadata,'code_sha256':code,
                  'image_format':'original RGB PNG','joint_order':['J1','J2','J3','J4','J5','J6'],
                  'torque_note':'physical_torque is raw SDK motor feedback, not calibrated fingertip force',
                  'state_unit':'radian', 'action_unit':'radian', 'sdk_internal_unit':'rad',
                  'policy_joint_order':['J1','J2','J3','J4','J6'],
                  'joint_measured_degree_unit':'degree',
                  'feedback_note':'motor_sample is post-command SDK encoder feedback; not external measured joint angle',
                  'created_unix_s':time.time()}
        (self.path/'manifest.json').write_text(json.dumps(snapshot(manifest),ensure_ascii=False,indent=2)+'\n')
        self._queue=queue.Queue(maxsize=size)
        self._thread=threading.Thread(target=self._write,name='borong-trace-writer',daemon=True)
        self._thread.start()
        print(f'[记录] 关节、动作、噪声和双相机图片：{self.path.resolve()}',flush=True)

    def check(self):
        if self._error is not None:raise RuntimeError('Trace writer failed; see disk space/permissions') from self._error

    def _submit(self, row, images=None):
        if not self.enabled:return
        self.check()
        if self._closed:raise RuntimeError('Trace recorder already closed')
        frozen=snapshot(row)
        # Arrays are copied before queueing; SDK camera buffers may be reused.
        frames={key:np.array(value,copy=True) for key,value in (images or {}).items()}
        try:self._queue.put_nowait((frozen,frames))
        except queue.Full as exc:
            raise RuntimeError('Trace queue full; refusing silent loss or blocking the control loop') from exc

    def record(self, kind, **fields):
        self._submit(dict(kind=kind,monotonic_s=time.monotonic(),unix_s=time.time(),**fields))

    def observation(self, observation, *, role, cycle=None, generation=None):
        if not self.enabled:return None
        self._sequence+=1
        ident=f'obs_{self._sequence:06d}'
        frames={f'images/{ident}_{name}.png':observation[name] for name in ('global','wrist')}
        row={k:v for k,v in observation.items() if k not in ('global','wrist')}
        self._submit(dict(kind='observation',observation_id=ident,role=role,cycle=cycle,
                          generation=generation,monotonic_s=time.monotonic(),unix_s=time.time(),
                          data=row,images={name:f'images/{ident}_{name}.png' for name in ('global','wrist')}),frames)
        return ident

    def _write(self):
        try:
            with (self.path/'events.jsonl').open('w',buffering=1) as stream:
                while True:
                    item=self._queue.get()
                    if item is None:return
                    row,images=item
                    for relative,frame in images.items():
                        if frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[-1]!=3:
                            raise ValueError('Trace images must be HWC uint8 RGB')
                        Image.fromarray(frame).save(self.path/relative,compress_level=1)
                    stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        except BaseException as exc:self._error=exc

    def close(self):
        if not self.enabled or self._closed:return
        self._closed=True
        # Flushing happens after motor cleanup, outside the action control loop.
        while self._thread.is_alive():
            try:self._queue.put(None,timeout=.1);break
            except queue.Full:self.check()
        self._thread.join()
        self.check()
