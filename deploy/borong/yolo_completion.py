"""Client-side CPU YOLOv10n completion: the requested floor's button must be lit."""
import hashlib
import json
import os
from pathlib import Path
import re
import time
import numpy as np
from PIL import Image
from deploy.borong.completion import CompletionResult
from deploy.borong.config import DEFAULT_CONFIG, load_config

EXPECTED_NAMES={i:(f'd{i//2+1:02d}' if i<80 else 'dunk')+('_lit' if i%2 else '_dark') for i in range(82)}


def check_detector_files(settings):
    """Read-only readiness check: no model load, image capture or robot access."""
    from importlib.util import find_spec
    if settings['completion']['detector'] == 'none':
        return {'enabled': False, 'weights_verified': False}
    config = settings['yolo']
    weights = Path(config['weights']).expanduser().resolve()
    if hashlib.sha256(weights.read_bytes()).hexdigest() != config['weights_sha256']:
        raise ValueError('YOLO checkpoint hash mismatch')
    for package in ('torch', 'ultralytics'):
        if find_spec(package) is None:
            raise RuntimeError(f'YOLO dependency missing: {package}')
    return {'enabled': True, 'weights_verified': True, 'weights': str(weights),
            'camera': config['camera'], 'baseline_camera': config.get('baseline_camera','global'), 'device': config['device'], 'model_loaded': False}


def resolve_target_floor(task, explicit=None):
    patterns=[r'\b(?:press|push)\s+(?:the\s+)?(?:elevator\s+)?button\s+for\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+floor\b',
              r'(?:按下|按|选择)\s*(?:电梯的?)?\s*(\d{1,2})\s*(?:楼|层)']
    matches={int(m) for pattern in patterns for m in re.findall(pattern,task,re.I)}
    if len(matches)>1:raise ValueError('Ambiguous task: more than one requested floor')
    if explicit is not None:
        if isinstance(explicit,bool) or not isinstance(explicit,int) or not 1<=explicit<=40:
            raise ValueError('target_floor must be an integer in [1,40]')
        if matches and matches!={explicit}:raise ValueError('Explicit target floor conflicts with task instruction')
        return explicit
    if len(matches)!=1:raise ValueError('Specify --target-floor; cannot safely infer requested floor from task text')
    floor=next(iter(matches))
    if not 1<=floor<=40:raise ValueError('Requested floor is not in YOLO classes 1..40')
    return floor


def classify_detections(detections, target_floor, threshold=.6):
    matches=[d for d in detections if d['class_id']<80 and d['class_id']//2+1==target_floor and d['confidence']>=threshold]
    details={'target_floor':target_floor,'target_detections':matches,
             'unknown_button_count':sum(d['class_id']>=80 for d in detections),
             'total_detections':len(detections)}
    if not matches:
        return CompletionResult('unknown',dict(details,reason='requested button not confidently visible'))
    if len(matches)!=1:
        return CompletionResult('unknown',dict(details,reason='ambiguous duplicate/conflicting target detections'))
    return CompletionResult('complete' if matches[0]['class_id']%2 else 'incomplete',details)


class YOLOCompletionDetector:
    def __init__(self, config, *, model=None):
        self.config=dict(config)
        if (config.get('camera') not in ('global','wrist') or config.get('baseline_camera','global') not in ('global','wrist')
                or config.get('imgsz')!=640):
            raise ValueError('Use a configured global/wrist camera and YOLO training size 640')
        self.threshold=float(config.get('confidence',.6))
        if not 0<self.threshold<=1 or not 0<float(config.get('iou',.45))<=1:
            raise ValueError('Invalid YOLO thresholds')
        self.target_floor=config.get('target_floor')
        cpu_threads=config.get('cpu_threads',1)
        if type(cpu_threads) is not int or not 1<=cpu_threads<=4:
            raise ValueError('yolo.cpu_threads must be an integer in [1,4]')
        if model is None:
            weights=Path(config['weights']).expanduser().resolve()
            if hashlib.sha256(weights.read_bytes()).hexdigest()!=config['weights_sha256']:
                raise ValueError('YOLO checkpoint hash mismatch')
            import torch
            # Share CPU with the feedback/command loop. Do not silently override
            # the launcher's single-thread budget with four inference threads.
            torch.set_num_threads(cpu_threads)
            from ultralytics import YOLO
            model=YOLO(str(weights))
        names={int(k):v for k,v in model.names.items()} if isinstance(model.names,dict) else dict(enumerate(model.names))
        if names!=EXPECTED_NAMES:raise ValueError('YOLO class mapping must be d01..d40 dark/lit plus dunk dark/lit')
        self.model=model

    def validate_task(self, task):
        return resolve_target_floor(task,self.target_floor)

    def warmup(self, *, observation, task):
        # Discard output: this must not advance the phase/completion gate.
        self.check(observation=observation,task=task,prediction={})

    def check_baseline(self, *, observation, task, prediction):
        return self._detect(observation, task, self.config.get('baseline_camera','global'))

    def check(self, *, observation, task, prediction):
        return self._detect(observation, task, self.config['camera'])

    def _detect(self, observation, task, camera):
        target=self.validate_task(task)
        image=np.asarray(observation[camera])
        if image.ndim!=3 or image.shape[-1]!=3 or image.dtype!=np.uint8:
            raise ValueError('YOLO requires original uint8 RGB image')
        started=time.perf_counter()
        # PIL explicitly marks RGB; Ultralytics ndarray inputs are otherwise BGR.
        results=self.model.predict(source=Image.fromarray(image),imgsz=640,conf=self.threshold,
                    iou=float(self.config.get('iou',.45)),device=self.config.get('device','cpu'),
                    verbose=False,save=False)
        rows=[]
        for box in results[0].boxes:
            cls=int(box.cls[0].item());confidence=float(box.conf[0].item())
            coords=box.xyxy[0].detach().cpu().tolist()
            if cls not in EXPECTED_NAMES or not np.isfinite([confidence,*coords]).all():
                raise ValueError('Invalid YOLO output')
            rows.append({'class_id':cls,'name':EXPECTED_NAMES[cls],'confidence':confidence,'xyxy':coords})
        result=classify_detections(rows,target,self.threshold)
        return CompletionResult(result.status,dict(result.details,camera=camera,
                                                  detector_s=time.perf_counter()-started))


def create_detector():
    settings=load_config()
    config=dict(settings['yolo'],target_floor=settings['client'].get('target_floor'))
    if os.environ.get('BORONG_TARGET_FLOOR'):
        config['target_floor']=int(os.environ['BORONG_TARGET_FLOOR'])
    return YOLOCompletionDetector(config)
