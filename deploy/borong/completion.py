"""Phase-3-gated task completion extension. No YOLO dependency or success heuristic."""
from dataclasses import dataclass, field
from typing import Literal, Protocol
import numpy as np


@dataclass(frozen=True)
class CompletionResult:
    status: Literal['unknown', 'incomplete', 'complete'] = 'unknown'
    details: dict = field(default_factory=dict)


class CompletionDetector(Protocol):
    def check(self, *, observation: dict, task: str, prediction: dict) -> CompletionResult:
        """Inspect current RGB images and the requested target, not only phase confidence.

        A future YOLO plugin must match the requested button and its completion state;
        merely finding any lit button must not count as success.
        """
        ...


class PendingYOLODetector:
    def check(self, *, observation, task, prediction):
        return CompletionResult('unknown', {'reason': 'YOLO completion detector not configured'})


class CompletionGate:
    """Latch entry after phase3 debounce; latch success until explicit new-task reset.

    Labels are future-window majorities. Entering phase3 enables visual verification,
    it does not assert that the robot is currently in phase3 or that the task succeeded.
    """
    def __init__(self, detector=None, phase_threshold=.6, phase_confirmations=2, success_confirmations=2):
        if (not 0 <= phase_threshold <= 1 or type(phase_confirmations) is not int
                or type(success_confirmations) is not int or phase_confirmations < 1 or success_confirmations < 1):
            raise ValueError('Invalid completion gate settings')
        self.detector = detector if detector is not None else PendingYOLODetector()
        self.threshold = phase_threshold
        self.phase_confirmations = phase_confirmations
        self.success_confirmations = success_confirmations
        self.reset()

    def reset(self):
        self.phase_hits = self.success_hits = 0
        self.entered = self.completed = False

    def update(self, *, observation, task, prediction):
        if self.completed:
            return CompletionResult('complete', {'latched': True})
        p = np.asarray(prediction['phase_probabilities'], dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1, atol=1e-5):
            raise ValueError('Invalid phase probabilities')
        hit = int(p.argmax()) == 2 and p[2] >= self.threshold
        self.phase_hits = self.phase_hits + 1 if hit else 0
        self.entered |= self.phase_hits >= self.phase_confirmations
        if not self.entered:
            return CompletionResult('unknown', {'reason': 'phase3 gate not entered'})
        result = self.detector.check(observation=observation, task=task, prediction=prediction)
        if not isinstance(result, CompletionResult) or result.status not in ('unknown', 'incomplete', 'complete'):
            raise ValueError('Detector must return CompletionResult with a supported status')
        self.success_hits = self.success_hits + 1 if result.status == 'complete' else 0
        self.completed = self.success_hits >= self.success_confirmations
        if result.status == 'complete' and not self.completed:
            return CompletionResult('unknown', {'reason': 'awaiting repeated completion confirmation', **result.details})
        return result


class ApproachCompletionGate(CompletionGate):
    """P3 threshold, with optional independent small-motion fallback."""
    def __init__(self, detector, phase_threshold=.75, phase_confirmations=3,
                 success_confirmations=3, *, motion_threshold_deg=1.5,
                 motion_window=5, motion_required_hits=3, success_window=5,
                 motion_fallback_enabled=True):
        from collections import deque
        if (type(motion_threshold_deg) not in (int,float)
                or not np.isfinite(motion_threshold_deg) or motion_threshold_deg<=0):
            raise ValueError('motion_threshold_deg must be finite and positive')
        if type(motion_window) is not int or not 1<=motion_window<=100:
            raise ValueError('motion_window must be an integer in 1..100')
        if type(motion_required_hits) is not int or not 1<=motion_required_hits<=motion_window:
            raise ValueError('motion_required_hits must be an integer in 1..motion_window')
        if type(success_window) is not int or not success_confirmations<=success_window<=20:
            raise ValueError('success_window must be >= success_confirmations and <=20')
        if type(motion_fallback_enabled) is not bool:
            raise ValueError('motion_fallback_enabled must be boolean')
        self.motion_fallback_enabled=motion_fallback_enabled
        self.motion_threshold_deg=float(motion_threshold_deg)
        self.motion_window=motion_window;self.motion_required_hits=motion_required_hits;self.success_window=success_window
        self.motion_history=deque(maxlen=motion_window)
        self.visual_window=deque(maxlen=success_window)
        super().__init__(detector,phase_threshold,phase_confirmations,success_confirmations)

    def reset(self):
        super().reset()
        self.motion_history.clear();self.baseline_checked=False;self.seen_dark=False
        self.visual_window.clear();self.evidence={};self.blocked_preexisting=False
        self.last_visual_stamp=None

    def record_chunk_motion(self, summary):
        """Consume one completed execution, never repeated model/visual requests.

        Both requested path span (including the measured start) and observed span
        must be small. Stalling while a large action was requested is not evidence.
        """
        if not isinstance(summary,dict) or summary.get('completed') is not True:
            self.motion_history.clear();return
        count=summary.get('total_waypoints')
        commanded=summary.get('commanded_waypoints')
        if (type(count) is not int or count<1 or type(commanded) is not int
                or not 1<=commanded<=count):
            self.motion_history.clear();return
        if (commanded!=count or summary.get('timing_mode') not in ('act_reference_all','act_reference_phase')
                or summary.get('final_arrival_confirmed') is not True):
            self.motion_history.clear();return
        spans=[]
        for key in ('planned_span_deg','measured_span_deg'):
            values=np.asarray(summary.get(key),dtype=float)
            if values.shape!=(5,) or not np.isfinite(values).all() or np.any(values<0):
                self.motion_history.clear();return
            spans.append(values)
        self.motion_history.append(float(np.max(spans)))

    def _visual(self, *, observation, task, prediction):
        stamp=float(observation['captured_at_monotonic'])
        if not np.isfinite(stamp) or (self.last_visual_stamp is not None and stamp<=self.last_visual_stamp):
            raise ValueError('Completion confirmation must use a fresh observation')
        self.last_visual_stamp=stamp
        check = self.detector.check if self.seen_dark else getattr(self.detector, 'check_baseline', self.detector.check)
        result=check(observation=observation,task=task,prediction=prediction)
        if not isinstance(result,CompletionResult) or result.status not in ('unknown','incomplete','complete'):
            raise ValueError('Invalid visual detector result')
        if result.status=='incomplete':
            self.seen_dark=True
            self.baseline_checked=True  # a valid dark baseline, not merely an attempt
        details=dict(result.details,**self.evidence,seen_dark=self.seen_dark,
                     baseline_pending=not self.seen_dark)
        if result.status=='complete' and not self.seen_dark:
            self.blocked_preexisting=True
            return CompletionResult('unknown',dict(details,reason='target lit before a dark baseline; operator check required',block_preexisting=True))
        return CompletionResult(result.status,details)

    def pause_reset(self):
        # A pause invalidates consecutive confirmations, not the task's observed
        # dark baseline. HOME/new-task still calls the full reset().
        seen_dark,baseline_checked=self.seen_dark,self.baseline_checked
        self.reset()
        self.seen_dark,self.baseline_checked=seen_dark,baseline_checked

    def _count(self,result):
        if result.details.get('block_preexisting'):return result
        lit=result.status=='complete'
        # Start a short confirmation window only at a positive visual candidate.
        if lit or self.visual_window:self.visual_window.append(lit)
        self.success_hits=sum(self.visual_window)
        self.completed=self.success_hits>=self.success_confirmations
        details=dict(result.details,visual_hits=self.success_hits,visual_samples=len(self.visual_window),
                     success_window=self.success_window)
        if self.completed:return CompletionResult('complete',details)
        if self.visual_window:
            return CompletionResult('unknown',dict(details,reason='hold pose for fresh visual confirmations',hold_for_confirmation=True))
        return CompletionResult(result.status,details)

    def check_before_inference(self, *, observation, task):
        """Retry an unresolved baseline on fresh shared observations before motion."""
        if not self.entered and self.seen_dark:
            return None
        result=self._visual(observation=observation,task=task,prediction={})
        return self._count(result) if self.entered else result

    def update(self, *, observation, task, prediction, visual_result=None):
        if self.completed:return CompletionResult('complete',{'latched':True})
        p=np.asarray(prediction['phase_probabilities'],dtype=float)
        state=np.asarray(observation['state'],dtype=float)
        if p.shape!=(3,) or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1,atol=1e-5):
            raise ValueError('Invalid phase probabilities')
        if state.shape!=(5,) or not np.isfinite(state).all():raise ValueError('Invalid measured active joints')
        phase_hit=float(p[2])>self.threshold
        self.phase_hits=self.phase_hits+1 if phase_hit else 0
        window_max=max(self.motion_history) if self.motion_history else None
        motion_hits=sum(value<=self.motion_threshold_deg for value in self.motion_history)
        motion_hit=self.motion_fallback_enabled and motion_hits>=self.motion_required_hits
        self.entered |= self.phase_hits>=self.phase_confirmations or motion_hit
        self.evidence={'gate_mode':'phase_or_motion' if self.motion_fallback_enabled else 'phase_only',
                       'phase3_probability':float(p[2]),
                       'motion_fallback_enabled':self.motion_fallback_enabled,
                       'phase_hits':self.phase_hits,'phase_threshold':self.threshold,'phase_comparison':'>','motion_match':motion_hit,
                       'motion_samples':len(self.motion_history),'motion_window':self.motion_window,
                       'motion_hits':motion_hits,'motion_required_hits':self.motion_required_hits,
                       'motion_comparison':'<=',
                       'motion_max_deg':window_max,'motion_threshold_deg':self.motion_threshold_deg,
                       'motion_history_deg':list(self.motion_history),'yolo_enabled':self.entered}
        result=None
        if visual_result is not None:
            # This same observation was already inspected before inference.
            # Update phase evidence, but never count the image a second time.
            return CompletionResult(visual_result.status,dict(visual_result.details,**self.evidence))
        if not self.baseline_checked:
            result=self._visual(observation=observation,task=task,prediction=prediction)
            if result.details.get('block_preexisting'):return result
        if not self.entered:return CompletionResult('unknown',dict(self.evidence,
            seen_dark=self.seen_dark,baseline_pending=not self.seen_dark,
            reason='P3 gate not entered; retrying dark baseline' if not self.seen_dark else 'P3 gate not entered'))
        if result is None:result=self._visual(observation=observation,task=task,prediction=prediction)
        return self._count(result)

    def confirm(self, *, observation, task, prediction):
        # Do not count the same model prediction as new phase evidence.
        return self._count(self._visual(observation=observation,task=task,prediction=prediction))

    def abandon_confirmation(self):
        self.visual_window.clear();self.success_hits=0


def create_completion_gate(settings, detector, target_floor, phase_threshold, phase_confirmations, success_confirmations):
    # No dataset, floor-specific pose table or absolute joint posture is consulted.
    options=settings['completion']
    mode=options.get('gate_mode','phase3')
    if mode=='phase3':return CompletionGate(detector,phase_threshold,phase_confirmations,success_confirmations)
    if mode not in ('phase_or_motion','phase_only'):
        raise ValueError('Use completion.gate_mode=phase_or_motion or phase_only')
    return ApproachCompletionGate(detector,phase_threshold,phase_confirmations,success_confirmations,
        motion_threshold_deg=options.get('motion_threshold_deg',1.5),
        motion_window=options.get('motion_window',5),
        motion_required_hits=options.get('motion_required_hits',3),success_window=options.get('success_window',5),
        motion_fallback_enabled=mode=='phase_or_motion')
