"""Single outstanding inference, interruptible action chunk, and keyboard HOME reset."""
from concurrent.futures import ThreadPoolExecutor
from deploy.borong.trajectory import execution_mode, reference_indices, CHUNK_RADIUS_THRESHOLD_MM
import time
from deploy.borong.console import cycle_status, brief_error
from deploy.borong.action_postprocess import deoscillation_enabled
from deploy.borong.completion import CompletionResult


def run_interactive(client, adapter, gate, task, controls, *, max_cycles=100, emit=print, trace=None,
                    observation_settle_s=0.0, press=None):
    # Imported lazily to keep runtime and its noninteractive path independent.
    from deploy.borong.runtime import (remaining_targets, wait_for_observation, confirm_completion,
                                     precheck_completion, update_shared_completion)
    if not task.strip() or type(max_cycles) is not int or max_cycles < 0:
        raise ValueError('Nonempty task and nonnegative max_cycles required (0 = unlimited)')
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='borong-inference')
    pending = None
    cycle = 0
    seen_generation = None
    finished = False
    new_task = True
    pending_observation = None
    gate.reset()

    def event(name, **extra):
        if trace is not None:trace.record('event',event=name,**extra)
        hints = {
            'keyboard_ready': '键盘已就绪：s 开始/暂停/恢复；h 回 HOME；q 退出；无需回车。',
            'task_running': '任务运行中：自动连续获取新观测并推理；s 暂停，h 回 HOME。',
            'task_paused': '已暂停并保持；s 开始/恢复，h 回 HOME。',
            'home_requested': '正在回 HOME，期间忽略 s/h，请等待到位。',
            'home_ready': 'HOME 已到位并保持，等待按 s 开始。',
            'task_complete': '任务完成并保持；h 回 HOME，s 使用新观测开始新一轮任务。',
            'cycle_limit': f'已达到 {max_cycles} 轮上限并保持；s 再运行一轮任务。连续模式使用 --max-cycles 0。',
        }
        if name in hints:
            emit('[操作提示] ' + hints[name])
        elif extra.get('error'):
            emit('[异常] ' + brief_error(extra['error']))

    def should_stop(generation):
        # Called on the same control thread between individual motor commands.
        return not controls.current(generation)

    def infer(request):
        # A cancelled generation may have encountered a network error. Reconnect
        # here, never on the robot/control thread. Generation checks still discard replies invalidated by pause or HOME.
        if not client.is_connected:
            client.connect()
        return client.infer(request)

    event('keyboard_ready', keys='s: start/pause/resume; h: clear actions and HOME; q: exit',
          running=False, max_cycles=max_cycles, unlimited=max_cycles == 0)
    try:
        while True:
            state = controls.snapshot()
            if state.quit_requested: return
            if state.generation != seen_generation:
                if press is not None:
                    press.window.clear()
                if not new_task and hasattr(gate,'pause_reset'):gate.pause_reset()
                else:gate.reset()
                adapter.stop()
                if pending is not None and pending[1] != state.generation:
                    pending[0].cancel()  # Running requests are logically invalidated below.
                event('task_running' if state.running else 'task_paused', generation=state.generation,
                      pending_actions_cleared=True)
                if state.running:
                    event('task_prompt', prompt=task)
                    emit('\033[1;38;5;205m[当前任务] ' + task + '\033[0m')
                seen_generation = state.generation
            if state.home_requested:
                controls.begin_home()
                gate.reset()
                cycle = 0
                finished = False
                new_task = True
                event('home_requested', pending_actions_cleared=True)
                # No action execution is concurrent with this operation. The only
                # worker here owns the network; the SDK manages its own serial handoff.
                if press is not None and not press.unload(lambda:controls.snapshot().quit_requested):
                    return
                adapter.return_home(should_stop=lambda: controls.snapshot().quit_requested)
                controls.end_home()
                if press is not None:
                    press.window.clear()
                event('home_ready', running=False)
                continue
            if pending is not None and pending[0].done():
                future, generation, captured, observation, prechecked = pending
                pending = None
                if not controls.current(generation):
                    # Consume failures too, but don't let obsolete requests become
                    # policy actions or completion detections after HOME/resume.
                    if not future.cancelled():
                        try:
                            discarded = future.result()
                        except Exception as exc:
                            if trace is not None:
                                trace.record('discarded_inference_error',generation=generation,error=repr(exc))
                        else:
                            if trace is not None:
                                trace.record('discarded_inference',generation=generation,
                                             input_observation_id=pending_observation,prediction=discarded)
                    event('stale_inference_discarded', generation=generation)
                    continue
                try:
                    prediction = future.result()
                except Exception as exc:
                    controls.finish_task(generation)
                    if press is not None:press.window.clear()
                    event('inference_failed_holding', error=str(exc))
                    emit('推理失败，继续保持。s 使用新观测重试，h 回位，托稳后 q 退出。')
                    continue
                if trace is not None:
                    trace.record('inference_response',cycle=cycle,generation=generation,
                                 input_observation_id=pending_observation,prediction=prediction)
                adapter.validate_server_metadata(client.metadata)
                if not controls.current(generation):
                    continue
                targets, reference_times = remaining_targets(prediction, captured, time.monotonic())
                assisted = press is not None and hasattr(gate, 'seen_dark')
                watch_motion = assisted and gate.seen_dark and press.monitors_chunk(prediction)
                if assisted:
                    # The baseline is checked before inference. Only the current chunk's
                    # eligible camera samples can interrupt this motion.
                    evidence = dict(prechecked.details) if prechecked is not None else {}
                    evidence.update(seen_dark=gate.seen_dark, yolo_enabled=watch_motion,
                                    phase3_probability=float(prediction['phase_probabilities'][2]),
                                    gate_mode='current_chunk')
                    completion = CompletionResult(prechecked.status if prechecked is not None else 'unknown', evidence)
                else:
                    completion = update_shared_completion(gate,observation,task,prediction,prechecked)
                if not controls.current(generation):
                    getattr(gate,'pause_reset',gate.reset)()
                    continue
                completion=confirm_completion(adapter,gate,task,prediction,completion,
                    should_stop=lambda:should_stop(generation),trace=trace,cycle=cycle,generation=generation)
                if completion is None or not controls.current(generation):
                    getattr(gate,'pause_reset',gate.reset)()
                    continue
                skip_action=completion.status=='complete' or completion.details.get('discard_action',False) or completion.details.get('block_preexisting',False)
                radius_mm = adapter.chunk_radius_mm(targets, prediction['phase_number']) if hasattr(adapter, 'chunk_radius_mm') else None
                indices=reference_indices(len(targets),execution_mode(getattr(adapter,'settings',{})), prediction['phase_number'], radius_mm,
                    postprocessed=deoscillation_enabled(getattr(adapter,'settings',{}), prediction['phase_number'], prediction['phase_probabilities'][2]))
                if trace is not None:
                    trace.record('cycle_decision',cycle=cycle,generation=generation,
                                 captured_at_monotonic=captured,task_rng=prediction.get('task_rng'),
                                 remaining_indices=list(range(7-len(targets),7)),targets_rad=targets,
                                 reference_times_monotonic=reference_times,completion=completion.status,
                                 completion_details=completion.details,
                                 action_skipped=skip_action,timing_mode=execution_mode(getattr(adapter,'settings',{})),
                                 phase_number=prediction['phase_number'],reference_indices=indices,chunk_radius_mm=radius_mm,completion_observation_id=pending_observation)
                    adapter.trace_cycle=cycle
                    adapter.trace_task=prediction.get('task_rng')
                emit(cycle_status(cycle,prediction,watch_motion if assisted else gate.entered,completion,skip_action,indices))
                cycle += 1
                if completion.status == 'complete':
                    controls.finish_task(generation)
                    finished = True
                    new_task = True
                    event('task_complete', running=False)
                    continue
                if completion.details.get('block_preexisting'):
                    controls.finish_task(generation)
                    finished=True;new_task=True
                    event('target_already_lit',running=False,details=completion.details)
                    emit('[操作提示] 目标按钮在暗灯基线建立前已亮，已保持；请检查按钮状态后再开始。')
                    continue
                if skip_action and press is not None:
                    press.window.clear()
                if len(targets) and not skip_action and controls.current(generation):
                    motion_lit = False
                    if watch_motion:
                        press.last_image = max(press.last_image, time.monotonic())
                    def interrupt_chunk():
                        nonlocal motion_lit
                        if should_stop(generation):
                            return True
                        if watch_motion and not motion_lit:
                            motion_lit = press.motion_lit(task, trace, cycle-1, generation)
                        return motion_lit or should_stop(generation)
                    motion=adapter.execute_chunk(targets_rad=targets, phase=prediction['phase_number'], p3_probability=prediction['phase_probabilities'][2],
                                                 should_stop=interrupt_chunk)
                    if hasattr(gate,'record_chunk_motion'):gate.record_chunk_motion(motion)
                    if press is not None and controls.current(generation):
                        candidate = press.candidate(prediction, targets, motion)
                    else:
                        candidate = False
                    if (press is not None and controls.current(generation) and getattr(gate,'seen_dark',False)
                            and (motion_lit or candidate)):
                        if motion_lit:
                            adapter._wait_stopped()
                            emit('[判灯] 运动中检测到目标亮灯，已停止本轮剩余动作。')
                        else:
                            emit(f'[补压] 最近 3 轮中至少 2 轮同时满足半径 <{CHUNK_RADIUS_THRESHOLD_MM:g} mm、P3 >0.8，正在确认本轮第 7 步到位。')
                        event('press_candidate',cycle=cycle-1,generation=generation,
                              trigger='motion_lit' if motion_lit else 'window')
                        if not controls.current(generation):
                            continue
                        if motion_lit:
                            emit('[判灯] 原位保持并复核目标楼层。')
                            outcome = press.vote(task,'motion_lit_confirmation',trace,cycle-1,generation,
                                                 lambda:should_stop(generation))
                            press.resume_after = time.monotonic()
                        else:
                            outcome = press.attempt(task,trace,cycle-1,generation,
                                lambda:should_stop(generation),emit)
                        event('press_outcome', result=outcome, cycle=cycle-1, generation=generation)
                        if outcome=='lit' and controls.current(generation):
                            controls.finish_task(generation)
                            finished = new_task = True
                            if getattr(gate,'seen_dark',False):
                                event('task_complete',running=False)
                            else:
                                event('target_already_lit',running=False)
                                emit('[补压] 建立暗灯基线前已亮，已保持，请核实现场。')
                            continue
                        if outcome=='interrupted':
                            continue
                        label = '判灯' if motion_lit else '补压'
                        emit(f'[{label}] 本次结果 {outcome}，正在获取新观测以继续推理。')
                if max_cycles > 0 and cycle >= max_cycles:
                    controls.finish_task(generation)
                    finished = True
                    new_task = True
                    event('cycle_limit', running=False)
                continue
            if state.running and pending is None:
                if finished:
                    cycle = 0
                    finished = False
                    gate.reset()
                generation = state.generation
                if press is not None and press.origin is not None:
                    if not press.unload(lambda:should_stop(generation)):
                        continue
                if new_task:
                    if hasattr(adapter, "reset_chunk_history"):
                        adapter.reset_chunk_history()
                    if press is not None:
                        press.reset_light_sampling()
                    if hasattr(client,'begin_task'):
                        rng=client.begin_task()
                        event('task_rng_reset',rng=rng)
                    new_task=False
                if not wait_for_observation(adapter,observation_settle_s,
                        should_stop=lambda: should_stop(generation),trace=trace,cycle=cycle,generation=generation):
                    continue
                observation = adapter.observe()
                if not controls.current(generation):
                    continue
                captured = float(observation['captured_at_monotonic'])
                if captured <= getattr(adapter, 'policy_observation_after', -float('inf')):
                    continue
                if press is not None and captured <= press.resume_after:
                    continue
                if trace is not None:
                    pending_observation=trace.observation(observation,role='policy_input',cycle=cycle,generation=generation)
                prechecked = None
                if press is None or not getattr(gate, 'seen_dark', False):
                    prechecked=precheck_completion(adapter,gate,observation,task,
                        should_stop=lambda:should_stop(generation),trace=trace,cycle=cycle,generation=generation)
                if not controls.current(generation):
                    continue
                if prechecked is not None:
                    event('visual_precheck',cycle=cycle,generation=generation,
                          input_observation_id=pending_observation,status=prechecked.status,details=prechecked.details)
                    if prechecked.status=='complete' or prechecked.details.get('block_preexisting'):
                        controls.finish_task(generation);finished=True;new_task=True
                        event('task_complete' if prechecked.status=='complete' else 'target_already_lit',running=False)
                        continue
                    if prechecked.details.get('discard_action'):
                        if press is not None:press.window.clear()
                        continue
                request = {key:observation[key] for key in ('global','wrist','state')}
                request['prompt'] = task
                pending = (executor.submit(infer, request), generation, captured, observation, prechecked)
            # The existing SDK worker keeps the last bounded position while idle,
            # paused or waiting for inference. Keyboard reading never writes motors.
            adapter.stop()
            time.sleep(.02)
    finally:
        # Closing the connection wakes recv before joining the network worker.
        # Do not leave a future or a reusable action queue after exiting.
        try:
            client.close()
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
