"""Short terminal summaries; full telemetry stays in RunTrace."""


def brief_error(error, limit=240):
    lines=[line.strip() for line in str(error).splitlines() if line.strip()]
    message=lines[-1] if lines else type(error).__name__
    return message if len(message)<=limit else message[:limit]+'…（详见日志）'


def cycle_status(cycle, prediction, gate_entered, completion, skip_action, indices):
    status={'complete':'已确认点亮','incomplete':'未点亮','unknown':'未确认'}.get(completion.status,completion.status)
    gate='判灯已开启' if gate_entered else '等待P3'
    steps = '、'.join(str(index + 1) for index in indices)
    action = '保持' if skip_action else f'执行第{steps}步'
    return (f'[第{cycle+1}轮] P{prediction["phase_number"]} '
            f'{prediction["phase_confidence"]:.1%} | {gate}，{status} | {action}')
