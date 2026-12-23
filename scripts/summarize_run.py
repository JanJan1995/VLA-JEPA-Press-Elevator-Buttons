#!/usr/bin/env python3
"""Summarise one asynchronous RTC run from its log folder.

    python scripts/summarize_run.py <log_dir>          # one run
    python scripts/summarize_run.py --latest 3         # the newest N runs
    python scripts/summarize_run.py <log_dir> --csv     # machine readable cycles

The numbers are the ones that decide whether a hand-off survived:
    obs_age   image timestamp -> request sent
    rtt       client round trip (pack/send/wait + server prepare/inference)
    slack     cut - commit time; it must stay above handoff_margin_s (60 ms)
    plan      committed trajectory duration
"""
import argparse
import collections
import json
import os
import statistics as st
import sys

import numpy as np

DEG = 180.0 / np.pi


def load(path):
    with open(os.path.join(path, 'events.jsonl')) as stream:
        return [json.loads(line) for line in stream]


def p50(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else float('nan')


def summarize(path):
    events = load(path)
    kinds = collections.Counter(e['kind'] for e in events)
    observations = {e['observation_id']: e for e in events
                    if e['kind'] == 'observation' and 'observation_id' in e}
    requests = [e for e in events if e['kind'] == 'inference_request']
    responses = {e['observation_id']: e for e in events
                   if e['kind'] == 'inference_response' and 'observation_id' in e}
    accepted = [e for e in events if e['kind'] == 'plan_accepted']
    invalid = collections.Counter(e['reason'] for e in events if e['kind'] == 'queue_invalidated')
    completion = collections.Counter(e['result']['status'] for e in events if e['kind'] == 'completion')

    cycles = []
    for request in requests:
        observation = observations.get(request['observation_id'])
        prediction = (responses.get(request['observation_id']) or {}).get('prediction') or {}
        captured = observation['data']['captured_at_monotonic'] if observation else None
        cycles.append(dict(
            cycle=request['cycle'], prefix=request['prefix_steps'],
            obs_age=(request['monotonic_s'] - captured) * 1000 if captured else None,
            rtt=prediction.get('client_round_trip_s', 0) * 1000,
            pack=prediction.get('client_pack_s', 0) * 1000,
            wait=prediction.get('client_wait_s', 0) * 1000,
            srv_prep=prediction.get('server_prepare_s', 0) * 1000,
            srv_inf=prediction.get('server_inference_s', 0) * 1000,
            bytes=prediction.get('client_payload_bytes'),
        ))
    slacks = [a['handoff_slack_s'] * 1000 for a in accepted if a.get('handoff_slack_s') is not None]
    plans = [(a['end'] - a['switch_at']) * 1000 for a in accepted]
    plan_prefix = collections.Counter(a['prefix_steps'] for a in accepted)

    name = os.path.basename(os.path.normpath(path))
    print('=' * 96)
    print(f'RUN {name}   {len(requests)} requests / {len(accepted)} plans accepted / '
          f'{kinds.get("control_overrun", 0)} control overruns')
    print('=' * 96)
    print('  prefix used on requests : %s' % dict(collections.Counter(c['prefix'] for c in cycles)))
    print('  prefix used on plans    : %s   <- 5 means the model continuation actually happened'
          % dict(plan_prefix))
    print('  queue invalidated        : %s' % dict(invalid))
    print('  completion verdicts      : %s' % dict(completion))
    print('  obs_age@request  ms      : p50 %.0f' % p50([c['obs_age'] for c in cycles]))
    print('  RTT               ms      : p50 %.0f  (pack %.0f / wait %.0f | srv prep %.0f / inf %.0f)'
          % (p50([c['rtt'] for c in cycles]), p50([c['pack'] for c in cycles]), p50([c['wait'] for c in cycles]),
             p50([c['srv_prep'] for c in cycles]), p50([c['srv_inf'] for c in cycles])))
    payloads = [c['bytes'] for c in cycles if c['bytes']]
    if payloads:
        print('  payload           KiB     : p50 %.1f' % (p50(payloads) / 1024))
    if slacks:
        print('  HANDOFF SLACK     ms      : p50 %.0f  min %.0f  max %.0f   (must exceed 60)'
              % (p50(slacks), min(slacks), max(slacks)))
    else:
        print('  HANDOFF SLACK     ms      : n/a (no prefix plan was ever committed)')
    if plans:
        print('  plan duration     s       : p50 %.2f  min %.2f  max %.2f   (training cadence ~1.0-1.5)'
              % (p50(plans) / 1000, min(plans) / 1000, max(plans) / 1000))

    # planner branch and de-oscillation (only present with the new chain)
    branches = collections.Counter(a.get('planner_branch') for a in accepted
                                   if a.get('planner_branch'))
    if branches:
        print('  planner branch            : %s   (rest_to_rest = slow fallback)'
              % dict(branches))
    mismatches = [a['velocity_mismatch_rad_s'] * DEG for a in accepted
                  if a.get('velocity_mismatch_rad_s') is not None]
    if mismatches:
        print('  velocity mismatch   deg/s : p50 %.2f  max %.2f   (tolerance %.0f)'
              % (p50(mismatches), max(mismatches),
                 accepted[0].get('velocity_tol_rad_s', 0) * DEG))
    peaks_v = [a['peak_velocity_deg_s'] for a in accepted if a.get('peak_velocity_deg_s') is not None]
    peaks_a = [a['peak_acceleration_deg_s2'] for a in accepted if a.get('peak_acceleration_deg_s2') is not None]
    if peaks_v:
        print('  peak speed/accel          : v p50 %.1f deg/s (max %.1f) | a p50 %.0f deg/s^2 (max %.0f)'
              % (p50(peaks_v), max(peaks_v), p50(peaks_a), max(peaks_a)))
    cleaned = [a['deosc'] for a in accepted if a.get('deosc')]
    if cleaned:
        print('  de-oscillation            : monotone %.2f -> %.2f | reversals %.0f -> %.0f'
              % (p50([c['before']['monotone'] for c in cleaned]),
                 p50([c['after']['monotone'] for c in cleaned]),
                 p50([c['before']['reversals'] for c in cleaned]),
                 p50([c['after']['reversals'] for c in cleaned])))

    # measured joint speed (feedback, not the commanded reference)
    ticks = [e for e in events if e['kind'] == 'control']
    stamps, positions = [], []
    for event in ticks:
        joints = (event.get('feedback_before_command') or {}).get('joints') or {}
        if not joints:
            continue
        stamps.append(event['monotonic_s'])
        positions.append([joints[f'joint_{i}']['position_rad'] for i in range(1, 5)])
    if len(stamps) > 2:
        stamps = np.asarray(stamps)
        positions = np.asarray(positions)
        speed = np.abs(np.diff(positions, axis=0)) / np.maximum(np.diff(stamps)[:, None], 1e-9) * DEG
        print('  joint speed deg/s         : p50 %s   p95 %s'
              % (' '.join('%.1f' % v for v in np.percentile(speed, 50, axis=0)),
                 ' '.join('%.1f' % v for v in np.percentile(speed, 95, axis=0))))
    return cycles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log_dir', nargs='?')
    parser.add_argument('--latest', type=int, default=0, help='summarise the newest N runs instead')
    parser.add_argument('--root', default='logs_async')
    parser.add_argument('--csv', action='store_true', help='print one CSV row per cycle')
    args = parser.parse_args()

    if args.latest:
        candidates = [os.path.join(args.root, d) for d in os.listdir(args.root)]
        runs = [p for p in candidates if os.path.exists(os.path.join(p, 'events.jsonl'))]
        runs.sort(key=lambda p: os.path.getmtime(os.path.join(p, 'events.jsonl')), reverse=True)
        paths = runs[:args.latest]
    elif args.log_dir:
        paths = [args.log_dir]
    else:
        parser.error('give a log directory or --latest N')

    for path in paths:
        cycles = summarize(path)
        if args.csv:
            print('cycle,prefix,obs_age_ms,rtt_ms,pack_ms,wait_ms,srv_prep_ms,srv_inf_ms,payload_bytes')
            for cycle in cycles:
                print('%d,%d,%s,%s,%s,%s,%s,%s,%s' % (
                    cycle['cycle'], cycle['prefix'],
                    '%.0f' % cycle['obs_age'] if cycle['obs_age'] is not None else '',
                    '%.0f' % cycle['rtt'], '%.0f' % cycle['pack'], '%.0f' % cycle['wait'],
                    '%.0f' % cycle['srv_prep'], '%.0f' % cycle['srv_inf'], cycle['bytes'] or ''))


if __name__ == '__main__':
    main()
