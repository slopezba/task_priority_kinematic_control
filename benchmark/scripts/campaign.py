#!/usr/bin/env python3
"""Runs the benchmark of several builds in turns and compares each one with the first.

  campaign.py --output results --urdf data/cirtesub_dual_alpha.urdf --config <yaml> \\
    --build "original=bash run.sh ~/ws_original" --build "accelerated=bash run.sh ~/ws_accelerated"

The builds alternate inside every repetition, so that a slow drift of the machine (heat,
other load) reaches all of them alike. Leaves the raw data of every run, runs.csv with one
row per run and measurement, and summary.csv with the medians over the repetitions. In a
controller run, a deadline is missed when the command is ready after the next cycle should start.
"""
import argparse
import csv
import json
import os
import platform
import shlex
import subprocess
import sys
import time

import numpy as np

STATISTICS = {
    'mean': np.mean, 'std': np.std, 'min': np.min, 'p50': np.median,
    'p95': lambda x: np.quantile(x, 0.95), 'p99': lambda x: np.quantile(x, 0.99),
    'p99.9': lambda x: np.quantile(x, 0.999), 'max': np.max}


def read_run(prefix):
    with open(prefix + '_cycles.csv') as file:
        rows = csv.reader(file)
        names = next(rows)
        data = np.array(list(rows), float)
    raw = open(prefix + '_commands.bin', 'rb').read()
    width = int(np.frombuffer(raw[:8], np.uint64)[0])
    return {n: data[:, i] for i, n in enumerate(names)}, np.frombuffer(raw[8:]).reshape(-1, width)


def read_extra(prefix, mode):
    """CPU and memory of a run and, in closed loop, its tracking error and task interference."""
    out = {}
    if os.path.exists(prefix + '_usage.json') and mode == 'controller':
        with open(prefix + '_usage.json') as file:
            usage = json.load(file)
        out.update({k: {'mean': v} for k, v in usage.items() if k != 'wall_s'})
    for suffix in ('_tracking.csv', '_priority.csv'):
        if mode != 'tracking' or not os.path.exists(prefix + suffix):
            continue
        with open(prefix + suffix) as file:
            rows = csv.reader(file)
            names = next(rows)
            data = np.array(list(rows), float)
        for i, name in enumerate(names):
            out[name] = {k: float(f(data[:, i])) for k, f in STATISTICS.items()}
            out[name]['rms'] = float(np.sqrt(np.mean(data[:, i] ** 2)))
    return out


def machine():
    info = {'date': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'platform': platform.platform(),
            'cpus': os.cpu_count(), 'governor': None, 'model': None}
    for key, path in (('governor', '/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'),
                      ('model', '/proc/device-tree/model')):
        if os.path.exists(path):
            info[key] = open(path).read().strip('\0\n')
    if not info['model']:
        info['model'] = next((line.split(':')[1].strip() for line in open('/proc/cpuinfo')
                              if line.startswith('model name')), None)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--build', action='append', required=True, metavar='LABEL=COMMAND')
    parser.add_argument('--output', required=True)
    parser.add_argument('--urdf', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--repetitions', type=int, default=5)
    parser.add_argument('--rate', type=float, nargs='+', default=[200.0],
                        help='cycles per second of the controller, one or several')
    parser.add_argument('--arms', type=int, nargs='+', default=[2], choices=(1, 2))
    parser.add_argument('--scenarios', nargs='+', default=['pose', 'facing'],
                        choices=('pose', 'facing', 'switching'))
    parser.add_argument('--modes', nargs='+', default=['library', 'controller'],
                        choices=('library', 'controller', 'tracking'),
                        help='tracking: the library in closed loop at each rate')
    parser.add_argument('--seconds', type=float, default=10.0, help='length of a controller run')
    parser.add_argument('--library-cycles', type=int, default=5000)
    parser.add_argument('--extra', default='', help='more options for the benchmark, e.g. "--cpu 3 --fifo 60"')
    args = parser.parse_args()
    builds = [build.split('=', 1) for build in args.build]
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, 'machine.json'), 'w') as file:
        json.dump({**machine(), 'arguments': sys.argv[1:]}, file, indent=2)

    cases = []
    for arms in args.arms:
        for scenario in args.scenarios:
            if arms == 1 and scenario == 'facing':
                continue  # Needs both arms
            base = ['--arms', str(arms), '--scenario', scenario]
            if 'library' in args.modes:
                cases.append(((arms, scenario, 'library', 0), base + [
                    '--mode', 'library', '--cycles', str(args.library_cycles)]))
            for rate in args.rate:
                timed = ['--rate', str(rate), '--cycles', str(int(rate * args.seconds))]
                if 'controller' in args.modes:
                    cases.append(((arms, scenario, 'controller', rate),
                                  base + timed + ['--mode', 'controller', '--subscribers']))
                if 'tracking' in args.modes and scenario == 'pose':
                    cases.append(((arms, scenario, 'tracking', rate), base + timed + [
                        '--mode', 'library', '--closed-loop', '--check', '--warmup', '0']))
    runs, commands = {}, {}
    for repetition in range(args.repetitions):
        order = builds[repetition % len(builds):] + builds[:repetition % len(builds)]
        for case, options in cases:
            arms, scenario, mode, rate = case
            for label, command in order:
                name = f'{label}_{mode}_{scenario}_{arms}arms' + (f'_{rate:g}hz' if rate else '')
                prefix = os.path.join(args.output, f'{name}_{repetition + 1}')
                with open(prefix + '.log', 'w') as log:
                    subprocess.run(
                        shlex.split(command) + options + shlex.split(args.extra) + [
                            '--urdf', args.urdf, '--config', args.config, '--output', prefix],
                        stdout=log, stderr=subprocess.STDOUT, check=True)
                columns, output = read_run(prefix)
                measured = {}
                for column, values in columns.items():
                    if column.endswith(('_us', '_allocs')) and not (
                            column.startswith(('wakeup', 'response')) and column.endswith('_allocs')):
                        measured[column] = {k: float(f(values)) for k, f in STATISTICS.items()}
                if mode == 'controller':
                    measured['missed_deadline_percent'] = {
                        'mean': 100 * float(np.mean(columns['response_us'] > 1e6 / rate))}
                for column, values in read_extra(prefix, mode).items():
                    measured[column] = values
                for column, values in measured.items():
                    runs.setdefault((*case, column, label), []).append(values)
                commands.setdefault((*case, label), output)
        print(f'repetition {repetition + 1} of {args.repetitions} done', flush=True)

    head = ['arms', 'scenario', 'mode', 'rate_hz', 'measurement', 'build']
    with open(os.path.join(args.output, 'runs.csv'), 'w', newline='') as file:
        out = csv.writer(file)
        out.writerow([*head, 'repetition', *STATISTICS])
        for key, values in runs.items():
            for i, value in enumerate(values):
                out.writerow([*key, i + 1, *(f'{value[s]:.4g}' if s in value else '' for s in STATISTICS)])
    with open(os.path.join(args.output, 'summary.csv'), 'w', newline='') as file:
        out = csv.writer(file)
        out.writerow([*head, 'statistic', 'median', 'minimum', 'maximum', 'change_percent'])
        for key, values in runs.items():
            for s in values[0]:
                x = [v[s] for v in values]
                first = np.median([v[s] for v in runs[(*key[:-1], builds[0][0])]])
                change = f'{100 * (np.median(x) / first - 1):.1f}' if first else ''
                out.writerow([*key, s, f'{np.median(x):.4g}', f'{min(x):.4g}', f'{max(x):.4g}', change])
    with open(os.path.join(args.output, 'equivalence.csv'), 'w', newline='') as file:
        out = csv.writer(file)
        out.writerow([*head[:4], 'build', 'cycles', 'cycles_differing_over_1e-9',
                      'p99.9_difference', 'maximum_difference'])
        for key, output in commands.items():
            if key[1] == 'switching' and key[2] == 'controller':
                continue  # The services act on a different cycle in every run
            difference = np.abs(output - commands[(*key[:-1], builds[0][0])])
            out.writerow([*key, len(output), int((difference.max(1) > 1e-9).sum()),
                          f'{np.quantile(difference, 0.999):.3g}', f'{difference.max():.3g}'])


if __name__ == '__main__':
    main()
