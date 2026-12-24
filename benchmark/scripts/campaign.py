#!/usr/bin/env python3
"""Runs the benchmark of several builds in turns and compares each one with the first.

  campaign.py --output results --urdf data/cirtesub_dual_alpha.urdf --config <yaml> \\
    --build "original=bash run.sh ~/ws_original" --build "accelerated=bash run.sh ~/ws_accelerated"

The builds alternate inside every repetition, so that a slow drift of the machine (heat,
other load) reaches all of them alike. Leaves the raw data of every run, runs.csv with one
row per run and measurement, and summary.csv with the medians over the repetitions.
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
    'mean': np.mean, 'p50': np.median, 'p99': lambda x: np.quantile(x, 0.99),
    'p99.9': lambda x: np.quantile(x, 0.999), 'max': np.max}


def read_run(prefix):
    with open(prefix + '_cycles.csv') as file:
        rows = csv.reader(file)
        names = next(rows)
        data = np.array(list(rows), float)
    raw = open(prefix + '_commands.bin', 'rb').read()
    width = int(np.frombuffer(raw[:8], np.uint64)[0])
    return {n: data[:, i] for i, n in enumerate(names)}, np.frombuffer(raw[8:]).reshape(-1, width)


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
    parser.add_argument('--rate', type=float, default=200.0, help='cycles per second of the controller')
    parser.add_argument('--seconds', type=float, default=10.0, help='length of a controller run')
    parser.add_argument('--library-cycles', type=int, default=5000)
    parser.add_argument('--extra', default='', help='more options for the benchmark, e.g. "--cpu 3 --fifo 60"')
    args = parser.parse_args()
    builds = [build.split('=', 1) for build in args.build]
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, 'machine.json'), 'w') as file:
        json.dump({**machine(), 'arguments': sys.argv[1:]}, file, indent=2)

    modes = {
        'library': ['--mode', 'library', '--cycles', str(args.library_cycles)],
        'controller': ['--mode', 'controller', '--subscribers', '--rate', str(args.rate),
                       '--cycles', str(int(args.rate * args.seconds))]}
    runs, commands = {}, {}
    for repetition in range(args.repetitions):
        order = builds[repetition % len(builds):] + builds[:repetition % len(builds)]
        for scenario in ('pose', 'facing'):
            for mode, options in modes.items():
                for label, command in order:
                    prefix = os.path.join(args.output, f'{label}_{mode}_{scenario}_{repetition + 1}')
                    with open(prefix + '.log', 'w') as log:
                        subprocess.run(
                            shlex.split(command) + options + shlex.split(args.extra) + [
                                '--scenario', scenario, '--urdf', args.urdf, '--config', args.config,
                                '--output', prefix], stdout=log, stderr=subprocess.STDOUT, check=True)
                    columns, output = read_run(prefix)
                    for name, values in columns.items():
                        if name.endswith(('_us', '_allocs')) and not (
                                name.startswith(('wakeup', 'response')) and name.endswith('_allocs')):
                            runs.setdefault((scenario, mode, name, label), []).append(
                                {k: float(f(values)) for k, f in STATISTICS.items()})
                    commands.setdefault((scenario, mode, label), output)
        print(f'repetition {repetition + 1} of {args.repetitions} done', flush=True)

    with open(os.path.join(args.output, 'runs.csv'), 'w', newline='') as file:
        out = csv.writer(file)
        out.writerow(['scenario', 'mode', 'measurement', 'build', 'repetition', *STATISTICS])
        for key, values in runs.items():
            for i, value in enumerate(values):
                out.writerow([*key, i + 1, *(f'{value[s]:.4g}' for s in STATISTICS)])
    with open(os.path.join(args.output, 'summary.csv'), 'w', newline='') as file:
        out = csv.writer(file)
        out.writerow(['scenario', 'mode', 'measurement', 'build', 'statistic',
                      'median', 'minimum', 'maximum', 'change_percent'])
        for (scenario, mode, name, label), values in runs.items():
            for s in STATISTICS:
                x = [v[s] for v in values]
                first = np.median([v[s] for v in runs[scenario, mode, name, builds[0][0]]])
                change = f'{100 * (np.median(x) / first - 1):.1f}' if first else ''
                out.writerow([scenario, mode, name, label, s, f'{np.median(x):.4g}',
                              f'{min(x):.4g}', f'{max(x):.4g}', change])
    with open(os.path.join(args.output, 'equivalence.csv'), 'w', newline='') as file:
        out = csv.writer(file)
        out.writerow(['scenario', 'mode', 'build', 'cycles', 'cycles_differing_over_1e-9',
                      'p99.9_difference', 'maximum_difference'])
        for (scenario, mode, label), output in commands.items():
            difference = np.abs(output - commands[scenario, mode, builds[0][0]])
            out.writerow([scenario, mode, label, len(output), int((difference.max(1) > 1e-9).sum()),
                          f'{np.quantile(difference, 0.999):.3g}', f'{difference.max():.3g}'])


if __name__ == '__main__':
    main()
