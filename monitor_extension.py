"""Log the extension's CPU and memory over time and draw the idle -> scan -> idle graph.

Chrome runs each extension in its own process (its command line contains
``--extension-process``). This script samples that process every ``--interval``
seconds while it opens safe test URLs in Chrome at fixed times, so the extension
scans them. Output, per run:

    browser_bench/timeseries/<stamp>_<model>.csv    one row per sample
    browser_bench/timeseries/<stamp>_<model>.json   machine, events, summary per phase
    browser_bench/timeseries/<stamp>_<model>.md     the summary as a table
    browser_bench/timeseries/<stamp>_<model>.png    memory and CPU over time

Memory is the process's private memory (Windows PrivateUsage), which should match
the "Memory footprint" column of Chrome's Task Manager; CPU is percent of one core,
as in Chrome's Task Manager. Compare one idle value with Shift+Esc once.

Usage (repo root; Chrome already open with the extension loaded):

    python monitor_extension.py --list                     # find the extension's PID
    python monitor_extension.py --model rf --pid 12345     # one run, about 2 minutes
    python monitor_extension.py --plot a.json b.json c.json --out combined.png

Before each run: choose the model in the popup and reload the extension at
chrome://extensions, so the first scan loads the model cold. Open Chrome's Task
Manager with the Process ID column showing, open and close the popup (only to
wake the extension; do not change the model or scan), read the PID and start the
script straight away. Chrome ends an idle extension's process after about 30 s;
if that happens before the last scan the run is marked not valid. While a run is
recording, type a label and press Enter in this terminal to add a marker.
"""

import argparse
import csv
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import winreg
from datetime import datetime
from statistics import mean

import psutil

OUTDIR = os.path.join('browser_bench', 'timeseries')
SAFE_URL = 'https://www.example.com/'                         # RF 9.0%: no action
TEST_URL = 'https://example.com/recovery-customer-login.php'  # RF 70%: banner; XGB/CatBoost > 80%: blocked page
# (seconds after start, label on the graph, URL opened in Chrome). Chrome ends an extension's
# process about 30 s after its last activity, so the scans are 20 s apart and the run starts
# right after the popup is closed; the long tail shows the process being ended.
SCENARIO = [
    (15, 'URL aman', SAFE_URL),
    (35, 'URL uji', TEST_URL),
    (55, 'URL uji lagi', TEST_URL),
]
DURATION = 120
ENDED = 'proses berakhir'
MIB = 1024 * 1024
NAMES = {'rf': 'Random Forest', 'xgb': 'XGBoost', 'catboost': 'CatBoost'}
COLORS = {'rf': '#2a78d6', 'xgb': '#eb6834', 'catboost': '#1baf7a'}   # as in make_thesis_figures.py
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e3e2de'
CHROME_PATHS = [r'C:\Program Files\Google\Chrome\Application\chrome.exe',
                r'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe',
                os.path.expandvars(r'%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe')]
FIELDS = ['t_s', 'pid', 'private_mib', 'wset_mib', 'cpu_pct']


# --- Finding the process ---

def extension_processes():
    """Chrome's extension processes, oldest first."""
    found = []
    for p in psutil.process_iter(['name']):           # names are cheap; command lines are not
        if (p.info['name'] or '').lower() != 'chrome.exe':
            continue
        try:
            if '--extension-process' in p.cmdline():
                found.append((p.create_time(), p))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return [p for _, p in sorted(found, key=lambda item: item[0])]


def list_processes():
    procs = extension_processes()
    if not procs:
        print('No Chrome extension process found. Is Chrome open with the extension loaded?')
    for p in procs:
        try:
            started = datetime.fromtimestamp(p.create_time()).strftime('%H:%M:%S')
            print(f'PID {p.pid:>6}   started {started}   memory {p.memory_info().private / MIB:6.1f} MiB')
        except psutil.NoSuchProcess:
            pass
    print('Find the same PID in Chrome Task Manager (Shift+Esc; right-click the column header and '
          'tick "Process ID") on the row "Extension: Phishing Detector".')


def pick_process(pid):
    if pid:
        try:
            return psutil.Process(pid)
        except psutil.NoSuchProcess:
            sys.exit(f'No process with PID {pid}: it may have ended. Open and close the popup, '
                     'read the PID again in Chrome Task Manager, and start right away.')
    procs = extension_processes()
    if len(procs) == 1:
        return procs[0]
    sys.exit(f'{len(procs)} extension processes found: run with --list, then pass --pid.')


def machine_info():
    info = {'os': f'Windows {sys.getwindowsversion().major} build {sys.getwindowsversion().build}',
            'logical_cores': psutil.cpu_count(),
            'ram_gib': round(psutil.virtual_memory().total / 1024 ** 3, 1)}
    for key, (hive, path, name) in {
        'cpu': (winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0', 'ProcessorNameString'),
        'chrome_version': (winreg.HKEY_CURRENT_USER, r'Software\Google\Chrome\BLBeacon', 'version'),
    }.items():
        try:
            with winreg.OpenKey(hive, path) as k:
                info[key] = str(winreg.QueryValueEx(k, name)[0]).strip()
        except OSError:
            info[key] = None
    return info


# --- Recording ---

def record(args):
    chrome = args.chrome or next((p for p in CHROME_PATHS if os.path.exists(p)), None)
    if not args.no_open and not chrome:
        sys.exit('chrome.exe not found: pass --chrome PATH, or --no-open to only use your own markers.')
    proc = pick_process(args.pid)
    proc.cpu_percent(None)   # the first call only starts the CPU counter
    ended = None             # when Chrome ended the process, if it did

    markers = queue.Queue()  # labels typed in the terminal while recording
    threading.Thread(target=lambda: [markers.put(line.strip() or 'penanda') for line in sys.stdin],
                     daemon=True).start()

    rows, events = [], []
    pending = [] if args.no_open else list(SCENARIO)
    started = datetime.now()
    t0 = time.perf_counter()
    print(f'Recording PID {proc.pid} for {args.duration} s. Type a label + Enter to add a marker.')
    while True:
        t = time.perf_counter() - t0
        if t >= args.duration:
            break
        while pending and t >= pending[0][0]:
            _, label, url = pending.pop(0)
            subprocess.Popen([chrome, *args.chrome_arg, url])
            events.append({'t': round(t, 2), 'label': label, 'url': url})
            print(f'  {t:6.1f} s  opened {url}')
        while not markers.empty():
            events.append({'t': round(t, 2), 'label': markers.get(), 'url': None})
            print(f'  {t:6.1f} s  marker "{events[-1]["label"]}"')

        try:
            if ended is not None:
                raise psutil.NoSuchProcess(proc.pid)
            mem = proc.memory_info()
            rows.append({'t_s': round(t, 3), 'pid': proc.pid, 'private_mib': round(mem.private / MIB, 2),
                         'wset_mib': round(mem.rss / MIB, 2), 'cpu_pct': round(proc.cpu_percent(None), 1)})
        except psutil.NoSuchProcess:
            # Chrome ends an idle extension's process. A later scan starts a new process that
            # cannot be told apart from other extensions' processes, so it is not followed.
            rows.append({'t_s': round(t, 3), 'pid': '', 'private_mib': '', 'wset_mib': '', 'cpu_pct': ''})
            if ended is None:
                ended = round(t, 2)
                events.append({'t': ended, 'label': ENDED, 'url': None})
                print(f'  {t:6.1f} s  the extension process ended')

        time.sleep(max(0.0, len(rows) * args.interval - (time.perf_counter() - t0)))

    # Valid only if every scheduled scan happened inside the recorded process.
    last_url = max((e['t'] for e in events if e['url']), default=0)
    valid = ended is None or ended > last_url
    if not valid:
        print(f'\nNOT VALID: the extension process ended at {ended} s, before the last scan at {last_url} s, '
              'so some scans ran in a new process this run did not record. Run it again and start '
              'the script right after closing the popup.')
    meta = {'model': args.model, 'started': started.isoformat(timespec='seconds'),
            'interval_s': args.interval, 'duration_s': args.duration, 'machine': machine_info(),
            'process_ended_s': ended, 'valid': valid,
            'events': events, 'phases': summarize(rows, events, args.duration)}
    write_outputs(rows, meta, args.outdir, f"{started:%Y%m%d_%H%M%S}_{args.model}")


def summarize(rows, events, duration):
    """Memory and CPU per phase; phases are split at every event."""
    cuts = [e for e in events if e['label'] != ENDED]
    bounds = [0] + [e['t'] for e in cuts] + [duration]
    labels = ['diam (sebelum)'] + [e['label'] for e in cuts]
    phases = []
    for label, a, b in zip(labels, bounds, bounds[1:]):
        rs = [r for r in rows if a <= r['t_s'] < b and r['private_mib'] != '']
        phase = {'phase': label, 'from_s': a, 'to_s': b, 'samples': len(rs)}
        if rs:
            mem, cpu = [r['private_mib'] for r in rs], [r['cpu_pct'] for r in rs]
            phase.update(mem_mean_mib=round(mean(mem), 1), mem_max_mib=round(max(mem), 1),
                         mem_end_mib=round(mem[-1], 1), cpu_mean_pct=round(mean(cpu), 1), cpu_max_pct=max(cpu))
        phases.append(phase)
    return phases


def write_outputs(rows, meta, outdir, stem):
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, stem)
    with open(base + '.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(base + '.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    m = meta['machine']
    lines = [f"# Extension process over time: {NAMES.get(meta['model'], meta['model'])}", '',
             f"Started {meta['started']}, sampled every {meta['interval_s']} s for {meta['duration_s']} s. "
             f"Machine: {m['cpu']}, {m['logical_cores']} logical cores, {m['ram_gib']} GiB RAM, "
             f"{m['os']}, Chrome {m['chrome_version']}.", '',
             'Memory = private memory of the extension process (MiB); CPU = percent of one core.', '',
             (f"Chrome ended the extension process at {meta['process_ended_s']} s; it uses no memory after that."
              if meta['process_ended_s'] is not None else 'The extension process stayed alive for the whole run.'),
             '' if meta['valid'] else '\n**Not valid:** the process ended before the last scan; run it again.', '',
             '| Phase | From–to (s) | Memory mean | Memory max | Memory at end | CPU mean | CPU max |',
             '|---|---|---:|---:|---:|---:|---:|']
    for p in meta['phases']:
        if p['samples']:
            lines.append(f"| {p['phase']} | {p['from_s']:g}–{p['to_s']:g} | {p['mem_mean_mib']} | "
                         f"{p['mem_max_mib']} | {p['mem_end_mib']} | {p['cpu_mean_pct']} | {p['cpu_max_pct']} |")
        else:
            lines.append(f"| {p['phase']} | {p['from_s']:g}–{p['to_s']:g} | – | – | – | – | – |")
    with open(base + '.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    plot([(meta, rows)], base + '.png')
    print(f'Written: {base}.csv / .json / .md / .png')


# --- Plotting ---

def load_run(path):
    base = os.path.splitext(path)[0]
    with open(base + '.json', encoding='utf-8') as f:
        meta = json.load(f)
    with open(base + '.csv', encoding='utf-8') as f:
        rows = [{k: (float(v) if v != '' else '') for k, v in r.items()} for r in csv.DictReader(f)]
    return meta, rows


def plot(runs, path):
    """Memory (top) and CPU (bottom) over time, one line per run, sharing the time axis."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'Times New Roman', 'font.size': 9, 'axes.edgecolor': MUTED,
        'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
        'legend.frameon': False, 'savefig.dpi': 300,
    })
    fig, (ax_mem, ax_cpu) = plt.subplots(2, 1, figsize=(5.6, 4.0), sharex=True)
    mem_top = cpu_top = 0
    for meta, rows in runs:
        # After Chrome ends the process the extension holds no memory and uses no CPU: plot 0.
        t = [r['t_s'] for r in rows]
        mem = [r['private_mib'] if r['private_mib'] != '' else 0.0 for r in rows]
        cpu = [r['cpu_pct'] if r['cpu_pct'] != '' else 0.0 for r in rows]
        color = COLORS.get(meta['model'], INK)
        width = 1.4 if len(runs) <= 3 else 1.0   # thinner lines when each model has several runs
        ax_mem.plot(t, mem, color=color, linewidth=width, label=NAMES.get(meta['model'], meta['model']))
        ax_cpu.plot(t, cpu, color=color, linewidth=width * 0.7)
        mem_top = max([mem_top] + [v for v in mem if not math.isnan(v)])
        cpu_top = max([cpu_top] + [v for v in cpu if not math.isnan(v)])
    # Headroom so the lines stay clear of the event labels; CPU keeps a 0-5% scale when idle.
    ax_mem.set_ylim(0, max(mem_top, 1) * 1.15)
    ax_cpu.set_ylim(0, max(cpu_top, 5) * 1.15)

    # Event lines from the first run; with several runs only the scheduled URLs, which every run shares.
    events = [e for e in runs[0][0]['events'] if len(runs) == 1 or e['url']]
    first = events[0]['t'] if events else runs[0][0]['duration_s']
    for ax in (ax_mem, ax_cpu):
        ax.axvspan(0, first, color=GRID, alpha=0.6, linewidth=0)
        for e in events:   # dashed: scheduled URL; dotted: your marker or a process restart
            ax.axvline(e['t'], color=MUTED, linestyle=(0, (3, 3)) if e['url'] else (0, (1, 2)), linewidth=0.7)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.tick_params(length=0)
    ax_mem.annotate('diam', xy=(first / 2, 1), xycoords=('data', 'axes fraction'),
                    ha='center', va='bottom', fontsize=7.5, color=MUTED)
    for e in events:
        if e['url']:
            ax_mem.annotate(e['label'], xy=(e['t'], 1), xycoords=('data', 'axes fraction'),
                            xytext=(2, 0), textcoords='offset points', ha='left', va='bottom', fontsize=7.5)
        else:
            ax_mem.annotate(e['label'], xy=(e['t'], 0.03), xycoords=('data', 'axes fraction'), rotation=90,
                            xytext=(2, 0), textcoords='offset points', ha='left', va='bottom',
                            fontsize=7, color=MUTED)
    ax_mem.set_ylabel('Memori (MB)')   # Chrome's K / 1024, written MB as in Tabel 4.6 of the thesis
    ax_cpu.set_ylabel('CPU (% satu inti)')
    ax_cpu.set_xlabel('Waktu sejak mulai (detik)')
    ax_cpu.set_xlim(0, runs[0][0]['duration_s'])
    if len(runs) > 1:
        handles, labels = ax_mem.get_legend_handles_labels()
        per_model = dict(zip(labels, handles))   # one legend entry per model, however many runs
        fig.legend(per_model.values(), per_model.keys(), loc='lower center', ncol=len(per_model), fontsize=8.5)
        fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    else:
        ax_mem.text(1, 1.08, NAMES.get(runs[0][0]['model'], runs[0][0]['model']), transform=ax_mem.transAxes,
                    ha='right', va='bottom', fontsize=8.5, color=MUTED)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, facecolor='#ffffff')
    plt.close(fig)


def summarize_runs(runs, path):
    """Per model over several runs: mean (min–max) of the numbers the figure shows."""
    def fmt(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return '–'
        return f'{mean(vals):.1f} ({min(vals):.1f}–{max(vals):.1f})' if len(vals) > 1 else f'{vals[0]:.1f}'

    by_model, skipped = {}, []
    for meta, rows in runs:
        if not meta.get('valid', True):
            skipped.append(meta['started'])
            continue
        idle, first = meta['phases'][0], meta['phases'][1]
        scans = [e['t'] for e in meta['events'] if e['url']]
        halfway = (idle['mem_mean_mib'] + first['mem_end_mib']) / 2
        by_model.setdefault(meta['model'], []).append({
            'idle': idle['mem_mean_mib'], 'peak': first['mem_max_mib'], 'settled': first['mem_end_mib'],
            'cpu_first': first['cpu_max_pct'],
            # highest CPU within 3 s of the second and third scan (model already loaded)
            'cpu_later': max((r['cpu_pct'] for r in rows if r['cpu_pct'] != ''
                              and any(s <= r['t_s'] < s + 3 for s in scans[1:])), default=None),
            # first sample after the last scan below halfway between idle and settled memory
            'freed': next((r['t_s'] - scans[-1] for r in rows if r['t_s'] > scans[-1]
                           and (r['private_mib'] == '' or r['private_mib'] < halfway)), None),
            'end': rows[-1]['private_mib'] or 0.0,
            'ended': meta.get('process_ended_s') is not None,
        })

    lines = ['# Extension process over time: summary of runs', '',
             'Each cell: mean (min–max) over the runs. Memory in MiB (Chrome Task Manager "Memory '
             'footprint" K / 1024; the thesis writes this unit as MB, as in Tabel 4.6); CPU in percent '
             'of one core, sampled every 0.5 s, so a scan that takes a few milliseconds barely shows.', '',
             '| Model | Runs | Idle | Peak at first scan | Settled after first scan | CPU peak, first scan | '
             'CPU peak, later scans | Memory freed (s after last scan) | Memory at end of run | Process ended |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for model, rs in by_model.items():
        cells = [fmt([r[k] for r in rs]) for k in ('idle', 'peak', 'settled', 'cpu_first', 'cpu_later', 'freed', 'end')]
        lines.append(f"| {NAMES.get(model, model)} | {len(rs)} | " + ' | '.join(cells)
                     + f" | {sum(r['ended'] for r in rs)} of {len(rs)} |")
    lines += ['', 'Runs: ' + ', '.join(f"`{m['started']}` ({m['model']})" for m, _ in runs) + '.']
    if skipped:
        lines.append('Left out as not valid: ' + ', '.join(skipped) + '.')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--list', action='store_true', help='list Chrome extension processes and exit')
    ap.add_argument('--model', choices=sorted(NAMES), help='model chosen in the popup for this run')
    ap.add_argument('--pid', type=int, help='extension process ID (see --list); optional if there is only one')
    ap.add_argument('--interval', type=float, default=0.5, help='seconds between samples (default 0.5)')
    ap.add_argument('--duration', type=float, default=DURATION, help=f'seconds to record (default {DURATION})')
    ap.add_argument('--no-open', action='store_true', help='do not open the test URLs; use your own markers')
    ap.add_argument('--chrome', help='path to chrome.exe (found automatically if installed normally)')
    ap.add_argument('--chrome-arg', action='append', default=[],
                    help='extra Chrome argument, e.g. --chrome-arg="--profile-directory=Profile 1"')
    ap.add_argument('--outdir', default=OUTDIR)
    ap.add_argument('--plot', nargs='+', metavar='RUN', help='draw saved runs (.json or .csv) in one figure')
    ap.add_argument('--out', help='output .png for --plot')
    args = ap.parse_args()

    if args.list:
        list_processes()
    elif args.plot:
        out = args.out or os.path.join(args.outdir, f'combined_{datetime.now():%Y%m%d_%H%M%S}.png')
        runs = [load_run(p) for p in args.plot]
        plot(runs, out)
        summarize_runs(runs, os.path.splitext(out)[0] + '.md')
        print(f'Written: {out} and {os.path.splitext(out)[0]}.md')
    elif args.model:
        record(args)
    else:
        ap.error('pass --list, --model MODEL or --plot RUN ...')


if __name__ == '__main__':
    main()
