"""Live recorded traces and standalone PNG/CSV evaluation artifacts; no HTML."""
import csv
import json
from pathlib import Path
import textwrap

import numpy as np

from .presentation_metrics import evaluation_window, number, summarize, timestamp_delay, unique_frames

TEAL, ORANGE, INK = '#137d83', '#bf7828', '#183342'


def evaluation_rows(summary):
    """Explicit metric sources distinguish controller estimates from accuracy."""
    s = summary
    rows = []

    def add(section, title, key, unit, source, digits=2):
        value = s.get(key)
        text = f'{value:.{digits}f}' if number(value) else str(value) if value is not None else 'N/A'
        rows.append((section, title, text, unit, source))

    add('Run', 'Lighting condition', 'lighting', '', 'Operator label')
    rows.append(('Run', 'Camera image size', ', '.join(s.get('image_sizes', [])) or 'N/A', 'px', 'Recorded geometry dimensions'))
    add('Run', 'Evaluation duration', 'duration_seconds', 's', 'Lap window when both markers exist; otherwise recording')
    add('Run', 'Lap time', 'lap_seconds', 's', s['lap_source'])
    add('Run', 'Completion', 'completion', '', 'Operator label; not inferred from lane validity')
    add('Run', 'Border contacts', 'border_contacts', 'count', 'Operator observation; N/A when not supplied', 0)
    for title, key, unit, source in [
        ('Center mean absolute error', 'center_mae_px', 'px', 'Published lookahead center; valid frames only'),
        ('Center root mean square error', 'center_rmse_px', 'px', 'Published lookahead center; valid frames only'),
        ('Center 95th absolute error', 'center_p95_abs_px', 'px', 'Published lookahead center; valid frames only'),
        ('Center maximum absolute error', 'center_max_abs_px', 'px', 'Published lookahead center; valid frames only'),
        ('Center signed mean / bias', 'center_bias_px', 'px', 'Positive: center lies right of image midpoint'),
        ('Center error standard deviation', 'center_std_px', 'px', 'Variation of signed image error'),
        ('Normalized center MAE', 'center_mae_units', 'units', '1000 units spans image width; compares resolutions'),
        ('Normalized center RMSE', 'center_rmse_units', 'units', '1000 units spans image width'),
        ('Near-row mean absolute error', 'near_mae_px', 'px', 'Supported near-row center, not physical robot offset'),
        ('Near offset / visible lane width', 'near_lane_offset_mae_percent', '%',
         f'Both-boundary near-row samples only: n={s.get("near_lane_offset_samples", 0)}'),
    ]:
        add('Image centering', title, key, unit, source)
    for title, key, unit, source, digits in [
        ('Average commanded speed', 'average_commanded_mps', 'm/s', 'Time weighted /cmd_vel; includes stops', 3),
        ('Average measured speed', 'average_measured_mps', 'm/s', 'Time weighted wheel odometry; includes stops', 3),
        ('Average moving commanded speed', 'average_moving_commanded_mps', 'm/s', 'Command intervals above 0.001 m/s', 3),
        ('Measured speed standard deviation', 'measured_speed_std_mps', 'm/s', 'Wheel-odometry samples', 3),
        ('Maximum measured speed', 'maximum_measured_mps', 'm/s', 'Wheel-odometry samples', 3),
        ('Average absolute steering rate', 'average_abs_commanded_angular', 'rad/s', 'Time weighted absolute /cmd_vel angular.z', 3),
        ('Observed moving time', 'moving_seconds', 's', 'Command intervals above 0.001 m/s', 2),
        ('Observed stopped time', 'stopped_seconds', 's', 'Command intervals at or below 0.001 m/s', 2),
        ('Command time coverage', 'command_coverage_percent', '%', 'Observed command interval duration / evaluation duration', 1),
    ]:
        add('Motion', title, key, unit, source, digits)
    for title, key, unit, source in [
        ('Camera delivery rate', 'camera_fps', 'FPS', 'Unique camera source stamps / evaluation duration'),
        ('Processed image rate', 'processed_fps', 'FPS', 'Unique geometry source stamps, including invalid lanes'),
        ('Valid lane output rate', 'lane_fps', 'FPS', 'Unique valid geometry source stamps'),
        ('DINO pipeline compute capacity', 'neural_compute_fps_mean', 'FPS', '1 / mean sampled detector runtime; not camera delivery'),
        ('Mean DINO pipeline processing time', 'model_processing_ms_mean', 'ms', 'Detector runtime includes head and postprocessing'),
        ('Mean image timestamp age', 'latency_ms_mean', 'ms', s['latency_kind']),
        ('Median image timestamp age', 'latency_ms_p50', 'ms', s['latency_kind']),
        ('95th percentile image timestamp age', 'latency_ms_p95', 'ms', s['latency_kind']),
        ('Maximum image timestamp age', 'latency_ms_max', 'ms', s['latency_kind']),
    ]:
        add('Timing', title, key, unit, source)
    for title, key, unit, source, digits in [
        ('Valid lane frames', 'valid_lane_percent', '%', 'Valid unique frames / all unique geometry frames', 1),
        ('Both-boundary frames', 'both_boundary_percent', '%', 'State 2 / all unique geometry frames', 1),
        ('Single-boundary frames', 'single_boundary_percent', '%', 'States 1 or 3 / all unique geometry frames', 1),
        ('Observed lane-loss episodes', 'lane_loss_events', 'count', 'Contiguous invalid geometry sequences', 0),
        ('Observed lane-loss duration', 'lane_loss_seconds', 's', 'Invalid geometry until next received geometry', 3),
        ('Longest observed lane-loss episode', 'longest_lane_loss_ms', 'ms', 'Not the complete stop and acceleration recovery time', 1),
        ('Average ROI image brightness', 'roi_luminance_mean_0_255', '0–255', 'Image grayscale mean; not calibrated illuminance', 1),
    ]:
        add('Detection / lighting', title, key, unit, source, digits)
    rows.extend([
        ('Ground truth', 'Physical cross-track error', 'Not measured', '', 'Requires calibrated physical ground truth'),
        ('Ground truth', 'Segmentation IoU / precision / recall', 'Not measured', '', 'Requires annotated evaluation masks'),
    ])
    return rows


def state_intervals(rows, start):
    geometry = unique_frames([r for r in rows if r['topic'] == 'geometry'])
    intervals, previous = [], None
    for row in geometry:
        state = row['data'].get('state', 0) if row['data'].get('valid') else 0
        t = row['monotonic'] - start
        if previous is None:
            previous = (state, t)
        elif state != previous[0]:
            intervals.append((previous[0], previous[1], t))
            previous = (state, t)
    if previous and geometry:
        intervals.append((previous[0], previous[1], geometry[-1]['monotonic'] - start))
    return intervals


def draw_traces(fig, axes, record):
    rows, lap_start, lap_finish = evaluation_window(record)
    start = lap_start if lap_finish is not None else rows[0]['monotonic'] if rows else 0.
    for ax in axes:
        ax.clear()
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    geometry = unique_frames([r for r in rows if r['topic'] == 'geometry'])
    for field, label, color in [('lookahead_error_units', 'Lookahead', TEAL), ('near', 'Near row', ORANGE)]:
        values = []
        for r in geometry:
            d = r['data']
            value = (d.get(field) * d['image_width'] / 1000 if field != 'near'
                     and number(d.get(field)) and number(d.get('image_width')) else
                     d.get('near', {}).get('error_px') if isinstance(d.get('near'), dict) and field == 'near' else None)
            values.append((r['monotonic'] - start, value if d.get('valid') and number(value) else np.nan))
        if values:
            axes[0].plot(*zip(*values), label=label, color=color, lw=1.2)
    axes[0].axhline(0, color='#7d8c93', lw=.8)
    axes[0].set_ylabel('Image error (px)')
    axes[0].set_title('Image-space centering · gaps remain visible', loc='left')
    for topic, label, color in [('command', 'Commanded', INK), ('odometry', 'Wheel odometry', TEAL)]:
        values = [(r['monotonic'] - start, r['data']['linear']) for r in rows
                  if r['topic'] == topic and number(r['data'].get('linear'))]
        if values:
            axes[1].plot(*zip(*values), label=label, color=color, lw=1.1)
    axes[1].set_ylabel('Speed (m/s)')
    axes[1].set_title('Commanded and measured forward speed', loc='left')
    delays = [(r['monotonic'] - start, *timestamp_delay(r)) for r in rows if r['topic'] == 'status']
    delays = [r for r in delays if r[1] is not None]
    if delays:
        preferred = ('Image to command publication' if any(r[2]=='Image to command publication' for r in delays)
                     else 'Image age at control tick (proxy)')
        delays = [r for r in delays if r[2]==preferred]
    if not delays:
        delays = [(r['monotonic'] - start, *timestamp_delay(r)) for r in geometry if timestamp_delay(r)[0] is not None]
    if delays:
        axes[2].plot([r[0] for r in delays], [r[1] for r in delays], color=ORANGE, lw=1.1)
    axes[2].set_ylabel('Timestamp age (ms)')
    axes[2].set_title(delays[0][2] if delays else 'Timestamp age unavailable', loc='left', fontsize=9)
    for topic, label, color, valid_only in [('camera', 'Camera', INK, False),
            ('geometry', 'Processed', ORANGE, False), ('geometry', 'Valid lane', TEAL, True)]:
        bins = {}
        for r in rows:
            if r['topic'] == topic and (not valid_only or r['data'].get('valid')):
                stamp = r['data'].get('source_stamp_ns')
                if isinstance(stamp, int) and stamp > 0:
                    bins.setdefault(int(r['monotonic'] - start), set()).add(stamp)
        elapsed = (rows[-1]['monotonic'] - start) if rows else 0.
        complete = list(range(max(0,int(elapsed)))) if bins else []
        if complete:
            axes[3].step([b + .5 for b in complete], [len(bins.get(b,set())) for b in complete],
                         where='mid', label=label, color=color, lw=1.1)
    axes[3].set_ylabel('Delivery rate (FPS)')
    axes[3].set_title('Delivered images and lane estimates', loc='left')
    axes[3].set_xlabel('Lap time (s) · manual markers' if lap_finish is not None else 'Recording time (s)')
    for state, a, b in state_intervals(rows, start):
        if state in (0, 1, 3):
            color = {0: '#949da4', 1: '#e9c331', 3: '#44c6db'}[state]
            for ax in axes:
                ax.axvspan(a, b, color=color, alpha=.12, lw=0)
    for ax in (axes[0], axes[1], axes[3]):
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='upper right', frameon=False, fontsize=8, ncol=3)
    label = record.get('metadata', {}).get('label', '')
    lighting = record.get('metadata', {}).get('lighting', 'unspecified')
    fig.suptitle(f'TurtleBot3 recorded evaluation · {lighting} lighting' + (f' · {label}' if label else ''),
                 color=INK, fontsize=12, weight='bold')
    fig.text(.01, .008, 'Image error is not physical cross-track error. Timestamp ages are uncorrected; motor response excluded. '
             'Shading: yellow only / white only / lane lost.', fontsize=7, color='#53656f')


class LivePlots:
    def __init__(self):
        import matplotlib.pyplot as plt
        self.plt = plt
        plt.ion()
        self.fig, self.axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
        self.fig.subplots_adjust(top=.92, bottom=.08, hspace=.4)
        self.fig.canvas.manager.set_window_title('TurtleBot3 live recorded metrics')
        plt.show(block=False)

    def update(self, record):
        if self.plt.fignum_exists(self.fig.number):
            # The footer is replaced rather than accumulating on each update.
            for text in list(self.fig.texts):
                if text is not getattr(self.fig, '_suptitle', None):
                    text.remove()
            draw_traces(self.fig, self.axes, record)
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()

    def close(self):
        self.plt.close(self.fig)


def export_evaluation(record, destination):
    import matplotlib.pyplot as plt
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    summary = summarize(record, destination.parent.name)
    rows = evaluation_rows(summary)
    with (destination / 'evaluation_table.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Section', 'Metric', 'Value', 'Unit', 'Measurement source'])
        writer.writerows(rows)
    (destination / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    fig.subplots_adjust(top=.93, bottom=.07, hspace=.4)
    draw_traces(fig, axes, record)
    fig.savefig(destination / 'performance.png', dpi=180, facecolor='white')
    # Separate PNGs use the same plotted data and axis scales as the overview.
    fig.canvas.draw()
    for ax, name in zip(axes, ('center_error', 'linear_velocity', 'timestamp_age', 'frame_rates')):
        ax.tick_params(labelbottom=True)
        ax.set_xlabel('Elapsed evaluation time (s)')
        fig.canvas.draw()
        extent = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(destination / (name + '.png'), dpi=200, bbox_inches=extent.expanded(1.02, 1.08), facecolor='white')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(15, max(10, .29 * len(rows) + 2.4)))
    ax.axis('off')
    cells = [[textwrap.fill(title, 35), value, unit, textwrap.fill(source, 52)]
             for _, title, value, unit, source in rows]
    table = ax.table(cellText=cells, colLabels=['Metric', 'Recorded value', 'Unit', 'Source / interpretation'],
                     colWidths=[.31, .14, .09, .46], loc='center', cellLoc='left', bbox=[0, .04, 1, .9])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#d9e3e7')
        cell.set_linewidth(.5)
        if r == 0:
            cell.set_facecolor(INK)
            cell.set_text_props(color='white', weight='bold')
        else:
            cell.set_facecolor('#eef6f5' if r % 2 else '#ffffff')
            if c == 1:
                cell.set_text_props(weight='bold', color=INK)
    ax.text(0, .99, 'TurtleBot3 · recorded evaluation metrics', transform=ax.transAxes,
            fontsize=17, weight='bold', color=INK)
    ax.text(0, .96, f'{summary["recording"]} | Lighting: {summary["lighting"]} | '
            f'{summary.get("label") or "Operator-recorded run"}', transform=ax.transAxes, fontsize=10)
    ax.text(0, .01, '\n'.join(textwrap.wrap(summary['scope'], 145)), transform=ax.transAxes,
            fontsize=8, color='#53656f', va='top')
    fig.savefig(destination / 'evaluation_table.png', dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    selected = {'Lap time', 'Center mean absolute error', 'Center root mean square error',
                'Center 95th absolute error', 'Average commanded speed', 'Average measured speed',
                'Camera delivery rate', 'Processed image rate', 'Valid lane output rate',
                'Mean image timestamp age', '95th percentile image timestamp age',
                'Valid lane frames', 'Observed lane-loss episodes', 'Border contacts'}
    compact = [[title,value,unit] for _,title,value,unit,_ in rows if title in selected]
    fig, ax = plt.subplots(figsize=(14,8))
    ax.axis('off')
    table = ax.table(cellText=compact,colLabels=['Metric','Recorded value','Unit'],
                     colWidths=[.63,.24,.13],cellLoc='left',bbox=[0,.10,1,.77])
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor('#d9e3e7')
        cell.set_facecolor(INK if r==0 else '#eef6f5' if r%2 else 'white')
        if r==0:
            cell.set_text_props(color='white',weight='bold')
        elif c==1:
            cell.set_text_props(color=INK,weight='bold')
    ax.text(0,.96,'TurtleBot3 · recorded performance summary',fontsize=20,weight='bold',color=INK,transform=ax.transAxes)
    ax.text(0,.90,f'{summary["lighting"]} lighting | {", ".join(summary["image_sizes"]) or "Size unavailable"} | '
            f'{summary.get("label") or summary["recording"]}',fontsize=11,transform=ax.transAxes)
    ax.text(0,.03,'Image errors are image-space estimates. Timestamp ages are uncorrected; motor response excluded.\n'
            'Lap time and contacts require operator labels. N/A means unavailable.',fontsize=9,color='#53656f',transform=ax.transAxes)
    fig.savefig(destination/'evaluation_summary.png',dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    with (destination.parent/'timeseries.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['Elapsed evaluation seconds','Topic','Source timestamp ns','Lane state','Valid lane',
                         'Lookahead error px','Lookahead error units','Near error px','Commanded linear mps',
                         'Measured linear mps','Angular radps','Image timestamp age ms'])
        samples,start,finish=evaluation_window(record)
        start=start if finish is not None else samples[0]['monotonic'] if samples else 0.
        for r in samples:
            d=r['data'];error=d.get('lookahead_error_units');width=d.get('image_width')
            pixels=error*width/1000 if d.get('valid') and number(error) and number(width) else None
            near=d.get('near') or {}
            writer.writerow([r['monotonic']-start,r['topic'],d.get('source_stamp_ns'),d.get('state'),d.get('valid'),
                             pixels,error if d.get('valid') else None,near.get('error_px'),
                             d.get('linear') if r['topic']=='command' else d.get('commanded_speed') if r['topic']=='status' else None,
                             d.get('linear') if r['topic']=='odometry' else None,d.get('angular'),timestamp_delay(r)[0]])
    return summary


def watch_recording(directory, refresh=1., exit_on_finish=False):
    """Run the GUI in its own process so drawing cannot block ROS recording."""
    import time
    directory = Path(directory)
    view = LivePlots()
    rows = []
    with (directory / 'samples.jsonl').open() as stream:
        finished = False
        while view.plt.fignum_exists(view.fig.number):
            while True:
                position = stream.tell()
                line = stream.readline()
                if not line or not line.endswith('\n'):
                    stream.seek(position)
                    break
                rows.append(json.loads(line))
            try:
                state = json.loads((directory / 'live_state.json').read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                state = {}
            record = {'samples':rows, 'metadata':state.get('metadata', {}),
                      'lap_marks':state.get('lap_marks', [])}
            view.update(record)
            if state.get('finished'):
                finished = True
                break
            deadline = time.monotonic() + refresh
            while time.monotonic() < deadline and view.plt.fignum_exists(view.fig.number):
                view.plt.pause(.05)
        if finished and not exit_on_finish:
            view.plt.ioff()
            view.plt.show(block=True)
        view.close()


def main():
    import argparse
    import os
    import tempfile
    parser = argparse.ArgumentParser(description='Live viewer for the read-only evaluation recorder')
    parser.add_argument('--watch', type=Path, required=True)
    parser.add_argument('--exit-on-finish', action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'turtlebot3-evaluation-matplotlib'))
    import matplotlib
    # Explicit QApplication also permits an offscreen Qt smoke test. Normal
    # desktop runs use the same event loop and a visible Matplotlib window.
    from PyQt5.QtWidgets import QApplication
    application = QApplication.instance() or QApplication(['TurtleBot3 evaluation'])
    application.setApplicationName('TurtleBot3 live recorded metrics')
    matplotlib.use('Qt5Agg')
    try:
        watch_recording(args.watch, exit_on_finish=args.exit_on_finish)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
