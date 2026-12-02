#!/usr/bin/env python3
"""Build a local presentation pack from real recordings and saved camera frames."""
import argparse
import csv
import html
import json
from pathlib import Path
import shutil
import os
import tempfile
import zipfile

import cv2
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'turtlebot3-presentation-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from dinov2_model.compatibility import native_geometry
from dinov2_model.mask_reconstruction import reconstruct_prediction
from dinov2_model.presentation_media import write_video, combine_external
from dinov2_model.presentation_metrics import summarize, number
from dinov2_model.visualization import render

COLORS = {'ink':'#183342','teal':'#137d83','orange':'#c17a24','yellow':'#e3bb38','cyan':'#53b9cf'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.labelcolor':COLORS['ink'],'text.color':COLORS['ink'],
    'figure.facecolor':'white','axes.titleweight':'bold','savefig.facecolor':'white'})


def save_figure(fig, path):
    fig.savefig(path.with_suffix('.svg'),bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'),dpi=160,bbox_inches='tight')
    plt.close(fig)


def pipeline(path):
    fig,ax=plt.subplots(figsize=(14,3.2))
    ax.set(xlim=(0,14),ylim=(0,3));ax.axis('off')
    ax.text(.1,2.65,'LIGHTING ROBUSTNESS + SPEED',fontsize=11,color=COLORS['teal'],weight='bold')
    names=[('Camera','Track images'),('Rectification','Correct lens distortion'),('DINOv2 teacher','Segment boundaries'),
           ('Lane estimation','Fit a usable center'),('Adaptive control','Steer and select speed'),('TurtleBot3','Follow the track')]
    for i,(title,subtitle) in enumerate(names):
        x=.1+i*2.33
        ax.add_patch(FancyBboxPatch((x,1.05),2.05,1.05,boxstyle='round,pad=.05,rounding_size=.08',
            facecolor='#edf7f6' if i in (2,4) else '#f1f4f6',edgecolor='#d1e1e4'))
        ax.text(x+1.025,1.7,title,ha='center',fontsize=11,weight='bold')
        ax.text(x+1.025,1.3,subtitle,ha='center',fontsize=8)
        if i<5:
            ax.add_patch(FancyArrowPatch((x+2.1,1.56),(x+2.29,1.56),arrowstyle='-|>',mutation_scale=12,color=COLORS['teal']))
    ax.text(.1,.4,'Evaluate with labeled lighting trials, image-center error, measured speed and manually marked laps.',fontsize=10)
    save_figure(fig,path)


def traces(record,path):
    rows=sorted(record.get('samples',[]),key=lambda x:x['monotonic'])
    if not rows:
        return False
    start=rows[0]['monotonic']
    fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True,constrained_layout=True)
    geometry=[x for x in rows if x['topic']=='geometry']
    for a,b in zip(geometry,geometry[1:]):
        state=a['data'].get('state')
        if state in (1,3,0):
            color=COLORS['yellow'] if state==1 else COLORS['cyan'] if state==3 else '#b8bec3'
            for ax in axes:
                ax.axvspan(a['monotonic']-start,b['monotonic']-start,color=color,alpha=.14,lw=0)
    values=[(x['monotonic']-start,x['data']['lookahead_error_units']*x['data']['image_width']/1000
             if x['data'].get('valid') and number(x['data'].get('lookahead_error_units'))
             and number(x['data'].get('image_width')) else np.nan) for x in geometry]
    if values:
        axes[0].plot(*zip(*values),color=COLORS['teal'],lw=1.4)
    axes[0].axhline(0,color='#8b989e',lw=.8)
    axes[0].set_ylabel('Image-center error (px)')
    axes[0].set_title('Recorded performance · shaded intervals: yellow only / white only / lane lost',loc='left')
    for topic,label,color in [('command','Commanded',COLORS['ink']),('odometry','Measured (odometry)',COLORS['teal'])]:
        series=[(x['monotonic']-start,x['data']['linear'])for x in rows if x['topic']==topic and number(x['data'].get('linear'))]
        if series:
            axes[1].plot(*zip(*series),label=label,color=color,lw=1.2,alpha=.85)
    axes[1].set_ylabel('Linear speed (m/s)')
    if axes[1].lines:
        axes[1].legend(frameon=False,loc='upper right')
    status=[x for x in rows if x['topic']=='status']
    exact=[(x['monotonic']-start,1000*x['data']['image_to_command_seconds'])for x in status
           if number(x['data'].get('image_to_command_seconds'))]
    proxy=[(x['monotonic']-start,1000*x['data']['source_age'])for x in status
           if number(x['data'].get('source_age')) and x['data']['source_age']<=.8
           and number(x['data'].get('receipt_age')) and x['data']['receipt_age']<=.35]
    if exact or proxy:
        axes[2].plot(*zip(*(exact or proxy)),color=COLORS['orange'],lw=1.2)
    axes[2].set_ylabel('Timestamp delay (ms)')
    axes[2].set_title('Image → command publication' if exact else 'Image age at control tick · latency proxy',loc='left',fontsize=10)
    axes[2].set_xlabel('Recording time (s) · not an automatically detected lap')
    for ax in axes:
        ax.grid(axis='y',alpha=.18)
    save_figure(fig,path)
    return True


def lighting_plot(summaries,path):
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),constrained_layout=True)
    labels=['normal','dim','bright']
    for ax,key,title in [(axes[0],'valid_lane_percent','Valid lane estimates (%)'),
                         (axes[1],'average_measured_mps','Mean measured speed (m/s)')]:
        for i,condition in enumerate(labels):
            values=[x[key]for x in summaries if x['lighting']==condition and number(x.get(key))]
            if values:
                ax.bar(i,float(np.mean(values)),color=COLORS['teal'],width=.55)
            else:
                ax.text(i,.12,'Metrics\npending',ha='center',transform=ax.get_xaxis_transform(),color='#73838c',fontsize=10)
        ax.set_xticks(range(3),[x.title()for x in labels]);ax.set_xlim(-.6,2.6)
        ax.set_title(title,loc='left',fontsize=11);ax.grid(axis='y',alpha=.15)
        ax.set_ylim(0,100 if key=='valid_lane_percent' else .25)
    fig.suptitle('Lighting tests · condition labels must be attached to each recording',fontsize=12,weight='bold')
    save_figure(fig,path)


def gallery(media,assets):
    manifest=media/'stage_audit.json'
    if not manifest.is_file():
        return [],None
    examples=[];video_frames=[]
    stages=json.loads(manifest.read_text())
    for i,item in enumerate(stages):
        raw=cv2.imread(item['input'])
        scores=media/f'offline_{i}_scores.npz'
        if raw is None or not scores.is_file():
            continue
        with np.load(scores,allow_pickle=False)as data:
            mask=reconstruct_prediction(data['probability'],data['cleaned_grid'],raw.shape,.4,gate=data['gate'])
        gated,geometry=native_geometry(mask)
        images=render(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB),gated,geometry,0.,roi_y_start=.55,
            requested={'image_presentation','image_lane_center','image_segmentation'},model_label='DINOv2 Teacher')
        name=f'example_{i}'
        path=assets/(name+'.jpg');cv2.imwrite(str(path),images['image_presentation'])
        if i==len(stages)-1:
            cv2.imwrite(str(assets/'clean_overlay.png'),images['image_lane_center'])
            cv2.imwrite(str(assets/'segmentation.png'),images['image_segmentation'])
        caption=('Single-boundary example · camera partly obstructed' if i==0 else
                 'Curved track · recorded camera frame')
        examples.append((str(path.name),caption))
        for j in range(15):
            video_frames.append({'monotonic':i*3+j*.2,'file':str(path)})
    package=Path(__file__).resolve().parents[1]
    raw=cv2.imread(str(package/'test/fixtures/hardware_camera.png'))
    yellow=cv2.imread(str(package/'validation/teacher/yellow_mask.png'),cv2.IMREAD_GRAYSCALE)
    white=cv2.imread(str(package/'validation/teacher/white_mask.png'),cv2.IMREAD_GRAYSCALE)
    if raw is not None and yellow is not None and white is not None and yellow.shape==white.shape==raw.shape[:2]:
        mask=np.zeros(yellow.shape,np.uint8);mask[yellow>127]=1;mask[white>127]=2
        gated,geometry=native_geometry(mask)
        images=render(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB),gated,geometry,0.,roi_y_start=.55,
                      requested={'image_presentation'},model_label='DINOv2 Teacher')
        path=assets/'example_straight.jpg';cv2.imwrite(str(path),images['image_presentation'])
        examples.append((path.name,'Straight approach · archived teacher prediction'))
        for j in range(15):
            video_frames.append({'monotonic':len(stages)*3+j*.2,'file':str(path)})
    video=write_video(video_frames,assets/'visualization_preview.mp4',
                      label='Recorded stills · visualization preview, not a timed lap') if video_frames else None
    return examples,video


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',nargs='*',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--media-dir',type=Path)
    parser.add_argument('--reported-lap-seconds',type=float,default=40.)
    parser.add_argument('--lighting-tested',nargs='*',choices=['normal','dim','bright'],default=['normal','dim','bright'])
    parser.add_argument('--lighting-map',type=Path,help='JSON mapping of recording name to its known lighting condition')
    parser.add_argument('--external-video',type=Path)
    parser.add_argument('--external-offset',type=float)
    args=parser.parse_args()
    workspace=Path(__file__).resolve().parents[3]
    output=args.output or workspace/'presentation'
    assets=output/'assets';assets.mkdir(parents=True,exist_ok=True)
    paths=args.runs if args.runs is not None else (sorted((workspace/'evidence/development_recordings').glob('adaptive_run_*.json'))
                                                +sorted((workspace/'presentation/recordings').glob('*/recording.json')))
    records=[];summaries=[]
    lighting_map=json.loads(args.lighting_map.read_text()) if args.lighting_map else {}
    for p in paths:
        record=json.loads(p.read_text())
        name=p.parent.name if p.stem=='recording' else p.stem
        if name in lighting_map:
            condition=lighting_map[name]
            if condition not in ('normal','dim','bright','unspecified','unassigned'):
                parser.error('Lighting map must use normal, dim, bright or unassigned')
            record.setdefault('metadata',{})['lighting']=condition
        summary=summarize(record,name)
        summary['source_file']=str(p.resolve())
        summaries.append(summary);records.append(record)
        traces(record,assets/f'traces_{len(records)-1}')
        if p.name=='recording.json':
            plots=p.parent/'plots';plots.mkdir(exist_ok=True)
            for extension in ('png','svg'):
                source=assets/f'traces_{len(records)-1}.{extension}'
                if source.is_file():
                    shutil.copy2(source,plots/f'performance.{extension}')
    labeled=[i for i,x in enumerate(summaries) if x['lighting'] in ('normal','dim','bright')
             and x['counts']['geometry']>0 and x['counts']['status']>0]
    featured=(labeled[-1] if labeled else max(range(len(summaries)),key=lambda i:summaries[i]['moving_seconds'])) if summaries else None
    pipeline(assets/'pipeline');lighting_plot(summaries,assets/'lighting_comparison')
    if not records:
        fig,ax=plt.subplots(figsize=(10,3));ax.axis('off');ax.text(.5,.5,'No recordings imported yet',ha='center')
        save_figure(fig,assets/'traces_0')
    examples,preview=gallery(args.media_dir or workspace/'evidence/examples',assets)
    labeled_examples=[]
    for condition in ('normal','dim','bright'):
        candidates=[r for r in records if r.get('metadata',{}).get('lighting')==condition and r.get('frames')]
        if candidates:
            frames=candidates[-1]['frames'];source=Path(frames[len(frames)//2]['file'])
            if source.is_file():
                name=f'lighting_{condition}.jpg';shutil.copy2(source,assets/name)
                labeled_examples.append((name,f'{condition.title()} lighting · labeled recorded preview'))
    examples=labeled_examples+examples
    actual_video=None
    for p in reversed(paths):
        candidate=p.parent/'onboard.mp4'
        if candidate.is_file():
            actual_video=assets/'onboard.mp4';shutil.copy2(candidate,actual_video);break
    synchronized=None
    if args.external_video:
        if not args.external_video.is_file():
            parser.error('External video does not exist')
        external=assets/('external'+args.external_video.suffix);shutil.copy2(args.external_video,external)
        if actual_video and args.external_offset is not None:
            synchronized=combine_external(actual_video,external,assets/'synchronized_demo.mp4',args.external_offset)
    manifest={'objectives':['Lighting robustness','Speed and continuity'],'reported_lap_seconds':args.reported_lap_seconds,
              'lap_claim_source':'Team reported; not extracted from these recordings',
              'lighting_tested_team_reported':args.lighting_tested,'recordings':summaries,
              'external_video_available':bool(args.external_video),'synchronized_video_available':bool(synchronized)}
    (output/'results.json').write_text(json.dumps(manifest,indent=2)+'\n')
    keys=['recording','lighting','duration_seconds','lap_seconds','lap_source','camera_fps','processed_fps','lane_fps',
          'neural_compute_fps_median','latency_ms_p50','latency_ms_p95','latency_kind','center_mae_px','center_rmse_px',
          'average_commanded_mps','average_measured_mps','valid_lane_percent','completion','border_contacts']
    with (output/'results.csv').open('w',newline='')as stream:
        writer=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(summaries)
    def fmt(value,precision=1):
        return f'{value:.{precision}f}' if number(value) else '—'
    chosen=summaries[featured]if featured is not None else {}
    rows=''.join('<tr data-lighting="'+html.escape(x['lighting'])+'">'+''.join('<td>'+html.escape(str(value))+'</td>'for value in
        (x['recording'],x['lighting'],fmt(x['duration_seconds']),fmt(x['lap_seconds']),fmt(x['camera_fps']),fmt(x['lane_fps']),
         fmt(x['neural_compute_fps_median']),fmt(x['latency_ms_p50']),fmt(x['center_mae_px']),fmt(x['average_measured_mps'],3),x['completion']))+'</tr>'for x in summaries)
    lighting=''.join(f'<article><span class="eyebrow">{condition.upper()}</span><h3>{"Tested · team reported" if condition in args.lighting_tested else "Not recorded"}</h3><p>{sum(x["lighting"]==condition for x in summaries)} tagged recordings. Per-condition measurements appear after recording labels are assigned.</p></article>'for condition in ('normal','dim','bright'))
    photos=''.join(f'<figure><img src="assets/{file}" alt="Camera, segmentation and lane tracking"><figcaption>{caption}</figcaption></figure>'for file,caption in examples)
    options=''.join(f'<option value="{i}" {"selected" if i==featured else ""}>{html.escape(x["recording"])}</option>'for i,x in enumerate(summaries))
    video=synchronized or actual_video or preview
    video_html=f'<video controls preload="metadata" src="assets/{video.name}"></video>'if video else '<p>No video recorded yet.</p>'
    video_scope=('Synchronized onboard and external views · alignment supplied by operator.'if synchronized else
                 'Recorded onboard view. External video is not paired yet.'if actual_video else
                 'Preview made from recorded still images. This is not a driving video or a timed lap.')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TurtleBot3 · Lighting robustness and speed</title>
<style>:root{--ink:#183342;--teal:#137d83}*{box-sizing:border-box}body{margin:0;background:#f5f6f2;color:var(--ink);font:16px/1.6 system-ui,sans-serif}main{max-width:1240px;margin:auto;padding:44px 28px}header{padding:38px;background:#163440;color:#f5f7f3;border-radius:20px}h1{font-size:clamp(32px,5vw,54px);line-height:1.12;margin:14px 0}h2{font-size:28px;margin:42px 0 18px}.eyebrow{font-size:12px;letter-spacing:2px;font-weight:700;color:#76c7bd}header p{max-width:760px;color:#d6e3e4}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;margin:24px 0}article,.panel{background:white;padding:22px;border:1px solid #dce3df;border-radius:14px}article h3{margin:8px 0;font-size:19px}.metric{font-size:34px;font-weight:700;line-height:1.2}.caption,figcaption{color:#667780;font-size:13px}img,video{max-width:100%;height:auto;border-radius:10px}figure{margin:22px 0}table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:13px 10px;text-align:left;border-bottom:1px solid #e6eae6}th{color:#526870;white-space:nowrap}.scroll{overflow:auto}a{color:var(--teal)}select,button{font:inherit;border:1px solid #cbd8d5;padding:8px 14px;border-radius:8px;background:white;color:var(--ink)}button{cursor:pointer;margin-right:6px}.notice{border-left:4px solid #d8ad54;padding:12px 18px;background:#fff9e9}code{font-size:13px}footer{margin:36px 0;color:#667780;font-size:13px}@media print{body{background:white}header{color:#183342;background:white;border:1px solid #ccd8d5}.grid{grid-template-columns:repeat(4,1fr)}button,select,video{display:none}.panel,figure{break-inside:avoid}}</style>
<main><header><span class="eyebrow">TURTLEBOT3 · DINOv2 TEACHER</span><h1>Lighting robustness.<br>Speed and continuity.</h1><p>From camera images to lane segmentation, center estimation and adaptive control. Evidence from recorded runs, with separate labels for team-reported results.</p></header>
<div class="grid"><article><div class="metric">~LAPs</div><b>Lap time</b><p class="caption">Team reported · approximately LAP seconds</p></article><article><div class="metric">RATE Hz</div><b>Valid lane updates</b><p class="caption">Featured recording</p></article><article><div class="metric">VALID%</div><b>Lane availability</b><p class="caption">Usable estimates, not segmentation accuracy</p></article><article><div class="metric">SPEED m/s</div><b>Mean measured speed</b><p class="caption">Wheel odometry · featured recording</p></article></div>
<h2>1. How it works</h2><div class="panel"><img src="assets/pipeline.svg" alt="Camera to TurtleBot3 control pipeline"></div>
<h2>2. See the perception</h2><p>One source frame across all three panels. Yellow and cyan identify the boundaries; green shows the fitted lane center. Error is an image displacement in pixels.</p>PHOTOS
<h2>3. Recorded performance</h2><p class="caption">Select a recording. Shading identifies single-boundary and lane-lost intervals. Historical latency traces are labeled as proxies when exact publication timing was unavailable.</p><select id="run" aria-label="Select recording">OPTIONS</select><figure><img id="traces" src="assets/traces_FEATURED.svg" alt="Image error, speed and timestamp delay over time"></figure>
<h2>4. Lighting robustness</h2><div class="grid">LIGHTING</div><div class="notice">Normal, dim and bright conditions were reported as tested. Existing development logs have no lighting labels; their measurements cannot establish per-condition performance or physical lane accuracy.</div><figure><img src="assets/lighting_comparison.svg" alt="Measured lighting comparisons or pending data indicators"></figure>
<h2>5. Results and provenance</h2><p class="caption">Window summaries are not lap measurements unless manual start/finish markers are present; with markers, metrics use that lap window. Missing values are shown as —. Camera FPS measures new rectified input frames; NN compute FPS is inverse processing time. Center error excludes unusable estimates; lane availability records those losses separately.</p><p><button data-filter="all">All</button><button data-filter="normal">Normal</button><button data-filter="dim">Dim</button><button data-filter="bright">Bright</button></p><div class="panel scroll"><table><thead><tr><th>Recording</th><th>Lighting</th><th>Window s</th><th>Lap s</th><th>Camera input FPS</th><th>Lane FPS</th><th>NN compute FPS</th><th>Delay p50 ms</th><th>Error MAE px</th><th>Measured m/s</th><th>Completion</th></tr></thead><tbody>ROWS</tbody></table></div><p><a href="results.csv" download>Download CSV</a> · <a href="results.json" download>Detailed metrics and provenance</a> · <a href="assets/pipeline.svg" download>Pipeline SVG</a></p>
<h2>6. Demonstration</h2>VIDEO<p class="caption">VIDEO_SCOPE</p><div class="panel"><b>Capture the next presentation run</b><p>Use the read-only recorder with a lighting label. Mark the lap manually at the start/finish line, and supply an external-video alignment offset when pairing camera views.</p><code>python3 src/dinov2_model/tools/record_presentation.py --lighting normal --interactive-lap --seconds 60</code></div><footer>Image-center error is not calibrated physical cross-track error. Timestamp-based latency depends on clock alignment and excludes motor response. Reported lighting tests and approximate lap time are distinguished from logged measurements.</footer></main>
<script>document.querySelector('#run').addEventListener('change',e=>{document.querySelector('#traces').src='assets/traces_'+e.target.value+'.svg'});document.querySelectorAll('[data-filter]').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('tbody tr').forEach(r=>r.hidden=b.dataset.filter!=='all'&&r.dataset.lighting!==b.dataset.filter)}));</script></html>'''
    replacements={'LAP':fmt(args.reported_lap_seconds,0),'RATE':fmt(chosen.get('lane_fps')),'VALID':fmt(chosen.get('valid_lane_percent')),
        'SPEED':fmt(chosen.get('average_measured_mps'),3),'PHOTOS':photos,'OPTIONS':options,'FEATURED':str(featured or 0),
        'LIGHTING':lighting,'ROWS':rows,'VIDEO_SCOPE':video_scope,'VIDEO':video_html}
    for key,value in replacements.items():
        page=page.replace(key,value)
    page=page.replace('NN compute FPS','Model compute FPS').replace('Model compute FPS is inverse processing time',
                    'Model compute FPS is inverse detector-processing time')
    page=page.replace('<a href="results.csv" download>',
                      '<a href="presentation_pack.zip" download>Download presentation pack</a> · <a href="results.csv" download>')
    (output/'index.html').write_text(page)
    with zipfile.ZipFile(output/'presentation_pack.zip','w',zipfile.ZIP_DEFLATED)as archive:
        for file in [output/'index.html',output/'results.csv',output/'results.json',*sorted(assets.glob('*'))]:
            if file.is_file():
                archive.write(file,file.relative_to(output))
    print('Presentation: '+str((output/'index.html').resolve()))
    print('Featured capture: '+str(chosen.get('recording','none')))
    print('External synchronized video: '+('ready'if synchronized else 'requires external footage and an alignment offset'))


if __name__=='__main__':
    main()
