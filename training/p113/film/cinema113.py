"""Render a synchronized G1 comparison from NPZ. No simulation, retiming or pose editing."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import imageio_ffmpeg as ff
import numpy as np

from records113 import HERE, BASE, shots, Studio, public_human, source_index, base, DT
from screen113 import SIZE,FPS,art,render
from chapter113 import check_markers, tag, page


def preview_cases():
    # The renderer always watermarks these preflight frames and writes them separately.
    return [
      dict(seed=8242002,title='真人动捕与三版步态',note='真人步行独立计时。三版样例来自历史数据，仅供检验布局。',view='side',
           human='08_04',start_s=1.08,end_s=5.08,snapshot_s=2.78),
      dict(seed=8212025,title='真人踉跄与三版受推',note='真人按原始速度播放，未记录匹配外力。',view='oblique',
           human='104_13',start_s=0.,end_s=4.56,snapshot_s=1.24),
      dict(seed=8212025,title='受推和继续手势',note='检查外力施加时刻、失衡以及随后手势切换。',view='oblique',snapshot_s=2.6,counter='support'),
      dict(seed=8212025,title='半速回看受推瞬间',note='观察脚跟与前掌离地高度。',view='feet',start_s=1.94,end_s=3.86,snapshot_s=2.66,slow=True),
      dict(seed=8212025,title='前探后切换手势',note='动作指令持续推进，显示各版腰臂跟踪情况。',view='upper',
           start_s=3.22,end_s=5.72,snapshot_s=4.22,slow=True,counter='momentum'),
      dict(seed=8222009,title='保留失败过程',note='检查一版终止后另一版继续运动的显示。',view='front',snapshot_s=6.76,counter='support'),
      dict(seed=8262007,title='实时足迹与重心投影',note='碎块地形的质心与落脚点。',view='side',snapshot_s=2.44,counter='support'),
      dict(seed=8263000,title='台阶测试',note='三版皆为旧数据。',view='feet',snapshot_s=2.44,counter='step')]


def record(case,cam,ticks,ts,key,mark,last,hold):
    rows=[]
    for t in ts:
        rows.append(dict(t['row'],sha256=t['digest'],last_frame=t['end'],
                         motion_sha256=t['motion_sha256'],diagnostics=t['pair'],momentum_max=float(t['magnitude'].max()),
                         family=t['family'],lateral_abs_cm=float(np.max(np.abs(t['lateral']))),
                         planning=None if t['mpc'] is None else dict(active_samples=int((t['mpc'][:,2]>=0).sum()),
                          peak_correction_mm=1000*float(np.linalg.norm(t['mpc'][:,:2],axis=1).max()),
                          peak_wbc_rad=float(t['mpc'][:,3].max()))))
    chapter=dict(title=case['title'],seed=case['seed'],from_s=mark/FPS,to_s=last/FPS,notes=case['note'],
                 speed=.5 if case.get('slow') else 1.,ticks=ticks,hold=hold,still_tick=key,view=case['view'],
                 terrain=cam['terrain'],slope=cam['slope'],counter=cam['counter'],anticipate=cam['anticipate'],
                 height=cam['height'],momentum_scale=cam['momentum_scale'],pulses=ts[0]['s'].get('pulses',[]),phases=cam['phases'],tracks=rows)
    if cam['human']:
        h=cam['human']
        chapter['human']=public_human(h)
        chapter['human']['samples']=[source_index(h,k*DT)[0]+h['first'] for k in ticks]
    return chapter


def verify(path,expected):
    stream=ff.read_frames(str(path))
    info=next(stream)
    decoded=sum(1 for _ in stream)
    if tuple(info['size'])!=SIZE or info['fps']!=FPS or decoded!=expected:
        raise RuntimeError(f'Film validation failed ({info}, frames {decoded} vs {expected})')
    return dict(frames=expected,decoded=decoded,duration_s=expected/FPS,fps=FPS,size=SIZE,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preview',action='store_true',help='Run an explicitly marked P1.12 archive layout test.')
    p.add_argument('--stills',action='store_true',help='Render only key frames.')
    p.add_argument('--check',action='store_true',help='Decode and match the published video and trace metadata.')
    args=p.parse_args()
    out=HERE/'preview' if args.preview else HERE
    out.mkdir(exist_ok=True)
    cases=preview_cases() if args.preview else json.loads((out/'shots.json').read_text(encoding='utf-8-sig'))['cases']
    if not cases:raise ValueError('No replay cases')
    dest=out/('layout_test.mp4' if args.preview else 'G1_P113.mp4')
    cmd=[ff.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x900','-r',str(FPS),
         '-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p','-preset','veryfast','-crf','16','-threads','4',
         '-movflags','+faststart',str(dest)]
    start=time.perf_counter()
    count=0
    chapters=[]
    stage=None if args.check else Studio()
    pipe=None
    try:
        if not (args.stills or args.check):pipe=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        for j,case in enumerate(cases):
            ts,cam,ticks,control=shots(case,args.preview)
            mark=count
            key=base.frame_choice(case,ticks,ts)
            hold=max(0,round(FPS*case.get('hold_s',.68)))
            if args.preview and not args.stills:
                where=ticks.index(key)
                ticks=ticks[max(0,where-4):where+5]
                hold=2
            if not args.check:
                bg=art(case,ts,cam,j,len(cases),ticks,args.preview)
                cache=[(-1,None)]*4
                for k in ([key] if args.stills else ticks):
                    img=render(stage,bg,case,cam,ts,ticks,control,cache,k)
                    if k==key:img.save(out/f'frame_{j+1}.png')
                    if pipe:pipe.stdin.write(img.tobytes())
                if pipe and hold:
                    still=render(stage,bg,case,cam,ts,ticks,control,cache,ticks[-1],True).tobytes()
                    for i in range(hold):pipe.stdin.write(still)
            count+=len(ticks)+hold
            chapters.append(record(case,cam,ticks,ts,key,mark,count,hold))
            print('Part',j+1,case['seed'],'frames',count,'elapsed',round(time.perf_counter()-start,1),'s',flush=True)
    finally:
        if stage:stage.close()
        if pipe:
            pipe.stdin.close()
            if pipe.wait()!=0:raise RuntimeError('Encoder stopped')
    if args.stills:return
    manifest=out/'video.json'
    chapter_count=(check_markers(dest,chapters) if args.check else tag(dest,chapters))
    result=verify(dest,count)
    result['native_chapters']=chapter_count
    result['chapters']=chapters
    encoded=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)
    if args.check:
        if json.loads(encoded)!=json.loads(manifest.read_text(encoding='utf8')):
            raise RuntimeError('Manifest and input traces disagree')
    else:
        manifest.write_text(encoded,encoding='utf8')
        page(dest,result)
    print('Decoded',count,'frames,',count/FPS,'seconds,',dest.stat().st_size,'bytes',flush=True)

if __name__=='__main__':main()
