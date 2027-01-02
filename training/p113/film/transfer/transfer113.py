"""Supplemental gait trial. Render only captured states in this directory."""
from pathlib import Path
import json,sys,subprocess,argparse
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
import records113 as replay
from cinema113 import ff,record,verify,base,Studio,check_markers,tag
from screen113 import FPS,SIZE,art,render

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    replay.BASE=OUT
    replay.VERSIONS=('p112','p113','transfer')
    replay.LABELS=dict(replay.LABELS,transfer='P1.13   /   步态实验')
    replay.episodes.cache_clear()
    cases=[
        dict(seed=9760000,view='side',start_s=1.08,end_s=5.08,snapshot_s=2.96,human='08_04',
             title='侧面看步幅与摆臂',
             note='右栏为独立的步态实验。三台 G1 同步接收 0.22 m/s 指令。真人动捕保持原始时间，步速不同，未对齐步相。'),
        dict(seed=9760000,view='front',counter='support',snapshot_s=3.54,
             title='正面看双脚之间的重心转移',
             note='全程无外力。0.50 秒开始直行，5.92 秒收到停车指令。本回合步态实验从每分钟 114 步放慢到 108 步，三版都完成精停。'),
        dict(seed=9760000,view='feet',slow=True,yaw_offset=61.,start_s=1.40,end_s=3.38,snapshot_s=2.22,
             title='半速观察左右脚交换支撑',
             note='比较一脚离地与另一脚开始承重的时机。此处取其中一例。12 条直行试验的踝宽中位数从主版 18.78 cm 降到 15.47 cm。')]
    dest=OUT/'G1_Transfer.mp4'
    manifest=OUT/'video.json'
    pipe=stage=None
    if not args.check:
        stage=Studio()
        pipe=subprocess.Popen([ff.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-s','1600x900','-r',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p',
             '-preset','veryfast','-crf','16','-threads','3','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
    chapters=[];count=0;hold=8
    try:
        for j,case in enumerate(cases):
            ts,cam,ticks,cmd=replay.shots(case)
            scene=ts[0]['s']
            assert not scene['pulses'] and scene['segments']==[[25,296,.22,0.]]
            assert all(t['end']==391 and t['row']['pass'] and not t['fall'] for t in ts)
            mark=count
            key=base.frame_choice(case,ticks,ts)
            if pipe:
                bg=art(case,ts,cam,j,len(cases),ticks,False)
                cache=[(-1,None)]*4
                for k in ticks:
                    img=render(stage,bg,case,cam,ts,ticks,cmd,cache,k)
                    if k==key:img.save(OUT/f'frame_{j+1}.png')
                    pipe.stdin.write(img.tobytes())
                still=render(stage,bg,case,cam,ts,ticks,cmd,cache,ticks[-1],True).tobytes()
                for _ in range(hold):pipe.stdin.write(still)
            count+=len(ticks)+hold
            chapters.append(record(case,cam,ticks,ts,key,mark,count,hold))
            print('Part',j+1,'start',mark/FPS,'s, frames',count,flush=True)
    finally:
        if stage:stage.close()
        if pipe:
            pipe.stdin.close()
            if pipe.wait()!=0:raise RuntimeError('Encoder stopped')
    n=check_markers(dest,chapters) if args.check else tag(dest,chapters)
    data=dict(verify(dest,count),native_chapters=n,chapters=chapters)
    encoded=json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)
    if args.check:
        assert json.loads(encoded)==json.loads(manifest.read_text(encoding='utf8'))
    else:manifest.write_text(encoded,encoding='utf8')
    print('Decoded',count,'frames',count/FPS,'seconds',dest.name,dest.stat().st_size,'bytes')

if __name__=='__main__':main()
