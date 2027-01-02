"""Inspect the actual H.264 & AAC streams, in addition to cut.py --check."""
from cut import *
import wave, re
def inspect():
    report=json.loads(QA.read_text(encoding='utf8'))
    assert sha(FILM)==report['sha256']
    assert sha(HERE/'AfterTwelveYears.blend')==json.loads((HERE/'blend_check.json').read_text())['sha256']
    assert not report['identical_thumbnails'],report['identical_thumbnails']
    cmd=[BIN,'-nostdin','-v','error','-xerror','-i',str(FILM)]
    audio=subprocess.check_output(cmd+['-map','0:a:0','-vn','-f','f32le','-acodec','pcm_f32le','pipe:1'])
    with wave.open(str(AUDIO),'rb') as w:
        orig=np.frombuffer(w.readframes(w.getnframes()),'<i2').reshape(-1,2)/32768.
    aud=np.frombuffer(audio,'<f4').reshape(-1,2)[:len(orig)]
    sync=[]
    for t in [1.2,8.,15.814,19.958,21.086,24.5]:
        i=round(t*48000)
        sample=orig[i-2048:i+2048].mean(1)
        track=aud[i-4096:i+4096].mean(1)
        dx=np.correlate(track,sample,'valid').argmax()-2048
        sync.append(dict(film_s=t,sample_offset=int(dx),correlation=float(np.corrcoef(sample,track[2048:6144])[0,1])))
    assert all(abs(a['sample_offset'])<=8 and a['correlation']>.95 for a in sync),sync
    probes=[38,130,218,302,396,429,496,524,532,570,622,704]
    sheet=Image.new('RGB',(480*3,201*4))
    data=[];metrics=[]
    proc=subprocess.Popen(cmd+['-map','0:v:0','-an','-vf','crop=1920:804:0:138,scale=in_color_matrix=bt709:out_range=full','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],stdout=subprocess.PIPE)
    try:
        for f in range(N):
            buf=proc.stdout.read(W*H*3)
            x=np.frombuffer(buf,np.uint8).reshape(H,W,3)
            if f in probes:
                k=probes.index(f);sheet.paste(Image.fromarray(x).resize((480,201),Image.Resampling.LANCZOS),((k%3)*480,(k//3)*201))
            col=round(W*wipe(f))
            if 0<col<W:
                line=x[:,col-1:col+1].mean()
                measured=int(np.argmax(x.mean(axis=(0,2))))
                assert line>226 and abs(measured-col)<=1,(f,line,col,measured)
                data.append(dict(i=f,boundary=col,detected=measured,luma=round(float(line),2)))
            small=x[::8,::8,:]
            metrics.append([round(float(small.mean()),3),round(float((small.min(-1)>249).mean()),6),round(float((small.max(-1)<5).mean()),6)])
        assert proc.stdout.read()==b''
    finally:
        proc.stdout.close();code=proc.wait()
    assert code==0 and len(data)==32
    assert all(v[0]>10 and v[1]<.1 for v in metrics[:729])
    with np.load(HERE/'rig.npz') as z:
        assert np.array_equal(z['step'],940+20*np.arange(N))
        assert not z['power'][:lit].any() and z['power'][lit:].all()
        assert np.allclose(z['device'][::20,-1],z['power'])
    sheet.save(HERE/'storyboard.jpg',quality=95,subsampling=0)
    result=dict(sha256=report['sha256'],projection=json.loads((HERE/'blend_check.json').read_text())['sweep_vertex_max_px'],
       audio_sync=sync,decoded_wipe=data,active_rgb_mean_clip_black=metrics,first_power_frame=lit,sheet_frames=probes)
    write(HERE/'checks.json',result)
    print('Decoded',len(metrics),'frames. Wipe columns',len(data),'audio alignment',sync)
if __name__=='__main__':inspect()
