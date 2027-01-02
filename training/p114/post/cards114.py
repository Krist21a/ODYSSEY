"""Titles, labels and optical wipe on the active 2.39:1 image. No pose retiming."""
from functools import lru_cache
import os
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter
HERE=Path(__file__).resolve().parent
W,H,TOP=1920,804,138
FONTS=Path(os.getenv('WINDIR','C:/Windows'))/'Fonts'
DPI=3
def clamp(t):return min(1.,max(0.,float(t)))
def smooth(t):
    t=clamp(t)
    return t*t*(3.-2.*t)
def wipe(f):
    """Fraction of the width occupied by the left (cinematic) plate."""
    if 320<=f<410:return 0.
    if 300<=f<320 or 410<=f<430:
        t=(f-(300 if f<320 else 410))/19.
        t=.38*t+.62*smooth(t)
        return (1.-t) if f<320 else t
    return 1.

@lru_cache(maxsize=28)
def font(name,sz):
    path=FONTS/name
    if not path.is_file():raise OSError(f'Windows font required for title rasterization: {name}')
    return ImageFont.truetype(str(path),round(sz*DPI))
def lettering(text,face,size,tracking,ink,top=None):
    fo=font(face,size)
    spans=[fo.getlength(c)+tracking*DPI for c in text]
    at=[sum(spans[:n]) for n in range(len(text))]
    bounds=[fo.getbbox(c,anchor='ls') for c in text]
    x=min(x+box[0] for x,box in zip(at,bounds));y=min(box[1] for box in bounds)
    xx=max(x+box[2] for x,box in zip(at,bounds));yy=max(box[3] for box in bounds)
    mask=Image.new('L',(int(xx-x)+10,int(yy-y)+10))
    pen=ImageDraw.Draw(mask)
    for c,xx in zip(text,at):pen.text((round(xx-x+5),round(5-y)),c,font=fo,fill=255,anchor='ls')
    size=tuple(round(b/DPI) for b in mask.size)
    mask=mask.resize(size,Image.Resampling.LANCZOS)
    if top is not None:
        color=np.linspace(np.asarray(top,float),np.asarray(ink,float),size[1])[:,None,:]
        plate=Image.fromarray(np.round(np.broadcast_to(color,(size[1],size[0],3))).astype(np.uint8))
    else:plate=Image.new('RGB',size,ink)
    plate.putalpha(mask)
    return plate
def center(im,layer,x,y):
    im.alpha_composite(layer,(round(x-layer.width*.5),round(y-layer.height*.5)))
@lru_cache(maxsize=1)
def endtitle():
    # Tiny vertical tonal range in the wordmark keeps the title legible on OLED.
    paper=Image.new('RGBA',(W,H),(0,0,0,255))
    word=lettering('ASTERIA','GOTHIC.TTF',132,40,(172,193,204),(237,242,244))
    zh=lettering('最后的值班者','msyhl.ttc',35.5,10,(207,216,219))
    en=lettering('THE LAST SHIFT','segoeuil.ttf',25,7,(196,206,211))
    tech=lettering('P1.13  ·  MuJoCo simulation / Blender','segoeui.ttf',19,.9,(125,140,149))
    center(paper,word,W*.5,335)
    mid=W*.5+(zh.width-en.width)*.5
    center(paper,zh,mid-32-zh.width*.5,474)
    center(paper,en,mid+32+en.width*.5,474)
    p=ImageDraw.Draw(paper)
    p.line((mid,465,mid,483),fill=(157,133,97,255),width=2)
    center(paper,tech,W*.5,687)
    return paper.convert('RGB')
def shadow(layer):
    # Blur only the lettering mask. No alteration to the camera or subject.
    cast=Image.new('RGBA',layer.size,(3,8,13,0))
    a=layer.getchannel('A')
    drop=Image.fromarray(np.minimum(215,np.asarray(a.filter(ImageFilter.GaussianBlur(3.8)),float)*1.6+np.asarray(a.filter(ImageFilter.GaussianBlur(10)),float)*.88).astype('uint8'))
    cast.putalpha(drop)
    return Image.alpha_composite(cast,layer)
@lru_cache(maxsize=1)
def intro():
    tag=Image.new('RGBA',(568,92))
    date=lettering('2087','GOTHIC.TTF',33,5,(240,239,228))
    zh=lettering('人类消失后第十二年','msyhl.ttc',27,4,(228,234,236))
    center(tag,date,24+date.width*.5,46)
    x=24+date.width+24
    p=ImageDraw.Draw(tag)
    p.line((x+4,35,x-4,57),fill=(209,173,119,255),width=2)
    center(tag,zh,x+24+zh.width*.5,46)
    return shadow(tag)
@lru_cache(maxsize=1)
def mujoco():
    tag=Image.new('RGBA',(172,66))
    center(tag,lettering('MuJoCo','segoeui.ttf',22,1.5,(225,232,234)),91,33)
    return shadow(tag)
def stamp(frame,tag,xy,alpha):
    if alpha<.001:return
    mask=tag.getchannel('A')
    if alpha<.999:mask=mask.point(lambda a:round(a*alpha))
    frame.paste(tag,xy,mask)

def divide(left,right,f):
    boundary=round(W*wipe(f))
    if boundary==0:return right
    if boundary==W:return left
    under=left.copy()
    under.paste(right.crop((boundary,0,W,H)),(boundary,0))
    # At normal incidence, two full white pixels and only very faint blue fringing.
    x1=max(0,boundary-12);x2=min(W,boundary+12)
    d=np.abs(np.arange(x1,x2)+.5-boundary)
    layer=np.asarray(under.crop((x1,0,x2,H)),np.float32)
    alpha=np.where(d<1.,.985,.155*np.exp(-.5*(d/4.)**2))
    color=np.where((d<1.)[:,None],[249.,252.,255.],[165.,212.,248.])
    layer+=(color-layer)*alpha[:,None]
    under.paste(Image.fromarray(np.rint(layer).astype('uint8')),(x1,0))
    return under

def plate(f,cin=None,raw=None):
    if f>=650:
        value=smooth((f-649)/7.)*smooth((699-f)/7.)
        return Image.blend(Image.new('RGB',(W,H)),endtitle(),value)
    if f<75:
        if f<8:
            value=.16+.84*smooth(f/8.)
            cin=cin.point(lambda a:round(value*a))
        stamp(cin,intro(),(88,50),smooth((f-6)/14.)*smooth((71-f)/12.))
    if 300<=f<430:
        # Reveal only after the full wordmark has at least 64 px of unbroken backdrop.
        stamp(raw,mujoco(),(W-227,25),.84*smooth((f-303)/4.)*smooth((426-f)/4.))
        if f in range(320,410):return raw
        return divide(cin,raw,f)
    if 639<=f<650:
        value=smooth((650-f)/11.)
        return cin.point(lambda a:round(value*a))
    return cin

def letterbox(active):
    full=Image.new('RGB',(W,1080))
    full.paste(active,(0,TOP))
    return full
def test():
    # Isolate wipe coverage and the line profile on known, uniform fields.
    l=Image.new('RGB',(W,H),(27,42,52));r=Image.new('RGB',(W,H),(61,73,84))
    for f in range(300,430):
        x=round(W*wipe(f))
        pic=plate(f,l.copy() if f<320 or f>=410 else None,r.copy())
        a=np.asarray(pic)[367]
        if x>12:assert (a[:x-12]==[27,42,52]).all()
        if W-x>12:assert (a[x+12:]==[61,73,84]).all()
        if 0<x<W:assert np.sum(a[:,0]>224)==2
    assert np.all(np.diff([wipe(f) for f in range(300,320)])<0)
    assert np.all(np.diff([wipe(f) for f in range(410,430)])>0)
    glyph=mujoco().getbbox()
    assert 227-glyph[2]>=70 and 25+glyph[1]>=30
    for f in range(304,426):assert W-227+glyph[0]-round(wipe(f)*W)>=64
    assert 88+intro().getbbox()[0]>=90 and 50+intro().getbbox()[1]>=60
    print('Checked both 20-frame sweeps, 90 full simulation frames and 2-pixel edge')
if __name__=='__main__':
    test()
    letterbox(endtitle()).save(HERE/'title.png')
    path=HERE/'preview'
    path.mkdir(exist_ok=True)
    letterbox(plate(47,Image.new('RGB',(W,H),(40,62,77)))).save(path/'intro_test.png')
