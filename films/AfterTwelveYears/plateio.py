"""Typesetting and image I/O from the project's P1.14 film tools, packaged for offline editing."""
import hashlib,json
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
def shadow(layer):
    # Blur only the lettering mask. No alteration to the camera or subject.
    cast=Image.new('RGBA',layer.size,(3,8,13,0))
    a=layer.getchannel('A')
    drop=Image.fromarray(np.minimum(215,np.asarray(a.filter(ImageFilter.GaussianBlur(3.8)),float)*1.6+np.asarray(a.filter(ImageFilter.GaussianBlur(10)),float)*.88).astype('uint8'))
    cast.putalpha(drop)
    return Image.alpha_composite(cast,layer)
def stamp(frame,tag,xy,alpha):
    if alpha<.001:return
    mask=tag.getchannel('A')
    if alpha<.999:mask=mask.point(lambda a:round(a*alpha))
    frame.paste(tag,xy,mask)

def letterbox(active):
    full=Image.new('RGB',(W,1080))
    full.paste(active,(0,TOP))
    return full
FIT=(W,H)
RES=Image.Resampling.LANCZOS
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def framepath(base,f):
    for suffix in ('.png','.jpg','.jpeg','.webp'):
        path=base/f'{f:04d}{suffix}'
        if path.is_file():return path
    raise FileNotFoundError(base/f'{f:04d}.png')
def read(path):
    with Image.open(path) as im:pic=im.convert('RGB')
    if pic.size==(W,1080):
        # Only allow this exception for plates that already contain physical mattes.
        if pic.crop((0,0,W,TOP-1)).getbbox() or pic.crop((0,TOP+H+1,W,1080)).getbbox():
            raise ValueError('Unmatted 16:9 plate would crop the physical subject. '+str(path))
        pic=pic.crop((0,TOP,W,TOP+H))
    if pic.size!=FIT:
        if abs(pic.height-pic.width*H/W)>1.25:raise ValueError((path,pic.size,FIT))
        pic=pic.resize(FIT,RES)
    return pic
