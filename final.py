"""Full-length render for the supplied PV. See README for instructions."""
from pathlib import Path
import math, ctypes,sys,time,subprocess
from ctypes import c_int as I, c_float as F, c_void_p as P
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from zeta import Zeta, GAMMA,fit_matrix,basis
root=Path(__file__).resolve().parent
lib=ctypes.CDLL(str(root/'lines.dylib'))
lib.draw.argtypes=[P,I,I,P,I,I,I]+[F]*10
lib.tracer.argtypes=[P,I,I,I,P,I,P,F]
W,H=1920,1080
A,B,L,D=514,36,1344,1008
ROWS=168
film=np.memmap(root/'film.raw',np.uint8,'r').reshape(-1,360,480)
pulse=np.load(root/'pulse.npy')
z=Zeta(480)
@lru_cache(maxsize=12)
def proj(n):
    p,_=fit_matrix(480,n)
    return (p@basis(L,n)).astype('f')
dy=360/ROWS
J=np.arange(360)
R=np.arange(ROWS)[:,None]*dy
area=((np.minimum(R+dy,J+1)-np.maximum(R,J)).clip(0,1)/dy).astype('f')
def source(k,n):
    # Work in linear signal space until phosphor rendering.
    lum=area@film[k].astype('f')
    return z.sample(lum)@proj(n)
def smooth(t):
    x=min(1.,max(0.,t))
    return x*x*(3-2*x)
def curve(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)
def trace(out,x,y,l,b=1):
    y=np.ascontiguousarray(y,dtype='f')
    l=np.ascontiguousarray(np.broadcast_to(l,y.shape),dtype='f')
    lib.tracer(out.ctypes.data,W,H,x,y.ctypes.data,len(y),l.ctypes.data,b)
def file(name):
    for base in [Path('/System/Library/Fonts/Supplemental'),Path('/System/Library/Fonts'),Path('/Library/Fonts')]:
        if (base/name).is_file():return str(base/name)
    return name
@lru_cache(maxsize=64)
def font(f,s):
    return ImageFont.truetype(file({'m':'Menlo.ttc','i':'STIXGeneralItalic.otf','n':'STIXGeneral.otf','r':'Times New Roman.ttf','s':'HelveticaNeue.ttc','b':'Arial Bold.ttf','t':'Times New Roman Bold Italic.ttf'}[f]),s)
def text(d,x,y,s,size=28,c=220,f='m',a='mm'):
    d.text((round(x),round(y)),s,font=font(f,size),anchor=a,fill=int(c))
def typeset(d,x,y,parts,color):
    widths=[font(f,s).getlength(i) for i,f,s,o in parts]
    x=x-sum(widths)/2
    for (i,f,s,o),a in zip(parts,widths):
        text(d,x,y+o,i,s,color,f,'ls')
        x+=a

# Sections are counted from the first bass hit of the supplied recording.
spb=10./23.
t0=1.35
x0=231
yt,yb=181,844
col=516
blocks=[(0,9),(32,16),(64,26),(96,32),(128,50),(160,64),(192,9),(224,9),(256,150),(288,183),(320,256),(352,288),(384,350),(416,420),(448,480),(480,512)]
def get_n(t):
    b=(t-t0)/spb
    # Reassemble the image twice during the quiet middle passage.
    octave=min(int(b-1),int(2*abs(b-208)),int(2*abs(b-253)))
    return 2**max(0,min(9,octave))
def section(t):
    b=(t-t0)/spb
    idx=int(max(0,b)//32)
    idx=min(len(blocks)-1,idx)
    end=blocks[idx][1]
    strength=1.
    if b>30.5 and b<blocks[-1][0]+2:
        shift=b-round(b/32)*32
        strength=.05+.95*smooth(abs(shift)/.84)
    return end,strength

@lru_cache(maxsize=128)
def group(end):
    m=9
    sub=GAMMA[end-m:end]
    positions=yb-(yb-yt)*(sub-sub[0])/(sub[-1]-sub[0])
    # If two ordinates in a zoomed-in group are nearly touching, remove
    # the nearby label; both dots keep their true vertical coordinates.
    keep=np.r_[True,np.diff(-positions)>28]
    return sub,positions,keep
u=np.arange(A+4-x0)/(A-x0)
win=np.sin(np.pi*np.minimum(1,u))**.62
tip=curve((1-u)*7)
@lru_cache(maxsize=128)
def fixed(end,n):
    sub,ys,keep=group(end)
    img=Image.new('L',(col,H),0)
    d=ImageDraw.Draw(img)
    eq=[('ζ','i',55,0),('(','n',55,0),('½','n',55,0),(' + ','n',49,0),('iγ','i',55,0),('n','i',30,10),(') = 0','n',55,0)]
    typeset(d,235,91,eq,255)
    d.line([x0,131,x0,887],fill=126,width=2)
    d.polygon([(x0-6,146),(x0,128),(x0+6,146)],fill=166)
    for i,(g,y) in enumerate(zip(sub,ys)):
        if keep[i]:
            text(d,x0-23,y,f'{g:.5f}',25,190 if i<n else 71,'m','rm')
    typeset(d,x0,938,[('Re(','n',38,0),('s','i',39,0),(') = ½','n',38,0)],219)
    text(d,x0,1004,f'{n} WAVE'+('S' if n!=1 else ''),28,228,'m')
    return np.asarray(img)
def compose_panel(out,k,n):
    t=k/30.
    beat=float(pulse[max(0,k-1)])
    end,opacity=section(t)
    sub,ys,keep=group(end)
    start=smooth(t/.36)
    stop=1-smooth((t-217.18)/.5)
    alpha=start*stop
    if not alpha:return
    act=fixed(end,min(n,512))
    np.copyto(out[:,:col],act)
    if alpha<1: out[:,:col]=(act*alpha).astype(np.uint8)
    if opacity<1: out[145:877,:x0-10]=(out[145:877,:x0-10]*opacity).astype(np.uint8)
    phase=2*math.pi*(t-t0)/spb
    focus=(phase/(2*math.pi)*.56)%len(sub)
    dots=[]
    for i,(g,y) in enumerate(zip(sub,ys)):
        dx=min(abs(focus-i),len(sub)-abs(focus-i))
        hot=math.exp(-dx**2/.54)
        on=i<n
        dot=alpha*opacity
        strength=(.6+.4*hot)+beat*.2 if on else .19
        dots.append((y,4.2+hot*2.7+beat*1.1 if on else 3.1, min(255,255*(strength+.2)*dot)))
        if not on:continue
        # Same coordinate scale for every wave within a given zoom.
        frac=g/sub[-1]
        a=g*(u-.5)*(28./sub[-1])-.35*phase*(.62+frac*.52)+i*2.39996
        y1=y+(9.+beat*3.1+hot*3.5)*np.sin(a)*win
        luma=(195-66*u+20*beat)*(.7+.5*hot)*dot*tip
        trace(out,x0,y1,luma,.76+.34*hot)
    for y,r,bri in dots:
        yi=round(y)
        yy,xx=np.ogrid[yi-13:yi+14,x0-13:x0+14]
        dist=np.hypot((xx-x0),(yy-y))
        val=(np.maximum(np.clip(r+.5-dist,0,1),.23*np.exp(-dist*dist/82))*bri).astype(np.uint8)
        reg=out[yi-13:yi+14,x0-13:x0+14]
        np.maximum(reg,val,out=reg)

def main_image(out,k,n):
    t=k/30.
    beat=float(pulse[max(0,k-1)])
    b=(t-t0)/spb
    phase=t*2.04+.48*math.sin(t*.92)
    gain=smooth((t-1.11)/.34)*(1-smooth((t-217.22)/.17))
    if gain<=0:return
    s=source(k,n)
    wave=math.sin(.5*t)**2
    # Keep the shot readable. The largest displacement is on transitions.
    accent=sum(math.exp(-((b-j)/1.62)**2) for j in (0,32,64,96,128,160,192,224,256,288,320,352,384,416,448,480))
    calm=smooth((t-84)/2)*(1-smooth((t-109)/3))
    strength=4.2+wave*3.2+1.6*beat+calm*4.1
    push=1.35+.68*wave+beat*.4+1.35*accent+calm*.68
    morph=9.0*accent+22*(1-smooth((t-1.24)/2.3))
    lib.draw(out.ctypes.data,W,H,s.ctypes.data,ROWS,L,A,B,D,phase,beat,strength,morph,9.,GAMMA[5],gain,push)

@lru_cache(maxsize=4)
def title(end):
    img=Image.new('L',(W,H))
    d=ImageDraw.Draw(img)
    if not end:
        text(d,959,443,'Bad Apple!!',192,255,'t')
        text(d,960,625,"but it’s the Riemann Hypothesis (Theorem)",68,232,'i')
    else:
        text(d,960,460,'512 zeros.',142,255,'t')
        text(d,960,627,'Still no proof.',76,243,'i')
    im=np.asarray(img).copy()
    im[::4]=im[::4]*.73
    return im

def postscript(k):
    """Silent tag after the original last frame. Times at 30 fps."""
    frame=Image.new('L',(W,H))
    if k<6597:
        return np.asarray(frame)
    d=ImageDraw.Draw(frame)
    fade=1-smooth((k-6678)/10)
    text(d,960,499,'nevermind',132,255*fade,'t')
    if k>=6621:
        date=smooth((k-6620)/7)
        text(d,960,628,'November 20, 2026.',45,218*date*fade,'r')
    arr=np.asarray(frame).copy()
    arr[:582:4]=arr[:582:4]*.73
    return arr

def render(k):
    if k>=6573:
        return postscript(k)
    t=k/30.
    n=get_n(t)
    out=np.zeros((H,W),np.uint8)
    main_image(out,k,n)
    if t<1.6 or t>217.1:
        end=t>217.1
        if not end:
            v=(1-smooth((t-1.04)/.28))*(.86+.14*smooth(t/.12))
            x=np.arange(1600)
            a=(.68+.26*math.sin(5.3*t))
            y=789+np.sin(GAMMA[0]*(x/1600-.5)*1.6-5.8*t)*42*a+np.cos(GAMMA[1]*(x/1600-.5)*1.6-4.1*t)*18
            envelop=np.sin(x*np.pi/1600)**.85
            trace(out,160,789+(y-789)*envelop,224*v*envelop,1.35)
        else:
            v=smooth((t-217.24)/.28)*(1-smooth((t-218.92)/.22))
        if v>0:np.maximum(out,(title(end)*np.float32(v)).astype('B'),out=out)
    if 1.13<t<217.54:
        compose_panel(out,k,n)
        if t<1.51:out[:,:col]=(out[:,:col]*smooth((t-1.15)/.36)).astype('B')
    return out

if __name__=='__main__':
    if len(sys.argv)==1:
        for i,k in enumerate([20,72,100,253,420,536,1690,3415,4590,5600,6410,6540]):
            frame=Image.fromarray(render(k))
            frame.resize((1152,648),Image.Resampling.LANCZOS).save(root/f'v{i}.png')
        tic=time.perf_counter()
        for k in range(270,390):render(k)
        print('FPS',120/(time.perf_counter()-tic))
    else:
        start,finish=map(int,sys.argv[1:3])
        tic=time.perf_counter()
        for k in range(start,finish):
            sys.stdout.buffer.write(render(k).tobytes())
            if k%300==0:print(k,round(time.perf_counter()-tic,2),file=sys.stderr,flush=True)
