"""Reproduce the 1080p animation from the exact 480x360, 30 fps source."""
from pathlib import Path
import tempfile
import shutil
import subprocess as sp
import sys
import argparse
import json
import numpy as np

def run(input_file, output_file, seconds):
    src=input_file.resolve()
    dst=output_file.resolve()
    meta=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0',
                '-show_entries','stream=width,height,avg_frame_rate,duration','-of','json',str(src)]))['streams'][0]
    if ((meta['width'],meta['height'],meta['avg_frame_rate'])!=(480,360,'30/1')
        or abs(float(meta['duration'])-219.067)>.05):
        raise SystemExit('This render requires the original 480 × 360, 30 fps clip (3:39). Use convert.py for other videos.')
    if dst.exists() or dst.suffix.lower()!='.mp4':
        raise SystemExit('Choose an unused filename ending in .mp4')
    dst.parent.mkdir(exist_ok=True,parents=True)
    root=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        tmp=Path(tmp)
        for name in ['zeros.txt','zeta.py','pulse.npy','final.py','lines.cpp']:
            shutil.copyfile(root/name,tmp/name)
        sp.run(['clang++','-O3','-ffast-math','-std=c++17','-dynamiclib','-o','lines.dylib','lines.cpp'],cwd=tmp,check=True)
        ff=['ffmpeg','-v','error','-nostdin','-xerror']
        sp.run(ff+['-i',str(src),'-map','0:v:0','-vf','scale=in_range=tv:out_range=full',
                   '-pix_fmt','gray','-fps_mode','passthrough','-f','rawvideo','samples.raw'],cwd=tmp,check=True)
        raws=tmp/'samples.raw'
        if raws.stat().st_size!=6572*480*360:
            raise SystemExit('Expected 6572 frames in the source video')
        # Original video starts one frame later than audio. Fill the missing
        # first frame explicitly, avoiding version-specific FFmpeg sync defaults.
        with raws.open('rb') as f, (tmp/'film.raw').open('wb') as out:
            out.write(f.read(480*360))
            f.seek(0)
            shutil.copyfileobj(f,out)
        n=6690 if seconds is None else min(6690,round(30*seconds))
        command=ff+['-f','rawvideo','-pix_fmt','gray','-s','1920x1080','-framerate','30',
             '-i','pipe:0','-i',str(src),'-map','0:v:0','-map','1:a:0','-map_metadata','-1',
             '-vf','scale=in_range=full:out_range=tv,format=yuv420p','-c:v','libx264','-preset','medium',
             '-crf','17','-tune','animation','-threads','8','-color_primaries','bt709','-color_trc','bt709',
             '-colorspace','bt709','-c:a','copy','-metadata','title=Bad Apple!! but it’s the Riemann Hypothesis (Theorem)',
             '-metadata','comment=Source video: 【東方】Bad Apple!! ＰＶ【影絵】 — kasidid2. Reconstructed with the first 512 positive zeta ordinates.',
             '-movflags','+faststart']
        if seconds is not None:command+=['-t',str(n/30)]
        with sp.Popen([sys.executable,'final.py','0',str(n)],cwd=tmp,stdout=sp.PIPE) as proc:
            try:
                sp.run(command+['video.mp4'],stdin=proc.stdout,cwd=tmp,check=True)
            finally:proc.stdout.close()
            if proc.wait():raise SystemExit('Rendering stopped before completion')
        if dst.exists():raise SystemExit('The output file already exists')
        (tmp/'video.mp4').rename(dst)
    print(dst)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description='Recreate the Bad Apple!! × Riemann video on macOS.')
    ap.add_argument('input',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--seconds',type=float,help='render only the first N seconds')
    a=ap.parse_args()
    if a.seconds is not None and not 1/30<=a.seconds<=223:
        ap.error('--seconds must be between 1/30 and 223')
    run(a.input,a.output,a.seconds)
