#!/usr/bin/env python3
"""python3 convert.py input.mp4 output.mp4 --width 1280 --build 3"""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

import numpy as np
from zeta import Zeta


def geometry(path, target_width):
    info = json.loads(sp.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'V:0', '-show_entries',
        'stream=width,height,sample_aspect_ratio,avg_frame_rate,r_frame_rate,start_time:'
        'stream_side_data=rotation:format=start_time', '-of', 'json', str(path)]))
    if not info.get('streams'):
        raise ValueError('В файле нет видеодорожки')
    stream = info['streams'][0]
    for key in ('avg_frame_rate', 'r_frame_rate'):
        try:
            fps = Fraction(stream[key])
            if fps > 0:
                break
        except (KeyError, ValueError, ZeroDivisionError):
            pass
    else:
        raise ValueError('Не удалось определить частоту кадров')

    # FFmpeg поворачивает изображение по метаданным до масштабирования.
    w, h = stream['width'], stream['height']
    sar = stream.get('sample_aspect_ratio', '1:1')
    aspect = w / h
    if sar not in ('N/A', '0:1', '0:0'):
        aspect *= float(Fraction(sar.replace(':', '/')))
    if any(abs(s.get('rotation', 0)) % 180 == 90 for s in stream.get('side_data_list', [])):
        w, aspect = h, 1 / aspect
    width = target_width or (w + w % 2)
    height = max(2, round(width / aspect / 2) * 2)
    start = float(info.get('format', {}).get('start_time', 0))
    offset = start - float(stream.get('start_time', start))
    return width, height, fps, offset


def convert(args, dest):
    src = str(args.input.resolve())
    w, h, rate, offset = geometry(src, args.width)
    fps = float(rate)
    effect = Zeta(w)
    print(f'{w} × {h}, {rate} fps, до {args.zeros} волн', file=sys.stderr)
    ff = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror']
    # Для переменной частоты кадров приводим видео к средней частоте по меткам времени.
    decode = ff + ['-i', src, '-map', '0:V:0', '-vf',
                   f'setpts=PTS-STARTPTS,fps={rate},scale={w}:{h}:flags=lanczos,setsar=1']
    if args.seconds:
        decode += ['-frames:v', str(math.ceil(args.seconds * fps))]
    decode += ['-pix_fmt', 'gray', '-f', 'rawvideo', 'pipe:1']
    silent = dest.with_name('silent.mp4')
    encode = ff + [
        '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{w}x{h}', '-framerate', str(rate),
        '-i', 'pipe:0', '-c:v', 'libx264', '-crf', str(args.crf),
        '-preset', 'fast', '-pix_fmt', 'yuv420p', str(silent)]
    frame = 0
    with sp.Popen(decode, stdout=sp.PIPE) as dec, sp.Popen(encode, stdin=sp.PIPE) as enc:
        try:
            while data := dec.stdout.read(w * h):
                if len(data) != w * h:
                    raise ValueError('Неполный кадр от FFmpeg')
                image = np.frombuffer(data, np.uint8).reshape(h, w)
                # Логарифмическая шкала даёт одинаковое время каждому удвоению.
                progress = min(1., frame / (fps * args.build)) if args.build else 1.
                n = round(args.zeros ** progress)
                result = effect.render(image, n=n)
                if result.shape != (h, w) or result.dtype != np.uint8:
                    raise ValueError('Фильтр вернул кадр неверного размера или типа')
                enc.stdin.write(result.tobytes())
                frame += 1
                if frame % max(1, round(fps)) == 0:
                    print(f'\r{frame / fps:.1f} с   {n} волн', end='', file=sys.stderr, flush=True)
            enc.stdin.close()
            if dec.wait() or enc.wait() or not frame:
                raise RuntimeError('FFmpeg не смог завершить обработку')
        finally:
            for process in (dec, enc):
                if process.poll() is None:
                    process.terminate()
    # Длительность известна после декодирования. Видео больше не перекодируем.
    duration = float(frame / rate)
    sp.run(ff + [
        '-i', str(silent), '-itsoffset', str(offset), '-i', src,
        '-map', '0:v:0', '-map', '1:a:0?', '-c:v', 'copy',
        '-af', f'aresample=async=1:first_pts=0,apad,atrim=duration={duration}',
        '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(dest)], check=True)
    print(f'\rГотово, {frame} кадров ({frame / fps:.2f} с)', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description='Собрать чёрно-белый клип из волн по нулям дзета-функции.')
    parser.add_argument('input', type=Path, help='исходное видео')
    parser.add_argument('output', type=Path, help='новый файл .mp4')
    parser.add_argument('--width', type=int, help='чётная ширина в пикселях, по умолчанию исходная')
    parser.add_argument('--seconds', type=float, help='обработать только первые N секунд')
    parser.add_argument('--zeros', type=int, default=512, help='число нулей от 1 до 512 (по умолчанию 512)')
    parser.add_argument('--build', type=float, default=0, help='за N секунд нарастить число волн от 1 до --zeros')
    parser.add_argument('--crf', type=int, default=16, help='качество H.264, от 0 до 51, меньше — лучше (по умолчанию 16)')
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error('Не найден исходный файл')
    if args.output.exists() or args.output.suffix.lower() != '.mp4':
        parser.error('Выберите свободное имя с расширением .mp4')
    if args.width is not None and (args.width < 2 or args.width % 2):
        parser.error('--width должна быть положительной и чётной')
    if not 1 <= args.zeros <= 512 or not 0 <= args.crf <= 51:
        parser.error('Требуется 1 ≤ --zeros ≤ 512 и 0 ≤ --crf ≤ 51')
    if not 0 <= args.build < math.inf or (args.seconds is not None and not 0 < args.seconds < math.inf):
        parser.error('Требуется --build ≥ 0 и --seconds > 0')
    if not all(shutil.which(exe) for exe in ('ffmpeg', 'ffprobe')):
        parser.error('Добавьте ffmpeg и ffprobe в PATH')
    try:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            dest = Path(tmp) / 'video.mp4'
            convert(args, dest)
            dest.rename(args.output)
    except (OSError, ValueError, RuntimeError, sp.CalledProcessError) as exc:
        parser.exit(1, f'Ошибка обработки. {exc}\n')


if __name__ == '__main__':
    main()
