"""Measure kick transients in the provided MP4 and write 30 fps pulse.npy.
Usage: python3 pulse.py input.mp4
Dependencies: numpy and ffmpeg on PATH. Only the audio stream is decoded.
"""
from pathlib import Path
from subprocess import check_output
import sys
import numpy as np


def lowpass(x, rate):
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / rate)
    weight = np.interp(f, [0, 20, 34, 170, 290, 400], [0, 0, 1, 1, .21, 0])
    return np.fft.irfft(spec * weight, len(x))


def measure_tempo(low, rate):
    # 5 ms RMS envelope smoothed over 40 ms, robust to bass note changes.
    hop = rate // 200
    rms = np.mean(low[:len(low) // hop * hop].reshape(-1, hop) ** 2, axis=1)
    smoothed = np.sqrt(np.convolve(rms, np.ones(8) / 8, mode="same"))
    rise = np.maximum(0, smoothed - np.roll(smoothed, 9))
    power = np.abs(np.fft.rfft(rise, 2 ** 20))
    bpm = np.fft.rfftfreq(2 ** 20, hop / rate) * 60
    return round(float(bpm[np.argmax(power * (bpm >= 110) * (bpm <= 165))]), 1)


def match(low, beats, rate, duration=.135, search=.021):
    # First kick as a reference. A sliding normalized dot product distinguishes
    # drum hits from sustained bass and measures fractional-frame timing shifts.
    anchors = np.round(beats * rate).astype(int)
    width = round(duration * rate)
    delta = round(search * rate)
    audio = np.pad(low, (0, width + delta))
    ref = audio[anchors[0]:anchors[0] + width]
    out = []
    for a0 in anchors:
        x = audio[a0 - delta:a0 + width + delta]
        dot = np.correlate(x, ref, 'valid')
        weights = np.cumsum(np.r_[0, x * x])
        power = np.maximum(0, weights[width:] - weights[:-width])
        corr = dot / (np.sqrt(np.dot(ref, ref) * power) + .001)
        i = corr.argmax()
        out.append((corr[i], (i - delta) / rate, np.sqrt(power[i] / width)))
    return np.array(out).T


def extract(source):
    rate = 12000
    raw = check_output(['ffmpeg', '-v', 'error', '-i', str(source), '-map',
                        '0:a:0', '-ac', '1', '-ar', str(rate), '-f', 'f32le', '-'])
    x = np.frombuffer(raw, dtype='<f4')
    low = lowpass(x, rate)
    bpm = measure_tempo(low, rate)
    start = np.flatnonzero(np.abs(x) > .2)[0] / rate
    beats = np.arange(start, len(x) / rate, 60 / bpm)
    corr, offset, rms = match(low, beats, rate)
    strong = (corr >= .65) & (rms > .31) & (np.abs(offset) < .012)
    neighborhood = np.convolve(strong.astype(int), np.ones(7), mode='same')
    active = (corr >= .55) & (neighborhood >= 2) & (rms > .30)
    # Only smooth alignment for less reliable hits. This keeps edit boundaries.
    for i in np.flatnonzero(active & ~strong):
        nearby = strong & (np.abs(np.arange(len(beats)) - i) <= 5)
        offset[i] = np.median(offset[nearby])
    aligned = beats + offset
    strength = corr * rms
    scale = np.percentile(strength[active], 96)
    intensity = np.clip(strength / scale, 0, 1)
    intensity *= np.take([1., .64, .79, .64], np.arange(len(beats)) % 4)
    # Frame i has presentation time (i + 1)/30. Pulse attack takes 30 ms,
    # peaking 15 ms after the hit. Total support is 160 ms.
    frame_t = (np.arange(6572) + 1) / 30
    pulses = np.zeros_like(frame_t)
    for i in np.flatnonzero(active):
        t = frame_t - aligned[i]
        attack = np.sin(np.clip((t + .015) / .030, 0, 1) * np.pi / 2) ** 2
        falloff = np.clip(1 - (t - .015) / .130, 0, 1) ** 2.45
        envelope = attack * falloff
        if envelope.max() > 0:
            pulses = np.maximum(pulses, intensity[i] * envelope / envelope.max())
    print('tempo, first hit, period:', bpm, start, 60 / bpm)
    ix = np.flatnonzero(active)
    for group in np.split(ix, np.flatnonzero(np.diff(ix) > 1) + 1):
        print(f'{len(group)} hits, {aligned[group[0]]:.3f} to {aligned[group[-1]]:.3f} s')
    print('active waveform range:', np.flatnonzero(np.abs(x) > .01)[[0,-1]] / rate)
    return (pulses / pulses.max()).astype(np.float32)


if __name__ == '__main__':
    pulses = extract(Path(sys.argv[1]))
    assert pulses.shape == (6572,) and pulses.max() == 1 and pulses.min() == 0
    np.save(Path(__file__).with_name('pulse.npy'), pulses)
