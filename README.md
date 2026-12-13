# Bad Apple!! but it’s the Riemann Hypothesis (Theorem)

[Watch the video on YouTube](https://www.youtube.com/watch?v=YMgo1bI9Q5k)

## How the waves form the silhouettes

Each zero ρₙ = ½ + iγₙ on the critical line gives us a wave.

    exp((ρₙ − ½)x) = exp(iγₙx) = cos(γₙx) + i sin(γₙx).

For each horizontal line in each frame, the program fits a sum of these waves to the brightness of the pixels along that line.

    L(x) = c + Σₙ [aₙ cos(γₙx) + bₙ sin(γₙx)],   n = 1…N.

The frequencies γₙ stay the same throughout the video. The original frames determine the amplitudes, phases and baseline brightness. The zeros alone can’t tell you what the video looks like.

The Riemann Hypothesis (Theorem) states that every nontrivial zero of the Riemann zeta function lies on the line Re(s) = ½. This video uses a finite set of known zeros. For background and a formal statement, see [NIST DLMF §25.10](https://dlmf.nist.gov/25.10) and the [Clay Mathematics Institute](https://www.claymath.org/millennium/riemann-hypothesis/).

1. The program downsamples each 480 × 360 frame to 448 columns and 168 rows by averaging brightness over the area of each output pixel.
2. For each row, it fits the waves over the interval [−0.45, 0.45] using least squares with a regularization parameter of 0.00015. With 512 frequencies, the unregularized problem would have many solutions. The program multiplies the fitting and evaluation matrices in advance so it can reuse the result across frames.
3. The renderer evaluates the sum at 1,344 points along each row. The resulting signal controls the brightness, thickness and vertical position of each stroke. The lines also sway and pulse on bass hits for visual effect. No part of the original frame is overlaid on the reconstruction.
4. The 1,344 × 1,008 image keeps the original 4:3 aspect ratio on a 1,920 × 1,080 canvas. In the source video, the audio starts at time zero and the first frame appears 1/30 of a second later. The renderer duplicates the first black frame to preserve that timing and copies the original AAC audio bit for bit.

## Recreate the video

Download the [original Bad Apple!! video](https://www.youtube.com/watch?v=FtutLA63Cp8) and save it as `source.mp4` in the project directory. The full renderer expects the 480 × 360, 30 fps version (3:39) and runs on macOS with `clang++`, `ffmpeg` and `ffprobe` installed.

From the project directory, install the Python dependencies and render a 12-second preview.

```sh
python3 -m pip install numpy pillow
python3 render.py source.mp4 preview.mp4 --seconds 12
```

To render the full video, omit `--seconds`.

```sh
python3 render.py source.mp4 result.mp4
```

## Try it on another video

`convert.py` applies the same reconstruction without labels, titles or vertical line displacement. It only needs NumPy, FFmpeg and ffprobe.

The script preserves the aspect ratio and converts the video to grayscale. For variable-frame-rate input, it uses the average frame rate as the output’s constant frame rate. If the video has audio, the script re-encodes the first audio track as AAC.

```sh
python3 convert.py input.mp4 output.mp4 --width 1280 --build 5 --zeros 512
```

`--build` sets how many seconds it takes to go from one wave to the number specified by `--zeros`. Add `--seconds 15` to process only the first 15 seconds.

## Checking the zeros

`zeros.txt` contains the first 512 positive imaginary parts of the nontrivial zeros of the Riemann zeta function. `zeros.py` computes them locally using Hardy’s Z-function and the Euler–Maclaurin formula, then checks the residuals numerically.

All 512 values in the original dataset matched [Andrew Odlyzko’s table](https://www-users.cse.umn.edu/~odlyzko/zeta_tables/zeros1) to nine decimal places. Checking a finite set of zeros tells us nothing conclusive about the infinitely many that remain.
