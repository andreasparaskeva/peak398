# Peak398 · MNIST in 32 pixels

Start with **zero visible pixels**. Choose 32 of 784, one at a time. Guess the digit and sketch the whole image.

The goal was 80% in under 400 bytes. [`peak.py`](peak.py) scores **82.16%** in **398 bytes** of Python, all parameters included.

![Peak398 sketches a handwritten 5. Final test accuracy is 82.16% after 32 reads.](peak.svg)

*On this training example, the last read flips the guess from 3 to 5. The dot tracks accuracy on 10,000 separate test digits.*

## Four bytes per question

[`train.py`](train.py) uses 60,000 complete, labeled images to learn **where to look** and **how to vote**. It adjusts pixel locations and weights to favor the correct digit.

[`peak.py`](peak.py) stores a pair of neighboring pixel locations and **ten weights** per step, one per digit (0–9). That’s **32 × 10 = 320 saved weights**.

- **Look.** Start at pixel 266. If its brightness is below 128, read 352 next. Otherwise read 353. Each reading selects the next pair’s left or right pixel.
- **Vote.** Each digit starts with zero points. At each step, multiply the pixel’s brightness by each digit’s weight and add the result to that digit’s score. In the animation, **5** overtakes **3** because the last pixel counts twice as much for **5**. The highest total wins. Ties favor the lowest digit.
- **Draw.** Paint a 4 × 3 block per read, then restore the observed pixels exactly.

Each pair index and its ten weights (0–4) fit in four bytes. The 128 learned bytes take 160 Base85 characters. The other 238 bytes include imports and the final newline. The runtime, sensor and trainer are external.

![First ten test digits and sketches. A 4 was read as 7 and a 5 as 6.](examples.svg)

*First ten test digits, in order. Across all 10,000 sketches, mean squared error is 0.06364 over all 784 pixels (brightness 0–1).*

## Which 32 pixels?

A **mask** lists the pixels to read. A fixed mask stays the same for every image.

- **Random** masks sample the full image or central 16 × 16 square. Only the weights are learned. Each score averages ten masks.
- **Optimized fixed** learns both the 32 locations in that square and their weights.
- **Peak398 (adaptive)** builds its mask one pixel at a time. Only the first location is fixed. Each pixel’s brightness determines which of two pixels to read next. Across 10,000 test images, Peak398 followed 8,669 distinct paths through 63 locations in a wider band.

![32-read accuracy. Random 54.91%, random center 72.69%, Peak398 82.16%, optimized fixed 84.21%.](sampling.svg)

*Dot area shows read frequency across runs. Each run reads 32 pixels. Random masks use weights 0–2. The other methods use 0–4.*

The optimized fixed mask got **205 more digits right** (8,421 vs. 8,216). The search regions differ too, so this comparison cannot isolate the effect of adapting.

## Test the saved camera

```sh
python -m pip install numpy
python mnist.py
```

[`mnist.py`](mnist.py) downloads MNIST once (11 MB) and checks the saved camera against a readable implementation. The path depends on the image. The same model and test set give **82.16%** every run.

For your own sensor, `mnist.predict(read)` requests one byte per call to `read(28*y + x)`.

## Retrain (optional)

```sh
python -m pip install scipy
python train.py
python train.py --baselines
```

`train.py` relearns **Peak398’s pairs and weights** and compares them with `peak.py`. With `--baselines`, it trains and tests the **random and optimized fixed masks** instead. Neither command changes `peak.py`.

<details>
<summary>About the reported scores</summary>

We fit each model on training images alone, then chose which camera to feature after comparing test scores. Retraining can yield different weights and baseline scores across math libraries. We reproduced the results with NumPy 2.4.6 and SciPy 1.17.1 on Apple silicon (Accelerate).

</details>

Inspired by [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563) and [curve398](https://github.com/Adamdad/curve398_latent_diffusion). Digits adapted from [MNIST](https://keras.io/api/datasets/mnist/) by Yann LeCun and Corinna Cortes, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

*Found with Astra*
