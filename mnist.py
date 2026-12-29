"""Score peak.py and replay its 32 readings through an equivalent, readable camera."""

from base64 import b85decode
from functools import cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np

PEAK = Path(__file__).with_name("peak.py")


@cache
def saved_camera():
    """Load the program and its encoded parameters only when requested."""
    source = PEAK.read_bytes()
    payload = source.split(b"b85decode('")[1].split(b"'")[0]
    return compile(source, "peak.py", "exec"), payload


def predict(read):
    """read(i) returns one integer byte at flat, zero-based address i."""
    program, _ = saved_camera()
    # peak.py calls f(i) and leaves its digit in c and its sketch in Y.
    state = {"f": read}
    exec(program, state)  # noqa: S102 - local peak.py
    return int(state["c"]), state["Y"].reshape(28, 28)


def readable(read):
    """Predict a digit and sketch the image in 32 reads, just like peak.py."""
    _, payload = saved_camera()
    scores = np.zeros(10, int)
    image = np.zeros(784, np.uint8)
    seen = {}
    previous = 0
    for word in np.frombuffer(b85decode(payload), "<u4"):
        # Look. The previous brightness selects the left or right pixel.
        pair, votes = divmod(int(word), 5**10)
        index = 2 * pair + (previous >= 128)
        previous = seen[index] = int(read(index))

        # Vote. Unpack one base-5 weight per digit, starting with digit 0.
        for digit in range(10):
            votes, weight = divmod(votes, 5)
            scores[digit] += weight * previous

        # Draw. A stride of 28 moves one row in the flattened image.
        for row in (-28, 0, 28):
            image[index + row - 1:index + row + 3] = previous

    # Restore measured pixels that a later block may have covered.
    for index, value in seen.items():
        image[index] = value
    return int(scores.argmax()), image.reshape(28, 28)


def mnist(split):
    path = Path("mnist.npz")
    url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
    checksum = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
    if path.exists():
        raw = path.read_bytes()
    else:
        print("Downloading MNIST (11 MB)")
        with urlopen(url, timeout=60) as src:
            raw = src.read()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Unexpected MNIST file: {path}")
    if not path.exists():
        path.write_bytes(raw)
    with np.load(BytesIO(raw)) as data:
        return data["x_" + split].reshape(-1, 784), data["y_" + split]


def check(pixels):
    """Run peak.py, then let readable() replay only the recorded answers."""
    answers = {}
    replayed = []

    def read(i):
        if len(answers) >= 32 or not 0 <= i < 784 or i in answers:
            raise ValueError(f"Invalid pixel request {i} at step {len(answers) + 1}")
        answers[i] = int(pixels[i])
        return answers[i]

    def replay(i):
        if i not in answers:
            raise ValueError(f"Readable camera requested unseen pixel {i}")
        replayed.append(i)
        return answers[i]

    digit, image = predict(read)
    expected, sketch = readable(replay)
    if len(answers) != 32 or replayed != list(answers):
        raise ValueError("Expected the same 32 pixel requests in order")
    if digit != expected or not np.array_equal(image, sketch):
        raise ValueError("Prediction or sketch differs from the readable camera")
    return digit, image


if __name__ == "__main__":
    images, labels = mnist("test")
    correct = error = 0
    for pixels, label in zip(images, labels):
        digit, image = check(pixels)
        correct += digit == label
        error += np.mean(((image.ravel().astype(float) - pixels) / 255) ** 2)
    print(f"{PEAK.stat().st_size} bytes, 32 reads, {correct}/{len(labels)} correct "
          f"({correct / len(labels):.2%}), MSE {error / len(labels):.5f}")
