import urllib.request
import gzip
import numpy as np

base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
files = {
    "train_img": "train-images-idx3-ubyte.gz",
    "train_lbl": "train-labels-idx1-ubyte.gz",
    "test_img":  "t10k-images-idx3-ubyte.gz",
    "test_lbl":  "t10k-labels-idx1-ubyte.gz",
}

def load_gz(filename, offset):
    url = base_url + filename
    data = urllib.request.urlopen(url).read()
    return np.frombuffer(gzip.decompress(data), dtype=np.uint8, offset=offset)

X = np.concatenate([
    load_gz(files["train_img"], 16).reshape(-1, 28, 28),
    load_gz(files["test_img"], 16).reshape(-1, 28, 28)
], axis=0)

Y = np.concatenate([
    load_gz(files["train_lbl"], 8),
    load_gz(files["test_lbl"], 8)
], axis=0)

# padding 30x30 y partición en 100 parches de 3x3
padded = np.pad(X, ((0, 0), (1, 1), (1, 1)), mode="constant").astype(np.float32) / 255.0
patches = padded.reshape(-1, 10, 3, 10, 3).swapaxes(2, 3).reshape(-1, 900)

# save: 1 byte label + 900 float
dt = np.dtype([("label", np.uint8), ("patches", "<f4", (900,))])
records = np.empty(len(Y), dtype=dt)
records["label"] = Y
records["patches"] = patches
records.tofile("dataset/mnist-converted.bin")
print(f"[+] {len(Y)} imagenes guardadas en dataset/mnist-converted.bin")