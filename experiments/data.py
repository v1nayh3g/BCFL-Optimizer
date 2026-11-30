"""Immutable dataset loader and non-uniform 50-device partitioner for GKWS.

Implements the dataset specification from Section IV-A of:
    D. Kushwaha et al., "Energy-Efficient and Latency-Aware Blockchain-Enabled
    Federated Learning for Edge Networks," IEEE TCAS-II, vol. 71, no. 3, 2024.

Eight Google Speech Commands keywords (go, stop, left, right, up, down, yes, no)
are converted to 32x32 log-magnitude spectrograms using pure SciPy (no torchaudio
or OS audio-codec dependencies) and partitioned non-uniformly across N_D = 50 edge
devices with zero train/test leakage.
"""

from __future__ import annotations

import io
import json
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import zoom
from scipy.signal import stft

KEYWORDS = ("go", "stop", "left", "right", "up", "down", "yes", "no")
SAMPLE_RATE = 16_000
SPEC_SIZE = 32

URL_FULL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
URL_MINI = "http://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"

CACHE_DIR = Path(__file__).parent / ".cache"


@dataclass(frozen=True)
class FederatedDataset:
    """Immutable federated train splits and held-out central test set."""

    x_train: np.ndarray            # (N_train, 1, 32, 32) float32, standardized
    y_train: np.ndarray            # (N_train,) int64
    x_test: np.ndarray             # (N_test, 1, 32, 32) float32, standardized
    y_test: np.ndarray             # (N_test,) int64
    client_indices: list[np.ndarray]  # 50 index arrays into x_train/y_train
    source: str

    @property
    def num_clients(self) -> int:
        return len(self.client_indices)

    @property
    def client_sizes(self) -> np.ndarray:
        return np.array([len(idx) for idx in self.client_indices], dtype=int)

    def client_label_entropy(self) -> np.ndarray:
        """Normalized Shannon entropy in [0, 1] of each client's class distribution."""
        entropies = np.zeros(self.num_clients, dtype=float)
        max_h = np.log(len(KEYWORDS))
        for i, idx in enumerate(self.client_indices):
            counts = np.bincount(self.y_train[idx], minlength=len(KEYWORDS)).astype(float)
            p = counts[counts > 0] / counts.sum()
            entropies[i] = -np.sum(p * np.log(p)) / max_h
        return entropies


def wav_bytes_to_spectrogram(raw: bytes) -> np.ndarray:
    """Convert raw 16 kHz mono WAV bytes to a (32, 32) float32 log spectrogram."""
    sr, wav = wavfile.read(io.BytesIO(raw))
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    if np.max(np.abs(wav)) > 0:
        wav = wav / 32768.0
    if len(wav) < SAMPLE_RATE:
        wav = np.pad(wav, (0, SAMPLE_RATE - len(wav)))
    else:
        wav = wav[:SAMPLE_RATE]

    _, _, zxx = stft(wav, fs=sr or SAMPLE_RATE, nperseg=256, noverlap=128)
    mag = np.log1p(np.abs(zxx).astype(np.float32))
    zy = SPEC_SIZE / mag.shape[0]
    zx = SPEC_SIZE / mag.shape[1]
    spec = zoom(mag, (zy, zx), order=1).astype(np.float32)
    return spec[:SPEC_SIZE, :SPEC_SIZE]


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[data] Downloading {url} -> {dest.name} ...")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def _extract_full_gkws(
    cache_dir: Path, max_per_class: int = 2000, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream only the 8 target keywords from Speech Commands v0.02 in a single O(N) pass."""
    archive = _download(URL_FULL, cache_dir / "speech_commands_v0.02.tar.gz")
    print("[data] Streaming 8 keywords & computing 32x32 spectrograms from v0.02 ...")
    kw_to_id = {kw: i for i, kw in enumerate(KEYWORDS)}

    test_list: set[str] = set()
    val_list: set[str] = set()
    by_kw: dict[int, list[tuple[str, np.ndarray]]] = {i: [] for i in range(len(KEYWORDS))}

    # Single sequential pass over the gzip stream avoids O(N^2) gzip backward seeks.
    with tarfile.open(archive, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            rel = m.name.lstrip("./")
            if rel == "testing_list.txt":
                fobj = tf.extractfile(m)
                if fobj is not None:
                    test_list = set(fobj.read().decode("utf-8").splitlines())
                continue
            if rel == "validation_list.txt":
                fobj = tf.extractfile(m)
                if fobj is not None:
                    val_list = set(fobj.read().decode("utf-8").splitlines())
                continue
            if not rel.endswith(".wav"):
                continue
            parts = rel.split("/")
            if len(parts) != 2 or parts[0] not in kw_to_id:
                continue
            fobj = tf.extractfile(m)
            if fobj is None:
                continue
            by_kw[kw_to_id[parts[0]]].append((rel, wav_bytes_to_spectrogram(fobj.read())))

    rng = np.random.default_rng(seed)
    x_tr, y_tr, x_te, y_te = [], [], [], []
    for label in range(len(KEYWORDS)):
        # Sort by filename for bit-for-bit determinism across platforms.
        items = sorted(by_kw[label], key=lambda kv: kv[0])
        train_specs = []
        for rel, spec in items:
            if rel in test_list:
                x_te.append(spec)
                y_te.append(label)
            elif rel not in val_list:
                train_specs.append(spec)
        rng.shuffle(train_specs)
        chosen = train_specs[:max_per_class]
        x_tr.extend(chosen)
        y_tr.extend([label] * len(chosen))

    return (
        np.stack(x_tr)[:, None, :, :],
        np.array(y_tr, dtype=np.int64),
        np.stack(x_te)[:, None, :, :],
        np.array(y_te, dtype=np.int64),
    )


def _extract_mini_gkws(
    cache_dir: Path, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the compact 182 MB mini_speech_commands.zip (exact 8 keywords, 1000/class)."""
    archive = _download(URL_MINI, cache_dir / "mini_speech_commands.zip")
    print("[data] Extracting mini_speech_commands (8 keywords) & computing spectrograms ...")
    kw_to_id = {kw: i for i, kw in enumerate(KEYWORDS)}

    by_kw: dict[int, list[np.ndarray]] = {i: [] for i in range(len(KEYWORDS))}
    with zipfile.ZipFile(archive, "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".wav"):
                continue
            parts = Path(name).parts
            if len(parts) < 2 or parts[-2] not in kw_to_id:
                continue
            label = kw_to_id[parts[-2]]
            by_kw[label].append(wav_bytes_to_spectrogram(zf.read(name)))

    rng = np.random.default_rng(seed)
    x_tr, y_tr, x_te, y_te = [], [], [], []
    for label in range(len(KEYWORDS)):
        specs = by_kw[label]
        idx = rng.permutation(len(specs))
        n_test = max(1, int(0.15 * len(specs)))
        for i in idx[:n_test]:
            x_te.append(specs[i])
            y_te.append(label)
        for i in idx[n_test:]:
            x_tr.append(specs[i])
            y_tr.append(label)

    return (
        np.stack(x_tr)[:, None, :, :],
        np.array(y_tr, dtype=np.int64),
        np.stack(x_te)[:, None, :, :],
        np.array(y_te, dtype=np.int64),
    )


def _generate_synthetic_gkws(
    n_train: int = 2400, n_test: int = 400, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Offline synthetic spectrogram task for fast CI smoke tests only."""
    rng = np.random.default_rng(seed)
    n_classes = len(KEYWORDS)
    # Each class has a distinct spectral-temporal energy signature.
    templates = np.zeros((n_classes, SPEC_SIZE, SPEC_SIZE), dtype=np.float32)
    yy, xx = np.mgrid[0:SPEC_SIZE, 0:SPEC_SIZE]
    for c in range(n_classes):
        cy = 4 + (c * 3.5) % (SPEC_SIZE - 8)
        cx = 6 + ((c * 7) % (SPEC_SIZE - 12))
        templates[c] = 2.0 * np.exp(-((yy - cy) ** 2 / 18.0 + (xx - cx) ** 2 / 24.0))

    def sample(n: int):
        y = rng.integers(0, n_classes, size=n, dtype=np.int64)
        noise = rng.normal(0.0, 0.85, size=(n, SPEC_SIZE, SPEC_SIZE)).astype(np.float32)
        x = (templates[y] + noise)[:, None, :, :]
        return x, y

    return (*sample(n_train), *sample(n_test))


def partition_non_uniform(
    y: np.ndarray,
    num_clients: int = 50,
    min_samples: int = 20,
    max_samples: int = 650,
    alpha: float = 0.75,
    seed: int = 42,
) -> list[np.ndarray]:
    """Partition training samples non-uniformly across edge devices.

    Matches Table I (D_n in [20, 650]) with heterogeneous client data quantities
    and non-IID Dirichlet class proportions (alpha = 0.75).
    """
    rng = np.random.default_rng(seed)
    n_total = len(y)
    n_classes = len(KEYWORDS)

    # Sample target sizes spanning [min_samples, max_samples] using a skewed lognormal.
    raw = rng.lognormal(mean=0.0, sigma=0.75, size=num_clients)
    sizes = np.round(raw / raw.sum() * n_total).astype(int)
    sizes = np.clip(sizes, min_samples, min(max_samples, n_total // 2))
    # Reconcile sum cleanly to n_total.
    diff = n_total - int(sizes.sum())
    order = rng.permutation(num_clients)
    for k in range(abs(diff)):
        c = order[k % num_clients]
        if diff > 0 and sizes[c] < max_samples:
            sizes[c] += 1
        elif diff < 0 and sizes[c] > min_samples:
            sizes[c] -= 1

    # Assign class samples via Dirichlet proportions so devices vary in both quantity & quality.
    class_pools = [list(rng.permutation(np.flatnonzero(y == c))) for c in range(n_classes)]
    props = rng.dirichlet(np.full(n_classes, alpha), size=num_clients)
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    for client in range(num_clients):
        target = int(sizes[client])
        desired = rng.multinomial(target, props[client])
        for c, k in enumerate(desired):
            take = min(int(k), len(class_pools[c]))
            if take > 0:
                client_indices[client].extend(class_pools[c][:take])
                del class_pools[c][:take]

    # Distribute any leftovers to clients still below their target size.
    leftovers = [idx for pool in class_pools for idx in pool]
    rng.shuffle(leftovers)
    cursor = 0
    for client in range(num_clients):
        need = max(0, int(sizes[client]) - len(client_indices[client]))
        if need > 0 and cursor < len(leftovers):
            client_indices[client].extend(leftovers[cursor : cursor + need])
            cursor += need
    while cursor < len(leftovers):
        client_indices[cursor % num_clients].append(leftovers[cursor])
        cursor += 1

    return [np.array(sorted(idxs), dtype=np.int64) for idxs in client_indices]


def load_gkws_federated(
    source: str = "full",
    num_clients: int = 50,
    seed: int = 42,
    cache_dir: Path = CACHE_DIR,
) -> FederatedDataset:
    """Load (and cache) the standardized 8-keyword federated Speech Commands dataset.

    Parameters
    ----------
    source : {"full", "mini", "synthetic"}
        "full" streams the 8 keywords (~2000 train/class + official test list)
        from Speech Commands v0.02; "mini" uses mini_speech_commands.zip (182 MB);
        "synthetic" generates offline spectrograms for fast CI smoke tests.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"gkws_{source}_s{seed}.npz"

    if source != "synthetic" and cache_file.exists():
        data = np.load(cache_file)
        x_tr, y_tr, x_te, y_te = data["x_train"], data["y_train"], data["x_test"], data["y_test"]
    else:
        if source == "full":
            x_tr, y_tr, x_te, y_te = _extract_full_gkws(cache_dir, max_per_class=2000, seed=seed)
        elif source == "mini":
            x_tr, y_tr, x_te, y_te = _extract_mini_gkws(cache_dir, seed=seed)
        elif source == "synthetic":
            x_tr, y_tr, x_te, y_te = _generate_synthetic_gkws(seed=seed)
        else:
            raise ValueError(f"Unknown source={source!r}; expected 'full', 'mini', or 'synthetic'")
        if source != "synthetic":
            np.savez_compressed(cache_file, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te)

    # Standardize strictly using training split statistics (zero leakage).
    mean = float(x_tr.mean())
    std = float(x_tr.std()) + 1e-6
    x_tr = ((x_tr - mean) / std).astype(np.float32)
    x_te = ((x_te - mean) / std).astype(np.float32)

    client_indices = partition_non_uniform(
        y_tr,
        num_clients=num_clients,
        min_samples=20,
        max_samples=650,
        alpha=0.75,
        seed=seed,
    )
    return FederatedDataset(
        x_train=x_tr,
        y_train=y_tr,
        x_test=x_te,
        y_test=y_te,
        client_indices=client_indices,
        source=source,
    )


def export_hf_bundle(dataset: FederatedDataset, out_dir: Path) -> Path:
    """Export the exact 50-client GKWS partition as a Hugging Face Datasets bundle."""
    out_dir.mkdir(parents=True, exist_ok=True)
    client_of = np.full(len(dataset.y_train), -1, dtype=np.int64)
    for cid, idx in enumerate(dataset.client_indices):
        client_of[idx] = cid

    np.savez_compressed(
        out_dir / "bcfl_gkws_50clients.npz",
        x_train=dataset.x_train,
        y_train=dataset.y_train,
        client_id=client_of,
        x_test=dataset.x_test,
        y_test=dataset.y_test,
    )
    meta = {
        "dataset": "Google Speech Commands (8 keywords, CC-BY-4.0)",
        "keywords": list(KEYWORDS),
        "num_clients": dataset.num_clients,
        "client_sizes": dataset.client_sizes.tolist(),
        "train_samples": int(len(dataset.y_train)),
        "test_samples": int(len(dataset.y_test)),
        "source": dataset.source,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir
