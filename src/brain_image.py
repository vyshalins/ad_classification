"""Read an uploaded brain MRI and estimate its FreeSurfer measurements.

Accepts one picture of a slice (PNG, JPG, a single DICOM file) or a whole scan (NIfTI, or a
zip of DICOM files). The network was trained by src/train_image.py and runs here with
numpy alone. Uploads are only ever held in memory.
"""

import gzip
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

NETWORK = Path(__file__).resolve().parents[1] / "models" / "improved" / "image_network.npz"

VIEWS = ["sagittal", "coronal", "axial"]
SLICES_PER_VIEW = 5
# As in notebooks/03_mri_preprocessing.ipynb
POSITIONS = {
    "sagittal": [0.40, 0.45, 0.50, 0.55, 0.60],
    "coronal": [0.40, 0.45, 0.50, 0.55, 0.60],
    "axial": [0.55, 0.60, 0.65, 0.70, 0.75],
}
SLICE_SIZE = 224
INPUT_SIZE = 160
MIN_VOLUME_SIDE = 64
MAX_UNPACKED = 1_500_000_000  # bytes


class UnreadableImage(ValueError):
    """The message is shown to the user."""


# ---- preparing one slice ----------------------------------------------------

def tidy(image):
    """Crop to the head, centre it on a black square and stretch the contrast."""
    pixels = image.astype(np.float32)
    bright = np.percentile(pixels, 99.5)
    if bright <= 0:
        return np.zeros((SLICE_SIZE, SLICE_SIZE), np.uint8)
    head = pixels > 0.12 * bright
    rows = np.flatnonzero(head.mean(axis=1) > 0.04)
    columns = np.flatnonzero(head.mean(axis=0) > 0.04)
    if len(rows) > 10 and len(columns) > 10:
        pixels = pixels[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    height, width = pixels.shape
    side = max(height, width)
    square = np.zeros((side, side), np.float32)
    top, left = (side - height) // 2, (side - width) // 2
    square[top:top + height, left:left + width] = pixels
    square = np.clip(square / np.percentile(square[square > 0], 99), 0, 1) * 255
    return np.asarray(Image.fromarray(square.astype(np.uint8)).resize(
        (SLICE_SIZE, SLICE_SIZE), Image.BILINEAR))


def shrink(image):
    """Area average from 224 to the network's 160 pixels."""
    starts = np.arange(INPUT_SIZE) * SLICE_SIZE // INPUT_SIZE
    ends = -(-(np.arange(1, INPUT_SIZE + 1) * SLICE_SIZE) // INPUT_SIZE)
    total = np.zeros((SLICE_SIZE + 1, SLICE_SIZE + 1), np.float64)
    total[1:, 1:] = image.astype(np.float64).cumsum(axis=0).cumsum(axis=1)
    box = (total[ends][:, ends] - total[starts][:, ends]
           - total[ends][:, starts] + total[starts][:, starts])
    size = ends - starts
    return np.round(box / np.outer(size, size)).astype(np.uint8)


# ---- the network --------------------------------------------------------------

def convolve(x, weight, bias, stride):
    """x: images, channels, height, width."""
    k = weight.shape[-1]
    if k > 1:
        x = np.pad(x, ((0, 0), (0, 0), (k // 2, k // 2), (k // 2, k // 2)))
    patches = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(2, 3))
    patches = patches[:, :, ::stride, ::stride].transpose(0, 2, 3, 1, 4, 5)
    n, height, width = patches.shape[:3]
    out = patches.reshape(n * height * width, -1) @ weight.reshape(len(weight), -1).T + bias
    return out.reshape(n, height, width, -1).transpose(0, 3, 1, 2)


def halve(x):
    """3x3 maximum with stride 2."""
    x = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
    windows = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(2, 3))
    return windows[:, :, ::2, ::2].max(axis=(-1, -2))


class Network:
    """ResNet18 followed by one linear layer."""

    def __init__(self, path=NETWORK):
        with np.load(path) as saved:
            stored = {name: saved[name] for name in saved.files}
        self.layers = {}
        for name in [n[:-7] for n in stored if n.endswith(".weight")]:
            scale = stored[f"{name}.scale"].reshape(-1, *[1] * (stored[f"{name}.weight"].ndim - 1))
            self.layers[name] = (stored[f"{name}.weight"].astype(np.float32) * scale,
                                 stored[f"{name}.bias"])
        self.mean, self.spread = stored["mean"], stored["spread"]
        for name in ("shapes", "centre", "whiten"):
            setattr(self, name, stored.get(name))

    def hidden(self, images):
        x = (images[:, None].astype(np.float32) / 255 - 0.45) / 0.225
        x = halve(np.maximum(convolve(x, *self.layers["conv1"], 2), 0))
        for stage in range(1, 5):
            for block in range(2):
                name = f"layer{stage}.{block}"
                stride = 2 if stage > 1 and block == 0 else 1
                y = np.maximum(convolve(x, *self.layers[f"{name}.conv1"], stride), 0)
                y = convolve(y, *self.layers[f"{name}.conv2"], 1)
                if f"{name}.short" in self.layers:
                    x = convolve(x, *self.layers[f"{name}.short"], stride)
                x = np.maximum(x + y, 0)
        return x.mean(axis=(2, 3))

    def measure(self, images):
        """Estimated measurements of each image, and the hidden values they came from."""
        hidden = np.concatenate([self.hidden(images[i:i + 5]) for i in range(0, len(images), 5)])
        weight, bias = self.layers["measure"]
        return (hidden @ weight.T + bias) * self.spread + self.mean, hidden

    @classmethod
    def export(cls, net, mean, spread, slices, path):
        """Save a torch network: batch norm folded in, weights stored as 8-bit numbers."""
        def fold(convolution, norm):
            gain = (norm.weight / (norm.running_var + norm.eps).sqrt()).detach().numpy()
            weight = convolution.weight.detach().numpy() * gain[:, None, None, None]
            return weight, norm.bias.detach().numpy() - norm.running_mean.numpy() * gain

        body = net.body
        first, bias = fold(body.conv1, body.bn1)
        layers = {"conv1": (first.sum(axis=1, keepdims=True), bias)}  # grey input
        for stage in range(1, 5):
            for block, part in enumerate(getattr(body, f"layer{stage}")):
                name = f"layer{stage}.{block}"
                layers[f"{name}.conv1"] = fold(part.conv1, part.bn1)
                layers[f"{name}.conv2"] = fold(part.conv2, part.bn2)
                if part.downsample is not None:
                    layers[f"{name}.short"] = fold(*part.downsample)
        layers["measure"] = (net.measure.weight.detach().numpy(),
                             net.measure.bias.detach().numpy())

        stored = {"mean": mean.astype(np.float32), "spread": spread.astype(np.float32)}
        for name, (weight, bias) in layers.items():
            scale = np.abs(weight).reshape(len(weight), -1).max(axis=1) / 127 + 1e-12
            shape = (-1, *[1] * (weight.ndim - 1))
            stored[f"{name}.weight"] = np.round(weight / scale.reshape(shape)).astype(np.int8)
            stored[f"{name}.scale"] = scale.astype(np.float32)
            stored[f"{name}.bias"] = bias.astype(np.float32)
        np.savez_compressed(path, **stored)
        np.savez_compressed(path, **stored, **appearance(cls(path), slices))


# ---- does it look like a brain MRI? ---------------------------------------------

def outline(images):
    """Coarse 32-pixel version of 160-pixel images, for comparing shapes by correlation."""
    coarse = images.reshape(len(images), 32, 5, 32, 5).astype(np.float32).mean(axis=(2, 4))
    coarse = coarse.reshape(len(images), -1)
    coarse -= coarse.mean(axis=1, keepdims=True)
    return coarse / (np.linalg.norm(coarse, axis=1, keepdims=True) + 1e-6)


def appearance(network, slices):
    """What ordinary slices look like: 60 average outlines, and the network's view of them."""
    from sklearn.cluster import KMeans
    from sklearn.covariance import LedoitWolf

    flat = slices.reshape(-1, INPUT_SIZE, INPUT_SIZE)
    outlines = np.vstack([outline(flat), outline(flat[:, :, ::-1])])[::2]
    shapes = KMeans(60, n_init=1, random_state=0).fit(outlines).cluster_centers_
    shapes /= np.linalg.norm(shapes, axis=1, keepdims=True)

    some = flat[::2]
    hidden = np.concatenate([network.hidden(some[i:i + 16]) for i in range(0, len(some), 16)])
    spread = LedoitWolf().fit(hidden)
    values, vectors = np.linalg.eigh(spread.precision_)
    found = {"shapes": shapes, "centre": spread.location_,
             "whiten": vectors * np.sqrt(np.maximum(values, 0))}
    return {name: value.astype(np.float32) for name, value in found.items()}


def judge(network, images, hidden):
    """'' if ordinary, otherwise 'turned', 'unusual' or 'other' (not a brain MRI)."""
    def likeness(x):
        return (outline(x) @ network.shapes.T).max(axis=1)

    upright = likeness(images)
    turned = np.max([likeness(np.rot90(images, k, (1, 2))) for k in (1, 2, 3)], axis=0)
    distance = np.sqrt((((hidden - network.centre) @ network.whiten) ** 2).mean(axis=1))
    if np.median(np.maximum(upright, turned)) < 0.3 or (images > 235).mean() > 0.25:
        return "other"
    if np.median(turned - upright) > 0.1:
        return "turned"
    # Development slices: likeness 0.4 to 0.95, distance 0.4 to 1.8.
    if np.median(upright) < 0.5 or np.median(distance) > 2:
        return "unusual"
    return ""


# ---- reading uploads ------------------------------------------------------------

def read_upload(data):
    """('picture', one slice) or ('scan', fifteen slices), as tidy 224-pixel images."""
    kind, slices = open_upload(data)
    if not slices.reshape(len(slices), -1).any(axis=1).all():
        raise UnreadableImage("This image is blank.")
    return kind, slices


def open_upload(data):
    try:
        if data[:2] == b"\x1f\x8b":
            data = unpack(gzip.GzipFile(fileobj=io.BytesIO(data)))
        if data[:4] in (b"\x5c\x01\x00\x00", b"\x00\x00\x01\x5c",
                        b"\x1c\x02\x00\x00", b"\x00\x00\x02\x1c"):
            return "scan", scan_slices(*read_nifti(data))
        if data[:2] == b"PK":
            return "scan", scan_slices(*read_dicom_zip(data))
        if data[128:132] == b"DICM":
            file = open_dicom(data)
            if int(file.get("NumberOfFrames") or 1) > 1:
                return "scan", scan_slices(*stack(frames_of(file)))
            pixels = dicom_pixels(file)
            if pixels.ndim != 2:
                raise UnreadableImage("This is a colour picture. An MRI slice should be black and white.")
            return "picture", tidy(np.maximum(pixels - np.percentile(pixels, 1), 0))[None]
        return "picture", tidy(read_picture(data))[None]
    except UnreadableImage:
        raise
    except ImportError as error:
        raise UnreadableImage(
            "Reading scans needs two more packages. Run: pip install -r requirements.txt") from error
    except Exception as error:
        raise UnreadableImage("This file could not be read. It may be damaged.") from error


def unpack(stream):
    data = stream.read(MAX_UNPACKED + 1)
    if len(data) > MAX_UNPACKED:
        raise UnreadableImage("This file is too large once unpacked.")
    return data


def read_picture(data):
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        image.load()
    except Exception as error:
        raise UnreadableImage(
            "This file type is not supported. Use PNG, JPG, NIfTI (.nii or .nii.gz), "
            "DICOM (.dcm) or a .zip of DICOM files.") from error
    if min(image.size) < MIN_VOLUME_SIDE:
        raise UnreadableImage("This picture is too small. Use one at least 64 pixels wide and tall.")
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "black"), image)
    if image.mode.startswith("I") or image.mode == "F":  # 16-bit grey
        return np.maximum(np.asarray(image, np.float32), 0)
    colour = np.asarray(image.convert("RGB"), np.float32)
    if (colour.max(axis=2) - colour.min(axis=2)).mean() > 12:
        raise UnreadableImage("This is a colour picture. An MRI slice should be black and white.")
    return colour.mean(axis=2)


def read_nifti(data):
    """Volume with axes running right, front and up, and its voxel sizes."""
    import nibabel

    kind = nibabel.Nifti1Image if data[:4] in (b"\x5c\x01\x00\x00", b"\x00\x00\x01\x5c") \
        else nibabel.Nifti2Image
    return canonical(kind.from_bytes(data))


def canonical(image):
    import nibabel

    image = nibabel.as_closest_canonical(nibabel.funcs.squeeze_image(image))
    if len(image.shape) != 3:
        raise UnreadableImage("This file holds several volumes. Upload one T1-weighted scan.")
    return np.nan_to_num(image.get_fdata(dtype=np.float32)), image.header.get_zooms()[:3]


def open_dicom(data):
    import pydicom

    return pydicom.dcmread(io.BytesIO(data))


def dicom_pixels(file):
    try:
        pixels = file.pixel_array.astype(np.float32)
    except Exception as error:
        raise UnreadableImage(
            "These DICOM files use a compression this app cannot read. Convert the scan to "
            "NIfTI, for example with dcm2niix, and upload that.") from error
    return pixels * float(file.get("RescaleSlope", 1)) + float(file.get("RescaleIntercept", 0))


def frames_of(file):
    """(position, orientation, pixel spacing, pixels) of every image in one DICOM file."""
    if int(file.get("NumberOfFrames") or 1) == 1:  # the usual format, one image per file
        if "ImagePositionPatient" not in file or "PixelData" not in file:
            return []
        return [(file.ImagePositionPatient, file.ImageOrientationPatient, file.PixelSpacing,
                 dicom_pixels(file))]
    shared = file.SharedFunctionalGroupsSequence[0]

    def part(frame, name):
        return (frame if name in frame else shared)[name][0]

    return [
        (part(frame, "PlanePositionSequence").ImagePositionPatient,
         part(frame, "PlaneOrientationSequence").ImageOrientationPatient,
         part(frame, "PixelMeasuresSequence").PixelSpacing, pixels)
        for frame, pixels in zip(file.PerFrameFunctionalGroupsSequence, dicom_pixels(file))
    ]


def stack(frames):
    """Volume from DICOM images in any order."""
    import nibabel

    if len(frames) < MIN_VOLUME_SIDE:
        raise UnreadableImage(
            "No full scan was found. Upload every DICOM file of one T1-weighted series.")
    along_row, along_column = np.array(frames[0][1], float).reshape(2, 3)
    normal = np.cross(along_row, along_column)
    places = {round(float(np.dot(np.array(f[0], float), normal)), 3): f for f in frames}
    frames = [places[p] for p in sorted(places)]
    if len(frames) < 2:
        raise UnreadableImage("The images in this file are not slices of one scan.")
    down, across = (float(v) for v in frames[0][2])
    first, last = (np.array(f[0], float) for f in (frames[0], frames[-1]))
    affine = np.eye(4)
    affine[:3, 0], affine[:3, 1] = along_row * across, along_column * down
    affine[:3, 2], affine[:3, 3] = (last - first) / (len(frames) - 1), first
    affine[:2] *= -1  # DICOM runs left and back; NIfTI runs right and front
    return canonical(nibabel.Nifti1Image(np.stack([f[3].T for f in frames], axis=2), affine))


def read_dicom_zip(data):
    series, size = {}, 0
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for entry in archive.infolist():
            if entry.is_dir() or "__MACOSX" in entry.filename:
                continue
            size += entry.file_size
            if size > MAX_UNPACKED:
                raise UnreadableImage("This file is too large once unpacked.")
            content = archive.read(entry)
            if content[:2] == b"\x1f\x8b" or entry.filename.lower().endswith(".nii"):
                raise UnreadableImage("Upload the NIfTI file itself, not a zip of it.")
            if content[128:132] != b"DICM":
                continue
            file = open_dicom(content)
            key = (file.get("SeriesInstanceUID"), file.get("Rows"), file.get("Columns"))
            series.setdefault(key, []).extend(frames_of(file))
    return stack(max(series.values(), key=len, default=[]))


def scan_slices(volume, spacing):
    """The fifteen slices used in training, from a volume running right, front and up."""
    if min(volume.shape) < MIN_VOLUME_SIDE:
        raise UnreadableImage(
            "This scan has too few slices. A 3D T1-weighted scan (MPRAGE or similar) is needed.")
    inside = volume[volume > 0]
    if inside.size == 0:
        raise UnreadableImage("This scan is empty.")
    low, high = np.percentile(inside, [1, 99])
    if high <= low:
        raise UnreadableImage("This scan is empty.")

    slices = []
    for axis, view in enumerate(VIEWS):
        pixel = [spacing[i] for i in range(3) if i != axis]
        for position in POSITIONS[view]:
            image = np.take(volume, round(position * (volume.shape[axis] - 1)), axis=axis)
            image = (np.clip(image, low, high) - low) / (high - low) * 255
            size = np.array(image.shape) * pixel
            height, width = np.maximum(1, np.round(size * SLICE_SIZE / size.max())).astype(int)
            image = Image.fromarray(image.astype(np.float32)).resize((width, height), Image.BILINEAR)
            slices.append(tidy(np.rot90(np.asarray(image))))
    return np.stack(slices)
