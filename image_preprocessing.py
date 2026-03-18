"""
image_preprocessing.py
-----------------------
Image preprocessing pipeline for face recognition.

Pipeline steps applied to every image before encoding:
    1. Resize with padding  — uniform size, no distortion
    2. Noise removal        — mild Gaussian blur
    3. Contrast enhancement — CLAHE on the L channel (LAB colour space)
    4. Sharpening           — unsharp mask via weighted addWeighted

This version is tracked so the cache in SimpleFacerec auto-invalidates
whenever the pipeline changes.
"""

import os
import shutil

import cv2
import numpy as np

# Increment this whenever the pipeline changes so cached encodings are rebuilt
PREPROCESSING_VERSION = 3


# ── Individual steps ───────────────────────────────────────────────────────────

def load_image_rgb(path: str) -> np.ndarray | None:
    """Load an image from *path* and return it as an RGB numpy array."""
    img = cv2.imread(path)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_with_padding(image: np.ndarray, size: tuple[int, int] = (500, 500)) -> np.ndarray:
    """
    Resize *image* to *size* while preserving aspect ratio.
    Empty space is filled with black padding so the output is always *size*.

    Args:
        image : Input image (any aspect ratio).
        size  : (width, height) of the output canvas.

    Returns:
        Padded, resized image of shape (height, width, 3).
    """
    target_w, target_h = size
    h, w = image.shape[:2]

    scale   = min(target_w / w, target_h / h)
    new_w   = int(w * scale)
    new_h   = int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas   = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return canvas


def resize_frame(frame: np.ndarray, scale: float) -> np.ndarray:
    """
    Downscale *frame* by *scale* for faster real-time face detection.

    Args:
        frame : BGR video frame.
        scale : Factor between 0 and 1 (e.g. 0.25 = quarter size).
    """
    return cv2.resize(frame, (0, 0), fx=scale, fy=scale)


def remove_noise(image: np.ndarray) -> np.ndarray:
    """
    Apply a mild Gaussian blur (3×3) to reduce sensor noise while
    preserving facial features.

    Note: A 3×3 kernel is intentionally small — large kernels (5×5+)
    smear edges and hurt recognition accuracy.
    """
    return cv2.GaussianBlur(image, (3, 3), 0)


def improve_contrast(image: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to
    the L channel of the LAB colour space.

    Why LAB instead of RGB/BGR?
        CLAHE on the luminance channel improves contrast without
        shifting colours, giving more natural-looking results.

    Args:
        image: BGR image.

    Returns:
        Contrast-enhanced BGR image.
    """
    lab          = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b      = cv2.split(lab)
    clahe        = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl           = clahe.apply(l)
    enhanced_lab = cv2.merge((cl, a, b))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def sharpen_image(image: np.ndarray) -> np.ndarray:
    """
    Unsharp mask sharpening.

    How it works:
        sharp = original * 1.5 - blurred * 0.5
        ≡ original + 0.5 * (original - blurred)

    The blurred version is subtracted to amplify high-frequency detail
    (edges, fine textures) without introducing artefacts.
    """
    blurred = cv2.GaussianBlur(image, (0, 0), 2.0)
    return cv2.addWeighted(image, 1.5, blurred, -0.5, 0)


# ── Full pipeline ──────────────────────────────────────────────────────────────

def preprocess_image(img: np.ndarray) -> np.ndarray:
    """
    Apply the full preprocessing pipeline to a single BGR image.

    Steps:
        1. Resize with padding → 500×500
        2. Noise removal       → 3×3 Gaussian blur
        3. Contrast boost      → CLAHE on L channel
        4. Sharpening          → unsharp mask

    Args:
        img: BGR image (as loaded by cv2.imread).

    Returns:
        Preprocessed BGR image.
    """
    img = resize_with_padding(img)
    img = remove_noise(img)
    img = improve_contrast(img)
    img = sharpen_image(img)
    return img


# ── Dataset batch processing ───────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


def _count_images(directory: str) -> int:
    """Recursively count supported image files in *directory*."""
    total = 0
    for _, _, files in os.walk(directory):
        total += sum(1 for f in files if f.lower().endswith(SUPPORTED_EXTENSIONS))
    return total


def process_dataset(
    input_dir:  str = "images",
    output_dir: str = "processed_images",
) -> str:
    """
    Preprocess every image in *input_dir* and write results to *output_dir*.

    The output directory is always cleared before processing so it exactly
    mirrors the input directory after a run. The folder structure is preserved.

    Args:
        input_dir  : Root folder containing raw face images.
        output_dir : Destination for preprocessed images.

    Returns:
        Path to *output_dir*.
    """
    print(f"\n{'─'*56}")
    print(f"  Image Preprocessing  (pipeline v{PREPROCESSING_VERSION})")
    print(f"  Input  : {input_dir}")
    print(f"  Output : {output_dir}")
    print(f"{'─'*56}")

    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input directory not found: '{input_dir}'")

    # Clear and recreate output directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    total  = _count_images(input_dir)
    if total == 0:
        print("[Warning] No supported images found in input directory.")
        return output_dir

    print(f"  Found {total} image(s) to process.\n")
    count = skipped = 0

    for root, _, files in os.walk(input_dir):
        for file in files:
            if not file.lower().endswith(SUPPORTED_EXTENSIONS):
                continue

            input_path = os.path.join(root, file)
            rel_path   = os.path.relpath(root, input_dir)
            target_dir = os.path.join(output_dir, rel_path)
            os.makedirs(target_dir, exist_ok=True)
            output_path = os.path.join(target_dir, file)

            try:
                img = cv2.imread(input_path)
                if img is None:
                    print(f"  [Skip] Cannot read: {input_path}")
                    skipped += 1
                    continue

                processed = preprocess_image(img)
                cv2.imwrite(output_path, processed)
                count += 1

                pct = (count / total) * 100
                bar = "█" * int(pct // 5) + "░" * (20 - int(pct // 5))
                print(f"  [{bar}] {pct:5.1f}%  {count}/{total}", end="\r")

            except Exception as e:
                print(f"\n  [Error] {input_path}: {e}")
                skipped += 1

    print(f"\n\n  ✓ Done — {count} processed, {skipped} skipped.")
    print(f"{'─'*56}\n")
    return output_dir


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    process_dataset()
