"""
simple_facerec.py
-----------------
Face recognition engine with preprocessing integration and encoding cache.

Key improvements over the basic version:
  - Runs the image_preprocessing pipeline before encoding
  - Caches encodings to a .pkl file — avoids re-encoding on every run
  - Cache auto-invalidates when the preprocessing version or dataset changes
  - Returns confidence scores alongside names
  - Stricter matching (threshold 0.45) with ambiguity detection
"""

import os
import pickle
import time
import logging
from collections import defaultdict

import cv2
import numpy as np
import face_recognition

import image_preprocessing

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
MAX_IMAGES_PER_PERSON = 5   # Cap to keep encoding fast
MATCH_THRESHOLD       = 0.45 # Stricter than default 0.5
AMBIGUITY_THRESHOLD   = 0.50 # If multiple faces are within this distance → "Unknown"


class SimpleFacerec:
    """
    Face recognition engine with preprocessing and caching.

    Workflow:
        1. Call load_encoding_images(path) once at startup.
           - If a valid cache exists it loads instantly.
           - Otherwise it encodes every image and saves a new cache.
        2. Call detect_known_faces(frame) on every video frame.
    """

    def __init__(
        self,
        frame_resizing: float = 0.25,
        cache_file: str = "face_encodings_cache.pkl",
    ):
        self.known_face_encodings: list     = []
        self.known_face_names: list[str]    = []
        self.frame_resizing                  = frame_resizing
        self.cache_file                      = cache_file

    # ── Cache helpers ──────────────────────────────────────────────────────────

    def _count_images(self, directory: str) -> int:
        """Recursively count supported images in *directory*."""
        total = 0
        for _, _, files in os.walk(directory):
            total += sum(1 for f in files if f.lower().endswith(SUPPORTED_EXTENSIONS))
        return total

    def _cache_is_valid(self, cache_data: dict, images_path: str, file_count: int) -> bool:
        """Return True only if the cache matches the current path, version, and file count."""
        return (
            cache_data.get("images_path")             == images_path
            and cache_data.get("preprocessing_version") == image_preprocessing.PREPROCESSING_VERSION
            and cache_data.get("dataset_size")          == file_count
        )

    def _load_cache(self, images_path: str, file_count: int) -> bool:
        """Try to load encodings from cache. Returns True on success."""
        if not os.path.exists(self.cache_file):
            return False
        try:
            with open(self.cache_file, "rb") as f:
                data = pickle.load(f)
            if self._cache_is_valid(data, images_path, file_count):
                self.known_face_encodings = data["encodings"]
                self.known_face_names     = data["names"]
                logger.info(
                    "Loaded %d encoding(s) from cache.", len(self.known_face_names)
                )
                return True
            else:
                logger.info(
                    "Cache outdated (version or file count changed) — re-encoding."
                )
                logger.info(
                    "  Cached count: %s  Current count: %d",
                    data.get("dataset_size"), file_count,
                )
        except Exception as e:
            logger.warning("Could not read cache (%s) — re-encoding.", e)
        return False

    def _save_cache(self, images_path: str, file_count: int) -> None:
        """Persist current encodings to cache."""
        try:
            payload = {
                "images_path":            images_path,
                "preprocessing_version":  image_preprocessing.PREPROCESSING_VERSION,
                "dataset_size":           file_count,
                "encodings":              self.known_face_encodings,
                "names":                  self.known_face_names,
            }
            with open(self.cache_file, "wb") as f:
                pickle.dump(payload, f)
            logger.info(
                "Encodings cached (pipeline v%d, %d face(s)).",
                image_preprocessing.PREPROCESSING_VERSION,
                len(self.known_face_names),
            )
        except Exception as e:
            logger.warning("Could not save cache: %s", e)

    # ── Loading ────────────────────────────────────────────────────────────────

    def load_encoding_images(self, images_path: str) -> None:
        """
        Load face encodings from *images_path*.

        Directory structure expected:
            images_path/
              PersonName/
                photo1.jpg
                photo2.jpg
              AnotherPerson/
                ...

        The folder name is used as the person's display name.
        Up to MAX_IMAGES_PER_PERSON images are encoded per person.

        If a valid cache exists the encoding step is skipped entirely.

        Args:
            images_path: Root directory of the face image dataset.

        Raises:
            FileNotFoundError: If *images_path* does not exist.
        """
        if not os.path.isdir(images_path):
            raise FileNotFoundError(f"Image directory not found: '{images_path}'")

        file_count = self._count_images(images_path)

        if self._load_cache(images_path, file_count):
            return

        # ── Encode from scratch ────────────────────────────────────────────────
        logger.info("Encoding images in '%s'…", images_path)
        start = time.time()

        person_images: dict[str, list[str]] = defaultdict(list)

        for root, _, files in os.walk(images_path):
            person_name = os.path.basename(root)
            if person_name == os.path.basename(images_path):
                continue   # skip the root folder itself
            for f in sorted(files):
                if f.lower().endswith(SUPPORTED_EXTENSIONS):
                    person_images[person_name].append(os.path.join(root, f))

        logger.info("Found %d person(s).", len(person_images))
        encoded = skipped = 0

        for person_name, paths in person_images.items():
            selected = paths[:MAX_IMAGES_PER_PERSON]
            for img_path in selected:
                try:
                    rgb = image_preprocessing.load_image_rgb(img_path)
                    if rgb is None:
                        logger.warning("Cannot read '%s' — skipping.", img_path)
                        skipped += 1
                        continue

                    face_encodings = face_recognition.face_encodings(rgb)
                    if not face_encodings:
                        logger.warning("No face in '%s' — skipping.", img_path)
                        skipped += 1
                        continue

                    self.known_face_encodings.append(face_encodings[0])
                    self.known_face_names.append(person_name)
                    encoded += 1

                except Exception as e:
                    logger.warning("Error on '%s': %s", img_path, e)
                    skipped += 1

        elapsed = round(time.time() - start, 2)
        logger.info(
            "Done — %d encoded, %d skipped, %.2fs.", encoded, skipped, elapsed
        )

        self._save_cache(images_path, file_count)

    # ── Detection ──────────────────────────────────────────────────────────────

    def detect_known_faces(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, list[str], list[float]]:
        """
        Detect and identify all faces in *frame*.

        Matching logic:
          - Best match distance must be below MATCH_THRESHOLD (0.45).
          - If more than one known face is within AMBIGUITY_THRESHOLD (0.50),
            the face is labelled "Unknown" to avoid misidentification.

        Args:
            frame: BGR image from cv2.VideoCapture.

        Returns:
            face_locations : (N, 4) int array — (top, right, bottom, left).
            face_names     : N strings ("Unknown" for unrecognised faces).
            confidences    : N floats — similarity score 0.0–1.0.
        """
        if not self.known_face_encodings:
            logger.warning("No known faces loaded. Call load_encoding_images() first.")
            return np.array([]), [], []

        small     = image_preprocessing.resize_frame(frame, self.frame_resizing)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        locations  = face_recognition.face_locations(rgb_small)
        encodings  = face_recognition.face_encodings(rgb_small, locations)

        face_names:   list[str]   = []
        confidences:  list[float] = []

        for enc in encodings:
            distances  = face_recognition.face_distance(self.known_face_encodings, enc)
            best_idx   = int(np.argmin(distances))
            best_dist  = float(distances[best_idx])
            confidence = round(1.0 - best_dist, 2)

            # Ambiguity check — multiple close matches → unreliable
            close_matches = int(np.sum(distances < AMBIGUITY_THRESHOLD))

            if best_dist < MATCH_THRESHOLD and close_matches == 1:
                name = self.known_face_names[best_idx]
            else:
                name       = "Unknown"
                confidence = 0.0

            face_names.append(name)
            confidences.append(confidence)

        locs_arr = np.array(locations, dtype=float)
        if locs_arr.size:
            locs_arr /= self.frame_resizing

        return locs_arr.astype(int), face_names, confidences
