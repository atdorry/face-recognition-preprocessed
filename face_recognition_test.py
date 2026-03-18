"""
face_recognition_test.py
------------------------
Test suite for the face recognition system.

Tests:
    1. Static images  — processes every image in test_images/ and shows results
    2. Live webcam    — real-time recognition from default camera

Usage:
    python face_recognition_test.py
    python face_recognition_test.py --skip-webcam   (static images only)
"""

import argparse
import os
import time

import cv2

from simple_facerec import SimpleFacerec

IMAGES_DIR      = "processed_images"
TEST_IMAGES_DIR = "test_images"
FONT            = cv2.FONT_HERSHEY_DUPLEX
COLOR_KNOWN     = (0, 200, 80)
COLOR_UNKNOWN   = (0, 60, 220)


# ── Drawing helper ─────────────────────────────────────────────────────────────

def draw_face(frame, loc, name: str, conf: float) -> None:
    top, right, bottom, left = loc
    color = COLOR_KNOWN if name != "Unknown" else COLOR_UNKNOWN
    label = f"{name}  {int(conf * 100)}%" if name != "Unknown" else "Unknown"

    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.65, 1)
    cv2.rectangle(frame, (left, top - th - 14), (left + tw + 10, top), color, -1)
    cv2.putText(frame, label, (left + 5, top - 6), FONT, 0.65, (255, 255, 255), 1)


# ── Test 1: Static images ──────────────────────────────────────────────────────

def test_static_images(sfr: SimpleFacerec) -> None:
    """Run recognition on every image in test_images/ and display results."""
    print(f"\n{'─'*52}")
    print("  Test 1 — Static Images")
    print(f"{'─'*52}")

    if not os.path.isdir(TEST_IMAGES_DIR):
        print(f"  [Skip] '{TEST_IMAGES_DIR}/' folder not found.")
        print("  Create it and add test photos to use this test.\n")
        return

    supported = (".png", ".jpg", ".jpeg", ".webp")
    images    = [
        f for f in os.listdir(TEST_IMAGES_DIR)
        if f.lower().endswith(supported)
    ]

    if not images:
        print(f"  [Skip] No images found in '{TEST_IMAGES_DIR}/'.\n")
        return

    print(f"  Found {len(images)} test image(s). Press any key to advance.\n")

    for img_name in images:
        img_path = os.path.join(TEST_IMAGES_DIR, img_name)
        frame    = cv2.imread(img_path)

        if frame is None:
            print(f"  [Error] Cannot read: {img_path}")
            continue

        print(f"  Testing: {img_name}")
        start = time.time()
        locs, names, confs = sfr.detect_known_faces(frame)
        elapsed = round((time.time() - start) * 1000, 1)

        for loc, name, conf in zip(locs, names, confs):
            draw_face(frame, loc, name, conf)
            status = f"✅ {name} ({int(conf*100)}%)" if name != "Unknown" else "❌ Unknown"
            print(f"    Face detected: {status}")

        if not names:
            print("    No faces detected.")

        print(f"    Inference time: {elapsed} ms")

        cv2.imshow(f"Test — {img_name}  (any key = next)", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    print("\n  ✓ Static image tests complete.\n")


# ── Test 2: Webcam ─────────────────────────────────────────────────────────────

def test_webcam(sfr: SimpleFacerec) -> None:
    """Real-time recognition from the default webcam. Press Q to quit."""
    print(f"{'─'*52}")
    print("  Test 2 — Live Webcam")
    print(f"{'─'*52}")
    print("  Press Q to quit.\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("  [Error] Cannot open webcam.\n")
        return

    fps_start = time.time()
    fps_count = 0
    fps_disp  = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("  [Error] Failed to read frame.")
            break

        locs, names, confs = sfr.detect_known_faces(frame)

        for loc, name, conf in zip(locs, names, confs):
            draw_face(frame, loc, name, conf)

        # FPS overlay
        fps_count += 1
        elapsed = time.time() - fps_start
        if elapsed >= 1.0:
            fps_disp  = fps_count / elapsed
            fps_count = 0
            fps_start = time.time()

        h, w = frame.shape[:2]
        cv2.putText(frame, f"FPS: {fps_disp:.1f}", (w - 120, 28),
                    FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("Webcam Test — Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n  ✓ Webcam test complete.\n")


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test the face recognition system."
    )
    parser.add_argument(
        "--skip-webcam", action="store_true",
        help="Run static image tests only (no webcam)"
    )
    args = parser.parse_args()

    print(f"\n{'═'*52}")
    print("  Face Recognition System — Test Suite")
    print(f"{'═'*52}")
    print(f"  Known faces dir : {IMAGES_DIR}")
    print(f"  Test images dir : {TEST_IMAGES_DIR}")
    print(f"{'═'*52}\n")

    input("Press Enter to begin…\n")

    sfr = SimpleFacerec()
    sfr.load_encoding_images(IMAGES_DIR)

    print(f"\n  Loaded {len(sfr.known_face_names)} known face(s): "
          f"{', '.join(sfr.known_face_names) or 'none'}\n")

    try:
        test_static_images(sfr)
        if not args.skip_webcam:
            test_webcam(sfr)
    except Exception as e:
        print(f"\n  [Error] {e}")
    finally:
        print("  Test suite finished.")


if __name__ == "__main__":
    main()
