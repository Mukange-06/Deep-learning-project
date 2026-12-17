#!/usr/bin/env python3
"""
Real-time face + emotion detection from your laptop webcam (or a video file).

  1. OpenCV Haar cascade finds faces in every frame.
  2. Each face is cropped -> grayscale -> 48x48 -> /255 and passed to the trained model(s).
  3. The emotion with the highest probability is drawn above the face (with a % confidence).

Examples
    python realtime_emotion.py --models emotion_resnet_seed42.keras
    python realtime_emotion.py --models emotion_resnet_seed42.keras emotion_resnet_seed1.keras emotion_resnet_seed2.keras   # ensemble
    python realtime_emotion.py --models emotion_model_cnn_backup.h5 --no-flip      # your old 62.5 % CNN
    python realtime_emotion.py --models emotion_resnet_seed42.keras --camera 1     # second camera
    python realtime_emotion.py --models emotion_resnet_seed42.keras --source clip.mp4 --save out.avi --no-display

Keys: press  q  or  Esc  in the video window to quit.
"""
import argparse, sys, time
import numpy as np
import cv2

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']   # same order as training labels 0..6
COLORS = [(0, 0, 255), (0, 128, 128), (128, 0, 128), (0, 200, 0), (200, 200, 200), (255, 120, 0), (0, 200, 255)]


def load_models(paths):
    try:
        import keras
        loader = keras.saving.load_model
    except Exception:
        import tensorflow as tf
        loader = tf.keras.models.load_model
    models = []
    for p in paths:
        m = loader(p, compile=False)
        shape = m.input_shape
        if shape[1:] != (48, 48, 1):
            sys.exit(f"ERROR: {p} expects input {shape}, but this script feeds 48x48x1 grayscale faces.")
        models.append(m)
        print(f"loaded {p}")
    return models


def predict_emotion(models, gray_face, use_flip=True):
    face = cv2.resize(gray_face, (48, 48), interpolation=cv2.INTER_AREA).astype('float32') / 255.0
    batch = [face, face[:, ::-1]] if use_flip else [face]          # original (+ mirrored copy)
    batch = np.ascontiguousarray(np.stack(batch)[..., None])
    probs = [np.asarray(m(batch, training=False)).mean(axis=0) for m in models]
    return np.mean(probs, axis=0)


class FaceSmoother:
    # Exponential moving average of the probabilities of each tracked face (matched by nearest centre)
    def __init__(self, alpha=0.4, ttl=10):
        self.alpha, self.ttl, self.tracks = alpha, ttl, []

    def update(self, box, probs):
        x, y, w, h = box
        cx, cy = x + w / 2, y + h / 2
        best, best_d = None, 0.75 * w
        for t in self.tracks:
            d = np.hypot(t['cx'] - cx, t['cy'] - cy)
            if d < best_d and not t['seen']:
                best, best_d = t, d
        if best is None:
            best = {'p': probs, 'cx': cx, 'cy': cy, 'miss': 0, 'seen': True}
            self.tracks.append(best)
        else:
            best['p'] = self.alpha * probs + (1 - self.alpha) * best['p']
            best.update(cx=cx, cy=cy, miss=0, seen=True)
        return best['p']

    def end_frame(self):
        for t in self.tracks:
            if not t['seen']:
                t['miss'] += 1
            t['seen'] = False
        self.tracks = [t for t in self.tracks if t['miss'] <= self.ttl]


def draw_bars(frame, probs):
    # Small probability panel for the largest face, top-left corner
    for i, (name, p) in enumerate(zip(EMOTIONS, probs)):
        y = 12 + i * 18
        cv2.rectangle(frame, (6, y), (6 + int(p * 110), y + 12), COLORS[i], -1)
        cv2.putText(frame, f"{name} {p*100:3.0f}%", (122, y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)


def annotate(frame, cascade, models, smoother, use_flip, min_face):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_face, min_face))
    biggest, biggest_p = 0, None
    for (x, y, w, h) in faces:
        probs = smoother.update((x, y, w, h), predict_emotion(models, gray[y:y + h, x:x + w], use_flip))
        k = int(np.argmax(probs))
        cv2.rectangle(frame, (x, y), (x + w, y + h), COLORS[k], 2)
        cv2.putText(frame, f"{EMOTIONS[k]} {probs[k]*100:.0f}%", (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS[k], 2, cv2.LINE_AA)
        if w * h > biggest:
            biggest, biggest_p = w * h, probs
    smoother.end_frame()
    if biggest_p is not None:
        draw_bars(frame, biggest_p)
    return frame, len(faces)


def open_source(a):
    if a.source:
        cap = cv2.VideoCapture(a.source)
    elif sys.platform.startswith('win'):
        cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW)       # DirectShow is the most reliable backend on Windows
    else:
        cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        sys.exit("ERROR: could not open the camera / video. Try --camera 1, close other apps that use the camera, "
                 "and check that your OS allows camera access for the terminal / Python.")
    return cap


def main():
    ap = argparse.ArgumentParser(description="Real-time facial emotion recognition",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument('--models', nargs='+', required=True, help='one or more .keras/.h5 files (several = ensemble)')
    ap.add_argument('--camera', type=int, default=0, help='webcam index (default 0)')
    ap.add_argument('--source', default=None, help='video file to use instead of the webcam')
    ap.add_argument('--no-flip', action='store_true', help='disable mirror-image averaging (faster)')
    ap.add_argument('--alpha', type=float, default=0.4, help='smoothing: 1 = no smoothing, lower = smoother (default 0.4)')
    ap.add_argument('--min-face', type=int, default=60, help='smallest face in pixels (default 60)')
    ap.add_argument('--no-display', action='store_true', help='do not open a window (use with --save)')
    ap.add_argument('--save', default=None, help='write the annotated video to this file (e.g. out.avi)')
    ap.add_argument('--max-frames', type=int, default=0, help='stop after N frames (0 = run until you quit)')
    a = ap.parse_args()

    models = load_models(a.models)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if cascade.empty():
        sys.exit("ERROR: Haar cascade file not found. Reinstall with: pip install --force-reinstall opencv-python")
    cap = open_source(a)
    smoother = FaceSmoother(alpha=a.alpha)
    writer, n, t0, fps = None, 0, time.time(), 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not a.source:
            frame = cv2.flip(frame, 1)                         # mirror view, like a selfie camera
        frame, nfaces = annotate(frame, cascade, models, smoother, not a.no_flip, a.min_face)
        n += 1
        if n % 10 == 0:
            fps = 10 / (time.time() - t0); t0 = time.time()
        cv2.putText(frame, f"FPS {fps:.1f} | faces {nfaces}", (6, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if a.save:
            if writer is None:
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*'MJPG'), 20.0, (frame.shape[1], frame.shape[0]))
            writer.write(frame)
        if not a.no_display:
            cv2.imshow('Facial emotion recognition  (q / Esc = quit)', frame)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break
        if a.max_frames and n >= a.max_frames:
            break

    cap.release()
    if writer is not None:
        writer.release()
    if not a.no_display:
        cv2.destroyAllWindows()
    print(f"done - {n} frames processed")


if __name__ == '__main__':
    main()
