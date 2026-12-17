#!/usr/bin/env python3
"""
Build fer2013_clean.zip (the file the notebooks load) from the Kaggle FER2013
image-folder download (https://www.kaggle.com/datasets/msambare/fer2013).

Expected input layout (this is how the Kaggle download looks after unzipping):

    fer2013/
      train/  angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/   (*.jpg)
      test/   angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/   (*.jpg)

What it does
  1. Reads every image as 48x48 grayscale.
  2. Removes exact duplicate images (same pixels). Duplicates that appear in both
     train and test are removed from test/val, so the test score is not inflated.
  3. Splits train into train + val (stratified, default 12 % validation).
  4. Writes fer2013_clean.zip containing train.npz, val.npz, test.npz
     (arrays X = uint8 (N,48,48), y = int labels 0..6) and manifest_clean.csv.

Usage
    python prepare_dataset.py --src path/to/fer2013 --out fer2013_clean.zip
Optional
    --val-frac 0.12      validation share taken from train
    --dedupe-dhash       also drop images whose 64-bit difference-hash is identical
                         (removes near-duplicates too; stricter)
    --seed 42
"""
import argparse, csv, hashlib, io, os, sys, zipfile
import numpy as np
from PIL import Image

CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']   # labels 0..6
EXTS = ('.jpg', '.jpeg', '.png', '.bmp')


def read_gray48(path):
    img = Image.open(path).convert('L')
    if img.size != (48, 48):
        img = img.resize((48, 48), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def dhash64(arr):
    small = np.asarray(Image.fromarray(arr).resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def scan(root):
    items = []
    for label, cname in enumerate(CLASSES):
        d = os.path.join(root, cname)
        if not os.path.isdir(d):
            sys.exit(f"ERROR: folder not found: {d}\nExpected sub-folders: {', '.join(CLASSES)}")
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(EXTS):
                items.append((os.path.join(d, fn), label))
    return items


def process(items, seen, use_dhash, stats, tag):
    kept = []
    for path, label in items:
        arr = read_gray48(path)
        md5 = hashlib.md5(arr.tobytes()).hexdigest()
        dh = dhash64(arr)
        key = dh if use_dhash else md5
        if key in seen:
            stats[tag] += 1
            continue
        seen.add(key)
        kept.append(dict(path=path, y=label, label=CLASSES[label], arr=arr, md5=md5, dhash=dh))
    return kept


def stratified_split(rows, val_frac, seed):
    rng = np.random.RandomState(seed)
    ys = np.array([r['y'] for r in rows])
    val_idx = set()
    for c in range(len(CLASSES)):
        idx = np.where(ys == c)[0]
        rng.shuffle(idx)
        val_idx.update(idx[:int(round(len(idx) * val_frac))].tolist())
    train = [r for i, r in enumerate(rows) if i not in val_idx]
    val = [r for i, r in enumerate(rows) if i in val_idx]
    return train, val


def npz_bytes(rows):
    X = np.stack([r['arr'] for r in rows]).astype(np.uint8)
    y = np.array([r['y'] for r in rows], dtype=np.int64)
    buf = io.BytesIO()
    np.savez_compressed(buf, X=X, y=y)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True, help='folder that contains train/ and test/')
    ap.add_argument('--out', default='fer2013_clean.zip')
    ap.add_argument('--val-frac', type=float, default=0.12)
    ap.add_argument('--dedupe-dhash', action='store_true')
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()

    stats = dict(dup_train=0, dup_test=0)
    seen = set()
    print("Reading train ...")
    train_all = process(scan(os.path.join(a.src, 'train')), seen, a.dedupe_dhash, stats, 'dup_train')
    print("Reading test ...")
    test = process(scan(os.path.join(a.src, 'test')), seen, a.dedupe_dhash, stats, 'dup_test')
    train, val = stratified_split(train_all, a.val_frac, a.seed)

    splits = {'train': train, 'val': val, 'test': test}
    with zipfile.ZipFile(a.out, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, rows in splits.items():
            z.writestr(f'{name}.npz', npz_bytes(rows))
        sbuf = io.StringIO()
        w = csv.writer(sbuf)
        w.writerow(['subset', 'split', 'label', 'y', 'path', 'md5', 'dhash', 'mean_px', 'std_px'])
        for name, rows in splits.items():
            for r in rows:
                w.writerow([name, name, r['label'], r['y'], r['path'], r['md5'], r['dhash'],
                            f"{r['arr'].mean():.4f}", f"{r['arr'].std():.4f}"])
        z.writestr('manifest_clean.csv', sbuf.getvalue())

    print(f"\nDuplicates removed: {stats['dup_train']} in train, {stats['dup_test']} in test (incl. train/test overlaps)")
    for name, rows in splits.items():
        counts = np.bincount([r['y'] for r in rows], minlength=len(CLASSES))
        print(f"{name:5s}: {len(rows):6d} images | per class {dict(zip(CLASSES, counts.tolist()))}")
    print(f"\nWrote {a.out}  ({os.path.getsize(a.out)/1e6:.1f} MB)")


if __name__ == '__main__':
    main()
