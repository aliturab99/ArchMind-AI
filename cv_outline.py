"""Computer vision input: photo/scan of a drawn plot outline -> corners in metres.
pip install opencv-python
python cv_outline.py sketch.jpg --width 12
"""
import argparse, cv2, numpy as np

p = argparse.ArgumentParser()
p.add_argument("image"); p.add_argument("--width", type=float, required=True, help="real width in metres")
a = p.parse_args()
img = cv2.imread(a.image)
if img is None: raise SystemExit("Cannot read image")

gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 10)  # handles shadows
ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))                              # joins broken strokes
found, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
if not found: raise SystemExit("No outline found")
c = max(found, key=cv2.contourArea)
x, y, w, h = cv2.boundingRect(c)
if w * h < 0.1 * gray.size: raise SystemExit("Outline too small: fill more of the photo")
pts = cv2.approxPolyDP(c, 0.015 * cv2.arcLength(c, True), True)[:, 0].astype(float)

for i in range(len(pts)):                 # snap near-straight edges to right angles
    q, r = pts[i], pts[(i + 1) % len(pts)]
    k = 0 if abs(q[0] - r[0]) < abs(q[1] - r[1]) else 1
    q[k] = r[k] = (q[k] + r[k]) / 2

cv2.polylines(img, [pts.astype(int)], True, (0, 0, 255), 4)
cv2.imwrite("outline_check.png", img)
m = (pts - pts.min(0)) * a.width / np.ptp(pts[:, 0])
text = " ".join(f"{px:.2f},{py:.2f}" for px, py in m)
print(f'--outline "{text}"')