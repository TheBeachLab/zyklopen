# calib.py
# Stereo calibration with checkerboard 11x8 (24 mm squares).
# Inner corners: (10,7). If held vertically, use (7,10).

import cv2, glob, numpy as np, yaml, sys, os

# --- BOARD CONFIG ---
PATTERN_INNER = (10, 7)   # (cols-1, rows-1) for 11x8
SQUARE = 0.024            # meters (24 mm)

# --- LOAD IMAGES ---
left  = sorted(glob.glob("uncommited/left_*.jpg"))
right = sorted(glob.glob("uncommited/right_*.jpg"))
if not left or not right:
    sys.exit("No images uncommited/left_*.jpg / uncommited/right_*.jpg found")
pairs = list(zip(left, right))
print(f"[INFO] Pairs found: {len(pairs)}")

# --- PREPARE POINTS ---
objp = np.zeros((PATTERN_INNER[0]*PATTERN_INNER[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN_INNER[0], 0:PATTERN_INNER[1]].T.reshape(-1, 2) * SQUARE

objpoints, imgpointsL, imgpointsR = [], [], []
size = None
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
flags_cb = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE

ok_cnt = 0
for l, r in pairs:
    imgL = cv2.imread(l); imgR = cv2.imread(r)
    if imgL is None or imgR is None:
        print(f"[SKIP] Could not read {l} / {r}"); continue
    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)
    if size is None: size = grayL.shape[::-1]

    okL, cornersL = cv2.findChessboardCorners(grayL, PATTERN_INNER, flags_cb)
    okR, cornersR = cv2.findChessboardCorners(grayR, PATTERN_INNER, flags_cb)
    if not (okL and okR):
        print(f"[SKIP] No checker found in {os.path.basename(l)}");
        continue

    cv2.cornerSubPix(grayL, cornersL, (11,11), (-1,-1), criteria)
    cv2.cornerSubPix(grayR, cornersR, (11,11), (-1,-1), criteria)

    objpoints.append(objp)
    imgpointsL.append(cornersL)
    imgpointsR.append(cornersR)
    ok_cnt += 1

print(f"[INFO] Valid pairs: {ok_cnt}")
if ok_cnt < 6:
    sys.exit("Too few valid pairs (<6).")

# --- INTRINSIC CALIBRATION ---
retL, mtxL, distL, _, _ = cv2.calibrateCamera(objpoints, imgpointsL, size, None, None)
retR, mtxR, distR, _, _ = cv2.calibrateCamera(objpoints, imgpointsR, size, None, None)
print(f"[INFO] RMS L={retL:.4f}  RMS R={retR:.4f}")

# --- STEREO CALIBRATION ---
flags = cv2.CALIB_FIX_INTRINSIC
stret, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpointsL, imgpointsR, mtxL, distL, mtxR, distR, size,
    criteria=criteria, flags=flags
)
baseline = float(np.linalg.norm(T))
print(f"[INFO] Stereo RMS={stret:.4f}  baseline={baseline:.4f} m")
print("[INFO] T (m) =", T.flatten())

# --- RECTIFICATION / PROJECTION ---
RL, RR, PL, PR, Q, _, _ = cv2.stereoRectify(
    mtxL, distL, mtxR, distR, size, R, T, alpha=0
)

# --- SAVE YAML (ROS format) ---
def dump_yaml(path, data):
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)

left_yaml = {
    "image_width": size[0],
    "image_height": size[1],
    "camera_name": "left",
    "camera_matrix": {"rows":3,"cols":3,"data": mtxL.flatten().tolist()},
    "distortion_model": "plumb_bob",
    "distortion_coefficients": {"rows":1,"cols":5,"data": distL.flatten().tolist()},
    "rectification_matrix": {"rows":3,"cols":3,"data": RL.flatten().tolist()},
    "projection_matrix": {"rows":3,"cols":4,"data": PL.flatten().tolist()},
}
right_yaml = {
    "image_width": size[0],
    "image_height": size[1],
    "camera_name": "right",
    "camera_matrix": {"rows":3,"cols":3,"data": mtxR.flatten().tolist()},
    "distortion_model": "plumb_bob",
    "distortion_coefficients": {"rows":1,"cols":5,"data": distR.flatten().tolist()},
    "rectification_matrix": {"rows":3,"cols":3,"data": RR.flatten().tolist()},
    "projection_matrix": {"rows":3,"cols":4,"data": PR.flatten().tolist()},
}
stereo_yaml = {"R": R.tolist(), "T": T.tolist(), "Q": Q.tolist(), "baseline_m": baseline}

dump_yaml("left.yaml", left_yaml)
dump_yaml("right.yaml", right_yaml)
dump_yaml("stereo.yaml", stereo_yaml)
print("Done: left.yaml  right.yaml  stereo.yaml")
