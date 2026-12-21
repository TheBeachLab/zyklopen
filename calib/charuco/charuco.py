# charuco.py
# Stereo calibration with the calib.io ChArUco board (A4, 11x8 squares, 24 mm, DICT_4X4).
# Reads uncommited/left_*.jpg + uncommited/right_*.jpg, writes left.yaml, right.yaml, stereo.yaml.
# Needs OpenCV >= 4.10 (cv2.aruco.CharucoDetector + CharucoBoard.setLegacyPattern).

import glob
import os
import sys

import cv2
import numpy as np
import yaml

# ------------ BOARD CONFIG (must match the printed board) ------------
BOARD_COLS = 11           # squares, horizontal
BOARD_ROWS = 8            # squares, vertical
SQUARE_LEN = 0.024        # m
MARKER_LEN = 0.018        # m
LEGACY_PATTERN = True     # calib.io board with an even row count uses the pre-4.7 layout
NOMINAL_BASELINE = 0.100  # m, rig design value. Only used for a warning.

MIN_CORNERS = 12          # per image, and in common per pair
MIN_PAIRS = 8
OUTLIER_FACTOR = 2.5      # pair flagged when its error exceeds this x the median

# ------------ OpenCV version check ------------
aruco = getattr(cv2, "aruco", None)
if (aruco is None or not hasattr(aruco, "CharucoDetector")
        or not hasattr(getattr(aruco, "CharucoBoard", None), "setLegacyPattern")):
    sys.exit(
        f"ERROR: OpenCV {cv2.__version__} is too old or has no aruco module.\n"
        "This script needs OpenCV >= 4.10. Update it with:\n"
        "    python3 -m venv --system-site-packages ~/cv && . ~/cv/bin/activate\n"
        "    pip install 'opencv-python>=4.10'\n"
        "then run this script again inside that venv."
    )
print(f"[INFO] OpenCV {cv2.__version__}")

dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
board = aruco.CharucoBoard((BOARD_COLS, BOARD_ROWS), SQUARE_LEN, MARKER_LEN, dictionary)
board.setLegacyPattern(LEGACY_PATTERN)
detector = aruco.CharucoDetector(board)
board_pts = board.getChessboardCorners()          # (N,3) in metres, indexed by ChArUco id

# ------------ Load image pairs (matched by timestamp) ------------
def by_stamp(side):
    out = {}
    for p in glob.glob(f"uncommited/{side}_*.jpg"):
        out[os.path.basename(p)[len(side) + 1:-4]] = p
    return out

lefts, rights = by_stamp("left"), by_stamp("right")
stamps = sorted(set(lefts) & set(rights))
print(f"[INFO] left={len(lefts)} right={len(rights)} matched pairs={len(stamps)}")
if not stamps:
    sys.exit("ERROR: no matching uncommited/left_<ts>.jpg / uncommited/right_<ts>.jpg pairs")

# ------------ Detection ------------
def detect(path):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None, None, None
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS:
        return gray.shape[::-1], None, None
    return gray.shape[::-1], corners.reshape(-1, 2).astype(np.float32), ids.flatten()

names, obj_pts, img_L, img_R = [], [], [], []
size = None
for ts in stamps:
    sizeL, cL, iL = detect(lefts[ts])
    sizeR, cR, iR = detect(rights[ts])
    if sizeL is None or sizeR is None:
        print(f"[SKIP] {ts}: could not read image"); continue
    if sizeL != sizeR or (size is not None and sizeL != size):
        print(f"[SKIP] {ts}: image size {sizeL}/{sizeR} differs"); continue
    if cL is None or cR is None:
        print(f"[SKIP] {ts}: board not found (left={'ok' if cL is not None else 'no'}, "
              f"right={'ok' if cR is not None else 'no'})"); continue
    common, idxL, idxR = np.intersect1d(iL, iR, return_indices=True)
    if len(common) < MIN_CORNERS:
        print(f"[SKIP] {ts}: only {len(common)} corners seen by both cameras"); continue
    size = sizeL
    names.append(ts)
    obj_pts.append(board_pts[common].astype(np.float32))
    img_L.append(cL[idxL]); img_R.append(cR[idxR])
    print(f"[OK]   {ts}: {len(common)} common corners")

if len(names) < MIN_PAIRS:
    sys.exit(f"ERROR: only {len(names)} usable pairs, need at least {MIN_PAIRS}.")

# ------------ Calibration ------------
def calibrate(obj, L, R):
    rL, mL, dL, _, _, _, _, eL = cv2.calibrateCameraExtended(obj, L, size, None, None)
    rR, mR, dR, _, _, _, _, eR = cv2.calibrateCameraExtended(obj, R, size, None, None)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    out = cv2.stereoCalibrateExtended(obj, L, R, mL, dL, mR, dR, size, None, None,
                                      flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)
    rS, Rm, T, eS = out[0], out[5], out[6], out[-1]
    per_pair = np.max(np.column_stack([eL.ravel(), eR.ravel(), eS.max(axis=1)]), axis=1)
    return dict(rL=rL, rR=rR, rS=rS, mL=mL, dL=dL, mR=mR, dR=dR, R=Rm, T=T, err=per_pair)

cal = calibrate(obj_pts, img_L, img_R)
limit = max(OUTLIER_FACTOR * float(np.median(cal["err"])), 1.0)
bad = [i for i, e in enumerate(cal["err"]) if e > limit]
if bad and len(names) - len(bad) >= MIN_PAIRS:
    for i in bad:
        print(f"[DROP] {names[i]}: reprojection error {cal['err'][i]:.2f} px (limit {limit:.2f})")
    keep = [i for i in range(len(names)) if i not in bad]
    names = [names[i] for i in keep]
    obj_pts = [obj_pts[i] for i in keep]
    img_L = [img_L[i] for i in keep]; img_R = [img_R[i] for i in keep]
    cal = calibrate(obj_pts, img_L, img_R)

print("\n[INFO] Reprojection error per pair (px, worst of left / right / stereo):")
for n, e in zip(names, cal["err"]):
    print(f"         {n}: {e:.2f}")
print(f"[INFO] Pairs used: {len(names)}")
print(f"[INFO] RMS left={cal['rL']:.3f}  right={cal['rR']:.3f}  stereo={cal['rS']:.3f} px")

R, T = cal["R"], cal["T"]
baseline = float(np.linalg.norm(T))
angle = float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))
print(f"[INFO] T (m) = {T.flatten()}")
print(f"[INFO] Baseline = {baseline * 1000:.1f} mm   relative rotation = {angle:.2f} deg")

warnings = []
if cal["rS"] > 1.0:
    warnings.append(f"stereo RMS {cal['rS']:.2f} px is high (expect < 0.5)")
if abs(baseline - NOMINAL_BASELINE) > 0.05 * NOMINAL_BASELINE:
    warnings.append(f"baseline {baseline * 1000:.1f} mm is more than 5 % off the nominal "
                    f"{NOMINAL_BASELINE * 1000:.0f} mm")
for w in warnings:
    print(f"[WARN] {w}")
if warnings:
    print("[WARN] Result is suspect: check fixed focus, board flatness and pose variety.")

# ------------ Rectification ------------
RL, RR, PL, PR, Q, _, _ = cv2.stereoRectify(cal["mL"], cal["dL"], cal["mR"], cal["dR"],
                                            size, R, T, alpha=0)

# ------------ Save ROS-compatible YAML ------------
def cam_yaml(name, K, D, Rr, P):
    return {
        "image_width": size[0], "image_height": size[1], "camera_name": name,
        "camera_matrix": {"rows": 3, "cols": 3, "data": K.flatten().tolist()},
        "distortion_model": "plumb_bob",
        "distortion_coefficients": {"rows": 1, "cols": 5, "data": D.flatten()[:5].tolist()},
        "rectification_matrix": {"rows": 3, "cols": 3, "data": Rr.flatten().tolist()},
        "projection_matrix": {"rows": 3, "cols": 4, "data": P.flatten().tolist()},
    }

def dump_yaml(fname, data):
    with open(fname, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)

dump_yaml("left.yaml", cam_yaml("left", cal["mL"], cal["dL"], RL, PL))
dump_yaml("right.yaml", cam_yaml("right", cal["mR"], cal["dR"], RR, PR))
dump_yaml("stereo.yaml", {
    "R": R.tolist(), "T": T.tolist(), "Q": Q.tolist(),
    "baseline_m": baseline, "stereo_rms_px": float(cal["rS"]), "pairs_used": len(names),
})
print("Done: left.yaml  right.yaml  stereo.yaml")
