# charuco.py
# Stereo calibration with ChArUco (no baseline rescaling). Outputs left.yaml, right.yaml, stereo.yaml.

import cv2
import cv2.aruco as aruco
import glob
import numpy as np
import yaml
import sys

# ------------ BOARD CONFIG ------------
BOARD_COLS = 11          # square columns (horizontal)
BOARD_ROWS = 8           # square rows (vertical)
SQUARE_LEN = 0.024       # meters (24 mm square side)
MARKER_LEN = 0.018       # meters (18 mm marker side inside square)
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_1000)
board = aruco.CharucoBoard_create(BOARD_COLS, BOARD_ROWS, SQUARE_LEN, MARKER_LEN, aruco_dict)
board.setLegacyPattern(True)
# ------------ Load images ------------
left_imgs  = sorted(glob.glob("uncommited/left_*.jpg"))
right_imgs = sorted(glob.glob("uncommited/right_*.jpg"))
print(f"[INFO] left imgs={len(left_imgs)}  right imgs={len(right_imgs)}")
if not left_imgs or not right_imgs:
    sys.exit("ERROR: Missing images uncommited/left_*.jpg / uncommited/right_*.jpg")

# ------------ ChArUco detection ------------
def detect_charuco(path):
    img = cv2.imread(path)
    if img is None: return None, None, None, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = aruco.detectMarkers(gray, aruco_dict)
    if ids is None: return img, gray, None, None
    aruco.refineDetectedMarkers(gray, board, corners, ids, None)
    ok, ch_corners, ch_ids = aruco.interpolateCornersCharuco(corners, ids, gray, board)
    if ch_corners is None or ch_ids is None or len(ch_corners) < 8:
        return img, gray, None, None
    cv2.cornerSubPix(gray, ch_corners, (11,11), (-1,-1),
                     (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
    return img, gray, ch_corners, ch_ids

# ------------ Collect valid pairs ------------
charuco_L, ids_L, charuco_R, ids_R = [], [], [], []
img_size = None

for lpath, rpath in zip(left_imgs, right_imgs):
    imgL, grayL, cL, idL = detect_charuco(lpath)
    imgR, grayR, cR, idR = detect_charuco(rpath)
    if imgL is None or imgR is None:
        print(f"[SKIP] Could not read {lpath} / {rpath}");
        continue
    if cL is None or cR is None:
        print(f"[SKIP] Not enough corners in {lpath} / {rpath}")
        continue
    if img_size is None: img_size = grayL.shape[::-1]  # (w,h)
    charuco_L.append(cL); ids_L.append(idL)
    charuco_R.append(cR); ids_R.append(idR)
    print(f"[OK] {lpath}: ptsL={len(cL)} ptsR={len(cR)}")

if len(charuco_L) < 5:
    sys.exit("ERROR: Too few valid captures (<5).")

print(f"[INFO] Using {len(charuco_L)} pairs")

# ------------ Per-camera intrinsic calibration ------------
retL, mtxL, distL, _, _ = aruco.calibrateCameraCharuco(
    charucoCorners=charuco_L, charucoIds=ids_L, board=board, imageSize=img_size,
    cameraMatrix=None, distCoeffs=None
)
retR, mtxR, distR, _, _ = aruco.calibrateCameraCharuco(
    charucoCorners=charuco_R, charucoIds=ids_R, board=board, imageSize=img_size,
    cameraMatrix=None, distCoeffs=None
)
print(f"[INFO] Intrinsic L RMS={retL:.3f}  R RMS={retR:.3f}")

# ------------ Prepare stereo correspondences ------------
objpoints, imgpoints_L, imgpoints_R = [], [], []
for cL, idL, cR, idR in zip(charuco_L, ids_L, charuco_R, ids_R):
    idsL = idL.flatten(); idsR = idR.flatten()
    common = np.intersect1d(idsL, idsR)
    if len(common) < 8: continue
    ptsL, ptsR, pts3d = [], [], []
    for cid in common:
        iL = np.where(idsL == cid)[0][0]; iR = np.where(idsR == cid)[0][0]
        ptsL.append(cL[iL][0]); ptsR.append(cR[iR][0])
        pts3d.append(board.chessboardCorners[cid])  # in meters
    imgpoints_L.append(np.array(ptsL, np.float32))
    imgpoints_R.append(np.array(ptsR, np.float32))
    objpoints.append(np.array(pts3d, np.float32))

if len(objpoints) < 5:
    sys.exit("ERROR: Insufficient stereo correspondences (<5).")

# ------------ Stereo calibration (R, T, E, F) ------------
criteria = (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
retval, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
    objectPoints=objpoints,
    imagePoints1=imgpoints_L, imagePoints2=imgpoints_R,
    cameraMatrix1=mtxL, distCoeffs1=distL,
    cameraMatrix2=mtxR, distCoeffs2=distR,
    imageSize=img_size, criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC
)
print(f"[INFO] Stereo RMS={retval:.3f}")
print("[INFO] T (m):", T.flatten())
baseline_est = float(np.linalg.norm(T))
print(f"[INFO] Estimated baseline = {baseline_est:.4f} m")

# ------------ Rectification and projection ------------
RL, RR, PL, PR, Q, _, _ = cv2.stereoRectify(
    cameraMatrix1=mtxL, distCoeffs1=distL,
    cameraMatrix2=mtxR, distCoeffs2=distR,
    imageSize=img_size, R=R, T=T, alpha=0
)

# ------------ Save ROS2-compatible YAML ------------
def dump_yaml(fname, data):
    with open(fname, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)

left_yaml = {
    "image_width": img_size[0],
    "image_height": img_size[1],
    "camera_name": "left",
    "camera_matrix": {"rows":3,"cols":3,"data": mtxL.flatten().tolist()},
    "distortion_model": "plumb_bob",
    "distortion_coefficients": {"rows":1,"cols":5,"data": distL.flatten().tolist()},
    "rectification_matrix": {"rows":3,"cols":3,"data": RL.flatten().tolist()},
    "projection_matrix": {"rows":3,"cols":4,"data": PL.flatten().tolist()}
}
right_yaml = {
    "image_width": img_size[0],
    "image_height": img_size[1],
    "camera_name": "right",
    "camera_matrix": {"rows":3,"cols":3,"data": mtxR.flatten().tolist()},
    "distortion_model": "plumb_bob",
    "distortion_coefficients": {"rows":1,"cols":5,"data": distR.flatten().tolist()},
    "rectification_matrix": {"rows":3,"cols":3,"data": RR.flatten().tolist()},
    "projection_matrix": {"rows":3,"cols":4,"data": PR.flatten().tolist()}
}
stereo_yaml = {
    "R": R.tolist(),
    "T": T.tolist(),            # in METERS (from board only)
    "Q": Q.tolist(),
    "baseline_est_m": baseline_est
}

dump_yaml("left.yaml", left_yaml)
dump_yaml("right.yaml", right_yaml)
dump_yaml("stereo.yaml", stereo_yaml)

print("Done: left.yaml  right.yaml  stereo.yaml")
