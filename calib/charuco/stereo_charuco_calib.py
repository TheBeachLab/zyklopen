# stereo_charuco_calib.py
# Stereo calibration with ChArUco board (newer OpenCV API).

import cv2
import cv2.aruco as aruco
import glob
import numpy as np
import yaml
import os
import sys

# ---- BOARD CONFIG ----
# 8 rows x 11 columns of squares
board_rows = 8
board_cols = 11

square_size = 0.025        # meters per square (25 mm)
marker_size = square_size*0.6  # ArUco marker side inside the square, approximate

aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

board = aruco.CharucoBoard(
    size=(board_cols, board_rows),
    squareLength=square_size,
    markerLength=marker_size,
    dictionary=aruco_dict,
)

left_images  = sorted(glob.glob("uncommited/left_*.jpg"))
right_images = sorted(glob.glob("uncommited/right_*.jpg"))

print(f"Pairs found: {len(left_images)}")
if len(left_images) == 0 or len(right_images) == 0:
    print("No images uncommited/left_*.jpg / uncommited/right_*.jpg found")
    sys.exit(1)

all_charuco_corners_left = []
all_charuco_ids_left = []
all_charuco_corners_right = []
all_charuco_ids_right = []

image_size = None

for lpath, rpath in zip(left_images, right_images):
    imgL = cv2.imread(lpath)
    imgR = cv2.imread(rpath)
    if imgL is None or imgR is None:
        print("Could not read:", lpath, rpath)
        continue

    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

    image_size = grayL.shape[::-1]

    # detect markers
    cornersL, idsL, _ = aruco.detectMarkers(grayL, aruco_dict)
    cornersR, idsR, _ = aruco.detectMarkers(grayR, aruco_dict)

    if idsL is None or idsR is None:
        print("FAIL (no aruco):", os.path.basename(lpath))
        continue

    # refine
    aruco.refineDetectedMarkers(grayL, board, cornersL, idsL, rejectedCorners=None)
    aruco.refineDetectedMarkers(grayR, board, cornersR, idsR, rejectedCorners=None)

    # interpolate charuco corners
    retL, charuco_cornersL, charuco_idsL = aruco.interpolateCornersCharuco(
        cornersL, idsL, grayL, board
    )
    retR, charuco_cornersR, charuco_idsR = aruco.interpolateCornersCharuco(
        cornersR, idsR, grayR, board
    )

    if (retL is None or retR is None or
        charuco_cornersL is None or charuco_cornersR is None or
        charuco_idsL is None or charuco_idsR is None):
        print("FAIL (no charuco):", os.path.basename(lpath))
        continue

    # need enough points
    if len(charuco_cornersL) < 8 or len(charuco_cornersR) < 8:
        print("FAIL (too few points):", os.path.basename(lpath))
        continue

    print("OK:", os.path.basename(lpath),
          "ptsL=",len(charuco_cornersL),
          "ptsR=",len(charuco_cornersR))

    all_charuco_corners_left.append(charuco_cornersL)
    all_charuco_ids_left.append(charuco_idsL)
    all_charuco_corners_right.append(charuco_cornersR)
    all_charuco_ids_right.append(charuco_idsR)

if len(all_charuco_corners_left) < 5:
    print("Not enough valid captures after filtering. Aborting.")
    sys.exit(1)

print("Calibrating left/right intrinsics...")

# per-camera intrinsics
retL, mtxL, distL, rvecsL, tvecsL = aruco.calibrateCameraCharuco(
    charucoCorners=all_charuco_corners_left,
    charucoIds=all_charuco_ids_left,
    board=board,
    imageSize=image_size,
    cameraMatrix=None,
    distCoeffs=None
)

retR, mtxR, distR, rvecsR, tvecsR = aruco.calibrateCameraCharuco(
    charucoCorners=all_charuco_corners_right,
    charucoIds=all_charuco_ids_right,
    board=board,
    imageSize=image_size,
    cameraMatrix=None,
    distCoeffs=None
)

print("Intrinsic L reprojection error:", retL)
print("Intrinsic R reprojection error:", retR)
print("mtxL:\n", mtxL)
print("mtxR:\n", mtxR)

print("Matching common points for stereo...")

objpoints = []
imgpoints_left = []
imgpoints_right = []

for cornersL, idsL, cornersR, idsR in zip(
        all_charuco_corners_left,
        all_charuco_ids_left,
        all_charuco_corners_right,
        all_charuco_ids_right):

    idsL_flat = idsL.flatten()
    idsR_flat = idsR.flatten()
    common_ids = np.intersect1d(idsL_flat, idsR_flat)

    if len(common_ids) < 8:
        continue

    ptsL = []
    ptsR = []
    pts3d = []

    for cid in common_ids:
        idxL = np.where(idsL_flat == cid)[0][0]
        idxR = np.where(idsR_flat == cid)[0][0]

        ptsL.append(cornersL[idxL][0])
        ptsR.append(cornersR[idxR][0])
        pts3d.append(board.chessboardCorners[cid])

    ptsL = np.array(ptsL, dtype=np.float32)
    ptsR = np.array(ptsR, dtype=np.float32)
    pts3d = np.array(pts3d, dtype=np.float32)

    if len(ptsL) >= 8 and len(ptsR) >= 8:
        objpoints.append(pts3d)
        imgpoints_left.append(ptsL)
        imgpoints_right.append(ptsR)

if len(objpoints) < 5:
    print("Not enough stereo correspondences. Aborting.")
    sys.exit(1)

print("Calibrating stereo...")

criteria_stereo = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    100, 1e-5
)

retval, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
    objpoints,
    imgpoints_left,
    imgpoints_right,
    mtxL, distL,
    mtxR, distR,
    image_size,
    criteria=criteria_stereo,
    flags=cv2.CALIB_FIX_INTRINSIC
)

print("Stereo RMS:", retval)
print("T (m):", T.flatten())
print("R:\n", R)

RL, RR, PL, PR, Q, _, _ = cv2.stereoRectify(
    mtxL, distL,
    mtxR, distR,
    image_size,
    R, T,
    alpha=0
)

def dump_yaml(fname, data):
    with open(fname, "w") as f:
        yaml.dump(data, f)

dump_yaml("left.yaml", {
    "image_width": image_size[0],
    "image_height": image_size[1],
    "camera_name": "left",
    "camera_matrix": {"rows":3,"cols":3,"data":mtxL.flatten().tolist()},
    "distortion_model": "plumb_bob",
    "distortion_coefficients":{"rows":1,"cols":5,"data":distL.flatten().tolist()},
    "rectification_matrix":{"rows":3,"cols":3,"data":RL.flatten().tolist()},
    "projection_matrix":{"rows":3,"cols":4,"data":PL.flatten().tolist()}
})

dump_yaml("right.yaml", {
    "image_width": image_size[0],
    "image_height": image_size[1],
    "camera_name": "right",
    "camera_matrix": {"rows":3,"cols":3,"data":mtxR.flatten().tolist()},
    "distortion_model": "plumb_bob",
    "distortion_coefficients":{"rows":1,"cols":5,"data":distR.flatten().tolist()},
    "rectification_matrix":{"rows":3,"cols":3,"data":RR.flatten().tolist()},
    "projection_matrix":{"rows":3,"cols":4,"data":PR.flatten().tolist()}
})

dump_yaml("stereo.yaml", {
    "R": R.tolist(),
    "T": T.tolist(),
    "Q": Q.tolist()
})

print("Done: left.yaml  right.yaml  stereo.yaml")
