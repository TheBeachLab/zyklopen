# test_charuco.py
# Quick test: detect ChArUco corners in right camera images.

import cv2, cv2.aruco as aruco, glob, numpy as np

aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
board = aruco.CharucoBoard_create(11, 8, 0.025, 0.015, aruco_dict)
images = sorted(glob.glob("uncommited/right_*.jpg"))

corners_all, ids_all = [], []
for path in images:
    img = cv2.imread(path)
    if img is None:
        print("No image:", path)
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = aruco.detectMarkers(gray, aruco_dict)
    if ids is None:
        print("No markers:", path)
        continue
    ok, char_corners, char_ids = aruco.interpolateCornersCharuco(corners, ids, gray, board)
    print(path, "->", ok, len(char_corners) if char_corners is not None else 0)
    if ok and char_corners is not None and len(char_corners) > 8:
        corners_all.append(char_corners)
        ids_all.append(char_ids)

print(">>> Total frames:", len(corners_all))
if len(corners_all) == 0:
    print("Not enough data, aborted")
else:
    ret, mtx, dist, *_ = aruco.calibrateCameraCharuco(
        corners_all, ids_all, board, gray.shape[::-1], None, None
    )
    print("OK. RMS:", ret)
