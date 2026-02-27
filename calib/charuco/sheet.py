# sheet.py
# Checkerboard calibration using a plain checker pattern (10x7 inner corners).
# Outputs left.yaml, right.yaml, stereo.yaml.

import cv2, glob, numpy as np, yaml, sys

PATTERN = (10, 7)      # inner corners (cols-1, rows-1) for an 11x8 board
SQUARE  = 0.024        # meters (24 mm)

left  = sorted(glob.glob("uncommited/left_*.jpg"))
right = sorted(glob.glob("uncommited/right_*.jpg"))
if not left or not right: sys.exit("No images uncommited/left_*.jpg / uncommited/right_*.jpg found")

objp = np.zeros((PATTERN[0]*PATTERN[1],3), np.float32)
objp[:,:2] = np.mgrid[0:PATTERN[0],0:PATTERN[1]].T.reshape(-1,2) * SQUARE

objpoints, imgL, imgR = [], [], []
size = None
crit = (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

for l,r in zip(left,right):
    L = cv2.imread(l); R = cv2.imread(r)
    gL = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY)
    gR = cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)
    if size is None: size = gL.shape[::-1]
    okL,cL = cv2.findChessboardCorners(gL, PATTERN)
    okR,cR = cv2.findChessboardCorners(gR, PATTERN)
    if okL and okR:
        cv2.cornerSubPix(gL, cL, (11,11), (-1,-1), crit)
        cv2.cornerSubPix(gR, cR, (11,11), (-1,-1), crit)
        objpoints.append(objp); imgL.append(cL); imgR.append(cR)

if len(objpoints) < 5: sys.exit("Too few valid detections.")

retL, mtxL, distL, _, _ = cv2.calibrateCamera(objpoints, imgL, size, None, None)
retR, mtxR, distR, _, _ = cv2.calibrateCamera(objpoints, imgR, size, None, None)

flags = cv2.CALIB_FIX_INTRINSIC
stret, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgL, imgR, mtxL, distL, mtxR, distR, size,
    criteria=crit, flags=flags
)

RL, RR, PL, PR, Q, _, _ = cv2.stereoRectify(mtxL, distL, mtxR, distR, size, R, T, alpha=0)

def dump_yaml(p, d):
    with open(p,"w") as f: yaml.safe_dump(d, f, sort_keys=False)

dump_yaml("left.yaml", {
    "image_width": size[0], "image_height": size[1], "camera_name": "left",
    "camera_matrix": {"rows":3,"cols":3,"data": mtxL.flatten().tolist()},
    "distortion_model":"plumb_bob",
    "distortion_coefficients":{"rows":1,"cols":5,"data": distL.flatten().tolist()},
    "rectification_matrix":{"rows":3,"cols":3,"data": RL.flatten().tolist()},
    "projection_matrix":{"rows":3,"cols":4,"data": PL.flatten().tolist()},
})
dump_yaml("right.yaml", {
    "image_width": size[0], "image_height": size[1], "camera_name": "right",
    "camera_matrix": {"rows":3,"cols":3,"data": mtxR.flatten().tolist()},
    "distortion_model":"plumb_bob",
    "distortion_coefficients":{"rows":1,"cols":5,"data": distR.flatten().tolist()},
    "rectification_matrix":{"rows":3,"cols":3,"data": RR.flatten().tolist()},
    "projection_matrix":{"rows":3,"cols":4,"data": PR.flatten().tolist()},
})
dump_yaml("stereo.yaml", {"R":R.tolist(),"T":T.tolist(),"Q":Q.tolist()})

print("baseline (||T||) =", float(np.linalg.norm(T)), "m")
print("Q[3,2] ~ -1/baseline =", Q[3,2])
