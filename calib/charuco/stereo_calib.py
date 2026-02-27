# stereo_calib.py
# Quick stereo calibration using pre-computed intrinsics from YAML files.

import cv2, cv2.aruco as aruco, numpy as np, glob, yaml

aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
board = aruco.CharucoBoard_create(11, 8, 0.025, 0.015, aruco_dict)

def load_yaml(f):
    with open(f) as x: return yaml.safe_load(x)

L = load_yaml("left.yaml")
R = load_yaml("right.yaml")

mtxL = np.array(L["camera_matrix"]["data"]).reshape(3,3)
distL = np.array(L["distortion_coefficients"]["data"])
mtxR = np.array(R["camera_matrix"]["data"]).reshape(3,3)
distR = np.array(R["distortion_coefficients"]["data"])

left = sorted(glob.glob("uncommited/left_*.jpg"))
right = sorted(glob.glob("uncommited/right_*.jpg"))

objpoints, imgL, imgR = [], [], []

for l,r in zip(left,right):
    gL = cv2.cvtColor(cv2.imread(l), cv2.COLOR_BGR2GRAY)
    gR = cv2.cvtColor(cv2.imread(r), cv2.COLOR_BGR2GRAY)
    cL,iL,_=aruco.detectMarkers(gL,aruco_dict)
    cR,iR,_=aruco.detectMarkers(gR,aruco_dict)
    if iL is None or iR is None: continue
    okL,chL,idL=aruco.interpolateCornersCharuco(cL,iL,gL,board)
    okR,chR,idR=aruco.interpolateCornersCharuco(cR,iR,gR,board)
    if chL is None or chR is None: continue
    common=np.intersect1d(idL.flatten(),idR.flatten())
    if len(common)<8: continue
    ptsL=[];ptsR=[];pts3d=[]
    for cid in common:
        ptsL.append(chL[np.where(idL==cid)[0][0]][0])
        ptsR.append(chR[np.where(idR==cid)[0][0]][0])
        pts3d.append(board.chessboardCorners[cid])
    objpoints.append(np.array(pts3d,np.float32))
    imgL.append(np.array(ptsL,np.float32))
    imgR.append(np.array(ptsR,np.float32))

print("Valid pairs:",len(objpoints))
ret,_,_,_,_,R,T,_,_=cv2.stereoCalibrate(
    objpoints,imgL,imgR,mtxL,distL,mtxR,distR,gL.shape[::-1],
    flags=cv2.CALIB_FIX_INTRINSIC)
print("Stereo RMS:",ret)
print("T:",T.flatten())
