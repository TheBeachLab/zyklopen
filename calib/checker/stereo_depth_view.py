# stereo_depth_view.py
# Compute disparity map and 3D point cloud from stereo calibration.

import cv2, yaml, numpy as np, glob

L = sorted(glob.glob("uncommited/left_*.jpg"))[0]
R = sorted(glob.glob("uncommited/right_*.jpg"))[0]
st = yaml.safe_load(open("stereo.yaml"))
Q = np.array(st["Q"], np.float32)
imgL = cv2.imread(L, cv2.IMREAD_GRAYSCALE)
imgR = cv2.imread(R, cv2.IMREAD_GRAYSCALE)
# Basic SGBM
sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=128, blockSize=5)
disp = sgbm.compute(imgL, imgR).astype(np.float32) / 16.0
cv2.imwrite("disparity.png", cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX))
# 3D
pts3d = cv2.reprojectImageTo3D(disp, Q)  # XYZ in meters
mask = disp > 0
cloud = np.hstack([pts3d[mask], cv2.cvtColor(cv2.imread(L), cv2.COLOR_BGR2RGB)[mask]])
# Save PLY
with open("cloud.ply","w") as f:
    f.write("ply\nformat ascii 1.0\nelement vertex %d\n"%len(cloud))
    f.write("property float x\nproperty float y\nproperty float z\n")
    f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    for x,y,z,r,g,b in cloud:
        f.write(f"{x} {y} {z} {int(r)} {int(g)} {int(b)}\n")
print("Done: disparity.png and cloud.ply")
