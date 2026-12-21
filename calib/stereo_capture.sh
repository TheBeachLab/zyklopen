#!/bin/bash

# --- stereo_capture.sh ---
# Preview for 15 s, then take two near-simultaneous photos.
#
# Focus is FIXED and identical on both cameras: autofocus moves the lens on every
# shot, which changes the focal length and invalidates the calibration.
# LENS_POSITION is in dioptres (1 / focus distance in metres; 0 = infinity).
# Use the same value when capturing calibration images and when running stereo.

LENS_POSITION="${LENS_POSITION:-1.0}"

echo "Showing preview for 15 seconds (lens position ${LENS_POSITION} dioptres)..."
rpicam-vid --camera 0 --width 640 --height 480 --preview 0,0,640,480 --timeout 15000 \
    --autofocus-mode manual --lens-position "${LENS_POSITION}" &
PID0=$!
rpicam-vid --camera 1 --width 640 --height 480 --preview 640,0,640,480 --timeout 15000 \
    --autofocus-mode manual --lens-position "${LENS_POSITION}" &
PID1=$!

wait $PID0
wait $PID1

echo "Capturing images..."
ts=$(date +%s)
rpicam-still --camera 0 --autofocus-mode manual --lens-position "${LENS_POSITION}" -t 1000 -o left_${ts}.jpg &
rpicam-still --camera 1 --autofocus-mode manual --lens-position "${LENS_POSITION}" -t 1000 -o right_${ts}.jpg &
wait

echo "Done: left_${ts}.jpg  right_${ts}.jpg"
