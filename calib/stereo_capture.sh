#!/bin/bash

# --- stereo_capture.sh ---
# Preview for 15 s, then take two near-simultaneous photos

echo "Showing preview for 15 seconds..."
rpicam-vid --camera 0 --width 640 --height 480 --preview 0,0,640,480 --timeout 15000 &
PID0=$!
rpicam-vid --camera 1 --width 640 --height 480 --preview 640,0,640,480 --timeout 15000 &
PID1=$!

wait $PID0
wait $PID1

echo "Capturing images..."
ts=$(date +%s)
rpicam-still --camera 0 --autofocus-on-capture 1 -t 1000 -o left_${ts}.jpg &
rpicam-still --camera 1 --autofocus-on-capture 1 -t 1000 -o right_${ts}.jpg &
wait

echo "Done: left_${ts}.jpg  right_${ts}.jpg"
