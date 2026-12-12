#!/bin/bash
# Copyright 2026 SiMa Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# make-face-stream.sh <apps root> <out.mp4>: build the 20 s face stream of the demo and the e2e
# test from the COCO images in assets/datasets/faces. Needs FFmpeg with libx264.
# 1280x720, 30 fps, H.264 high, no B-frames, and a keyframe every second.
#   0-4 s  PersonA (000000389812) moves and scales     4-8 s   PersonB (000000172877)
#   8-12 s both together                               12-16 s both + two unknown people (000000203389 crop)
#   16-20 s the unknown people of 000000203389, zooming in
set -euo pipefail
REPO=${1:?apps root}
OUT=${2:?out.mp4}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
C="$REPO/assets/datasets/faces"
crop() {
  local box
  box=$(ffmpeg -loop 1 -i "$1" -vf cropdetect=limit=24:round=2 -frames:v 3 -f null - 2>&1 \
    | grep -oE 'crop=[0-9:]+' | tail -1)
  ffmpeg -loglevel error -i "$1" -vf "$box" -y "$2"
}
# Each person photo is cut to a portrait around its person, so the two stand side by side.
ffmpeg -loglevel error -i "$C/000000389812.jpg" -vf "crop=320:480:160:0" -y "$T/a.png"
ffmpeg -loglevel error -i "$C/000000172877.jpg" -vf "crop=320:480:185:0" -y "$T/b.png"
crop "$C/000000203389.jpg" "$T/u.png"
ffmpeg -loglevel error -i "$T/u.png" -vf "crop=420:358:180:100" -y "$T/u2.png"
ENC=(-c:v libx264 -preset slow -crf 20 -pix_fmt yuv420p -profile:v high -bf 0 -g 30 -keyint_min 30
  -sc_threshold 0 -r 30)
BG="color=c=0x303030:s=1280x720:r=30:d=4"
ffmpeg -loglevel error -f lavfi -i "$BG" -loop 1 -i "$T/a.png" -filter_complex \
  "[1]scale=-2:'560+100*sin(2*PI*t/4)':eval=frame[p];[0][p]overlay=x='60+700*t/4':y='(H-h)/2':shortest=1" \
  -t 4 "${ENC[@]}" -y "$T/1.mp4"
ffmpeg -loglevel error -f lavfi -i "$BG" -loop 1 -i "$T/b.png" -filter_complex \
  "[1]scale=-2:'600-120*sin(2*PI*t/4)':eval=frame[p];[0][p]overlay=x='760-700*t/4':y='(H-h)/2':shortest=1" \
  -t 4 "${ENC[@]}" -y "$T/2.mp4"
ffmpeg -loglevel error -f lavfi -i "$BG" -loop 1 -i "$T/a.png" -loop 1 -i "$T/b.png" -filter_complex \
  "[1]scale=-2:'520+60*sin(2*PI*t/4)':eval=frame[a];[2]scale=-2:'560-60*sin(2*PI*t/4)':eval=frame[b];[0][a]overlay=x='140+40*sin(2*PI*t/4)':y='(H-h)/2':shortest=1[ab];[ab][b]overlay=x='740-40*sin(2*PI*t/4)':y='(H-h)/2':shortest=1" \
  -t 4 "${ENC[@]}" -y "$T/3.mp4"
ffmpeg -loglevel error -f lavfi -i "$BG" -loop 1 -i "$T/a.png" -loop 1 -i "$T/b.png" -loop 1 -i "$T/u2.png" -filter_complex \
  "[1]scale=-2:'480+40*sin(2*PI*t/4)':eval=frame[a];[2]scale=-2:'500-40*sin(2*PI*t/4)':eval=frame[b];[3]scale=-2:'420+30*sin(2*PI*t/4)':eval=frame[u];[0][a]overlay=x='20+20*sin(2*PI*t/4)':y='(H-h)/2':shortest=1[x1];[x1][b]overlay=x='400-20*sin(2*PI*t/4)':y='(H-h)/2':shortest=1[x2];[x2][u]overlay=x='760+15*sin(2*PI*t/4)':y='(H-h)/2':shortest=1" \
  -t 4 "${ENC[@]}" -y "$T/4.mp4"
ffmpeg -loglevel error -loop 1 -i "$T/u.png" -vf \
  "scale=2560:1440:force_original_aspect_ratio=increase,crop=2560:1440,zoompan=z='1+0.25*on/120':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=120:s=1280x720:fps=30" \
  -t 4 "${ENC[@]}" -y "$T/5.mp4"
printf "file '%s'\n" "$T/1.mp4" "$T/2.mp4" "$T/3.mp4" "$T/4.mp4" "$T/5.mp4" > "$T/list.txt"
ffmpeg -loglevel error -f concat -safe 0 -i "$T/list.txt" -c copy -y "$OUT"
