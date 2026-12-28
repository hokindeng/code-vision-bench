#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/multi-object-tracking/dancetrack0073-formal.tar.gz" 6480711afb4914d563d7213ab14ac55adb86ed350e4cc8594c995b4ee28d0601 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
