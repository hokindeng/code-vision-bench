#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-sepia-6-formal.tar.gz" f4da8e0d8239869230e2658e9aa0d798980411d6325d336a8c334101dfcd9546 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
