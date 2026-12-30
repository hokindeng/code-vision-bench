#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/multi-object-tracking/dancetrack0026-formal.tar.gz" 8fb39546d56c3d721fc5d362a9d12dd9867b53f15b52d2fc1ec9caf6de6bce3b /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
