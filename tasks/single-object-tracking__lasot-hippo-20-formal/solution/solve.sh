#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-hippo-20-formal.tar.gz" 704650b434f7f4c301b7169632bab17d880aed06dcec0b3f5af6297dce2b2817 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
