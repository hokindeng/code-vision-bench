#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/multi-object-tracking/dancetrack0043-formal.tar.gz" 80b13837c9fde95bbc45368bcef80dd2dc2156798b5977458867d4a6df2392b5 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
