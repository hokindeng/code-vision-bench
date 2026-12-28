#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-chameleon-6-formal.tar.gz" bd1ba25cc742ccc3fcc94d9a5c2978b491fa858a43b9c5afc84b6da6ed991fd9 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
