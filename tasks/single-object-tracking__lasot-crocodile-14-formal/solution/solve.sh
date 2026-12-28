#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-crocodile-14-formal.tar.gz" 3390227f1e96dc8c87519a556ed760c31e7e429ed65ef1d0ff865fb8ff0c1fbf /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
