#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-hat-2-formal.tar.gz" d42bf4429d0eb7b7343d5916dad40845430e94b6b761547342f2bcfb3a71a754 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
