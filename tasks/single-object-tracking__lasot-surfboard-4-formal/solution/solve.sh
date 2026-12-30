#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-surfboard-4-formal.tar.gz" 9c49809150ed3aeb89943a75fbf6f6e40947eb6f45db03a5c8b1f776d236c029 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
