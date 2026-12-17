"""Stand-in for the real detector's predict.py: copies the CSV named in $FAKE_DETECTIONS to the -o path."""
import argparse, os, shutil, sys
ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("data", nargs="+")
ap.add_argument("-t"); ap.add_argument("-d"); ap.add_argument("-b"); ap.add_argument("-o", required=True)
a = ap.parse_args()
src = os.environ.get("FAKE_DETECTIONS")
if not src or not os.path.exists(src):
    sys.exit("FAKE_DETECTIONS not set")
if os.environ.get("FAKE_DETECTOR_FAIL"):
    sys.exit(3)
shutil.copy(src, a.o)
