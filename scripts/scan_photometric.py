
import argparse
import sys
from pathlib import Path

import numpy as np
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut


def load_cxr_uint8(path, use_voi_lut=False):
   
    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array.astype(np.float32)

    if use_voi_lut:
        arr = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)

    if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        arr = arr.max() - arr

    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = (arr - lo) / (hi - lo) * 255.0
    return arr.round().astype(np.uint8)


def scan(folder, out_csv):
    import pandas as pd
    from tqdm import tqdm

    files = sorted(Path(folder).rglob("*.dicom")) + sorted(Path(folder).rglob("*.dcm"))
    if not files:
        sys.exit(f"No .dicom/.dcm files found under {folder}")

    rows = []
    for f in tqdm(files, desc="reading headers"):
        ds = pydicom.dcmread(str(f), stop_before_pixels=True)
        rows.append({
            "image_id": f.stem,
            "photometric": getattr(ds, "PhotometricInterpretation", "NA"),
            "manufacturer": getattr(ds, "Manufacturer", "NA"),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    print("\nPhotometricInterpretation counts:")
    print(df["photometric"].value_counts().to_string())
    print("\nMONOCHROME1 by manufacturer:")
    print(df[df.photometric == "MONOCHROME1"]["manufacturer"].value_counts().to_string())
    print(f"\nSaved per-image table to {out_csv}")
    print("Tip: merge it with your test-set scores to see whether MONOCHROME1 images "
          "cluster at very low or very high anomaly scores in the CURRENT results.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="count photometric interpretations")
    s.add_argument("folder")
    s.add_argument("--out", default="photometric.csv")
    a = ap.parse_args()
    if a.cmd == "scan":
        scan(a.folder, a.out)
