"""Download the public raw datasets and verify their SHA-256 fingerprints.

Run:  python -m src.data.fetch

Only dataset files are downloaded (CSV / ZIP). No URL found *inside* a message is ever visited.
URLs are pinned to a git commit so the bytes cannot change silently; a hash mismatch aborts.

Why a mirror for Mendeley?  The official Mendeley Data download (DOI 10.17632/f45bkkt8pr.1) sits behind a
Cloudflare browser challenge that scripts cannot pass. The SMISH_DT research collection redistributes the same
file verbatim (5,971 rows, label counts identical to the official description). To check it yourself,
download Dataset_5971.zip from https://data.mendeley.com/datasets/f45bkkt8pr/1 in a browser and compare.
"""
import hashlib
import sys
import urllib.request
import zipfile

from src.paths import EXTERNAL, RAW

SMISH_DT = "https://raw.githubusercontent.com/MarazMia/SMISH_DT/cf4756fc15d1059223ca45869778c6075b620b04/Dataset"
EXAIS = ("https://raw.githubusercontent.com/AbayomiAlli/SMS-Spam-Dataset/"
         "228408132fe5ab4edd884e8111c693bc1eabe385/ExAIS_SMS%20Spam%20Dataset.zip")

SOURCES = {
    "mendeley": {
        "url": f"{SMISH_DT}/Mendeley_Dataset_5971.csv",
        "dest": RAW / "mendeley_smishing" / "Mendeley_Dataset_5971.csv",
        "sha256": "649844f1c62a6b27e145eaf17a65f7010c56c390e11a794ea8329993a05ba71e",
    },
    "smishtank": {
        "url": f"{SMISH_DT}/smishtank.csv",
        "dest": EXTERNAL / "raw" / "smishtank.csv",
        "sha256": "55dd9a19d48b51a86acd35b97cfa50f77453488434498521ce1f6ba5d52bef15",
    },
    "exais": {
        "url": EXAIS,
        "dest": EXTERNAL / "raw" / "ExAIS_SMS_Spam_Dataset.zip",
        "sha256": "5911f5bb8ec6a6bf29068de1a44f27cad660d2334a446f2e3cf11220d8bdf222",
    },
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, force: bool = False):
    src = SOURCES[name]
    dest = src["dest"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if force or not dest.exists():
        req = urllib.request.Request(src["url"], headers={"User-Agent": "research-dataset-fetch/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            dest.write_bytes(r.read())
    digest = sha256(dest)
    if digest != src["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {dest}: {digest} != {src['sha256']}")
    if dest.suffix == ".zip":
        with zipfile.ZipFile(dest) as z:
            for member in z.namelist():           # refuse path traversal in archive members
                if member.startswith("/") or ".." in member.split("/"):
                    raise RuntimeError(f"unsafe path in archive: {member}")
            z.extractall(dest.parent / dest.stem)
    print(f"ok  {name:<10} {dest.relative_to(dest.parents[2])}  sha256={digest[:12]}…")
    return dest


def main():
    for name in (sys.argv[1:] or SOURCES):
        fetch(name)


if __name__ == "__main__":
    main()
