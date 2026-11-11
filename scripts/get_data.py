"""Download and extract the Sandia Matrices norming set into data/raw/.

After extraction, normalize image extensions: 79 files in "3 Layer Stim" ship as
uppercase .PNG. Renaming them to .png gives every image the same extension, so path
building (e.g. name + ".png", name + "_Answers.png") works the same for all 1,680 files
and on case-sensitive filesystems too.
"""
import pathlib
import urllib.request
import zipfile

URL = "https://github.com/sandialabs/Matrices/raw/master/Matzen_et_al_2010_norming_stim.zip"
ROOT = pathlib.Path(__file__).resolve().parents[1]  # repo root, regardless of where this is run from
raw = ROOT / "data" / "raw"
raw.mkdir(parents=True, exist_ok=True)

zip_path = raw / "sandia.zip"
print("downloading...")
urllib.request.urlretrieve(URL, zip_path)
with zipfile.ZipFile(zip_path) as z:
    z.extractall(raw)
print("extracted ->", raw)

# normalize .PNG -> .png
renamed = 0
for image in list(raw.rglob("*.PNG")):
    image.rename(image.with_suffix(".png"))
    renamed += 1
print(f"normalized {renamed} .PNG extensions to .png")

pngs = list(raw.rglob("*.png"))
assert not list(raw.rglob("*.PNG")), "uppercase .PNG files remain after normalization"
assert len(pngs) == 1680, f"expected 1680 PNGs (840 problems + 840 answer panels), got {len(pngs)}"
print(f"done: {len(pngs)} PNGs, all lowercase .png")
