import urllib.request, zipfile, pathlib
URL = "https://github.com/sandialabs/Matrices/raw/master/Matzen_et_al_2010_norming_stim.zip"
raw = pathlib.Path("data/raw"); raw.mkdir(parents=True, exist_ok=True)
zip_path = raw / "sandia.zip"
print("downloading..."); urllib.request.urlretrieve(URL, zip_path)
with zipfile.ZipFile(zip_path) as z: z.extractall(raw)
print("done ->", raw)
