"""Descarga los datos de TREC Tip-of-the-Tongue 2023 a data/trec_tot_2023/.

Uso: python scripts/download_data.py

Fuente principal: registro de Zenodo 11104912 ("TREC-ToT 2023", CC BY 4.0), que
contiene corpus.jsonl.zip (~950 MB), train.zip, dev.zip y test.zip. Los zips NO se
extraen: src/data.py los lee directamente.

train.zip y dev.zip traen sus qrels; test.zip NO trae qrels. Las relevancias de
test se intentan bajar de trec.nist.gov (2023-qrels.txt); si falla, el script avisa
y el resto de los archivos queda igual de usable.
"""
import sys
import zipfile
from pathlib import Path

import requests

OUT = Path("data/trec_tot_2023")
ZENODO = "https://zenodo.org/records/11104912/files/{}?download=1"
ZENODO_FILES = ["train.zip", "dev.zip", "test.zip", "corpus.jsonl.zip"]
QRELS_TEST_URL = "https://trec.nist.gov/data/tot/2023-qrels.txt"


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"ya existe: {dest}")
        return
    print(f"descargando {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    print(f"  ok: {dest.stat().st_size / 1e6:.1f} MB")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ZENODO_FILES:
        download(ZENODO.format(name), OUT / name)
        if name.endswith(".zip") and not zipfile.is_zipfile(OUT / name):
            print(f"ERROR: {name} no es un zip válido; borralo y reintentá")
            return 1
    try:
        download(QRELS_TEST_URL, OUT / "2023-qrels.txt")
    except requests.RequestException as e:
        print(f"AVISO: no se pudieron bajar los qrels de test ({e}). Ver PLAN.md.")
    print("listo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
