"""Descarga y lectura de las grabaciones de OpenNeuro ds004504."""

import csv
import hashlib
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "datos"
CONJUNTO = RAIZ / "conjunto"
# Las grabaciones que los autores ya filtraron entre 0,5 y 45 Hz y limpiaron de parpadeos y movimientos.
URL = "https://s3.amazonaws.com/openneuro.org/ds004504/derivatives/{0}/eeg/{0}_task-eyesclosed_eeg.set"


@dataclass
class Registro:
    """La señal de una persona con los ojos cerrados."""

    senal: np.ndarray  # electrodo x muestra, en microvoltios
    electrodos: list[str]
    hz: int
    cortes: np.ndarray  # muestras donde se quitó un trozo malo: ahí la señal salta


@dataclass
class Personas:
    nombre: np.ndarray  # sub-001, sub-002...
    grupo: np.ndarray  # A, F o C
    edad: np.ndarray
    mujer: np.ndarray
    mmse: np.ndarray  # examen cognitivo, de 0 a 30


def personas() -> Personas:
    with open(CONJUNTO / "participants.tsv", encoding="utf-8") as f:
        t = list(csv.DictReader(f, delimiter="\t"))
    return Personas(
        np.array([p["participant_id"] for p in t]),
        np.array([p["Group"] for p in t]),
        np.array([float(p["Age"]) for p in t]),
        np.array([p["Gender"] == "F" for p in t]),
        np.array([float(p["MMSE"]) for p in t]),
    )


def leer(ruta: Path) -> Registro:
    if not Path(ruta).exists():
        raise SystemExit(f"No está {ruta}. Descarga las grabaciones con: python -m ondas descargar")
    m = loadmat(ruta, squeeze_me=True, struct_as_record=False)
    e = m["EEG"] if "EEG" in m else type("EEG", (), m)
    eventos = [v for v in np.atleast_1d(e.event) if str(getattr(v, "type", "")) == "boundary"]
    # EEGLAB cuenta desde uno, y pone el corte entre dos muestras.
    cortes = np.array(sorted(int(np.ceil(v.latency)) - 1 for v in eventos), dtype=int)
    return Registro(np.asarray(e.data, dtype=np.float32), [str(c.labels) for c in e.chanlocs], int(e.srate), cortes)


def huellas() -> dict[str, str]:
    lineas = (CONJUNTO / "huellas.sha256").read_text(encoding="utf-8").split("\n")
    return {n: h for h, n in (linea.split() for linea in lineas if linea)}


def huella(ruta: Path) -> str:
    with open(ruta, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _bajar(nombre: str, esperada: str) -> None:
    ruta = DATOS / f"{nombre}.set"
    if ruta.exists() and huella(ruta) == esperada:
        return
    parcial = ruta.with_suffix(".parcial")
    with urllib.request.urlopen(URL.format(nombre), timeout=60) as r, open(parcial, "wb") as f:
        shutil.copyfileobj(r, f)
    if huella(parcial) != esperada:
        parcial.unlink()
        raise SystemExit(f"{nombre} llegó distinta de la que se usó aquí. Vuelve a probar.")
    parcial.replace(ruta)
    print(f"  {nombre}", flush=True)


def descargar() -> None:
    """Baja las 88 grabaciones (3 GB) y comprueba que sean las mismas. Si se corta, sigue donde quedó."""
    DATOS.mkdir(exist_ok=True)
    print("Descargando de OpenNeuro. Lo que ya está no se baja otra vez.")
    with ThreadPoolExecutor(6) as e:
        list(e.map(lambda x: _bajar(*x), huellas().items()))
    print(f"Listo: {DATOS}")
