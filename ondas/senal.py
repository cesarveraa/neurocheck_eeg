"""De la grabación al espectro de cada persona, y del espectro a la fuerza de cada banda."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from .datos import DATOS, RAIZ, Registro, huellas, leer

VENTANA, PASO = 4.0, 2.0  # segundos
BANDAS = {"Delta": (0.5, 4), "Theta": (4, 8), "Alfa": (8, 12), "Beta": (12, 30), "Gamma": (30, 45)}
MINUTOS = (0.25, 0.5, 1, 2, 5)
ATRAS = ("P3", "Pz", "P4", "T5", "T6", "O1", "O2")  # la parte de atrás de la cabeza
# El resumen de las 88 grabaciones. Va en el repositorio: con él se vuelve a medir sin bajar los 3 GB.
ESPECTROS = RAIZ / "conjunto" / "espectros.npz"


@dataclass
class Espectros:
    persona: np.ndarray
    electrodos: list[str]
    hz: np.ndarray
    potencia: np.ndarray  # persona x electrodo x frecuencia, en microvoltios al cuadrado por Hz
    al_empezar: np.ndarray  # minutos x persona x electrodo x banda: la parte de cada banda con solo el comienzo


def ventanas(r: Registro, largo: float = VENTANA, paso: float = PASO) -> np.ndarray:
    """Dónde empieza cada ventana. Ninguna cruza un corte, porque ahí la señal salta."""
    n, p = round(largo * r.hz), round(paso * r.hz)
    bordes = [0, *r.cortes, r.senal.shape[1]]
    return np.concatenate([np.arange(a, b - n + 1, p) for a, b in zip(bordes[:-1], bordes[1:])]).astype(int)


def espectro(r: Registro, minutos: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """La potencia en cada frecuencia. Entre ventanas se toma la mediana, para que no mande un trozo con ruido."""
    n, inicio = round(VENTANA * r.hz), ventanas(r)
    if minutos is not None:
        inicio = inicio[inicio + n <= minutos * 60 * r.hz]
    if not len(inicio):
        raise ValueError("La grabación no alcanza ni para una ventana.")
    forma = np.hanning(n + 1)[:-1]
    hz = np.fft.rfftfreq(n, 1 / r.hz)
    sirven = (hz >= BANDAS["Delta"][0]) & (hz <= BANDAS["Gamma"][1])
    potencias = []
    for i in inicio:
        f = np.fft.rfft(r.senal[:, i : i + n].astype(float) * forma, axis=1)[:, sirven]
        potencias.append(2 * np.abs(f) ** 2 / (r.hz * np.sum(forma**2)))
    return hz[sirven], np.median(potencias, axis=0)


def partes(hz: np.ndarray, potencia: np.ndarray) -> np.ndarray:
    """Qué parte del total le toca a cada banda, en cada electrodo. No depende de cuán fuerte llegue la señal."""
    # La última banda incluye su límite de arriba.
    b = np.stack([potencia[..., (hz >= a) & ((hz < z) | (z == BANDAS["Gamma"][1]))].sum(axis=-1) for a, z in BANDAS.values()], axis=-1)
    return b / b.sum(axis=-1, keepdims=True)


def _resumir(ruta: Path):
    r = leer(ruta)
    hz, p = espectro(r)
    return r.electrodos, hz, p, [partes(*espectro(r, m)) for m in MINUTOS]


def preparar() -> Espectros:
    """Resume las 88 grabaciones. Tarda alrededor de un minuto."""
    nombres = sorted(huellas())
    todo = Parallel(n_jobs=4)(delayed(_resumir)(DATOS / f"{n}.set") for n in nombres)
    if any(t[0] != todo[0][0] for t in todo):
        raise ValueError("No todas las grabaciones tienen los mismos electrodos.")
    e = Espectros(np.array(nombres), todo[0][0], todo[0][1], np.array([t[2] for t in todo]), np.array([t[3] for t in todo]).swapaxes(0, 1))
    np.savez_compressed(
        ESPECTROS,
        persona=e.persona,
        electrodos=np.array(e.electrodos),
        hz=e.hz.astype(np.float32),
        potencia=e.potencia.astype(np.float32),
        al_empezar=e.al_empezar.astype(np.float32),
    )
    return e


def cargar(ruta: Path = ESPECTROS) -> Espectros:
    with np.load(ruta) as d:
        return Espectros(d["persona"], d["electrodos"].tolist(), d["hz"].astype(float), d["potencia"].astype(float), d["al_empezar"].astype(float))


def variables(parte: np.ndarray) -> np.ndarray:
    """Una fila por persona: el logaritmo de la parte de cada banda en cada electrodo."""
    return np.log(parte).reshape(len(parte), -1)


def diferencias(e: Espectros, grupo: np.ndarray) -> dict:
    """Cuánto cambia cada banda en la parte de atrás de la cabeza frente a las personas sanas, en %."""
    b = np.log(partes(e.hz, e.potencia))[:, [e.electrodos.index(n) for n in ATRAS]].mean(axis=1)
    return {g: dict(zip(BANDAS, ((np.exp(b[grupo == g].mean(axis=0) - b[grupo == "C"].mean(axis=0)) - 1) * 100).tolist())) for g in "AF"}
