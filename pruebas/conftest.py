"""Personas inventadas, con un efecto que se conoce de antemano."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ondas.datos import Personas, Registro  # noqa: E402
from ondas.senal import BANDAS, MINUTOS, Espectros  # noqa: E402

HZ, ELECTRODOS = 100, 4


def grabar(theta: float, semilla: int, segundos=60, fuerza=1.0) -> Registro:
    """Ruido con un ritmo de 6 Hz más o menos fuerte."""
    r = np.random.default_rng(semilla)
    t = np.arange(segundos * HZ) / HZ
    x = r.normal(0, 10, (ELECTRODOS, len(t))) + theta * np.sin(2 * np.pi * 6 * t + r.uniform(0, 6, (ELECTRODOS, 1)))
    return Registro((x * fuerza).astype(np.float32), [f"E{i}" for i in range(ELECTRODOS)], HZ, np.array([], int))


def inventar(efecto: bool, por_grupo=16, semilla=0) -> tuple[Espectros, Personas]:
    """Espectros parecidos entre sí. Con efecto, el grupo A tiene más theta, y el F menos alfa."""
    r = np.random.default_rng(semilla)
    hz = np.arange(2, 181) / 4
    grupo = r.permutation(np.repeat(["A", "F", "C"], por_grupo))
    x = np.exp(r.normal(0, 0.3, (len(grupo), ELECTRODOS, len(BANDAS))))
    if efecto:
        x[grupo == "A", :, 1] *= 4
        x[grupo == "F", :, 2] /= 4
    potencia = np.zeros((len(grupo), ELECTRODOS, len(hz)))
    for i, (a, b) in enumerate(BANDAS.values()):
        en = (hz >= a) & ((hz < b) | (b == 45))
        potencia[:, :, en] = x[:, :, [i]] / en.sum()
    parte = x / x.sum(axis=2, keepdims=True)
    nombre = np.array([f"sub-{i:03}" for i in range(len(grupo))])
    e = Espectros(nombre, [f"E{i}" for i in range(ELECTRODOS)], hz, potencia, np.array([parte] * len(MINUTOS)))
    return e, Personas(nombre, grupo, r.normal(66, 8, len(grupo)), r.random(len(grupo)) < 0.5, np.where(grupo == "C", 30, r.integers(5, 28, len(grupo))))


@pytest.fixture(scope="session")
def con_efecto():
    return inventar(True)


@pytest.fixture(scope="session")
def sin_efecto():
    return inventar(False)
