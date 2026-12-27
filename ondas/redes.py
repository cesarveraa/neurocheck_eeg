"""Las dos redes neuronales, que miran la señal misma en trozos de dos segundos.

Todos los trozos de una persona quedan del mismo lado: o se aprende con ella, o se prueba con ella.
"""

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch import nn

from . import clasificar
from .datos import DATOS, Personas, leer
from .senal import ventanas

SEGUNDOS = 2.0
POR_PERSONA = 60  # trozos de cada persona en cada vuelta: así pesan todas igual
VUELTAS, PACIENCIA, LOTE = 40, 8, 64


class EEGNet(nn.Module):
    ritmo = 1e-3

    def __init__(self, electrodos: int, muestras: int, clases: int = 2):
        super().__init__()
        self.red = nn.Sequential(
            nn.Conv2d(1, 16, (1, 64), padding=(0, 32)),
            nn.Conv2d(16, 32, (electrodos, 1), groups=16),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.5),
            nn.Flatten(),
            nn.LazyLinear(clases),
        )
        self.red(torch.zeros(1, 1, electrodos, muestras))

    def forward(self, x):
        return self.red(x.unsqueeze(1))


class ShallowConvNet(EEGNet):
    ritmo = 5e-4

    def __init__(self, electrodos: int, muestras: int, clases: int = 2):
        nn.Module.__init__(self)
        self.red = nn.Sequential(
            nn.Conv2d(1, 20, (1, 25), padding=(0, 12)),
            nn.ReLU(),
            nn.Conv2d(20, 20, (electrodos, 1), bias=False),
            nn.ReLU(),
            nn.MaxPool2d((1, 75), stride=(1, 15)),
            nn.Dropout(0.3),
            nn.Flatten(),
            nn.LazyLinear(clases),
        )
        self.red(torch.zeros(1, 1, electrodos, muestras))


REDES = {"EEGNet": EEGNet, "ShallowConvNet": ShallowConvNet}


def trozos(r) -> np.ndarray:
    """Trozos de dos segundos, cada electrodo con promedio cero y desvío uno."""
    n = round(SEGUNDOS * r.hz)
    x = np.stack([r.senal[:, i : i + n] for i in ventanas(r, SEGUNDOS, SEGUNDOS)])
    x = x - x.mean(axis=2, keepdims=True)
    return (x / (x.std(axis=2, keepdims=True) + 1e-6)).astype(np.float16)


def cargar(nombres) -> list[np.ndarray]:
    return [trozos(leer(DATOS / f"{n}.set")) for n in nombres]


def _por_persona(red, personas, donde, lote=256) -> np.ndarray:
    """La probabilidad de la segunda respuesta: el promedio de todos los trozos de cada persona."""
    red.eval()
    salida = []
    with torch.no_grad():
        for t in personas:
            s = [red(torch.from_numpy(t[i : i + lote]).to(donde).float()).softmax(1)[:, 1].cpu() for i in range(0, len(t), lote)]
            salida.append(float(torch.cat(s).mean()))
    return np.array(salida)


def _perdida(p, y) -> float:
    """El error de las probabilidades, con el mismo peso para cada grupo."""
    e = -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-6, 1))
    return float(np.mean([e[y == c].mean() for c in np.unique(y)]))


def entrenar(clase, personas, y, semilla: int, donde, vueltas=VUELTAS):
    """Aparta una de cada seis personas para saber cuándo parar, y se queda con la mejor vuelta."""
    torch.manual_seed(semilla)
    r = np.random.default_rng(semilla)
    a, v = next(StratifiedShuffleSplit(1, test_size=1 / 6, random_state=semilla).split(y, y))
    red = clase(*personas[0].shape[1:]).to(donde)
    paso = torch.optim.Adam(red.parameters(), lr=clase.ritmo)
    peso = torch.tensor([len(a) / (2 * np.sum(y[a] == c)) for c in (0, 1)], dtype=torch.float32, device=donde)
    error = nn.CrossEntropyLoss(weight=peso)
    mejor, guardada, sin_mejorar = np.inf, None, 0
    for _ in range(vueltas):
        x = np.concatenate([personas[i][r.integers(0, len(personas[i]), POR_PERSONA)] for i in a])
        z = np.repeat(y[a], POR_PERSONA)
        orden = r.permutation(len(z))
        red.train()
        for i in range(0, len(z), LOTE):
            j = orden[i : i + LOTE]
            paso.zero_grad()
            error(red(torch.from_numpy(x[j]).to(donde).float()), torch.from_numpy(z[j]).to(donde)).backward()
            paso.step()
        ahora = _perdida(_por_persona(red, [personas[i] for i in v], donde), y[v])
        if ahora < mejor - 1e-4:
            mejor, guardada, sin_mejorar = ahora, {k: t.clone() for k, t in red.state_dict().items()}, 0
        else:
            sin_mejorar += 1
            if sin_mejorar == PACIENCIA:
                break
    red.load_state_dict(guardada)
    return red


def predecir(clase, personas, y, semilla=0, partes=10, donde=None, vueltas=VUELTAS) -> np.ndarray:
    """Las personas se parten en diez grupos; cada grupo se predice con una red que no lo vio."""
    donde = donde or ("cuda" if torch.cuda.is_available() else "cpu")
    p = np.zeros(len(y))
    for a, b in StratifiedKFold(partes, shuffle=True, random_state=semilla).split(y, y):
        red = entrenar(clase, [personas[i] for i in a], y[a], semilla, donde, vueltas)
        p[b] = _por_persona(red, [personas[i] for i in b], donde)
    return p


def medir(p: Personas, semillas=(0, 1, 2)) -> dict:
    """La pregunta principal con cada red. Se repite con tres repartos y se promedia la probabilidad de cada persona."""
    quienes, y = clasificar.elegir(p, clasificar.PRINCIPAL)
    personas = cargar(p.nombre[quienes])
    res = {}
    for nombre, clase in REDES.items():
        varios = [predecir(clase, personas, y, s) for s in semillas]
        junto = np.mean(varios, axis=0)
        res[nombre] = {**clasificar.medir(y, (junto > 0.5).astype(int), junto), "repartos": [clasificar.equilibrado(y, (v > 0.5).astype(int)) for v in varios]}
        print(f"  {nombre}: {res[nombre]['bien']} de {res[nombre]['de']}", flush=True)
    return res
