"""A qué grupo pertenece cada persona. Cada una se predice con un modelo que no la vio."""

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import binomtest, spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .datos import Personas
from .senal import BANDAS, MINUTOS, Espectros, partes, variables

# Cada pregunta y sus respuestas. La segunda es la que se busca.
PREGUNTAS = {
    "Alzhéimer o sano": (("C",), ("A",)),
    "Frontotemporal o sano": (("C",), ("F",)),
    "Con demencia o sano": (("C",), ("A", "F")),
    "Alzhéimer o frontotemporal": (("F",), ("A",)),
    "Los tres grupos": (("C",), ("A",), ("F",)),
}
PRINCIPAL = "Alzhéimer o sano"


def lda(clases=2):
    """El modelo que se eligió antes de medir. Trata a los grupos como igual de probables, aunque no haya la misma cantidad."""
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=np.full(clases, 1 / clases)))


def modelos() -> dict:
    igual = {"class_weight": "balanced", "random_state": 0}
    return {
        "LDA": lda(),
        "SVM lineal": make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.01, class_weight="balanced")),
        "SVM con núcleo RBF": make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
        "Vecinos más cercanos": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "Bosque aleatorio": RandomForestClassifier(300, **igual),
        "Extra Trees": ExtraTreesClassifier(300, **igual),
        "Árboles con refuerzo": GradientBoostingClassifier(random_state=0),
        "AdaBoost": AdaBoostClassifier(random_state=0),
        "Red neuronal": make_pipeline(StandardScaler(), MLPClassifier((64,), alpha=1.0, max_iter=1000, random_state=0)),
    }


def elegir(p: Personas, pregunta: str) -> tuple[np.ndarray, np.ndarray]:
    """Quiénes entran en la pregunta, y la respuesta de cada uno."""
    y = np.full(len(p.grupo), -1)
    for i, grupos in enumerate(PREGUNTAS[pregunta]):
        y[np.isin(p.grupo, grupos)] = i
    quienes = np.flatnonzero(y >= 0)
    return quienes, y[quienes]


def _uno(modelo, x, y, entrenar, probar):
    m = modelo.fit(x[entrenar], y[entrenar])
    if len(np.unique(y)) > 2:
        return probar, m.predict(x[probar]), None
    # Cuánto se inclina hacia la segunda respuesta. Sirve para la curva ROC.
    puntaje = m.decision_function(x[probar]) if hasattr(m, "decision_function") else m.predict_proba(x[probar])[:, 1]
    return probar, m.predict(x[probar]), puntaje


def predecir(modelo, x, y, cortes=None) -> tuple[np.ndarray, np.ndarray]:
    """Lo que dice el modelo de cada persona cuando aprende solo con las demás."""
    dicho, puntaje = np.zeros(len(y), int), np.zeros(len(y))
    for a, b in (cortes or LeaveOneOut()).split(x, y):
        _, dicho[b], s = _uno(modelo, x, y, a, b)
        if s is not None:
            puntaje[b] = s
    return dicho, puntaje


def equilibrado(y, dicho) -> float:
    """El promedio del acierto en cada grupo. Decir siempre lo mismo da la mitad, o un tercio si son tres."""
    return float(np.mean([np.mean(dicho[y == c] == c) for c in np.unique(y)]))


def medir(y, dicho, puntaje=None) -> dict:
    bien = int(np.sum(y == dicho))
    i = binomtest(bien, len(y)).proportion_ci(method="wilson")
    res = {
        "bien": bien,
        "de": len(y),
        "acierto": bien / len(y),
        "intervalo": [float(i.low), float(i.high)],
        "equilibrado": equilibrado(y, dicho),
        "por_grupo": [{"bien": int(np.sum(dicho[y == c] == c)), "de": int(np.sum(y == c))} for c in np.unique(y)],
        "mas_comun": float(np.bincount(y).max() / len(y)),
        "confusion": confusion_matrix(y, dicho).tolist(),
    }
    if puntaje is not None and len(np.unique(y)) == 2:
        res["auc"] = float(roc_auc_score(y, puntaje))
    return res


def _varios(tareas):
    return Parallel(n_jobs=-1)(tareas)


def _mezcla(x, y, clases):
    return equilibrado(y, predecir(lda(clases), x, y)[0])


def _repartos(x, y, clases, semilla):
    return equilibrado(y, predecir(lda(clases), x, y, StratifiedKFold(10, shuffle=True, random_state=semilla))[0])


def pregunta(e: Espectros, p: Personas, cual: str, permutaciones=500, repartos=20) -> dict:
    quienes, y = elegir(p, cual)
    x, k = variables(partes(e.hz, e.potencia[quienes])), len(PREGUNTAS[cual])
    dicho, puntaje = predecir(lda(k), x, y)
    res = medir(y, dicho, puntaje)
    r = np.random.default_rng(0)
    suerte = np.array(_varios(delayed(_mezcla)(x, r.permutation(y), k) for _ in range(permutaciones)))
    res["por_suerte"] = {"media": suerte.mean(), "maximo": suerte.max(), "p": (1 + np.sum(suerte >= res["equilibrado"])) / (1 + permutaciones), "veces": permutaciones}
    # Lo mismo dejando fuera a una de cada diez personas, con distintos repartos.
    varios = _varios(delayed(_repartos)(x, y, k, s) for s in range(repartos))
    res["de_a_diez"] = {"media": np.mean(varios), "minimo": np.min(varios), "maximo": np.max(varios)}
    # Lo que se acierta sin mirar el cerebro.
    datos = np.column_stack([p.edad, p.mujer])[quienes]
    res["edad_y_sexo"] = equilibrado(y, predecir(lda(k), datos, y)[0])
    if puntaje is not None and k == 2:
        res["personas"] = {"nombre": p.nombre[quienes].tolist(), "dicho": dicho.tolist(), "puntaje": puntaje.tolist()}
        fpr, tpr, _ = roc_curve(y, puntaje)
        res["roc"] = {"falsas_alarmas": fpr.tolist(), "detectados": tpr.tolist()}
    return res


def comparar(e: Espectros, p: Personas) -> dict:
    quienes, y = elegir(p, PRINCIPAL)
    x, m = variables(partes(e.hz, e.potencia[quienes])), modelos()
    return dict(zip(m, [medir(y, *d) for d in _varios(delayed(predecir)(v, x, y) for v in m.values())]))


def por_banda(e: Espectros, p: Personas) -> dict:
    quienes, y = elegir(p, PRINCIPAL)
    b = partes(e.hz, e.potencia[quienes])
    return {n: medir(y, *predecir(lda(), variables(b[..., [i]]), y)) for i, n in enumerate(BANDAS)}


def por_electrodo(e: Espectros, p: Personas) -> list[float]:
    quienes, y = elegir(p, PRINCIPAL)
    b = partes(e.hz, e.potencia[quienes])
    return [medir(y, *predecir(lda(), variables(b[:, [i]]), y))["auc"] for i in range(b.shape[1])]


def con_menos_minutos(e: Espectros, p: Personas) -> list[dict]:
    """Cuánto se acierta con solo el comienzo de la grabación, tanto para aprender como para probar."""
    quienes, y = elegir(p, PRINCIPAL)
    return [{"minutos": m, **medir(y, *predecir(lda(), variables(b[quienes]), y))} for m, b in zip(MINUTOS, e.al_empezar)]


def con_el_examen(res: dict, p: Personas) -> dict:
    """Si el puntaje del modelo acompaña al examen cognitivo, solo entre las personas con alzhéimer."""
    mmse = dict(zip(p.nombre, p.mmse))
    grupo = dict(zip(p.nombre, p.grupo))
    pares = [(s, mmse[n]) for n, s in zip(res["personas"]["nombre"], res["personas"]["puntaje"]) if grupo[n] == "A"]
    r = spearmanr(*zip(*pares))
    return {"rho": float(r.statistic), "p": float(r.pvalue), "personas": len(pares)}
