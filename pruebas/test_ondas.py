import json
import re

import numpy as np
import pytest
from conftest import ELECTRODOS, HZ, grabar
from scipy.io import savemat
from sklearn.base import BaseEstimator, ClassifierMixin

from ondas import clasificar, datos, senal

RAIZ = datos.RAIZ


def test_lee_la_grabacion_y_sus_cortes(tmp_path):
    x = np.arange(20.0).reshape(2, 10)
    canales = np.array([("Fp1",), ("O2",)], dtype=[("labels", object)])
    eventos = np.array([("boundary", 4.5), ("ojos", 2.0), ("boundary", 7.5)], dtype=[("type", object), ("latency", object)])
    savemat(tmp_path / "r.set", {"EEG": {"data": x, "srate": 500, "chanlocs": canales, "event": eventos}}, appendmat=False)
    r = datos.leer(tmp_path / "r.set")
    assert r.senal.tolist() == x.tolist() and r.electrodos == ["Fp1", "O2"] and r.hz == 500
    # EEGLAB pone el corte entre la cuarta y la quinta muestra: el trozo nuevo empieza en la 4, contando desde cero.
    assert r.cortes.tolist() == [4, 7]


def test_sin_grabacion_dice_como_descargarla(tmp_path):
    with pytest.raises(SystemExit, match="python -m ondas descargar"):
        datos.leer(tmp_path / "no-esta.set")


def test_no_acepta_una_grabacion_distinta(tmp_path, monkeypatch):
    otra = tmp_path / "otra.set"
    otra.write_bytes(b"otra cosa")
    monkeypatch.setattr(datos, "DATOS", tmp_path)
    monkeypatch.setattr(datos, "URL", otra.as_uri() + "#{0}")
    with pytest.raises(SystemExit, match="llegó distinta"):
        datos._bajar("sub-001", "0" * 64)
    assert [f.name for f in tmp_path.iterdir()] == ["otra.set"]
    datos._bajar("sub-001", datos.huella(otra))
    assert (tmp_path / "sub-001.set").read_bytes() == b"otra cosa"


def test_ninguna_ventana_cruza_un_corte():
    r = grabar(0, 0, segundos=30)
    r.cortes = np.array([1050, 1100])
    v = senal.ventanas(r)
    assert v[0] == 0 and v[-1] == 2500 and np.all(np.diff(v) > 0)
    for i in v:
        assert not np.any((r.cortes > i) & (r.cortes < i + 4 * HZ))
    # El trozo de 0,5 segundos entre los dos cortes no alcanza para una ventana.
    assert not np.any((v >= 1050) & (v < 1100)) and 1100 in v


def test_el_espectro_mide_la_potencia_de_un_ritmo_conocido():
    t = np.arange(60 * HZ) / HZ
    x = np.array([3 * np.sin(2 * np.pi * 10 * t) + 50, 2 * np.sin(2 * np.pi * 20 * t)])
    hz, p = senal.espectro(datos.Registro(x, ["a", "b"], HZ, np.array([], int)))
    assert hz[0] == 0.5 and hz[-1] == 45 and hz[p.argmax(axis=1)].tolist() == [10, 20]
    # La potencia de un seno es la mitad de su altura al cuadrado; el nivel fijo de 50 no cuenta.
    np.testing.assert_allclose(p.sum(axis=1) * 0.25, [4.5, 2], rtol=0.01)
    np.testing.assert_allclose(senal.partes(hz, p)[:, [2, 3]], [[1, 0], [0, 1]], atol=0.01)


def test_un_rato_de_ruido_no_cambia_el_espectro():
    r = grabar(10, 1)
    _, antes = senal.espectro(r)
    r.senal[:, 1000:1400] += np.random.default_rng(0).normal(0, 1000, (ELECTRODOS, 400))
    _, despues = senal.espectro(r)
    np.testing.assert_allclose(despues.sum(axis=1), antes.sum(axis=1), rtol=0.25)


def test_las_partes_suman_uno_y_no_dependen_de_la_fuerza():
    a, b = senal.espectro(grabar(10, 2)), senal.espectro(grabar(10, 2, fuerza=7))
    np.testing.assert_allclose(senal.partes(*a).sum(axis=1), 1)
    np.testing.assert_allclose(senal.partes(*a), senal.partes(*b), rtol=1e-4)
    # Cada frecuencia cae en una banda y en una sola, también las de los bordes.
    for hz, banda in ((0.5, 0), (4, 1), (8, 2), (12, 3), (30, 4), (45, 4)):
        solo = np.where(a[0] == hz, 1.0, 0.0)[None]
        assert senal.partes(a[0], solo)[0].tolist() == [float(k == banda) for k in range(5)], hz


def test_con_menos_minutos_no_mira_lo_que_viene_despues():
    r, otra = grabar(5, 3), grabar(5, 3)
    otra.senal[:, 30 * HZ :] *= 50
    np.testing.assert_array_equal(senal.espectro(r, 0.5)[1], senal.espectro(otra, 0.5)[1])
    assert not np.allclose(senal.espectro(r)[1], senal.espectro(otra)[1])
    with pytest.raises(ValueError, match="no alcanza"):
        senal.espectro(r, 0.05)


def test_encuentra_el_efecto_que_hay(con_efecto):
    e, p = con_efecto
    for cual in clasificar.PREGUNTAS:
        res = clasificar.pregunta(e, p, cual, permutaciones=40, repartos=3)
        # Con las dos demencias juntas hay dos efectos distintos, y una recta los separa peor.
        assert res["equilibrado"] >= (0.75 if cual == "Con demencia o sano" else 0.9), cual
        assert res["por_suerte"]["p"] < 0.05 and res["de_a_diez"]["minimo"] > 0.7, cual
    assert clasificar.por_banda(e, p)["Theta"]["auc"] > 0.95
    assert all(m["equilibrado"] > 0.85 for m in clasificar.comparar(e, p).values())


def test_no_encuentra_nada_donde_no_hay(sin_efecto):
    e, p = sin_efecto
    res = clasificar.pregunta(e, p, clasificar.PRINCIPAL, permutaciones=100, repartos=3)
    assert res["por_suerte"]["p"] > 0.05 and res["equilibrado"] < 0.7
    assert 0.4 < res["por_suerte"]["media"] < 0.55


class _Memoria(ClassifierMixin, BaseEstimator):
    """Acierta solo si ya vio a esa persona."""

    def fit(self, x, y):
        self.classes_, self.vistas = np.unique(y), {tuple(f): c for f, c in zip(x, y)}
        return self

    def predict(self, x):
        return np.array([self.vistas.get(tuple(f), -1) for f in x])

    def decision_function(self, x):
        return self.predict(x).astype(float)


def test_nunca_se_prueba_con_alguien_que_ya_se_vio(con_efecto):
    e, p = con_efecto
    quienes, y = clasificar.elegir(p, clasificar.PRINCIPAL)
    x = senal.variables(senal.partes(e.hz, e.potencia[quienes]))
    assert np.all(clasificar.predecir(_Memoria(), x, y)[0] == -1)


def test_cada_pregunta_junta_a_quien_corresponde():
    n = np.array(["a", "b", "c", "d"])
    p = datos.Personas(n, np.array(["A", "F", "C", "A"]), *[np.zeros(4)] * 3)
    esperado = {
        "Alzhéimer o sano": ([0, 2, 3], [1, 0, 1]),
        "Frontotemporal o sano": ([1, 2], [1, 0]),
        "Con demencia o sano": ([0, 1, 2, 3], [1, 1, 0, 1]),
        "Alzhéimer o frontotemporal": ([0, 1, 3], [1, 0, 1]),
        "Los tres grupos": ([0, 1, 2, 3], [1, 2, 0, 1]),
    }
    assert {k: tuple(v.tolist() for v in clasificar.elegir(p, k)) for k in clasificar.PREGUNTAS} == esperado


def test_el_modelo_no_prefiere_al_grupo_mas_grande():
    r = np.random.default_rng(0)
    x, y = r.normal(0, 1, (200, 3)), np.repeat([0, 1], [160, 40])
    x[y == 1] += 0.3
    assert 0.35 < np.mean(clasificar.lda().fit(x, y).predict(r.normal(0.15, 1, (2000, 3)))) < 0.65


def test_las_cuentas_se_hacen_bien():
    y, dicho = np.array([0, 0, 1, 1, 1, 1, 1, 1]), np.array([0, 1, 1, 1, 1, 1, 1, 0])
    res = clasificar.medir(y, dicho, np.array([0, 3, 1, 2, 4, 5, 6, -1.0]))
    assert (res["bien"], res["de"], res["mas_comun"]) == (6, 8, 0.75)
    assert res["equilibrado"] == pytest.approx((1 / 2 + 5 / 6) / 2)
    assert res["por_grupo"] == [{"bien": 1, "de": 2}, {"bien": 5, "de": 6}] and res["confusion"] == [[1, 1], [1, 5]]
    assert res["auc"] == pytest.approx(8 / 12)


def test_las_redes_separan_a_las_personas_y_aprenden():
    torch = pytest.importorskip("torch")
    from ondas import redes

    torch.set_num_threads(2)
    r, y = np.random.default_rng(0), np.tile([0, 1], 12)
    # A los del grupo 1 se les agrega un ritmo de 10 Hz.
    t = np.arange(200) / HZ
    personas = [(r.normal(0, 1, (20, 3, 200)) + c * 2 * np.sin(2 * np.pi * 10 * t + r.uniform(0, 6, (20, 1, 1)))).astype(np.float16) for c in y]
    for clase in redes.REDES.values():
        p = redes.predecir(clase, personas, y, partes=3, donde="cpu", vueltas=5)
        assert np.mean((p > 0.5) == y) >= 0.9, clase
    grupos = []
    original = redes.entrenar
    redes.entrenar = lambda clase, ps, *a: grupos.append(ps) or original(clase, ps, *a)
    try:
        redes.predecir(redes.EEGNet, personas, y, partes=3, donde="cpu", vueltas=1)
    finally:
        redes.entrenar = original
    assert [len(g) for g in grupos] == [16, 16, 16]


def test_los_trozos_de_la_red_no_cruzan_cortes():
    pytest.importorskip("torch")
    from ondas import redes

    r = grabar(5, 4, segundos=9)
    r.cortes = np.array([350])
    x = redes.trozos(r)
    assert x.shape == (3, ELECTRODOS, 200)
    np.testing.assert_allclose(x.astype(float).std(axis=2), 1, atol=0.01)


# Lo que hay en el repositorio.


def test_el_conjunto_esta_completo():
    p, e = datos.personas(), senal.cargar()
    assert {g: int(np.sum(p.grupo == g)) for g in "AFC"} == {"A": 36, "F": 23, "C": 29}
    assert p.nombre.tolist() == e.persona.tolist() == sorted(datos.huellas())
    assert e.potencia.shape == (88, 19, len(e.hz)) and np.all(e.potencia > 0)
    assert np.all(p.mmse[p.grupo == "C"] == 30)


def test_las_cifras_del_readme_son_las_medidas():
    res = json.loads((RAIZ / "resultados" / "resultados.json").read_text(encoding="utf-8"))
    readme = (RAIZ / "README.md").read_text(encoding="utf-8")
    for cual, v in res["preguntas"].items():
        assert re.search(rf"\| {cual} \| {v['bien']} de {v['de']} \| {v['equilibrado'] * 100:.0f} % \|", readme), cual
    redes = json.loads((RAIZ / "resultados" / "redes.json").read_text(encoding="utf-8"))
    for m, v in {**res["modelos"], **redes}.items():
        assert f"| {m} | {v['bien']} de {v['de']} | {v['equilibrado'] * 100:.0f} % | {v['auc']:.2f} |".replace(".", ",") in readme, m
    for m, v in redes.items():
        assert f"{m} {'va ' if m == 'EEGNet' else ''}de {min(v['repartos']) * 100:.0f} % a {max(v['repartos']) * 100:.0f} %" in readme, m
    for b, v in res["bandas"].items():
        assert re.search(rf"\| {b} \| [^|]+ \| {v['bien']} \| {v['equilibrado'] * 100:.0f} % \|", readme), b
    a = res["preguntas"][clasificar.PRINCIPAL]
    d = res["diferencias"]
    for cifra in (
        f"va entre {a['intervalo'][0] * 100:.0f} % y {a['intervalo'][1] * 100:.0f} %",
        f"acierta {a['por_suerte']['media'] * 100:.0f} % en promedio y {a['por_suerte']['maximo'] * 100:.0f} % como máximo",
        f"la edad y el sexo se llega a {a['edad_y_sexo'] * 100:.0f} %",
        f"el promedio es {a['de_a_diez']['media'] * 100:.0f} %",
        f"baja {-d['A']['Alfa']:.0f} % frente a las sanas, y el theta, que es más lento, sube {d['A']['Theta']:.0f} %",
        f"el alfa baja casi lo mismo, {-d['F']['Alfa']:.0f} %",
        f"primeros 30 segundos de grabación, el promedio por grupo es {res['con_menos_minutos'][1]['equilibrado'] * 100:.0f} %",
    ):
        assert cifra in readme, cifra


def test_medir_otra_vez_da_lo_mismo():
    res = json.loads((RAIZ / "resultados" / "resultados.json").read_text(encoding="utf-8"))
    e, p = senal.cargar(), datos.personas()
    quienes, y = clasificar.elegir(p, clasificar.PRINCIPAL)
    dicho, _ = clasificar.predecir(clasificar.lda(), senal.variables(senal.partes(e.hz, e.potencia[quienes])), y)
    assert np.sum(dicho == y) == res["preguntas"][clasificar.PRINCIPAL]["bien"]
