"""python -m ondas [descargar | preparar | medir | redes | dibujar]. Sin nada, mide y dibuja."""

import json
import sys

from .datos import RAIZ

RESULTADOS = RAIZ / "resultados" / "resultados.json"
REDES = RAIZ / "resultados" / "redes.json"


def _corto(v):
    if isinstance(v, dict):
        return {k: _corto(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_corto(x) for x in v]
    return round(float(v), 4) if hasattr(v, "dtype") or isinstance(v, float) else v


def _guardar(ruta, res):
    ruta.parent.mkdir(exist_ok=True)
    ruta.write_text(json.dumps(_corto(res), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def medir() -> dict:
    from . import clasificar, datos, senal

    e, p = senal.cargar(), datos.personas()
    preguntas = {k: clasificar.pregunta(e, p, k) for k in clasificar.PREGUNTAS}
    return {
        "preguntas": preguntas,
        "modelos": clasificar.comparar(e, p),
        "bandas": clasificar.por_banda(e, p),
        "por_electrodo": clasificar.por_electrodo(e, p),
        "diferencias": senal.diferencias(e, p.grupo),
        "con_menos_minutos": clasificar.con_menos_minutos(e, p),
        "con_el_examen": clasificar.con_el_examen(preguntas[clasificar.PRINCIPAL], p),
    }


def main() -> None:
    que = sys.argv[1] if len(sys.argv) > 1 else "todo"
    if que not in ("todo", "descargar", "preparar", "medir", "redes", "dibujar"):
        raise SystemExit(__doc__)
    if que == "descargar":
        from .datos import descargar

        descargar()
    if que == "preparar":
        from .senal import ESPECTROS, preparar

        preparar()
        print(f"Listo: {ESPECTROS}")
    if que in ("todo", "medir"):
        res = medir()
        _guardar(RESULTADOS, res)
        for k, v in res["preguntas"].items():
            print(f"{k}: {v['bien']} de {v['de']}; {v['equilibrado']:.0%} en promedio por grupo")
    if que == "redes":
        from . import datos, redes

        _guardar(REDES, redes.medir(datos.personas()))
    if que in ("todo", "dibujar"):
        from .figuras import dibujar

        dibujar(json.loads(RESULTADOS.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
