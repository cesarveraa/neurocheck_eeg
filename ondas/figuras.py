"""Las figuras del README, siempre a partir de los espectros y de resultados.json."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import Circle
from scipy.interpolate import RBFInterpolator

from . import GRUPOS, datos, senal
from .clasificar import PRINCIPAL
from .datos import RAIZ

FIGURAS = RAIZ / "figuras"
TINTA, SUAVE, LINEA, FONDO = "#1f2328", "#59636e", "#d8dee4", "#ffffff"
COLOR = {"A": "#f47230", "F": "#00a383", "C": "#257de0"}
AZULES = LinearSegmentedColormap.from_list("azules", ["#f1f5fa", "#8fbdf0", "#257de0", "#0f3f7a"])
CAMBIO = LinearSegmentedColormap.from_list("cambio", ["#2b6a9b", "#a9cbe4", "#f1f1ef", "#f3a98a", "#c23b22"])
# Dónde va cada electrodo, con la cabeza vista desde arriba y la nariz hacia arriba. Sale de las propias grabaciones.
LUGAR = {
    "Fp1": (-0.174, 0.495),
    "Fp2": (0.174, 0.495),
    "F3": (-0.229, 0.242),
    "F4": (0.236, 0.247),
    "C3": (-0.251, -0.045),
    "C4": (0.257, -0.042),
    "P3": (-0.185, -0.274),
    "P4": (0.191, -0.27),
    "O1": (-0.12, -0.46),
    "O2": (0.122, -0.46),
    "F7": (-0.466, 0.281),
    "F8": (0.465, 0.283),
    "T3": (-0.525, -0.1),
    "T4": (0.527, -0.093),
    "T5": (-0.356, -0.361),
    "T6": (0.359, -0.359),
    "Fz": (0.001, 0.23),
    "Cz": (0.001, -0.029),
    "Pz": (0.001, -0.247),
}


def estilo():
    for f in (RAIZ / "fuentes").glob("*.ttf"):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update(
        {
            "font.family": "Lato",
            "font.size": 12,
            "text.color": TINTA,
            "axes.labelcolor": SUAVE,
            "axes.edgecolor": LINEA,
            "xtick.color": SUAVE,
            "ytick.color": SUAVE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": FONDO,
            "axes.facecolor": FONDO,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
        }
    )


def _guardar(fig, nombre):
    FIGURAS.mkdir(exist_ok=True)
    fig.savefig(FIGURAS / nombre, dpi=130, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def _cabeza(ax, electrodos, valores, mapa, norma):
    """Los 19 electrodos sobre la cabeza. Entre uno y otro, el color se rellena suavemente."""
    p = np.array([LUGAR[e] for e in electrodos])
    g = np.linspace(-0.6, 0.6, 240)
    x, y = np.meshgrid(g, g)
    z = RBFInterpolator(p, valores, smoothing=1e-3)(np.column_stack([x.ravel(), y.ravel()])).reshape(x.shape)
    m = ax.imshow(z, extent=(-0.6, 0.6, -0.6, 0.6), origin="lower", cmap=mapa, norm=norma, interpolation="bilinear")
    m.set_clip_path(Circle((0, 0), 0.585, transform=ax.transData))
    ax.add_patch(Circle((0, 0), 0.585, fill=False, ec="#8a939c", lw=1.6))
    ax.plot([-0.08, 0, 0.08], [0.58, 0.66, 0.58], color="#8a939c", lw=1.6, solid_joinstyle="round")
    for s in (-1, 1):
        ax.plot([s * 0.585, s * 0.625, s * 0.63, s * 0.585], [0.1, 0.07, -0.07, -0.1], color="#8a939c", lw=1.6)
    ax.scatter(*p.T, s=9, color=TINTA, linewidths=0, alpha=0.75)
    ax.set(xlim=(-0.68, 0.68), ylim=(-0.62, 0.7), xticks=[], yticks=[], aspect="equal")
    ax.spines[:].set_visible(False)
    return m


def personas(res, p):
    """Cada punto es una persona, y su lugar es lo que dijo un modelo que no la vio."""
    v = res["preguntas"][PRINCIPAL]
    grupo = dict(zip(p.nombre, p.grupo))
    s = np.array(v["personas"]["puntaje"])
    g = np.array([grupo[n] for n in v["personas"]["nombre"]])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[2, 1], gridspec_kw={"wspace": 0.22})
    tope = np.abs(s).max() * 1.08
    a.axvspan(0, tope, color="#fef3ec", lw=0)
    a.axvspan(-tope, 0, color="#eef5fd", lw=0)
    a.axvline(0, color=SUAVE, lw=1)
    for i, c in enumerate(("A", "C")):
        x = np.sort(s[g == c])
        # Los que caen muy cerca se apilan, para que se vean todos.
        alto = np.zeros(len(x))
        for j in range(len(x)):
            usados = {alto[k] for k in range(j) if x[j] - x[k] < tope * 0.036}
            alto[j] = next(h for h in (0, 0.13, -0.13, 0.26, -0.26, 0.39, -0.39) if h not in usados)
        a.scatter(x, i + alto, s=62, color=COLOR[c], edgecolors="white", linewidths=1.2, zorder=3)
    a.set(xlim=(-tope, tope), ylim=(1.65, -0.65), xticks=[], title="Lo que dijo el modelo de cada persona")
    a.set_yticks([0, 1], [f"{GRUPOS[c]}\n{v['por_grupo'][k]['bien']} de {v['por_grupo'][k]['de']}" for c, k in (("A", 1), ("C", 0))])
    a.tick_params(length=0, axis="y", labelcolor=TINTA, labelsize=12.5)
    a.spines[["left", "bottom"]].set_visible(False)
    a.text(-tope * 0.98, 1.72, "← Dice sano", color=SUAVE, va="top")
    a.text(tope * 0.98, 1.72, "Dice alzhéimer →", color=SUAVE, va="top", ha="right")
    b.plot([0, 1], [0, 1], color=SUAVE, lw=1, ls=(0, (4, 3)))
    b.plot(v["roc"]["falsas_alarmas"], v["roc"]["detectados"], color=TINTA, lw=2.2)
    b.text(0.62, 0.54, "Por suerte", color=SUAVE, rotation=45, ha="center", va="center", rotation_mode="anchor", transform_rotates_text=True)
    b.text(0.98, 0.06, f"Área: {v['auc']:.2f}".replace(".", ","), ha="right", fontsize=14, fontweight="bold")
    b.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.03), aspect="equal", xlabel="Sanos señalados por error", ylabel="Alzhéimer detectado", title="Según dónde se ponga el límite")
    b.set_xticks([0, 0.5, 1], ["0 %", "50 %", "100 %"])
    b.set_yticks([0, 0.5, 1], ["0 %", "50 %", "100 %"])
    _guardar(fig, "personas.png")


def espectros(e, p):
    """Cuánta señal hay en cada frecuencia, en la parte de atrás de la cabeza."""
    x = e.potencia / e.potencia.sum(axis=2, keepdims=True)
    x = np.log10(x[:, [e.electrodos.index(n) for n in senal.ATRAS]]).mean(axis=1) * 10
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ve = (e.hz >= 2) & (e.hz <= 30)
    curvas = {c: np.percentile(x[p.grupo == c][:, ve], [25, 50, 75], axis=0) for c in "CFA"}
    piso, techo = min(v[0].min() for v in curvas.values()), max(v[2].max() for v in curvas.values())
    alto = techo - piso
    for n, (a, b) in senal.BANDAS.items():
        if a < 30:
            if n in ("Theta", "Beta"):
                ax.axvspan(a, b, color="#f4f6f8", lw=0)
            ax.text((max(a, 2) * b) ** 0.5, techo + alto * 0.07, n, ha="center", color=SUAVE)
    for c, (abajo, medio, arriba) in curvas.items():
        ax.fill_between(e.hz[ve], abajo, arriba, color=COLOR[c], alpha=0.13, lw=0)
        ax.plot(e.hz[ve], medio, color=COLOR[c], lw=2.4, label=GRUPOS[c])
    ax.set(xscale="log", xlim=(2, 30), ylim=(piso - alto * 0.03, techo + alto * 0.14), xlabel="Ondas por segundo (Hz)", ylabel="Parte del total, en decibelios")
    ax.set_xticks([2, 4, 8, 12, 20, 30], ["2", "4", "8", "12", "20", "30"])
    ax.minorticks_off()
    ax.grid(axis="y", color="#eceff2", lw=0.8)
    ax.set_axisbelow(True)
    h, n = ax.get_legend_handles_labels()
    ax.legend(h[::-1], n[::-1], frameon=False, loc="lower left")
    _guardar(fig, "espectros.png")


def cabezas(e, p, res):
    """Dónde cambia cada banda en las personas con alzhéimer, y cuánto separa cada electrodo por su cuenta."""
    b = np.log(senal.partes(e.hz, e.potencia))
    cambio = (np.exp(b[p.grupo == "A"].mean(axis=0) - b[p.grupo == "C"].mean(axis=0)) - 1) * 100
    tope = np.ceil(np.abs(cambio).max() / 10) * 10
    fig, ejes = plt.subplots(1, 6, figsize=(13, 3.1), gridspec_kw={"wspace": 0.08})
    for i, n in enumerate(senal.BANDAS):
        uno = _cabeza(ejes[i], e.electrodos, cambio[:, i], CAMBIO, TwoSlopeNorm(0, -tope, tope))
        ejes[i].set_title(n, loc="center")
    dos = _cabeza(ejes[5], e.electrodos, np.array(res["por_electrodo"]), AZULES, Normalize(0.5, 0.9))
    ejes[5].set_title("Cada electrodo solo", loc="center")
    c1 = fig.colorbar(uno, ax=ejes[:5], orientation="horizontal", fraction=0.06, pad=0.06, aspect=55)
    c1.set_label("Diferencia de las personas con alzhéimer frente a las sanas, en %")
    c2 = fig.colorbar(dos, ax=ejes[5], orientation="horizontal", fraction=0.06, pad=0.06, aspect=11, ticks=[0.5, 0.7, 0.9])
    c2.ax.set_xticklabels(["0,5", "0,7", "0,9"])
    c2.set_label("Área")
    for c in (c1, c2):
        c.outline.set_visible(False)
    _guardar(fig, "cabezas.png")


def dibujar(res):
    plt.switch_backend("agg")
    estilo()
    e, p = senal.cargar(), datos.personas()
    personas(res, p)
    espectros(e, p)
    cabezas(e, p, res)
    print(f"Figuras en {FIGURAS}")
