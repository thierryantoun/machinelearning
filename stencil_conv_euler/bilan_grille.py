"""Bilan de la recherche d'hyperparamètres (grille_hyper.txt) : précision / coût de chaque configuration.

Lit tous les losses_dv*_b*_l*.txt du dossier, et pour chaque run :
  - coût      : nombre de paramètres, calculé avec P, Q de network_parameters (mêmes que training.py) ;
  - précision : meilleur critère val (lambda_phys * loss_phys + lambda_hf * loss_hf), celui qui pilote la sauvegarde ;
  - loss_pos val à l'epoch de ce meilleur critère, et dernière epoch atteinte (run fini ou non).
Affiche le tableau trié par critère, marque le front de Pareto (aucune autre config à la fois moins chère et plus
précise), et trace critère val vs nombre de paramètres dans bilan_grille.png.

Second coût, le temps d'un bloc du réseau à l'inférence (bloc de loss.py, batch_size états), mesuré par
bench_step.py en mode BENCH_BLOC=1, une config à la fois, SUR LE GPU (nœud de calcul, pas la frontale) :
  --temps : mesure les configs absentes de temps_bloc.txt et les y ajoute (cache, relançable) ;
  sans --temps, temps_bloc.txt est lu s'il existe. Avec des temps, la figure a un second panneau (critère vs temps).

Usage : python bilan_grille.py [dossier] [--temps]   (dossier par défaut : le dossier courant)
"""
import glob
import os
import re
import subprocess
import sys

# le bilan lui-même tourne sur CPU : sinon l'import de network_parameters (jax) préalloue 75 % du GPU et les mesures
# bench_step.py lancées en sous-processus n'ont plus de mémoire (cublas). Les sous-processus retrouvent le réglage d'origine
_JAX_PLATFORMS_ORIG = os.environ.get("JAX_PLATFORMS")
os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from network_parameters import P, Q, lambda_phys, lambda_hf, batch_size

batch_size = int(os.environ.get("BENCH_BATCH", batch_size))   # comme bench_step.py (BENCH_BATCH=8 : test local léger)

ARGS    = [a for a in sys.argv[1:] if not a.startswith("--")]
DOSSIER = ARGS[0] if ARGS else "."
MESURER = "--temps" in sys.argv
MOTIF   = re.compile(r"losses_dv(\d+)_b(\d+)_l(\d+)\.txt$")
CACHE   = os.path.join(DOSSIER, "temps_bloc.txt")   # lignes "dv nb nl ms"
BENCH   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_step.py")


def lire_cache():
    temps = {}
    if os.path.exists(CACHE):
        for l in open(CACHE):
            if l.strip():
                dv, nb, nl, ms = l.split()
                temps[(int(dv), int(nb), int(nl))] = float(ms)
    return temps


def mesurer_temps(dv, nb, nl):
    "Lance bench_step.py en mode BENCH_BLOC pour une config ; renvoie le temps d'un bloc en ms (None si échec)."
    env = dict(os.environ, DV=str(dv), N_BLOCKS=str(nb), N_LIFT=str(nl), BENCH_BLOC="1")
    if _JAX_PLATFORMS_ORIG is None:       # la mesure se fait sur le GPU, pas sur le CPU imposé au bilan
        env.pop("JAX_PLATFORMS")
    else:
        env["JAX_PLATFORMS"] = _JAX_PLATFORMS_ORIG
    res = subprocess.run([sys.executable, BENCH, str(batch_size)], env=env, capture_output=True, text=True,
                         cwd=os.path.dirname(BENCH))
    m = re.search(r"TEMPS_BLOC_MS (\S+)", res.stdout)
    if m is None:
        print(f"  échec de la mesure dv{dv} b{nb} l{nl} :\n{res.stderr[-1500:]}")
        return None
    return float(m.group(1))


def n_params(dv, nb, nl):
    "Même compte que model.init : liftings + blocs + projection."
    w = dv // nl
    return dv * (3 * (P + Q + 1) + 1) + nb * (w * w + w) + 3 * w + 3


def lire(chemin):
    "Colonnes du fichier de losses (en-tête écrit par training.py) -> dict nom -> tableau."
    with open(chemin) as f:
        entete = f.readline().split()
        lignes = [l.split() for l in f if l.strip()]
    if not lignes:
        return None
    data = np.array(lignes, dtype=float)
    return {nom: data[:, i] for i, nom in enumerate(entete)}


runs = []
for chemin in sorted(glob.glob(os.path.join(DOSSIER, "losses_dv*_b*_l*.txt"))):
    dv, nb, nl = map(int, MOTIF.search(chemin).groups())
    d = lire(chemin)
    if d is None:
        print(f"(vide, ignoré) {os.path.basename(chemin)}")
        continue
    crit = lambda_phys * d["val_loss_phys"] + lambda_hf * d["val_loss_hf"]
    crit = np.where(np.isfinite(crit), crit, np.inf)
    i = int(np.argmin(crit))
    runs.append(dict(dv=dv, nb=nb, nl=nl, w=dv // nl, params=n_params(dv, nb, nl),
                     crit=float(crit[i]), pos=float(d["val_loss_pos"][i]),
                     epoch_best=int(d["epoch"][i]), epoch_fin=int(d["epoch"][-1])))

if not runs:
    sys.exit(f"Aucun losses_dv*_b*_l*.txt dans {os.path.abspath(DOSSIER)}")

# temps d'un bloc : cache, complété par les mesures manquantes avec --temps
temps = lire_cache()
if MESURER:
    manquants = [r for r in runs if (r["dv"], r["nb"], r["nl"]) not in temps]
    print(f"Mesure du temps d'un bloc pour {len(manquants)} config(s) (batch de {batch_size} états)...")
    for r in manquants:
        cle = (r["dv"], r["nb"], r["nl"])
        ms = mesurer_temps(*cle)
        if ms is not None:
            temps[cle] = ms
            with open(CACHE, "a") as f:
                f.write(f"{r['dv']} {r['nb']} {r['nl']} {ms:.6f}\n")
            print(f"  dv{r['dv']} b{r['nb']} l{r['nl']} : {ms:.3f} ms")
for r in runs:
    r["ms"] = temps.get((r["dv"], r["nb"], r["nl"]), np.nan)
AVEC_TEMPS = any(np.isfinite(r["ms"]) for r in runs)


def marquer_pareto(cout, cle):
    "r[cle] = True si r est sur le front (cout, critère) : il bat le meilleur critère des configs moins chères."
    meilleur = np.inf
    for r in sorted([r for r in runs if np.isfinite(r[cout])], key=lambda r: (r[cout], r["crit"])):
        r[cle] = r["crit"] < meilleur
        meilleur = min(meilleur, r["crit"])


for r in runs:
    r["pareto"] = r["pareto_t"] = False
marquer_pareto("params", "pareto")
marquer_pareto("ms", "pareto_t")

print(f"\n{len(runs)} runs, fenêtre P+Q+1 = {P + Q + 1}, critère = {lambda_phys:g} * phys + {lambda_hf:g} * hf "
      f"(* = front de Pareto en paramètres, + = en temps d'un bloc)\n")
print(f"{'':3}{'dv':>4} {'blocs':>5} {'n_lift':>6} {'w':>4} {'params':>10} {'ms/bloc':>8} {'critère val':>12} "
      f"{'loss_pos':>10} {'epoch best':>10} {'epoch fin':>9}")
for r in sorted(runs, key=lambda r: r["crit"]):
    marque = ("*" if r["pareto"] else " ") + ("+" if r["pareto_t"] else " ")
    ms = f"{r['ms']:8.3f}" if np.isfinite(r["ms"]) else f"{'—':>8}"
    print(f"{marque:3}{r['dv']:>4} {r['nb']:>5} {r['nl']:>6} {r['w']:>4} {r['params']:>10,} {ms} "
          f"{r['crit']:>12.6f} {r['pos']:>10.4f} {r['epoch_best']:>10} {r['epoch_fin']:>9}")

# ------------------------------------------------------------------ figure
# couleur = n_lift (ordre catégoriel fixe), forme = nombre de blocs (codage secondaire, pas seulement la couleur)
COULEURS = {1: "#257de0", 2: "#f47230", 4: "#00b894", 8: "#f2a600"}
FORMES   = {4: "o", 8: "s"}
TEXTE, GRILLE = "#1f1f1f", "#d9d9d9"

def panneau(ax, cout, cle_front, xlabel):
    "Critère val vs un coût (params ou ms), front de Pareto de ce coût."
    pts = [r for r in runs if np.isfinite(r["crit"]) and np.isfinite(r[cout])]
    for nl in sorted({r["nl"] for r in pts}):
        for nb in sorted({r["nb"] for r in pts}):
            sel = [r for r in pts if r["nl"] == nl and r["nb"] == nb]
            if sel:
                ax.scatter([r[cout] for r in sel], [r["crit"] for r in sel], s=64,
                           color=COULEURS.get(nl, "#7f7f7f"), marker=FORMES.get(nb, "D"),
                           edgecolor="white", linewidth=2, zorder=3, label=f"n_lift = {nl}, {nb} blocs")
    front = sorted([r for r in pts if r[cle_front]], key=lambda r: r[cout])
    if front:
        ax.step([r[cout] for r in front], [r["crit"] for r in front], where="post",
                color="#7f7f7f", linewidth=2, zorder=2, label="front de Pareto")
        for r in front:   # étiquettes seulement sur le front
            ax.annotate(f"dv{r['dv']} b{r['nb']} l{r['nl']}", (r[cout], r["crit"]), xytext=(6, 6),
                        textcoords="offset points", fontsize=8, color=TEXTE)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel, color=TEXTE)
    ax.grid(True, which="major", color=GRILLE, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


if AVEC_TEMPS:
    fig, (ax, ax_t) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    panneau(ax_t, "ms", "pareto_t", f"temps d'un bloc du réseau (ms, batch de {batch_size})")
else:
    fig, ax = plt.subplots(figsize=(8, 5.5))
panneau(ax, "params", "pareto", "nombre de paramètres")
ax.set_ylabel("meilleur critère val (phys + hf)", color=TEXTE)
ax.legend(fontsize=8, frameon=False, loc="upper right")
fig.suptitle(f"Précision / coût — fenêtre de {P + Q + 1} cellules", color=TEXTE)
fig.tight_layout()
sortie = os.path.join(DOSSIER, "bilan_grille.png")
fig.savefig(sortie, dpi=150)
print(f"\nFigure : {sortie}")
