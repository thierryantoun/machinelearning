import os
# autotuning XLA réactivé (niveau par défaut) : avec le niveau 0, cuDNN prend un algorithme de conv
# par défaut, potentiellement bien plus lent ; remettre la ligne ci-dessous si la compilation pose problème
# os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"
from functools import partial

import jax
import jax.numpy as jnp
from jax import random
import optax
import pickle
import math
import numpy as np
from network_parameters import (
    MODEL, PAS_PAR_EPOCH, N_VAL_TRAJ, MULTIPLE_STEPS, batch_size, nb_epoch, x, SOLVER, NEW_STAGE, LAMBDA, a, P, Q,
    ONPOLICY_ENABLED, ONPOLICY_TRAJ, ONPOLICY_MAX_STEPS, ONPOLICY_DEPTHS_PER_TRAJ, ONPOLICY_REGEN_EVERY,
    EPS_ADMISSIBLE,
)
from initial_data import generate_initial_data, generate_initial_data_euler, ic_types_euler, keys_non_constantes
from cas_difficiles import generer_validation, FAMILLES
from euler_solver import primitives, gamma
from loss import model, loss_fn, make_train_step, predict_F, V_max, R_max, normalise, T_bloc, T_cfl, bloc
from network_parameters import lambda_phys, lambda_hf

if SOLVER == "advection":
    from advection_solver import advection_solver as _solver
elif SOLVER == "burgers":
    from burgers_solver import burgers_solver as _solver
else:
    from euler_solver import euler_solver as _solver

print(jax.devices())
print(f"Modèle : {MODEL}")

dx = x[1] - x[0]

# recherche d'hyperparamètres : si DV, N_BLOCKS ou N_LIFT est défini (network.py), les sorties sont suffixées par la
# configuration -> plusieurs runs dans le même dossier ne s'écrasent pas. Sinon, noms inchangés.
TAG = (f"_dv{model.dv}_b{model.n_blocks}_l{model.n_lift}"
       if any(v in os.environ for v in ("DV", "N_BLOCKS", "N_LIFT")) else "")
# PAS_PAR_EPOCH (variable d'environnement) : pas par epoch propre à la config, pour des runs à temps d'entraînement égal.
# Ajouté au suffixe -> ne reprend pas un checkpoint de la même config entraînée avec un autre nombre de pas
if "PAS_PAR_EPOCH" in os.environ:
    PAS_PAR_EPOCH = int(os.environ["PAS_PAR_EPOCH"])
    TAG += f"_pas{PAS_PAR_EPOCH}"
print(f"Pas par epoch : {PAS_PAR_EPOCH}")
print(f"Réseau : dv={model.dv}, n_blocks={model.n_blocks}, n_lift={model.n_lift} (blocs de largeur {model.dv // model.n_lift})")

# noms séparés par solveur : les poids Burgers n'ont pas la même forme, et ne sont pas écrasés
CHECKPOINT_PATH = f"checkpoint_{MODEL}_{SOLVER}{TAG}.pkl"
CHECKPOINT_EVERY = 50   # epochs entre deux checkpoints ; multiple de 10 (la sauvegarde se fait dans le bloc d'évaluation, epoch % 10 == 0)
PARAMS_PATH     = f"params_{MODEL}_{SOLVER}{TAG}.pkl"

key = random.PRNGKey(0)
key_init, key_train, key_val = random.split(key, 3)

# réseau CFL pré-entraîné (cfl/training_cfl.py), gelé : chaque bloc dure T = T_cfl(params_cfl, u),
# durée prédite pour que l'onde la plus rapide parcoure LAMBDA cellules.
PARAMS_CFL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cfl", "params_cfl.pkl")
with open(PARAMS_CFL_PATH, "rb") as f:
    params_cfl = pickle.load(f)
print(f"Params CFL (gelés) chargés depuis {PARAMS_CFL_PATH}")

N_VAL      = N_VAL_TRAJ * MULTIPLE_STEPS

# calcul stencil max sur tout le jeu de données pour savoir quelles valeurs prendre pour p et q
# vitesses normalisées par le V du début du bloc : dans [-1, 1] au début, peuvent dépasser à la fin
def wave_speeds(U, V):
    rho, u, p = primitives(normalise(U, V, 1.0))   # u et c ne dépendent pas de R
    c = jnp.sqrt(gamma * p / rho)
    return jnp.min(u - c), jnp.max(u + c)

def generate_trajectory(key):
    "Trajectoire de MULTIPLE_STEPS blocs en vraies valeurs, chacun integre sur T = T_cfl(params_cfl, u)."
    return trajectoire(generate_initial_data_euler(key))

def trajectoire(u0):
    "MULTIPLE_STEPS blocs du vrai solveur depuis l'état u0 (3, n)."
    def run_chunk(u, _):
        V = V_max(u)
        T = T_cfl(params_cfl, u)
        u_next, _, _ = _solver(u, T)
        return u_next, (u, u_next, T, wave_speeds(u_next, V))

    _, (u0s, u_finals, ts, speeds) = jax.lax.scan(run_chunk, u0, None, length=MULTIPLE_STEPS)
    return u0s, u_finals, ts, speeds


def admissible(U):
    """Etat (3, n) gardé : tout fini (NaN -> False), rho > EPS_ADMISSIBLE et p > EPS_ADMISSIBLE partout.
    Seuil absolu et non relatif à la CI : une double détente exacte peut descendre sous min(CI).
    Sous le seuil, p/rho et m/rho deviennent du bruit vis-à-vis de l'erreur du réseau : V_max peut
    exploser, ce qui fausse la normalisation et T_bloc de tout l'état et ralentit le solveur."""
    rho, _, p = primitives(U)
    return (jnp.all(jnp.isfinite(U))
            & jnp.all(rho > EPS_ADMISSIBLE)
            & jnp.all(p > EPS_ADMISSIBLE))


# par morceaux de CHUNK_ONPOLICY trajectoires : en un seul vmap, chaque couche du réseau déroulé produit un tenseur
# (ONPOLICY_TRAJ, n, dv) (43 Go à 150 000 trajectoires), plus all_states (ONPOLICY_TRAJ, MAX_STEPS+1, 3, n) -> OOM.
# Clés et profondeurs tirées pour toutes les trajectoires avant découpage : mêmes paires qu'en un seul vmap
CHUNK_ONPOLICY = 10000

def generate_onpolicy_pairs(key, params):
    key_ic, key_depth = random.split(key)
    keys_ic = random.split(key_ic, ONPOLICY_TRAJ)
    r = random.uniform(key_depth, (ONPOLICY_TRAJ, ONPOLICY_DEPTHS_PER_TRAJ))
    morceaux = [_onpolicy_chunk(keys_ic[i:i + CHUNK_ONPOLICY], r[i:i + CHUNK_ONPOLICY], params)
                for i in range(0, ONPOLICY_TRAJ, CHUNK_ONPOLICY)]
    u0s_corrupted, u_finals_true, last_states, fail, ic_info = jax.tree_util.tree_map(
        lambda *xs: jnp.concatenate(xs, axis=0), *morceaux)
    return u0s_corrupted, u_finals_true, jnp.sum(fail), jnp.mean(ic_info["n_valid"]), last_states, fail, ic_info


@jax.jit
def _onpolicy_chunk(keys_ic, r, params):
    n_traj = keys_ic.shape[0]
    ics = jax.vmap(generate_initial_data_euler)(keys_ic)  # (n_traj, 3, n)
    ic_riemann, ic_types = jax.vmap(ic_types_euler)(keys_ic)  # (ONPOLICY_TRAJ,), (ONPOLICY_TRAJ, 3)

    def rollout_model(u0):
        def body(u, _):
            u_next, _ = bloc(params, params_cfl, u)   # un bloc du réseau en vraies valeurs (normalisation par V incluse)
            return u_next, u_next
        _, states = jax.lax.scan(body, u0, None, length=ONPOLICY_MAX_STEPS)
        return jnp.concatenate([u0[None], states], axis=0)  # (ONPOLICY_MAX_STEPS+1, 3, n), indice 0 = IC

    all_states = jax.vmap(rollout_model)(ics)  # (ONPOLICY_TRAJ, ONPOLICY_MAX_STEPS+1, 3, n)

    # pas de principe du maximum pour Euler (les chocs créent des extrema) : on tronque la
    # trajectoire avant le 1er état non admissible (rho ou p sous EPS_ADMISSIBLE, ou NaN),
    # où le relabelling serait mal conditionné ou indéfini
    ok = jax.vmap(jax.vmap(admissible))(all_states)  # (ONPOLICY_TRAJ, MAX_STEPS+1)
    ok = jnp.concatenate([ok, jnp.zeros((ok.shape[0], 1), bool)], axis=1)
    n_valid = jnp.argmin(ok, axis=1)                                    # 1er état non admissible, >= 1 (IC ok)

    depths = jnp.floor(r * n_valid[:, None]).astype(jnp.int32)          # dans [0, n_valid)
    gather_traj = jax.vmap(lambda states, ds: states[ds])  # (max_steps+1,3,n),(k,) -> (k,3,n)
    u0s_corrupted = jax.lax.stop_gradient(gather_traj(all_states, depths))  # (ONPOLICY_TRAJ, k, 3, n)
    u0s_corrupted = u0s_corrupted.reshape(-1, *u0s_corrupted.shape[-2:])    # (ONPOLICY_TRAJ*k, 3, n)

    def relabel(u):
        u_true_next, _, _ = _solver(u, T_cfl(params_cfl, u))
        return u_true_next

    u_finals_true = jax.vmap(relabel)(u0s_corrupted)

    # diagnostic : dernier état admissible de chaque trajectoire. Pour celles qui ratent, c'est
    # l'état dont le pas suivant du réseau n'est plus admissible ; pour les saines, l'état final
    fail = n_valid <= ONPOLICY_MAX_STEPS
    last_states = jax.lax.stop_gradient(all_states[jnp.arange(n_traj), n_valid - 1])  # (n_traj, 3, n)

    ic_info = {"riemann": ic_riemann, "types": ic_types, "n_valid": n_valid}
    return u0s_corrupted, u_finals_true, last_states, fail, ic_info


@jax.jit
def relabel_batch(us):
    "Cibles du vrai solveur sur T_cfl(params_cfl, u) pour un lot d'états (N, 3, n)."
    return jax.vmap(lambda u: _solver(u, T_cfl(params_cfl, u))[0])(us)


def print_memoire(etiquette):
    """Pic de mémoire GPU réellement utilisé par JAX depuis le lancement (nvidia-smi montre la préallocation
    de 75 %, pas l'usage). memory_stats() vaut None sur CPU : rien n'est affiché."""
    mem = jax.devices()[0].memory_stats() or {}
    if "bytes_limit" in mem:
        print(f"  Mémoire GPU ({etiquette}) : pic {mem['peak_bytes_in_use'] / 2**30:.2f} Go / {mem['bytes_limit'] / 2**30:.2f} Go "
              f"({100 * mem['peak_bytes_in_use'] / mem['bytes_limit']:.1f} %), en cours {mem['bytes_in_use'] / 2**30:.2f} Go, "
              f"batch_size={batch_size}, N_VAL_TRAJ={N_VAL_TRAJ}")


# génération par morceaux : le solveur vmappé sur toutes les trajectoires d'un coup a des temporaires ~ N_TRAJ
# (OOM au-delà de quelques 1e5) ; par morceaux, le pic de la génération ne dépend que de CHUNK_TRAJ.
# Mêmes clés -> mêmes données qu'en un seul vmap
CHUNK_TRAJ = 50000
_generate_chunk = jax.jit(jax.vmap(generate_trajectory))

def generate_trajectories(keys):
    morceaux = [_generate_chunk(keys[i:i + CHUNK_TRAJ]) for i in range(0, keys.shape[0], CHUNK_TRAJ)]
    return jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *morceaux)


key_train, key_traj_train, key_traj_val = random.split(key_train, 3)

# Apprentissage en ligne : pas de jeu d'entraînement stocké. Chaque pas génère un batch neuf (batch_size paires :
# batch_size // MULTIPLE_STEPS CI, MULTIPLE_STEPS blocs du vrai solveur chacune), l'utilise une fois et le jette.
# Une "epoch" = PAS_PAR_EPOCH pas : unité des logs, du cosine, des checkpoints.
# CI entièrement constantes (rho, m et E constants : loss nulle, aucun signal) écartées comme keys_non_constantes : on tire
# 2x plus de CI et on garde les premières non constantes (taille fixe sous jit). Validation : jeu fixe généré une fois.
assert batch_size % MULTIPLE_STEPS == 0, "batch_size doit être un multiple de MULTIPLE_STEPS"
assert not ONPOLICY_ENABLED, "on-policy pas encore adapté à l'apprentissage en ligne"

def generate_batch(key):
    "Batch neuf de batch_size paires (u0, u_final), (batch_size, 3, n) chacune, sans CI constante."
    n_ci = batch_size // MULTIPLE_STEPS
    cis  = jax.vmap(generate_initial_data_euler)(random.split(key, 2 * n_ci))          # (2 n_ci, 3, n)
    ok   = jnp.any(jnp.max(cis, axis=-1) - jnp.min(cis, axis=-1) > 0, axis=1)           # au moins une variable non constante
    cis  = cis[jnp.nonzero(ok, size=n_ci, fill_value=jnp.argmax(ok))[0]]                # (n_ci, 3, n) ; manque : 1re non constante
    u0s, ufs, _, _ = jax.vmap(trajectoire)(cis)
    return u0s.reshape(-1, 3, x.shape[0]), ufs.reshape(-1, 3, x.shape[0])

# validation = cas difficiles (blast, Riemann fort, proche du vide, collision de chocs ; cas_difficiles.py), fixe :
# sélection des meilleurs paramètres sur ces cas. La loss "Train" (batchs neufs) suit la distribution d'entraînement
u0s_validation, _, familles_validation = generer_validation(key_traj_val, N_VAL_TRAJ)
# cas_difficiles.py donne des cibles à T_bloc : recalculées à T_cfl(params_cfl, u), par morceaux de CHUNK_TRAJ (mémoire)
u_finals_validation = jnp.concatenate([relabel_batch(u0s_validation[i:i + CHUNK_TRAJ])
                                       for i in range(0, u0s_validation.shape[0], CHUNK_TRAJ)], axis=0)
ts_validation = jax.vmap(lambda u: T_cfl(params_cfl, u))(u0s_validation)
r_validation  = ts_validation / jax.vmap(T_bloc)(u0s_validation)
print_memoire("après génération de la validation")
print(f"Validation : {u0s_validation.shape[0]} paires de cas difficiles, "
      + ", ".join(f"{nom} {int(jnp.sum(familles_validation == i))}" for i, nom in enumerate(FAMILLES)))

speeds_traj_val = jax.vmap(wave_speeds)(u_finals_validation, jax.vmap(V_max)(u0s_validation))
a_min = float(jnp.min(speeds_traj_val[0]))
a_max = float(jnp.max(speeds_traj_val[1]))
# estimation grossière (vitesse de fin de bloc sur tout le bloc, durée r * T_bloc) ; mesure_Q.py est plus précis
cellules = math.ceil(float(jnp.max(jnp.maximum(-speeds_traj_val[0], speeds_traj_val[1]) * r_validation)) * LAMBDA)
print(f"Vitesses normalisées en fin de bloc (validation) : a_min={a_min:.4f}, a_max={a_max:.4f}, lambda={LAMBDA:g} "
      f"-> {cellules} cellules de chaque côté, MARGE={cellules - LAMBDA:g} cellules (réseau : Q={Q})")

n_batches     = PAS_PAR_EPOCH
n_batches_val = max(1, u0s_validation.shape[0] // batch_size)
print(f"Apprentissage en ligne : {n_batches} pas par epoch x {batch_size} paires neuves = {n_batches * batch_size} paires par epoch")

# Diagnostic : T = T_cfl = r * T_bloc ; T * V0 / dx = LAMBDA * r varie selon l'état (V0 = V_max du début du bloc)
print(f"T_batch (validation): min={ts_validation.min():.6f}, max={ts_validation.max():.6f}, mean={ts_validation.mean():.6f}")
print(f"dx = {dx:.6f}")
print(f"r = T_cfl / T_bloc (validation) : min={r_validation.min():.4f}, max={r_validation.max():.4f}, mean={r_validation.mean():.4f} "
      f"-> T * V0 / dx = LAMBDA * r dans [{LAMBDA * r_validation.min():.2f}, {LAMBDA * r_validation.max():.2f}]")

# optimiseur
PEAK_LR       = 5e-4
WARMUP_EPOCHS = 5
MIN_LR        = 1e-6   # LR final du cosine decay : warmup puis cosinus de PEAK_LR à MIN_LR sur nb_epoch epochs depuis le début du stage
RESUME_LR     = None   # LR d'un nouveau stage (NEW_STAGE) ; None = PEAK_LR
WEIGHT_DECAY  = 1e-3

optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.inject_hyperparams(optax.adamw)(learning_rate=PEAK_LR, weight_decay=WEIGHT_DECAY),
)
train_step = make_train_step(optimizer)


def set_lr(opt_state, lr):
    "Écrit le LR dans l'état de inject_hyperparams (2e élément du chain)."
    opt_state[1].hyperparams["learning_rate"] = jnp.asarray(lr, dtype=jnp.float32)
    return opt_state


@partial(jax.jit, static_argnames=("n_batches_epoch",))
def run_epoch(params, opt_state, key, n_batches_epoch):
    """Une epoch entière compilée en un seul scan (pas d'aller-retour host/device par batch).
    En ligne : chaque pas génère son batch neuf (generate_batch, clé propre) puis fait le pas d'entraînement.
    Renvoie aussi, pour chaque pas, saute (1 si loss ou gradient non fini, mise à jour sautée) et la clé de son batch,
    pour pouvoir regénérer et examiner un batch pathologique."""
    def body(carry, k):
        params, opt_state = carry
        u0s, ufs = generate_batch(k)
        params, opt_state, saute = train_step(params, params_cfl, opt_state, u0s, ufs)
        return (params, opt_state), (saute, k)

    (params, opt_state), (sautes, cles) = jax.lax.scan(body, (params, opt_state), random.split(key, n_batches_epoch))
    return params, opt_state, sautes, cles


_generate_batch_jit = jax.jit(generate_batch)

def eval_losses_en_ligne(params, key, n_batches_eval):
    "Moyenne des métriques de loss_fn sur n_batches_eval batches neufs (suivi de la loss d'entraînement en ligne)."
    totals = None
    for i in range(n_batches_eval):
        u0s, ufs = _generate_batch_jit(random.fold_in(key, i))
        _, aux = loss_fn(params, params_cfl, u0s, ufs)
        totals = {k: 0.0 for k in aux} if totals is None else totals
        for k, v in aux.items():
            totals[k] += v
    return {k: v / n_batches_eval for k, v in totals.items()}


IC_NOMS = ["sinus", "gaussiennes", "polynomes", "constante", "rampe",
           "marches", "creneau", "riemann", "sinus_hf", "champ_gaussien"]


def print_echecs_par_type(fail, info):
    """Taux d'échec on-policy par catégorie de CI. Hors Riemann commun, une trajectoire compte
    dans le type t si au moins une des variables (rho, u, p) est de type t."""
    riemann, types, n_valid = info["riemann"], info["types"], info["n_valid"]
    taux_global = float(jnp.mean(fail))
    print(f"           Échecs par type de CI (taux global {100 * taux_global:.1f} %, "
          f"dont {int(jnp.sum(fail & (n_valid == 1)))} dès le 1er pas) :")
    categories = [("Riemann commun", riemann)] + [
        (nom, ~riemann & jnp.any(types == t, axis=1)) for t, nom in enumerate(IC_NOMS)]
    for nom, mask in categories:
        n_cat = int(jnp.sum(mask))
        if n_cat == 0:
            continue
        n_fail = int(jnp.sum(fail & mask))
        n_fail_1 = int(jnp.sum(fail & mask & (n_valid == 1)))
        print(f"             {nom:15s} : {n_fail:5d}/{n_cat:5d} = {100 * n_fail / n_cat:5.1f} %"
              f"  (1er pas : {n_fail_1})")


def eval_losses(params, u0s, u_finals, n_batches_eval):
    "Moyenne des métriques de loss_fn (dict aux) sur n_batches_eval batches."
    totals = None
    for i in range(n_batches_eval):
        sl = slice(i * batch_size, (i + 1) * batch_size)
        _, aux = loss_fn(params, params_cfl, u0s[sl], u_finals[sl])
        if totals is None:
            totals = {k: 0.0 for k in aux}
        for k, v in aux.items():
            totals[k] += v
    return {k: v / n_batches_eval for k, v in totals.items()}


# diagnostic seul (hors gradient, loss inchangée) : cellules où la prédiction d'un bloc sort du domaine physique,
# même calcul de u_pred que _loss_stencil_conv1D. p < 0 compté là où rho > 0 (q = rho p / (gamma - 1) < 0)
@jax.jit
def _non_physique(params, params_cfl, u0s):
    r_pred = jax.vmap(lambda u: T_cfl(params_cfl, u) / T_bloc(u))(u0s)
    Vs, Rs = jax.vmap(V_max)(u0s), jax.vmap(R_max)(u0s)
    u0s    = jax.vmap(normalise)(u0s, Vs, Rs)
    F_pred = jax.vmap(lambda u: predict_F(params, u))(u0s)
    u_pred = u0s - LAMBDA * r_pred.reshape(-1, 1, 1) * (F_pred - jnp.roll(F_pred, 1, axis=-1))
    rho, q = u_pred[:, 0], u_pred[:, 0] * u_pred[:, 2] - 0.5 * u_pred[:, 1]**2
    rho_neg, p_neg = rho < 0, (rho > 0) & (q < 0)
    return jnp.sum(rho_neg), jnp.sum(p_neg), jnp.sum(jnp.any(rho_neg | p_neg, axis=-1))

def print_non_physique(params, u0s, n_batches_eval, etiquette):
    n_rho, n_p, n_ci = 0, 0, 0
    for i in range(n_batches_eval):
        sl = slice(i * batch_size, (i + 1) * batch_size)
        a, b, c = _non_physique(params, params_cfl, u0s[sl])
        n_rho, n_p, n_ci = n_rho + int(a), n_p + int(b), n_ci + int(c)
    print(f"  {etiquette} non physique : rho<0 dans {n_rho} cellules, p<0 dans {n_p} cellules "
          f"(sur {n_batches_eval * batch_size} × {u0s.shape[-1]}), {n_ci} CI touchées")


if os.path.exists(CHECKPOINT_PATH):
    with open(CHECKPOINT_PATH, "rb") as f:
        ckpt = pickle.load(f)
    params        = ckpt["params"]

    # opt_state absent ou de structure différente (anciens checkpoints adamw + cosine) -> reprise à froid
    opt_state = optimizer.init(params)
    if jax.tree_util.tree_structure(ckpt.get("opt_state")) == jax.tree_util.tree_structure(opt_state):
        opt_state = ckpt["opt_state"]
    else:
        print("⚠️  opt_state absent ou incompatible avec l'optimiseur actuel, réinitialisation (reprise à froid).")

    lr_current = ckpt.get("lr_current", PEAK_LR)   # reprise simple : on garde le LR courant

    start_epoch   = ckpt["epoch"] + 1
    losses_training   = ckpt["losses_training"]
    losses_validation = ckpt["losses_validation"]
    best_params   = ckpt["best_params"]

    if NEW_STAGE:
        # nouveau stage : on repart des meilleurs poids, avec un LR neuf (warmup compris) et un Adam réinitialisé
        params            = best_params
        opt_state         = optimizer.init(params)
        lr_current        = RESUME_LR if RESUME_LR is not None else PEAK_LR
        best_val          = float("inf")
        epochs_no_improve = 0
        print(f"Reprise depuis l'epoch {start_epoch} — NOUVEAU STAGE : meilleurs poids, Adam réinitialisé, "
              f"LR → {lr_current:.2e} après warmup ; best_val réinitialisé (ancien : {ckpt['best_val']:.6f})")
    else:
        best_val          = ckpt["best_val"]
        epochs_no_improve = ckpt["epochs_no_improve"]
        print(f"Reprise depuis l'epoch {start_epoch} (meilleure val: {best_val:.6f})")
else:
    params = model.init(key_init, jnp.ones((3, x.shape[0])))  # (rho, m, E), (3, n)
    opt_state = optimizer.init(params)
    start_epoch = 0
    losses_training, losses_validation = [], []
    best_val = float("inf")
    best_params = params
    epochs_no_improve = 0
    lr_current = PEAK_LR
    loss0, _ = loss_fn(params, params_cfl, *_generate_batch_jit(key_traj_train))
    print(f"[init] loss={loss0:.6f}")

print(f"Nombre de paramètres : {sum(p.size for p in jax.tree_util.tree_leaves(params)):,}")

if ONPOLICY_ENABLED:
    print(f"Model-in-the-loop actif : {ONPOLICY_TRAJ} trajectoires on-policy, "
          f"profondeur max {ONPOLICY_MAX_STEPS}, régénérées tous les {ONPOLICY_REGEN_EVERY} epoch(s).")

u0s_onpolicy = None   # dernières paires on-policy générées, pour le diagnostic

# losses toutes les 10 epochs, écrasé à chaque training (colonnes séparées par des tabulations, pour tracer)
LOSS_LOG_PATH = f"losses{TAG}.txt"
# pas sautés (loss ou gradient non fini) : epoch, indice du pas, clé du batch (regénérable par generate_batch)
SAUTES_PATH = f"pas_sautes{TAG}.txt"
open(SAUTES_PATH, "w").close()
n_sautes_total = 0
loss_log = open(LOSS_LOG_PATH, "w")

# warmup au début d'un entraînement neuf ou d'un nouveau stage ; pas de warmup pour une simple reprise
warmup_start = start_epoch if (start_epoch == 0 or NEW_STAGE) else None
# début du stage : origine du warmup et du cosine ; une simple reprise continue le cosine du stage en cours
debut_stage = start_epoch if warmup_start is not None else ckpt.get("debut_stage", start_epoch)

def lr_cosine(epoch):
    "warmup linéaire sur WARMUP_EPOCHS, puis cosinus de lr_current (pic du stage) à MIN_LR à l'epoch debut_stage + nb_epoch"
    s = epoch - debut_stage
    if warmup_start is not None and s < WARMUP_EPOCHS:
        return lr_current * (s + 1) / WARMUP_EPOCHS
    frac = min(1.0, (s - WARMUP_EPOCHS) / max(1, nb_epoch - WARMUP_EPOCHS))
    return MIN_LR + 0.5 * (lr_current - MIN_LR) * (1.0 + math.cos(math.pi * frac))

for epoch in range(start_epoch, debut_stage + nb_epoch):   # nb_epoch : durée du stage (fin du cosine)
    # (on-policy : à réintégrer dans la génération en ligne ; désactivé, cf. assert plus haut)
    lr_epoch = lr_cosine(epoch)
    opt_state = set_lr(opt_state, lr_epoch)

    # clé propre à l'epoch (fold_in) : une reprise à l'epoch k régénère d'autres batchs que l'epoch 0, jamais les mêmes
    params, opt_state, sautes, cles = run_epoch(params, opt_state, random.fold_in(key_traj_train, epoch), n_batches)
    sautes = np.asarray(sautes)
    if sautes.any():   # batchs à loss ou gradient non fini : mise à jour sautée ; clés gardées pour regénérer le batch
        n_sautes_total += int(sautes.sum())
        with open(SAUTES_PATH, "a") as f:
            for i in np.nonzero(sautes)[0]:
                f.write(f"{epoch}\t{i}\t{' '.join(str(v) for v in np.asarray(cles[i]).ravel())}\n")

    if epoch % 10 == 0:
        # train : batchs neufs (autant que la validation) ; val : jeu fixe
        metrics_train = eval_losses_en_ligne(params, random.fold_in(key_val, epoch), n_batches_val)
        metrics_val   = eval_losses(params, u0s_validation, u_finals_validation, n_batches_val)
        loss_train = metrics_train["loss"]
        loss_val   = metrics_val["loss"]
        # critère de sélection du meilleur modèle : précision seule (loss_phys + loss_hf pondérées), sans loss_pos,
        # dominée par quelques cellules proches du vide et trop bruitée en val. loss_pos reste dans la loss d'entraînement
        crit_val = lambda_phys * metrics_val["loss_phys"] + lambda_hf * metrics_val["loss_hf"]

        improved = crit_val < best_val
        if improved:
            best_val = float(crit_val)
            best_params = params
            epochs_no_improve = 0
        else:
            epochs_no_improve += 10   # informatif seulement : le LR suit le cosine, pas la val

        detail_train = " ".join(f"{k}={v:.6f}" for k, v in metrics_train.items() if k != "loss")
        detail_val   = " ".join(f"{k}={v:.6f}" for k, v in metrics_val.items() if k != "loss")
        marker = " *" if improved else ""
        print(f"Epoch {epoch} | Train: {loss_train:.6f}{' (' + detail_train + ')' if detail_train else ''}"
              f" | Val: {loss_val:.6f}{' (' + detail_val + ')' if detail_val else ''} | critère val (phys+hf)={crit_val:.6f}{marker}"
              f" | lr={lr_epoch:.2e}")
        print_non_physique(params, u0s_validation, n_batches_val, "Val")
        print_memoire(f"epoch {epoch}")
        if n_sautes_total:
            print(f"  ⚠ {n_sautes_total} pas sautés depuis le début (loss ou gradient non fini), clés dans {SAUTES_PATH}")
        if loss_log.tell() == 0:   # en-tête à la 1re écriture : noms des métriques renvoyées par loss_fn
            loss_log.write("\t".join(["epoch"] + [f"train_{k}" for k in metrics_train] + [f"val_{k}" for k in metrics_val] + ["lr"]) + "\n")
        loss_log.write("\t".join([str(epoch)] + [f"{float(v):.8e}" for v in [*metrics_train.values(), *metrics_val.values(), lr_epoch]]) + "\n")
        loss_log.flush()           # lisible pendant le training

        if u0s_onpolicy is not None:
            # loss sur les états produits par le réseau lui-même : c'est là que l'on-policy doit agir
            n_batches_onpolicy = max(1, u0s_onpolicy.shape[0] // batch_size)
            metrics_onpolicy = eval_losses(params, u0s_onpolicy, u_finals_onpolicy, n_batches_onpolicy)
            detail_onpolicy = " ".join(f"{k}={v:.6f}" for k, v in metrics_onpolicy.items() if k != "loss")
            print(f"           OnPolicy: {metrics_onpolicy['loss']:.6f} ({detail_onpolicy})")

            # loss sur le dernier état admissible : trajectoires qui ratent vs trajectoires saines
            targets_last = relabel_batch(last_states_onpolicy)
            for nom, mask in (("ratées", fail_onpolicy), ("saines", ~fail_onpolicy)):
                n_mask = int(jnp.sum(mask))
                if n_mask == 0:
                    continue
                m = eval_losses(params, last_states_onpolicy[mask], targets_last[mask], max(1, n_mask // batch_size))
                detail = " ".join(f"{k}={v:.6f}" for k, v in m.items() if k != "loss")
                print(f"           Dernier état valide, {nom} ({n_mask}) : {m['loss']:.6f} ({detail})")

            print_echecs_par_type(fail_onpolicy, ic_info_onpolicy)
        losses_training.append(float(loss_train))
        losses_validation.append(float(loss_val))

        if epoch % CHECKPOINT_EVERY == 0:
            with open(CHECKPOINT_PATH, "wb") as f:
                pickle.dump({
                    "epoch": epoch,
                    "params": params,
                    "opt_state": opt_state,
                    "losses_training": losses_training,
                    "losses_validation": losses_validation,
                    "best_val": best_val,
                    "best_params": best_params,
                    "epochs_no_improve": epochs_no_improve,
                    "lr_current": lr_current,
                    "debut_stage": debut_stage,
                }, f)
            print(f"  → Checkpoint sauvegardé (epoch {epoch})")

        if jnp.isnan(loss_train):
            print(f"NaN détecté à l'epoch {epoch}, arrêt.")
            break

print(f"Fin du cosine (epoch {debut_stage + nb_epoch - 1}, LR → {MIN_LR:.0e}). Meilleur critère val (phys+hf) : {best_val:.6f}")
loss_log.close()
print(f"Losses écrites dans {LOSS_LOG_PATH}")

with open(PARAMS_PATH, "wb") as f:
    pickle.dump(best_params, f)
print(f"Params sauvegardés dans {PARAMS_PATH}")