"""Jeu de validation de cas difficiles pour Euler 1D (domaine périodique [0, 1), gamma du solveur).

Quatre familles tirées à parts égales, paramètres aléatoires :
  - blast        : p haute / très basse / haute (rapports jusqu'à ~1e6), rho = 1, u = 0, interfaces aléatoires
  - riemann_fort : saut de pression 1e3 à 1e5, densités sur deux décades, u = 0
  - vide         : double détente, u = -u0 / +u0 avec u0 = 2 à 2.9 c (vide exact à 3c pour gamma = 5/3)
  - collision    : écoulements convergents u = +u0 / -u0, u0 = 1 à 5 c, deux chocs forts
Chaque CI est décalée d'une quantité aléatoire puis avancée de 0 à K_MAX blocs par le vrai solveur (interactions
d'ondes plus tardives). Paire de validation : (u, u après un bloc T_bloc(u)), comme les paires d'entraînement.
"""
import jax
import jax.numpy as jnp
from jax import random

from network_parameters import n
from euler_solver import euler_solver, gamma
from loss import T_bloc

FAMILLES = ("blast", "riemann_fort", "vide", "collision")
K_MAX    = 20      # blocs du vrai solveur avant la paire (0 à K_MAX, tirés au hasard)
CHUNK    = 10000   # états par appel vmappé (mémoire du solveur)
X        = (jnp.arange(n) + 0.5) / n


def _etat(rho, u, p):
    return jnp.stack([rho, rho * u, p / (gamma - 1.0) + 0.5 * rho * u**2])


def _log_unif(k, a, b):
    return 10.0 ** random.uniform(k, (), minval=a, maxval=b)


def blast(k):
    k1, k2, k3, k4, k5 = random.split(k, 5)
    pL, pM, pR = _log_unif(k1, 1, 3), _log_unif(k2, -3, -1), _log_unif(k3, 0, 2)
    x1, x2 = random.uniform(k4, (), minval=0.05, maxval=0.25), random.uniform(k5, (), minval=0.75, maxval=0.95)
    p = jnp.where(X < x1, pL, jnp.where(X > x2, pR, pM))
    return _etat(jnp.ones_like(X), jnp.zeros_like(X), p)


def riemann_fort(k):
    k1, k2, k3, k4, k5, k6 = random.split(k, 6)
    rhoL, rhoR = _log_unif(k1, -1, 1), _log_unif(k2, -1, 1)
    p_haut = _log_unif(k3, 0, 2)
    p_bas  = p_haut / _log_unif(k4, 3, 5)
    gauche_haut = random.bernoulli(k5)
    pL, pR = jnp.where(gauche_haut, p_haut, p_bas), jnp.where(gauche_haut, p_bas, p_haut)
    x0 = random.uniform(k6, (), minval=0.3, maxval=0.7)
    return _etat(jnp.where(X < x0, rhoL, rhoR), jnp.zeros_like(X), jnp.where(X < x0, pL, pR))


def vide(k):
    k1, k2, k3 = random.split(k, 3)
    rho, p = _log_unif(k1, -0.5, 0.5), _log_unif(k2, -1, 0)
    u0 = random.uniform(k3, (), minval=2.0, maxval=2.9) * jnp.sqrt(gamma * p / rho)
    return _etat(jnp.full_like(X, rho), jnp.where(X < 0.5, -u0, u0), jnp.full_like(X, p))


def collision(k):
    k1, k2, k3 = random.split(k, 3)
    rho, p = _log_unif(k1, -0.3, 0.3), _log_unif(k2, -2, 0)
    u0 = random.uniform(k3, (), minval=1.0, maxval=5.0) * jnp.sqrt(gamma * p / rho)
    return _etat(jnp.full_like(X, rho), jnp.where(X < 0.5, u0, -u0), jnp.full_like(X, p))


def _paire(ci, k):
    "Décalage aléatoire, 0 à K_MAX blocs du solveur, puis la paire (u, u après un bloc)."
    k_dec, k_blocs = random.split(k)
    u = jnp.roll(ci, random.randint(k_dec, (), 0, n), axis=-1)
    n_blocs = random.randint(k_blocs, (), 0, K_MAX + 1)
    u = jax.lax.fori_loop(0, n_blocs, lambda i, v: euler_solver(v, T_bloc(v))[0], u)
    return u, euler_solver(u, T_bloc(u))[0]


def _famille(f, k):
    k_ci, k_paire = random.split(k)
    return _paire(f(k_ci), k_paire)


_GEN = {nom: jax.jit(jax.vmap(lambda k, f=f: _famille(f, k))) for nom, f in zip(FAMILLES, (blast, riemann_fort, vide, collision))}


def generer_validation(key, n_total):
    """n_total paires de cas difficiles (n_total // 4 par famille), mélangées : u0s, ufs de forme (N, 3, n), et le
    numéro de famille de chaque paire (N,), indice dans FAMILLES."""
    n_par = n_total // len(FAMILLES)
    u0s, ufs, fam = [], [], []
    for i, (nom, k) in enumerate(zip(FAMILLES, random.split(key, len(FAMILLES)))):
        keys = random.split(k, n_par)
        for j in range(0, n_par, CHUNK):
            a, b = _GEN[nom](keys[j:j + CHUNK])
            u0s.append(a); ufs.append(b)
        fam.append(jnp.full((n_par,), i))
    u0s, ufs, fam = jnp.concatenate(u0s), jnp.concatenate(ufs), jnp.concatenate(fam)
    perm = random.permutation(random.fold_in(key, 1), u0s.shape[0])   # familles mélangées dans chaque batch
    return u0s[perm], ufs[perm], fam[perm]
