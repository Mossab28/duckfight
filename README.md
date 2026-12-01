# 🦆 DuckFight — sumo MicroDuck

Notre participation à **Physical AI Builders Day — Paris** (1er décembre 2026), piste 1 :
DuckFightClub, sumo de petits robots canards simulés sous MuJoCo.

Un petit réseau de neurones (le *commandeur*) regarde l'adversaire, le bord du ring et
l'équilibre du robot, puis envoie à chaque pas une commande `[avant, latéral, rotation]` au
**walker figé** fourni par le kit (Alpha Walking de Pollen Robotics). Le tout s'exporte en
**un seul fichier ONNX autonome** : `[1,72]` → `[1,14]`, contrat `sumo_v1`, sans poids externes.

## 🏆 Modèle recommandé

[`models/grpo/grpo-G4-1m-shape-best.onnx`](models/grpo/grpo-G4-1m-shape-best.onnx)

| | |
| --- | --- |
| Méthode | GRPO (récompense centrée sur la victoire), entraîné en **ring de 1 m**, partant de `ppo-v3-ck1` |
| Contrat | `sumo_v1`, validé par `duckfight validate --team`, inférence ≈ 0,34 ms |
| SHA-256 | `1a2e0f3a7e46909f6be226728dba85de7eba6172f4ccd13eaee477ffe5aef081` |
| Résultat | **17 victoires / 0 défaite / 49 nuls** (66 combats, ring 1 m, graines scellées 601–603) |

> ⚠️ Honnêteté sur les chiffres : l'écart avec les autres candidats tient à **2–4 combats sur 66**.
> Il est dans le bruit de mesure. Tous les candidats ci-dessous sont solides (quasi aucune
> défaite) mais font **nul** contre `pressure`, `counter` et `chase` en 1 m. Convertir ces nuls
> en victoires est le vrai chantier restant.

## 📊 Comparaison des candidats

Évaluateur officiel du kit, 30 s, un seul round, **ring 1 m**, les deux côtés, contre les
**11 adversaires du kit** : `alpha_walking` et `velstand` × {`pressure`, `counter`, `chase`,
`retreat`, `idle`} + `rookie-starter`. Les graines 601–610 n'ont **jamais** servi à
l'entraînement ni à la sélection.

| Modèle | Ring d'entraînement | Graines | V / D / N |
| --- | --- | --- | ---: |
| **GRPO G4 (1 m, shaping)** | 1 m | 601–603 | **17 / 0 / 49** |
| GRPO G5 (1 m, KL) | 1 m | 601–603 | 19 / 1 / 46 |
| PPO `ppo-v3-ck1` | 0,5 m | 601–603 | 15 / 0 / 51 |
| PPO `ppo-v3-ck1` | 0,5 m | 601–610 | 60 / 0 / 160 |
| GRPO G1 (KL) | 0,5 m | 821–823 | 22 / 0 / 44 |
| GRPO G2 (sans KL) | 0,5 m | 821–823 | 18 / 0 / 48 |
| PPO v4a | 0,5 m | 821–823 | 18 / 0 / 48 |
| PPO v4b | 0,5 m | 821–823 | 17 / 0 / 49 |

Les lignes ne sont comparables qu'à graines identiques. Détail par adversaire :
[`models/benchmarks/`](models/benchmarks/) et `ppo/results/`.

**Le ring change tout.** Avec l'évaluateur du kit, `ppo-v3-ck1` fait 53 / 3 / 10 en ring de
0,5 m mais seulement 19 / 1 / 46 en 1 m (graines 301–303) : en 1 m il ne bat nettement que
`retreat` et `idle`. L'interface du kit démarre en 1 m, donc **tous les entraînements récents
sont en 1 m**.

## 🧭 Contenu du dépôt

| Dossier | Rôle |
| --- | --- |
| [`ppo/`](ppo/) | Entraînement PPO sur le walker figé : environnement (vraie physique et arbitre du kit), ligue d'adversaires, export ONNX, bancs de mesure (`kit_bench.py`, `league_eval.py`). |
| [`grpo/`](grpo/) | Variante GRPO : récompense victoire, trainer relatif au groupe, configs ring 1 m, état de l'art. |
| [`models/`](models/) | ONNX publiés (GRPO/PPO, 0,5 m et 1 m) et benchmarks. |
| [`fighter/`](fighter/) | `smart-v3`, commandeur scripté + paramètres ajustés, point de départ du clonage de comportement. |
| [`meta_policy/`](meta_policy/) | Piste méta-policy (choix entre experts, arbre de décision). Techniquement validée, **sans gain compétitif net** : gardée comme recherche. |
| [`puffer/`](puffer/) | Audit PufferLib : pas d'avantage démontré, car le goulot est la physique MuJoCo sur CPU. |

## ⚙️ Comment ça marche

1. **Environnement** : la classe `Duel` du kit (physique, observations, arbitre) ; le commandeur
   émet une commande toutes les 0,1 s, exactement comme le graphe exporté.
2. **Entrées** (17, sans état) : position/vitesse/cap relatifs de l'adversaire, vecteur vers le
   centre, marge au bord, temps restant, gravité projetée, gyroscope.
3. **Réseau** : acteur MLP 17→64→64→3, sorties compressées dans la plage de commandes.
4. **Récompense** : +1 victoire, −1 défaite, pénalité de timeout, plus un shaping potentiel
   corrigé (`DUCK_PBRS=0.99`, Φ terminal = 0) pour qu'il ne paie jamais un nul autant qu'une
   victoire.
5. **Curriculum d'adversaires** : ligue `DUCK_LEAGUE=kit` (les 11 policies du kit + `smart-v3`),
   côté tiré au hasard, adversaires difficiles échantillonnés plus souvent, puis **self-play**
   contre une version gelée du meilleur checkpoint.
6. **Export** : features, MLP et compression recompilés en opérateurs ONNX devant le walker ;
   écart de parité avec le chemin d'entraînement ≈ 2·10⁻⁷.

## ▶️ Reproduire

```bash
uv venv ppo/.venv --python 3.12
VIRTUAL_ENV=ppo/.venv uv pip install torch --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV=ppo/.venv uv pip install -e duckfight-sumo      # kit v0.2.0, commit 14c0860
cd ppo
# entraînement en ring 1 m contre la ligue du kit
DUCK_LEAGUE=kit DUCK_RADII=1.0 DUCK_PBRS=0.99 \
  .venv/bin/python train_ppo.py --out runs/ppo --workers 6 --minutes 60 --init candidates/ppo-v3-ck1.pt
.venv/bin/python export_ppo.py runs/ppo/best.pt runs/ppo.onnx
# mesure sur graines tenues à l'écart
.venv/bin/python kit_bench.py runs/ppo.onnx --seeds 601-610 --radii 1.0
duckfight validate --team runs/ppo.onnx
```

## 🧪 Ce qu'on a appris

- **Le GPU ne sert à rien ici** : la physique MuJoCo et l'inférence ONNX tournent sur CPU,
  le nombre de cœurs fait la vitesse. Les instances AWS spot se sont fait reprendre en cours
  d'entraînement (deux fois), sans checkpoint récupéré.
- **Mesurer sur des graines scellées** : les chiffres de sélection (301–306) sont optimistes.
- **Les nuls dominent** en 1 m : la défense est bonne, l'attaque reste à améliorer.

## 🙏 Crédits

Construit sur le kit officiel [picsoung/duckfight-sumo](https://github.com/picsoung/duckfight-sumo)
v0.2.0 (Apache-2.0). Le réseau de marche embarqué est la policy *Alpha Walking* de Pollen Robotics
livrée avec le kit.
