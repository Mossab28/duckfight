# Méta-policy tactique

## Battre les combattants du kit

Le benchmark principal fige `picsoung/duckfight-sumo` au commit
`14c08608d6d3b361f910a9c4388375c18cce85f6`. Il prend directement les trois
ONNX versionnés, configure les deux marcheurs comme dans l'exhibition et
reconstruit les exemples avec le composeur de ce commit. Le tutoriel CPU
reproduit Rookie. Le guide du hackathon utilise aussi le nom
`my-first-sumo`, avec des paramètres différents. Le benchmark joue également
le composeur par défaut et les paramètres sélectionnés du pilote CPU publié.
[Politiques livrées](https://github.com/picsoung/duckfight-sumo/blob/14c08608d6d3b361f910a9c4388375c18cce85f6/POLICIES.md) · [Guide du hackathon](https://github.com/picsoung/duckfight-sumo/blob/14c08608d6d3b361f910a9c4388375c18cce85f6/docs/HACKATHON.md) · [Pilote CPU](https://github.com/picsoung/duckfight-sumo/blob/14c08608d6d3b361f910a9c4388375c18cce85f6/training/PILOT_2026-11-25.md)

Les deux divisions publiées de « Prise de bec » fixent un rayon de **0,5 m**,
30 s par manche et une série au premier à deux victoires en cinq manches
maximum. Le ring de 1 m sert de test supplémentaire sur le format de
pratique. Les mesures locales tournent sur Linux x86-64. La compétition
annonce Linux arm64. [Règlement des divisions](https://duckfight.club/api/club/public/events)

Sur les seeds 721–728, à 0,5 m, le [PPO v3-ck1](results/upstream/ppo-v3-ck1.onnx)
obtient **49 victoires, 10 défaites et 37 nuls** contre les six adversaires,
avec un bilan positif contre chacun. Alpha/Pressure donne 4 / 3 / 9,
Velstand/Counter 14 / 0 / 2 et Rookie 10 / 0 / 6. Le composeur par défaut
donne 7 / 3 / 6, l'exemple du hackathon 4 / 1 / 11 et le pilote CPU publié
10 / 3 / 3. Chaque triplet indique victoires, défaites et nuls du PPO. Les
conditions de départ sont identiques pour les trois candidats mesurés.

### Résultats en séries au format tournoi

Le PPO de Claude a affronté chaque adversaire sur quatre nouvelles seeds
(781–784), deux fois par seed en inversant le côté de départ. Le règlement
prévoit une manche supplémentaire si la série reste indécise, puis un
tirage à pile ou face en cas de nouvelle égalité. Les séries ci-dessous
s'arrêtent avant ce tirage. Pour reproduire la manche supplémentaire, le
banc inverse le côté de départ et dérive sa seed avec `round_seed(seed, 5)`.

| Adversaire du dépôt | Avant la manche de départage, V / D / N | Après la manche de départage, V / D / N |
|---|---:|---:|
| Alpha / Pressure | 6 / 0 / 2 | 6 / 1 / 1 |
| Velstand / Counter | 8 / 0 / 0 | 8 / 0 / 0 |
| Rookie Starter | 7 / 0 / 1 | 7 / 0 / 1 |
| **Total des séries** | **21 / 0 / 3** | **21 / 1 / 2** |

Il y a eu 69 manches en série et 3 manches de départage, avec 48 sorties
et 24 nuls au temps. Les 72 manches ont été arbitrées sans faute.
[Résultats et déroulé des 24 séries](results/upstream-series/ppo-v3-ck1.json)

### Poussée prolongée contre Alpha

La variante `ppo-drive` pousse davantage lorsque le duck est stable, dispose
de plus de 13 cm de marge et a son adversaire devant à moins de 27 cm. Sur
les seeds de développement 751–754, elle passe de 1 à 3 victoires contre
Alpha/Pressure, avec zéro défaite dans les deux cas. La comparaison suivante
utilise les nouvelles seeds 761–768 et les deux côtés.

| Adversaire | PPO v3-ck1 · V / D / N | PPO avec poussée · V / D / N |
|---|---:|---:|
| Alpha / Pressure | 7 / 4 / 5 | 7 / 2 / 7 |
| Velstand / Counter | 15 / 1 / 0 | 8 / 0 / 8 |
| Rookie Starter | 11 / 1 / 4 | 7 / 3 / 6 |
| **Total des manches** | **33 / 6 / 9** | **22 / 5 / 21** |

Le PPO d'origine reste le choix pour gagner. La poussée réduit les défaites
contre Alpha sur ce lot, avec autant de victoires. Elle gagne onze manches
de moins au total face aux trois adversaires.
[PPO de référence](results/upstream/ppo-confirmation.json) · [Poussée prolongée](results/upstream/drive-confirmation.json)

Une deuxième variante, [interception](results/upstream-attack/attack-intercept.onnx),
vise la position projetée de son adversaire. À 0,5 m face aux trois ONNX,
elle obtient 32 / 3 / 13 sur 721–728, puis 28 / 8 / 12 sur 761–768.
Le PPO obtient respectivement 28 / 3 / 17 et 33 / 6 / 9. Dans le grand ring
de pratique, les 48 combats du PPO sur 721–728 sont nuls. L'interception y
gagne une manche contre Alpha et une contre Velstand, et en perd deux contre
Rookie. [Premier lot et grand ring](results/upstream/intercept-confirmation.json) · [Second lot](results/upstream/intercept-small-confirmation.json)

```bash
python meta_policy/upstream_league.py --candidate ppo/candidates/ppo-v3-ck1.onnx \
  --seeds 721 722 723 724 725 726 727 728 --output /tmp/duels-upstream.json
```

## Résultats des matchs

Chaque modèle affronte les sept mêmes adversaires des deux côtés, avec les
mêmes seeds physiques. Les triplets donnent les **victoires / défaites / nuls**.
Le premier lot (451–453) sert au développement. Les lots suivants mesurent les
règles fixées sur d'autres positions initiales.

| Policy | 451–453 · 42 combats | 471–473 · 42 combats | 491–495 · 70 combats |
|---|---:|---:|---:|
| [Méta v2 de référence](results/meta-v2.onnx) | 8 / 7 / 27 | 5 / 7 / 30 | 11 / 9 / 50 |
| [Méta v2 avec recentrage](results/meta-center-v2.onnx) | 7 / 1 / 34 | 3 / 5 / 34 | 9 / 5 / 56 |
| [Méta v2 avec recentrage et poursuite](results/meta-finish-v2.onnx) | 13 / 1 / 28 | 2 / 5 / 35 | 19 / 3 / 48 |
| [Sélecteur appris à cinq experts](results/meta-v3.onnx) | 9 / 3 / 30 | — | — |
| PPO v3-ck1 de Claude | 24 / 3 / 15 | 22 / 4 / 16 | 39 / 8 / 23 |
| [PPO avec correction du déplacement vers l'extérieur](results/meta-inside-ppo.onnx) | 25 / 3 / 14 | 22 / 4 / 16 | 38 / 9 / 23 |

Sur le premier lot, le recentrage avec poursuite transforme six défaites de
la méta v2 en nuls, huit nuls en victoires et trois victoires en nuls. Sur
le deuxième lot, il transforme deux défaites et trois victoires en nuls. Sur
le dernier lot il gagne trois anciennes défaites et neuf anciens nuls. Trois
autres défaites et quatre victoires deviennent des nuls. Contre `smart-v3`
sur ce dernier lot, il passe de 2 / 3 / 5 à 5 / 1 / 4.

Sur les **112 combats des deux lots indépendants du développement**, la méta
avec recentrage et poursuite obtient **21 / 8 / 83** contre **16 / 16 / 80**
pour la référence et **12 / 10 / 90** avec le recentrage seul. C'est la
variante retenue pour la piste méta. Le PPO v3-ck1 reste le meilleur candidat
pour gagner, avec **61 / 12 / 39**. Lui ajouter la correction du déplacement
donne **60 / 13 / 39**. Les matchs décisifs des deux lots se terminent tous
par une sortie. Les seeds finales 601–610 restent réservées au tournoi final.
[Comparaisons appariées](results/center-comparison.json) · [Détail de chaque combat](results/)

## Ce qui précède une sortie

Sur 48 matchs de la méta-policy v2 contre les quatre adversaires qui lui ont
infligé ses six défaites de sélection, elle gagne 12 fois et obtient 30 nuls.
Une seconde avant une défaite, le duck est généralement encore debout. Il lui
reste 11,2 cm de marge médiane et il dérive vers l'extérieur à 5,1 cm/s.
Contre `alpha-chase` sur la seed 302, il ne reste que 4,3 cm à 15,9 cm/s.
Depuis le même état repris environ 1,6 s avant chacune des six sorties,
0,8 s vers le centre donne cinq nuls et une victoire. L'heure du verdict
sert à choisir ces six instants rétrospectivement.

Une seconde avant une victoire, les marges médianes sont de 15,6 cm pour notre
duck et 5,4 cm pour son adversaire, qui se déplace vers l'extérieur à 9,3 cm/s.
Dans dix de ces douze matchs, il y a eu contact dans les 0,2 s précédentes.
Depuis les positions gagnantes rejouées, la poursuite conserve dix victoires
et le recentrage en conserve cinq. Cinq victoires survivent aux trois choix testés.

La première présence simultanée d'une marge propre supérieure à 12 cm et d'un
adversaire à moins de 10 cm du bord dérivant vers l'extérieur à plus de 2,5 cm/s
donne 12 victoires, 2 défaites et 13 nuls sur 27 matchs. C'est une occasion
de pousser, avec moins d'une victoire sur deux. Pour examiner les décisions
incertaines en cours de jeu, huit autres matchs ont été interrompus au premier
contact équilibré après 2 s. Les deux ducks avaient plus de 10 cm de marge et
leurs marges différaient de moins de 8 cm. Revenir au centre à cet instant
convertit deux nuls en victoires et deux victoires en nuls. Aucun des huit
états ne donne une victoire sous les trois choix. Les vitesses radiales et le
contact du simulateur servent au diagnostic. La policy exportée utilise la
distance, l'équilibre et la position relative qu'elle reçoit en compétition.
[Trajectoires et issues depuis chaque état](results/trace-cases.json)

Deux cas illustrent pourquoi la règle conserve la commande courante dans
l'incertitude. Contre `alpha:pressure` (seed 342, côté 0), à 2,2 s les ducks
sont à 8,3 cm l'un de l'autre avec 35,2 et 41,5 cm de marge. Le retour au
centre produit une victoire à 10,055 s, les deux autres branches un nul.
Contre `trained-v1` (seed 341, côté 1), avec 41,6 et 45,2 cm de marge à
2,0 s, la commande courante gagne et les deux interventions donnent un nul.

## Rejouer une décision de match

`trace_cases.py` enregistre les marges des deux robots, leur vitesse radiale,
leur orientation, leur équilibre et le contact. Il restaure ensuite le même
état du moteur, des servos et de l'arbitre. Trois branches jouent jusqu'au
verdict officiel à 30 s. La première conserve le modèle, la deuxième essaie
0,8 s vers le centre et la troisième 0,8 s de poursuite. Les branches
préterminales expliquent un résultat connu. Une seconde expérience choisit
l'instant d'intervention en cours de jeu, au premier contact équilibré après
2 s. Les diagnostics désactivent la limite de temps murale d'inférence pour
s'affranchir de la charge CPU. Les comparaisons de ligue utilisent le runner
officiel avec sa limite habituelle.

`center_policy.py` ajoute une décision au niveau des trois commandes de marche.
La règle lit uniquement l'observation disponible en compétition. La distance
au centre et les deux marges permettent de distinguer retour au centre,
engagement disputé et occasion de pousser depuis l'intérieur. À 50 cm de rayon,
le recentrage croît progressivement entre 17 cm et 8 cm du bord. Une attaque
rapprochée depuis l'intérieur garde la commande d'origine quand l'adversaire a
moins de 12 cm de marge, que l'on dispose d'au moins 5 cm de marge de plus
et que le robot est suffisamment redressé. Sous 8 cm de marge propre, la
sécurité du robot reprend la priorité.

Le mode `recenter` produit un déplacement vers le centre. Le mode `project`
conserve la rotation et la composante tangentielle de la commande et corrige
la composante vers l'extérieur. Il cherche aussi à reprendre la position
intérieure lors d'un contact probable (distance < 23 cm) depuis l'extérieur.
Le mode `finish` reprend le recentrage et engage la poursuite dans les
occasions rapprochées depuis l'intérieur si le duck est bien redressé
(verticalité > 0,88) et possède plus de 12 cm de marge. Dans un contact
équilibré loin du bord, le sélecteur conserve le choix des experts appris.
Le mode expérimental `balance` réduit la foulée quand la gravité projetée et
le gyroscope indiquent un basculement imminent.

```bash
# Depuis la racine du projet, avec le kit DuckFight installé
python meta_policy/center_policy.py meta_policy/results/meta-v2.onnx /tmp/center-v2.onnx
python meta_policy/center_policy.py meta_policy/results/meta-v2.onnx /tmp/finish-v2.onnx --mode finish
python meta_policy/center_policy.py ppo/candidates/ppo-v3-ck1.onnx /tmp/inside-ppo.onnx --mode project
duckfight validate --team /tmp/inside-ppo.onnx
python meta_policy/compare_center.py ppo/candidates/ppo-v3-ck1.onnx /tmp/reference.json --seeds 471,472,473
python meta_policy/compare_center.py /tmp/inside-ppo.onnx /tmp/candidat.json --seeds 471,472,473 --baseline /tmp/reference.json
python meta_policy/trace_cases.py --output /tmp/trajectoires.json
python meta_policy/trace_cases.py --output /tmp/trajectoires.json --append-prospective --seeds 341,342 --opponents 0,5
```

Le rapport associe chaque combat par adversaire, seed physique et côté pour
compter les défaites évitées, les victoires perdues et les nuls convertis.

## Entraîner un sélecteur

Le premier prototype entraîne un petit **gate** qui choisit entre quatre commandeurs de
haut niveau : `smart-v3`, `charger`, `guardian` et `interceptor`. Les quatre
commandeurs alimentent le même walker `alpha_walking` figé. Le gate mélange
leurs commandes `[vx, vy, yaw]`; il ne commute donc jamais brutalement entre
des actions articulaires ou des normaliseurs incompatibles.

Les labels ne sont pas écrits à la main. À chaque état échantillonné, le duel
MuJoCo est sauvegardé intégralement (physique, referee, historique des actions,
servos, délais et RNG), puis chaque expert est déroulé depuis exactement le
même état pendant un horizon court. Le meilleur rollout fournit la cible. La
validation est séparée par épisode et non par frame.

```bash
python meta_policy/train_gate.py --dataset /tmp/cases.npz --output /tmp/gate.pt --episodes 28 --hidden 8 --epochs 50
python meta_policy/export_gate.py \
  /tmp/gate.pt /tmp/gate.onnx
duckfight validate --team /tmp/gate.onnx
python meta_policy/evaluate_gate.py \
  --candidate meta=/tmp/gate.onnx \
  --candidate smart=fighter/smart-v3.onnx
```

`DUCKFIGHT_PROJECT_ROOT` peut pointer vers une autre racine de projet et
`DUCKFIGHT_KIT` directement vers le starter kit. L'évaluation de sélection
utilise les seeds 301–306. Un candidat n'est promu qu'après un test séparé, des
deux côtés, sur les seeds scellées 601–610.

La v2 compare un changement de commande de 20 ms suivi de 2,5 s de jeu
avec `smart-v3`, sous deux tirages de délais servo partagés par les experts.
Ses 31 entrées incluent les actions articulaires précédentes. La v3 ajoute la
tête de commande de `ppo-v1-it176` comme cinquième expert sur le même walker.
La collecte v3 comprend 782 états issus de 28 épisodes. Sur les 411 états
des épisodes réservés, le gate reproduit le meilleur expert du rollout court
dans 16,8 % des cas. En matchs complets, cette v3 finit à 9 victoires,
3 défaites et 30 nuls sur le lot 451–453.

## Verdict du premier prototype

La collecte initiale contient 1 787 cas issus de 48 épisodes. La validation par
épisode du gate quasi-discret atteint 45,8 % de top-1 pour quatre experts et un
regret oracle moyen de 0,031. Cela ne se traduit toutefois pas en meilleure
policy de combat sur le mini go/no-go (seeds 301–302, deux côtés, sept
adversaires) :

| Candidat | Victoires | Défaites | Nuls |
|---|---:|---:|---:|
| `smart-v3` | 9 | 2 | 17 |
| gate doux | 3 | 5 | 20 |
| gate quasi-discret | 1 | 4 | 23 |

Conclusion : le pipeline est valide et réutilisable, mais ces gates ne doivent
pas remplacer `smart-v3`. Le problème est probablement l'horizon court et le
changement de tactique sans mémoire ; la priorité reste le PPO entraîné sur les
résultats complets des matchs.
