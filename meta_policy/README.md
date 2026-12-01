# Méta-policy tactique

Cette piste entraîne un petit **gate** qui choisit entre quatre commandeurs de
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
python meta_policy/train_gate.py
python meta_policy/export_gate.py \
  meta_policy/results/gate.pt meta_policy/results/meta-v1.onnx
duckfight validate --team meta_policy/results/meta-v1.onnx
python meta_policy/evaluate_gate.py \
  --candidate meta=meta_policy/results/meta-v1.onnx \
  --candidate smart=fighter/smart-v3.onnx
```

`DUCKFIGHT_PROJECT_ROOT` peut pointer vers une autre racine de projet et
`DUCKFIGHT_KIT` directement vers le starter kit. L'évaluation de sélection
utilise les seeds 301–306. Un candidat n'est promu qu'après un test séparé, des
deux côtés, sur les seeds scellées 601–610.

## Verdict du prototype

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
