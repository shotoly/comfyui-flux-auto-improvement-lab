# HYPOTHESES & ROADMAP — Laboratoire d'Auto-Amélioration Image (ComfyUI + Ollama)

> **Objectif final** : Produire un rendu photoréaliste exceptionnel sur `SERVER_IA` (RTX 3060 12 Go) à partir de requêtes utilisateur françaises brutes, courtes et naturelles (`raw_user_prompt`), via ComfyUI (`FLUX.1 [dev] Q6_K`) + Ollama (`keep_alive: 0`).

---

## Grille d'évaluation durcie (`/20` par image) & Duels A/B
Pour éviter l'effet plafond :
- **`3,0 / 5`** : rendu IA correct mais défauts visibles.
- **`3,5 / 5`** : très bon rendu IA (référence haute standard).
- **`4,0 / 5`** : excellent, proche d'une photo réelle, légers indices IA au zoom.
- **`4,5 / 5`** : quasi indiscernable, un seul micro-détail trahissant l'IA.
- **`5,0 / 5`** : **strictement indiscernable d'une vraie photo brute**, même sur les micro-détails.

Critères :
- **Texture `/5`** : micro-détails peau, tissus, bois, métal, grain photo naturel (zéro aspect plastique/cire).
- **Lumière `/5`** : cohérence physique des ombres, température de couleur, dynamique naturelle (zéro HDR excessif).
- **Adhérence `/5`** : respect fidèle du sujet, de l'environnement, de l'action et de la composition demandée.
- **Zéro artefact `/5`** : mains, doigts, visages, objets, textes, perspectives propres et anatomiquement plausibles.

**Décision par duel A/B direct** : chaque scène est comparée côte à côte face au Champion actuel (`WIN` / `LOSS` / `TIE` + raison précise). Un challenger n'est promu que s'il remporte nettement les duels A/B.

---

## État d'avancement global
- **Phase active** : **Toutes les phases (1, 2, 3) sont validées (`iter_007`)** → prêt pour l'intégration production dans le Pipe **`Studio Image`** sur Open WebUI (`serverraspi4`).
- **Config championne actuelle** : `iter_007` (`BEST_CONFIG.json` : **`mistral-small3.1:24b`** en 2 passes avec Étage 1 fusionné `sys_pass1_router_brief_v1.txt` + `sys_flux_dev_v2.txt` + moteur `dpmpp_2m / sgm_uniform / 32 steps / guidance=2.0` — **17,75/20** qualité image, **10/10** JSON/routage/fluidité, **9/10** ratios)

---

## Plan des Phases & Hypothèses

### Phase 1 : Moteur seul (`fixed_prompt_en`, LLM désactivé)
Isoler le moteur de rendu ComfyUI sur les 4 scènes du `golden_dataset.json` (seeds fixés) pour calibrer les paramètres physiques du graphe.
- [x] **H1.0 — Baseline** : Établir la référence (`guidance=2.5`, `euler + beta`, `steps=25`) → `18,25/20` (barème initial).
- [x] **H1.1 — Balayage `FluxGuidance`** : `2.0` (`16,25/20` recalibré durci) bat `2.5` et `3.5`. Promu en `iter_002`.
- [x] **H1.2 — Steps & Samplers** (barème durci + duels A/B) :
  - *Samplers (25 steps)* : `dpmpp_2m + sgm_uniform` (**3W–0T–1L**, `16,63/20`) bat `euler + beta` (`16,25/20`) et `deis + beta` (`2W–1T–1L`, `16,50/20`, rejeté pour gros texte charabia `LEPT 6-3/X`).
  - *Steps (`dpmpp_2m + sgm_uniform`)* : **`32` steps** (**17,25/20**, **4W–0T–0L** vs `iter_002`, **3W–1T–0L** vs `25` steps) bat `25` steps (`16,63/20`) et `20` steps (`16,25/20`). Promu en **`iter_003`**.
- [ ] **H1.3 — LoRA réalisme / seconde passe (optionnel)** : Tester l'injection d'un LoRA réalisme (`LoraLoaderModelOnly`, poids `0.4–0.6`) ou d'une passe de micro-détail si nécessaire.

### Phase 2 : Optimisation du Template de Prompt (`sys_flux_dev_v*.txt`)
Une fois le moteur calé, tester l'impact de la structure du prompt anglais sur le réalisme (blocs photographiques, vocabulaire optique, bannissement strict des buzzwords).
- [x] **H2.1 — Template `sys_flux_dev_v2.txt`** (adaptation au type de scène sans sujet inventé + verrouillage des contraintes de temps/lieu + prévention des logos/textes) :
  - *Verdict* : **Validé et promu en `iter_005`** (**16,63/20**, `+0,63 pt` vs `iter_004`, 0 buzzword, 0 sujet inventé). `02_horloger_nuit` atteint `18,0/20` (`TIE` vs humain) et `03_paysage_provence` passe de `14,0` à `17,5/20`.
- [ ] **H2.2 — Affinage anti-pièges FLUX (optionnel)** : éviter les poses à double anse (mug tenu à deux mains) et les boîtiers SLR à prisme frontal (propices aux logos charabia).

### Phase 3 : Pipeline LLM sur les `raw_user_prompt` (Ollama `keep_alive: 0`)
Passer en conditions réelles à partir des requêtes brutes courtes en français (`raw_user_prompt`).
- [x] **H3.1 — Choix du modèle Ollama** (`sys_flux_dev_v1.txt`, moteur `iter_003`, 0 buzzword sur les 3 modèles) :
  - **`mistral-small3.1:24b`** : **16,00/20** (**1W–1T–2L** vs prompts humains `iter_003`, ~57,8 s LLM) — **Promu en `iter_004`**. Bat `iter_003` sur Paris (`17/20`), égale sur l'appareil photo (`17/20`), seul à conserver la nuit sur l'horloger.
  - `gemma3:12b` : `14,88/20` (`0W–0T–4L`, ~9,7 s LLM) — oublie la nuit sur l'horloger + invente une femme en Provence.
  - `qwen3:14b` : `14,75/20` (`0W–0T–4L`, ~30,0 s LLM) — oublie la nuit, 2 tasses à Paris, appareil photo qui fume.
- [x] **H3.2 — Nombre de passes (1 passe vs 2 passes)** (`mistral-small3.1:24b`, consignes 100 % générales anti-overfitting) :
  - *Verdict* : **Victoire nette de la 2-passes, promue en `iter_006`** (**17,75/20**, `3W–1T–0L` vs `iter_005` 1 passe à `16,63/20`, et **`2W–2T–0L` vs prompts humains `iter_003` à `17,25/20`**). 0 buzzword, 0 sujet inventé, surcoût LLM de seulement `+6,4 s` (`55,9 s` vs `49,5 s`).
- [x] **H3.3 — Étage 1 (Routage & Ratio automatique fusionné dans Passe 1)** (`sys_pass1_router_brief_v1.txt`, `mistral-small3.1:24b` à chaud en mode `format: json`, 10 requêtes françaises variées) :
  - *Verdict* : **Validé et promu en `iter_007`** — **10/10 JSON valides**, **10/10 routages corrects** (`qwen_image_api.json` sur affiche/logo, `flux1_dev_q6k_api.json` sur photo), **10/10 fluidité** (`needs_clarification=true` uniquement sur `"fais moi une belle image"`), **9/10 ratios exacts** (moyenne `28,6 s`, zéro swap de modèle).

---

## Journal des décisions
- **2026-12-06 — `iter_002` (`FluxGuidance = 2.0` promu)** : `p1_g2.0` bat `p1_baseline_g2.5` et écrase `p1_g3.5`. Recalibré sur barème durci : **16,25/20** (`65/80`).
- **2026-12-06 — `iter_003` (`dpmpp_2m + sgm_uniform @ 32 steps` promu)** : Victoire unanime **4W–0T–0L** face à `iter_002` (**17,25/20** vs `16,25/20`, ~144 s/img). À 32 steps, `dpmpp_2m + sgm_uniform` élimine les artefacts de convergence de 25 steps (pied de lampe horloger 100 % propre, disparition du faux logo sur le capot de l'appareil, bord droit de tasse propre) tout en offrant le meilleur piqué micro-textural.
- **2026-12-06 — `iter_004` (`mistral-small3.1:24b` promu pour le pipeline LLM)** : Remporte nettement H3.1 (**16,00/20**, `1W–1T–2L` vs prompts humains `iter_003`) devant `gemma3:12b` (`14,88/20`) et `qwen3:14b` (`14,75/20`).
- **2026-12-06 — `iter_005` (`sys_flux_dev_v2.txt` promu)** : **16,63/20** (`+0,63 pt` vs `iter_004`, à `-0,62 pt` des prompts humains `iter_003`). Corrige à 100 % l'invention de personnages sur les paysages (`03_paysage_provence` : `14,0 → 17,5/20`) et propulse `02_horloger_nuit` à `18,0/20` (`TIE` vs humain).
- **2026-12-06 — `iter_006` (Pipeline 2-passes `sys_pass1_brief_v1.txt` + `sys_flux_dev_v2.txt` promu)** : **17,75/20 (`71/80`)** — bat `iter_005` (1 passe) **3W–1T–0L** (`+1,12 pt`) et **dépasse la référence humaine `iter_003` (`17,25/20`) par 2W–2T–0L** sans aucune défaite !
- **2026-12-06 — `iter_007` (Étage 1 fusionné dans Passe 1 `sys_pass1_router_brief_v1.txt` promu)** : **10/10 JSON**, **10/10 routage**, **10/10 fluidité**, **9/10 ratios** sur `mistral-small3.1:24b` à chaud (zéro swap supplémentaire). Pipeline complet prêt pour l'intégration dans le Pipe **`Studio Image`** d'Open WebUI.
