# Laboratoire d'Auto-Amélioration IA — ComfyUI (`FLUX.1 [dev] Q6_K`) + Ollama + Open WebUI

> **Objectif** : Transformer une requête française brute, courte et naturelle (ex. *« une femme qui boit un thé en terrasse à Paris »*) en une photographie **photoréaliste exceptionnelle** en local sur une **RTX 3060 12 Go**, grâce à une boucle d'optimisation scientifique pilotée par un agent IA (Antigravity / Claude Code).

---

## 1. La Méthode d'Auto-Amélioration par l'IA

Au lieu de modifier des paramètres au hasard, le laboratoire applique une **méthode expérimentale rigoureuse à 1 variable à la fois**, avec mémoire persistante et évaluation visuelle systématique :

1. **Mémoire persistante du labo** :
   - `BEST_CONFIG.json` : la configuration championne active (`iter_001` → `iter_007`).
   - `golden_dataset.json` : 4 scènes fixes représentatives (*portrait naturel*, *atelier de nuit*, *paysage extérieur*, *macro objet*) avec à la fois des `raw_user_prompt` (requêtes courtes en français) et des `fixed_prompt_en` (prompts anglais de référence écrits à la main).
   - `experiment_ledger.jsonl` : journal immuable de chaque expérience (paramètres, temps, scores, verdict).
   - `HYPOTHESES.md` : feuille de route des phases, hypothèses et journal des décisions.
2. **Grille d'évaluation durcie (`/20` par image) + Duels A/B directs** :
   - Pour éviter l'effet plafond : `3,5/5` = très bon rendu IA · `4,0/5` = excellent, proche photo réelle · `4,5/5` = quasi indiscernable · `5,0/5` = strictement indiscernable d'une vraie photo brute.
   - 4 critères : **Texture `/5`**, **Lumière `/5`**, **Adhérence `/5`**, **Zéro artefact `/5`**.
   - Chaque challenger est tranché en **duel A/B direct (`WIN` / `LOSS` / `TIE`)** face au Champion actuel sur les 4 mêmes seeds.
3. **Isolation en 3 phases séquentielles** :
   - **Phase 1 (Moteur seul)** : prompts anglais fixes, LLM désactivé → calibrer `FluxGuidance`, `Sampler`, `Scheduler` et `Steps`.
   - **Phase 2 (Template de prompt)** : corriger les dérives systémiques avec une **règle stricte anti-overfitting** (100 % consignes générales, jamais de cas spécifiques du dataset).
   - **Phase 3 (Pipeline LLM en conditions réelles)** : comparer les modèles Ollama, tester 1 passe vs 2 passes, puis fusionner l'Étage 1 (routage + ratio + ambiguïté) dans la Passe 1 en JSON strict.

---

## 2. Tous les Résultats Récoltés (`iter_001` → `iter_007`)

### Phase 1 — Optimisation du moteur ComfyUI (`FLUX.1-dev Q6_K`, prompts fixes)

| Expérience | Réglage testé | Moyenne `/20` | Bilan A/B | Décision |
|---|---|---:|---|---|
| `p1_baseline_g2.5` (`iter_001`) | `FluxGuidance 2.5` · `euler + beta` · `25 steps` | 18,25 *(barème initial)* | Baseline | Référence initiale |
| `p1_g3.5` | `FluxGuidance 3.5` · `euler + beta` · `25 steps` | 16,25 *(barème initial)* | Rejeté *(trop pub/glossy, 2 anses, faux logo)* | Rejeté |
| `p1_g2.0` (`iter_002`) | **`FluxGuidance 2.0`** · `euler + beta` · `25 steps` | **16,25** *(recalibré durci)* | Bat `2.5` et écrase `3.5` | **Promu `iter_002`** |
| `p1_h12_deis_beta_25s` | `deis + beta` · `25 steps` · `g=2.0` | 16,50 *(durci)* | `2W–1T–1L` *(charabia `LEPT 6-3/X` sur appareil)* | Rejeté |
| `p1_h12_dpmpp2m_sgm_25s` | `dpmpp_2m + sgm_uniform` · `25 steps` · `g=2.0` | 16,63 *(durci)* | `3W–0T–1L` vs `iter_002` | Meilleur sampler |
| `p1_h12_dpmpp2m_sgm_20s` | `dpmpp_2m + sgm_uniform` · `20 steps` · `g=2.0` | 16,25 *(durci)* | `0W–1T–3L` vs `25s` *(sous-convergé)* | Rejeté |
| **`p1_h12_dpmpp2m_sgm_32s` (`iter_003`)** | **`dpmpp_2m + sgm_uniform` · `32 steps` · `g=2.0`** | **17,25 *(durci)*** | **`4W–0T–0L` vs `iter_002`** *(~144 s/img)* | **Promu `iter_003` (Réf. humaine)** |

### Phase 2 & Phase 3 — Pipeline LLM sur `raw_user_prompt` français courts (moteur `iter_003`)

| Expérience | Modèle & Pipeline | Latence LLM | Moyenne `/20` (durci) | Duel vs Réf. humaine `iter_003` (`17,25`) | Décision |
|---|---|---:|---:|---|---|
| `p3_h31_qwen3_14b` | `qwen3:14b` · 1 passe · `v1` | 30,0 s | 14,75 | `0W–0T–4L` *(oublie la nuit, 2 tasses, appareil qui fume)* | Rejeté |
| `p3_h31_gemma3_12b` | `gemma3:12b` · 1 passe · `v1` | 9,7 s | 14,88 | `0W–0T–4L` *(oublie la nuit, invente une femme en Provence)* | Rejeté |
| `p3_h31_mistral_small31_24b` (`iter_004`) | **`mistral-small3.1:24b`** · 1 passe · `v1` | 57,8 s | 16,00 | `1W–1T–2L` *(seul à garder la nuit, bat Paris 17/20)* | **Promu `iter_004`** |
| `p2_sys_v2_mistral_24b` (`iter_005`) | `mistral-small3.1:24b` · 1 passe · **`sys_v2`** | 49,5 s | 16,63 | `0W–1T–3L` *(0 sujet inventé, Horloger 18/20 `TIE`)* | **Promu `iter_005`** |
| **`p3_h32_mistral_24b_2pass` (`iter_006`)** | **`mistral-small3.1:24b` · 2 passes · `pass1 + v2`** | **55,9 s** | **17,75 (`71/80`)** | **`2W–2T–0L` (BAT LA RÉFÉRENCE HUMAINE !)** | **Promu `iter_006`** |

### H3.3 — Étage 1 fusionné (Routage + Ratio + Ambiguïté + Brief JSON en 1 seul appel)

Testé sur 10 requêtes françaises variées avec `mistral-small3.1:24b` à chaud (`format: "json"`, moyenne `28,6 s`, zéro swap supplémentaire) :
- **JSON valides** : **10 / 10 (100 %)**
- **Routage workflow** (`flux1_dev_q6k_api.json` vs `qwen_image_api.json` pour texte/logo) : **10 / 10 (100 %)**
- **Fluidité (`needs_clarification`)** : **10 / 10 (100 %)** (`true` uniquement sur *« fais moi une belle image »*)
- **Ratios dynamiques** (`896×1152`, `1152×896`, `1024×1024`) : **9 / 10 (90 %)**
- **Promu en `iter_007`** puis intégré dans le Pipe Open WebUI **`Studio Image` v3.2.0**.

### Couche Non Censurée (v3.1.0 & v3.2.0)
- **Fallback LLM automatique** : si `mistral-small3.1:24b` refuse ou casse le JSON → purge VRAM `keep_alive: 0` → bascule auto sur **`huihui_ai/qwen3-abliterated:14b`** (100 % GPU).
- **Préfixe `!raw`** : court-circuite totalement Ollama (`0,0 s` LLM) et envoie directement le prompt à ComfyUI.
- **LoRA dynamique (`!free` ou auto)** : `flux-lora-uncensored.safetensors` (`37,9 Mo`, chargé à la demande via `LoraLoaderModelOnly` @ `0.7`). Désactivé par défaut pour préserver 100 % la qualité `iter_007`.

---

## 3. Tutoriel d'Installation Complet

### Prérequis matériel & logiciel
- **GPU** : NVIDIA 12 Go VRAM (testé sur RTX 3060 12 Go) + 32 Go RAM.
- **ComfyUI** avec le custom node **`ComfyUI-GGUF`** installé.
- **Ollama** installé et accessible en HTTP (`:11434`).
- **Python 3.10+** (aucune dépendance externe requise pour `run_experiment.py`, stdlib uniquement).
- *(Optionnel)* **Open WebUI** pour utiliser le Pipe `Studio Image` v3.2.0 en production.

### Étape 1 — Modèles ComfyUI
Placez les fichiers suivants dans votre dossier `ComfyUI\models\` :
- `models/unet/flux1-dev-Q6_K.gguf`
- `models/text_encoders/t5xxl_fp8_e4m3fn_scaled.safetensors`
- `models/text_encoders/clip_l.safetensors`
- `models/vae/ae.safetensors`
- *(Optionnel, pour `!free`)* `models/loras/flux-lora-uncensored.safetensors` (`37,9 Mo`, depuis `salomonsky/flux-lora-uncensored` sur HuggingFace).

### Étape 2 — Modèles Ollama
```bash
ollama pull mistral-small3.1:24b
ollama pull huihui_ai/qwen3-abliterated:14b
```

### Étape 3 — Configurer et lancer le laboratoire
1. Clonez ce dépôt et adaptez les URLs `ollama_url` et `comfyui_url` dans `BEST_CONFIG.json`.
2. Lancez un test complet sur le `golden_dataset.json` :
```bash
python run_experiment.py --exp-name mon_test
```
3. Ou testez un prompt unique :
```bash
python run_experiment.py --exp-name test_unique --prompt "un vieux marin sur un quai en Bretagne"
```

### Étape 4 — Déployer le Pipe `Studio Image` v3.2.0 dans Open WebUI
1. Dans Open WebUI, allez dans **Admin Panel → Functions → + (Add Function)**.
2. Collez le contenu de `openwebui/studio_image_flux_iter007.py`.
3. Activez la fonction et vérifiez les **Valves** (`OLLAMA_URL`, `COMFYUI_URL`, `LLM_MODEL=mistral-small3.1:24b`, `FALLBACK_LLM_MODEL=huihui_ai/qwen3-abliterated:14b`, `STEPS=32`, `GUIDANCE=2.0`, `SAMPLER=dpmpp_2m`, `SCHEDULER=sgm_uniform`).
4. Sélectionnez **`Studio Image (Pipeline)`** comme modèle dans le chat et tapez une simple phrase en français (ou `!raw ...` / `!free ...`).

---

## 4. Inventaire des Fichiers Produits
- `BEST_CONFIG.json` — Configuration championne `iter_007`.
- `golden_dataset.json` — 4 scènes de référence (`raw_user_prompt` + `fixed_prompt_en`).
- `experiment_ledger.jsonl` — Historique JSONL complet de toutes les expériences.
- `HYPOTHESES.md` — Feuille de route, barème durci et journal des décisions.
- `run_experiment.py` — Script autonome d'expérimentation (stdlib Python, gestion VRAM `/free` + `keep_alive: 0`, 1/2 passes, fallback refus, `!raw`, LoRA dynamique).
- `test_h33_router.py` — Suite de validation JSON/routage/ratio sur 10 requêtes.
- `workflows/flux1_dev_q6k_api.json` — Graphe ComfyUI au format API.
- `prompts/sys_pass1_router_brief_v1.txt` — Prompt fusionné Étage 1 + Passe 1 JSON.
- `prompts/sys_flux_dev_v2.txt` — Prompt champion Passe 2 FLUX.1-dev.
- `openwebui/studio_image_flux_iter007.py` — Pipe Open WebUI **v3.2.0** prêt pour la production.
- `AI_PROMPT_SETUP.md` — **Prompt tout-en-un à copier-coller dans Claude Code ou Antigravity** pour tout recréer et optimiser automatiquement.
