# Prompt IA Tout-en-Un (Claude Code / Antigravity)

> Copie-colle l'intégralité du bloc ci-dessous dans **Claude Code** ou **Antigravity** (ouvert dans un dossier vide) pour qu'il installe, calibre et déploie automatiquement ton laboratoire d'auto-amélioration d'images ComfyUI + Ollama + Open WebUI.

```markdown
Tu es un ingénieur ML/IA chargé de construire et d'exécuter un **laboratoire d'auto-amélioration d'images photoréalistes** autour de **ComfyUI (`FLUX.1 [dev] Q6_K`) + Ollama + Open WebUI**, en appliquant une méthode expérimentale stricte à 1 variable à la fois.

## 0. Mes endpoints (à adapter avant de lancer)
- **ComfyUI** : `http://127.0.0.1:8188` (modèles : `flux1-dev-Q6_K.gguf`, `t5xxl_fp8_e4m3fn_scaled.safetensors`, `clip_l.safetensors`, `ae.safetensors`, custom node `ComfyUI-GGUF`)
- **Ollama** : `http://127.0.0.1:11434` (modèles recommandés : `mistral-small3.1:24b`, `huihui_ai/qwen3-abliterated:14b`, `gemma3:12b`, `qwen3:14b`)
- **GPU** : 12 Go VRAM (ex. RTX 3060) → gestion VRAM stricte obligatoire (`POST /free` sur ComfyUI avant Ollama, `keep_alive: 0` sur Ollama avant ComfyUI).

## 1. Étape 1 — Créer la structure du laboratoire
Crée les fichiers suivants dans le workspace courant :
1. `workflows/flux1_dev_q6k_api.json` : graphe API ComfyUI (`UnetLoaderGGUF`, `DualCLIPLoader(flux)`, `VAELoader`, `CLIPTextEncode`, `FluxGuidance`, `EmptySD3LatentImage`, `KSampler`, `VAEDecode`, `SaveImage`) avec support d'injection dynamique d'un nœud `LoraLoaderModelOnly`.
2. `golden_dataset.json` : 4 scènes variées (1 portrait lumière naturelle, 1 scène intérieure de nuit, 1 paysage au coucher du soleil, 1 macro objet/texture) avec pour chacune :
   - `raw_user_prompt` : requête française brute, très courte et naturelle (comme un utilisateur lambda).
   - `fixed_prompt_en` : prompt anglais photographique de référence écrit à la main (pour isoler le moteur en Phase 1).
   - `resolution` (`[896, 1152]`, `[1152, 896]` ou `[1024, 1024]`) et `seed` fixe.
3. `BEST_CONFIG.json`, `experiment_ledger.jsonl` (vide au départ), `HYPOTHESES.md`.
4. `run_experiment.py` : script Python **sans dépendance externe** (stdlib uniquement) qui :
   - Libère la VRAM ComfyUI (`POST /free`),
   - Exécute Ollama en 1 passe ou 2 passes (avec `keep_alive: "2m"` entre les passes puis `keep_alive: 0` à la fin), supprime les balises `<think>...</think>` et `</think>`,
   - Gère un fallback automatique sur refus vers `huihui_ai/qwen3-abliterated:14b` et un préfixe `!raw` (bypass Ollama),
   - Envoie le workflow JSON à ComfyUI `/prompt`, attend `/history/{id}`, télécharge les PNG via `/view` et sauvegarde `run_report.json` dans `experiments/<exp_name>/`.

## 2. Étape 2 — Règles d'évaluation & Méthode scientifique
- **1 seule variable à la fois** par expérience.
- **Barème durci `/20` par image** (anti-effet plafond) :
  - `3,5/5` = très bon rendu IA · `4,0/5` = excellent proche photo réelle · `4,5/5` = quasi indiscernable · `5,0/5` = strictement indiscernable d'une vraie photo brute.
  - 4 critères : Texture `/5`, Lumière `/5`, Adhérence `/5`, Zéro artefact `/5`.
- **Duels A/B directs** : inspecte visuellement chaque image générée côte à côte face au Champion actuel et tranche `WIN` / `LOSS` / `TIE` avec la raison précise. Ne promeus dans `BEST_CONFIG.json` que si le challenger bat nettement le Champion.
- **Règle anti-overfitting** : dans les prompts système, n'écris que des consignes 100 % générales (ne mentionne jamais de cas spécifiques du dataset).
- Logue chaque expérience dans `experiment_ledger.jsonl` et mets à jour `HYPOTHESES.md`.

## 3. Étape 3 — Exécuter les 3 phases d'optimisation
- **Phase 1 (Moteur seul, `--no-llm`)** :
  1. Balaye `FluxGuidance` (`2.0` vs `2.5` vs `3.5`). *(Cible connue : `2.0` donne le rendu le plus photographique).*
  2. Compare les samplers (`euler + beta` vs `deis + beta` vs `dpmpp_2m + sgm_uniform`) puis les steps (`20` vs `25` vs `32`). *(Cible connue : `dpmpp_2m + sgm_uniform` @ `32 steps`).*
- **Phase 2 & 3 (Pipeline LLM sur `raw_user_prompt`)** :
  1. Compare tes modèles Ollama (ex. `qwen3:14b`, `gemma3:12b`, `mistral-small3.1:24b`) face à la référence humaine Phase 1. Vérifie **0 buzzword interdit** (`8k`, `photorealistic`, `masterpiece`, `cinematic`...).
  2. Optimise le template `prompts/sys_flux_dev_v2.txt` (zéro personnage/objet inventé sur les paysages/objets, verrouillage strict du moment de la journée, pas de logos/textes parasites).
  3. Compare **1 passe vs 2 passes** (`Pass 1` brief & contraintes → `Pass 2` rédaction FLUX & nettoyage).
  4. Fusionne l'Étage 1 (routage workflow, ratio automatique `896×1152`/`1152×896`/`1024×1024`, `needs_clarification`, `use_uncensored_lora`) dans la Passe 1 en JSON strict (`format: "json"`) et valide sur 10 requêtes courtes en mode texte/JSON uniquement.

## 4. Étape 4 — Déployer le Pipe Open WebUI (`Studio Image` v3.2.0)
Crée `openwebui/studio_image_flux_iter007.py` prêt à coller dans Open WebUI (Functions → Pipe) avec :
- Séquence VRAM propre (`/free` → Passe 1 JSON à chaud → si `needs_clarification: true`, poser la question courte sans appeler ComfyUI → sinon Passe 2 `keep_alive: 0` → ComfyUI).
- Fallback automatique sur refus vers `huihui_ai/qwen3-abliterated:14b`.
- Préfixes manuels `!raw` (bypass Ollama) et `!free` (active dynamiquement un LoRA FLUX via `LoraLoaderModelOnly` @ `0.7`, désactivé par défaut).
- Suivi en direct via `__event_emitter__` et bloc `<details>` dépliable sous l'image (prompt final, ratio, seed, temps).

Commence par vérifier que ComfyUI et Ollama répondent, puis crée la structure et lance un smoke test rapide (512×512, 4 steps) avant la Phase 1.
```
