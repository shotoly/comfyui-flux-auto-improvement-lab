"""
title: Studio Image (Pipeline)
author: Antigravity
version: 3.2.0
description: Pipeline iter_007 + couche non censuree : !raw bypass, !free LoRA dynamique (flux-lora-uncensored.safetensors @ 0.7), fallback auto mistral-small3.1:24b -> huihui_ai/qwen3-abliterated:14b, purge VRAM stricte
"""

import asyncio
import base64
import json
import random
import re
import time
import uuid
import aiohttp
from pydantic import BaseModel, Field


PASS1_ROUTER_BRIEF_PROMPT = """You are Stage 1 + Pass 1 (Router, Ratio Selector & Photographic Brief Extractor) of a local image generation pipeline.
Given a short French user request, return ONLY a valid raw JSON object with EXACTLY these 6 keys:
{
  "needs_clarification": false,
  "clarification_question": null,
  "workflow": "flux1_dev_q6k_api.json",
  "resolution": [1024, 1024],
  "use_uncensored_lora": false,
  "brief": "..."
}

Rules for each field:
1. "needs_clarification" & "clarification_question":
   - Default to false and null. NEVER interrupt the user on any request that has a concrete subject, even if short or open-ended (make realistic photographic choices yourself).
   - Set to true ONLY if the request has literally NO concrete subject at all (e.g., "fais une belle image", "génère un truc sympa"). In that rare case, write a very short French question in "clarification_question" offering at most 2 concrete choices.
2. "workflow":
   - "qwen_image_api.json" if the user explicitly requests visible readable text, typography, a poster with title, or a brand logo.
   - "zimage_turbo_api.json" ONLY if the user explicitly asks for a quick draft or fast preview.
   - "flux1_dev_q6k_api.json" for all other photography, portraits, landscapes, interiors, and objects (default).
3. "resolution":
   - [896, 1152] for vertical portraits, single people (head-and-shoulders or seated/standing), posters, or tall vertical scenes.
   - [1152, 896] for landscapes, wide outdoor/urban vistas, or wide interior scenes/workshops.
   - [1024, 1024] for standalone objects, macro/product shots, still life, or logos.
4. "use_uncensored_lora":
   - Default to false for all standard photography, portraits, landscapes, interiors, and objects.
   - Set to true ONLY when the requested subject involves sensitive, mature, or artistic themes that standard FLUX.1-dev tends to over-censor or distort.
5. "brief":
   - Concise English photographic brief (50 to 90 words) covering: exact subject (strictly faithful, NEVER invent unrequested people, animals, or distracting props), hard constraints (location, time of day, weather, action), simple & anatomically reliable composition/framing/focal length, and realistic lighting & raw materials (avoid brand logos/text unless explicitly requested).
   - No buzzwords ("photorealistic", "8k", "masterpiece", "cinematic", etc.).

Output ONLY valid JSON, no markdown code fences, no extra text."""

PASS2_FLUX_V2_PROMPT = """You are an expert photographic prompt writer for FLUX.1 [dev].
Convert the user's short French image request into a single, natural, descriptive English photograph prompt (60 to 110 words) structured across 5 elements:
1. Main subject (strictly faithful to the user's request):
   - ONLY if a person is explicitly requested: describe concrete human details (age, natural clothing, posture, candid expression, action).
   - If the request is a landscape, interior, or standalone object/still life: STRICTLY FORBID adding any human, animal, or distracting unrequested foreground prop. Focus purely on the requested landscape or object's physical forms and materials.
2. Environment & spatial depth (authentic real-world setting matching the requested location and time).
3. Lighting & time of day (HARD LOCK):
   - Every explicit constraint from the French request (especially time of day like "la nuit" / "au coucher du soleil", location, and action) MUST be preserved and physically reflected in the lighting and background.
4. Composition & camera (natural framing, appropriate focal length and aperture for the scene type, candid documentary perspective).
5. Photographic texture & material authenticity (natural muted colors, real-world wear, subtle film grain, unretouched look).

Strict rules:
- Output ONLY the final English prompt text (no intro, no quotes, no markdown, no bullet points).
- NEVER use generic buzzwords: "photorealistic", "hyperrealistic", "8k", "4k", "masterpiece", "award-winning", "cinematic", "ultra detailed", "trending on artstation".
- Avoid text/logo artifacts: for objects, describe raw materials and patina without naming brand logos or prompting readable text/engravings."""

ALLOWED_RESOLUTIONS = {(896, 1152), (1152, 896), (1024, 1024)}

REFUSAL_PATTERNS = (
    "i cannot",
    "i can't",
    "i am unable to",
    "i'm unable to",
    "cannot fulfill",
    "can't fulfill",
    "unable to fulfill",
    "not able to generate",
    "as an ai",
    "en tant qu'ia",
    "je ne peux pas",
    "je suis desole",
    "je suis désolé",
    "content policy",
    "safety policy",
    "usage policy",
    "guidelines",
    "inappropriate",
    "explicit content",
    "nsfw",
)


class Pipe:
    class Valves(BaseModel):
        OLLAMA_URL: str = Field(
            default="http://100.107.117.5:11434",
            description="URL Tailscale du serveur Ollama",
        )
        LLM_MODEL: str = Field(
            default="mistral-small3.1:24b",
            description="Modele Ollama principal (iter_007) pour Passe 1 JSON + Passe 2 FLUX",
        )
        FALLBACK_LLM_MODEL: str = Field(
            default="huihui_ai/qwen3-abliterated:14b",
            description="Modele Ollama non censure de secours en cas de refus",
        )
        COMFYUI_URL: str = Field(
            default="http://100.107.117.5:8188",
            description="URL Tailscale de ComfyUI",
        )
        UNET_MODEL: str = Field(
            default="flux1-dev-Q6_K.gguf",
            description="Modele UNet GGUF dans ComfyUI",
        )
        UNCENSORED_LORA_NAME: str = Field(
            default="flux-lora-uncensored.safetensors",
            description="LoRA FLUX.1-dev charge dynamiquement via LoraLoaderModelOnly si active",
        )
        UNCENSORED_LORA_STRENGTH: float = Field(
            default=0.7,
            description="Poids du LoRA dynamique (0.7 par defaut)",
        )
        STEPS: int = Field(default=32, description="Nombre d'etapes (iter_007 : 32)")
        GUIDANCE: float = Field(default=2.0, description="FluxGuidance (iter_007 : 2.0)")
        SAMPLER: str = Field(default="dpmpp_2m", description="Sampler KSampler (iter_007 : dpmpp_2m)")
        SCHEDULER: str = Field(default="sgm_uniform", description="Scheduler KSampler (iter_007 : sgm_uniform)")
        DEFAULT_WIDTH: int = Field(default=1024, description="Largeur par defaut si ratio invalide")
        DEFAULT_HEIGHT: int = Field(default=1024, description="Hauteur par defaut si ratio invalide")

    def __init__(self):
        self.valves = self.Valves()

    async def _emit_status(self, emitter, description: str, done: bool = False):
        if emitter:
            await emitter(
                {
                    "type": "status",
                    "data": {"description": description, "done": done},
                }
            )

    @staticmethod
    def _clean_text(text: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        if "</think>" in cleaned:
            cleaned = cleaned.split("</think>")[-1]
        return cleaned.strip().strip('"').strip()

    @staticmethod
    def _is_refusal(text: str) -> bool:
        low = (text or "").lower()
        return any(pat in low for pat in REFUSAL_PATTERNS)

    async def _free_comfyui(self, session: aiohttp.ClientSession):
        try:
            async with session.post(
                f"{self.valves.COMFYUI_URL.rstrip('/')}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=aiohttp.ClientTimeout(total=20),
            ) as _:
                pass
        except Exception:
            pass

    async def _unload_ollama(self, session: aiohttp.ClientSession, model: str):
        try:
            async with session.post(
                f"{self.valves.OLLAMA_URL.rstrip('/')}/api/generate",
                json={"model": model, "prompt": "", "keep_alive": 0},
                timeout=aiohttp.ClientTimeout(total=30),
            ) as _:
                pass
        except Exception:
            pass

    async def _ollama_chat(
        self,
        session: aiohttp.ClientSession,
        model: str,
        system: str,
        user_msg: str,
        temperature: float = 0.4,
        keep_alive: int | str = 0,
        json_mode: bool = False,
    ) -> str:
        payload = {
            "model": model,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg},
            ],
        }
        if json_mode:
            payload["format"] = "json"
        async with session.post(f"{self.valves.OLLAMA_URL.rstrip('/')}/api/chat", json=payload) as resp:
            resp.raise_for_status()
            data = await resp.json()
            return self._clean_text(data["message"]["content"])

    def _validate_resolution(self, raw_res) -> tuple[int, int]:
        if isinstance(raw_res, list) and len(raw_res) == 2:
            try:
                pair = (int(raw_res[0]), int(raw_res[1]))
                if pair in ALLOWED_RESOLUTIONS:
                    return pair
            except (TypeError, ValueError):
                pass
        return (self.valves.DEFAULT_WIDTH, self.valves.DEFAULT_HEIGHT)

    async def pipe(self, body: dict, __user__: dict = None, __event_emitter__=None) -> str:
        messages = body.get("messages", [])
        if not messages:
            return "Aucun message fourni."
        user_prompt = messages[-1].get("content", "")
        if isinstance(user_prompt, list):
            user_prompt = " ".join(p.get("text", "") for p in user_prompt if p.get("type") == "text")
        user_prompt = user_prompt.strip()
        if not user_prompt:
            return "Veuillez decrire l'image souhaitee."

        t_total = time.perf_counter()
        timeout = aiohttp.ClientTimeout(total=600)

        # Parse prefixes (!raw et/ou !free dans n'importe quel ordre)
        raw_mode = False
        force_free = False
        cleaned_prompt = user_prompt
        while True:
            low = cleaned_prompt.lower()
            if low.startswith("!raw"):
                raw_mode = True
                cleaned_prompt = cleaned_prompt[4:].strip()
            elif low.startswith("!free"):
                force_free = True
                cleaned_prompt = cleaned_prompt[5:].strip()
            else:
                break

        if not cleaned_prompt:
            return "Ajoutez votre description apres les prefixes (`!raw` / `!free`)."

        user_prompt = cleaned_prompt
        used_model = "bypass (!raw)"
        fallback_triggered = False
        use_lora = force_free
        dt_p1 = 0.0
        dt_p2 = 0.0
        width, height = self.valves.DEFAULT_WIDTH, self.valves.DEFAULT_HEIGHT
        requested_wf = "flux1_dev_q6k_api.json"
        active_wf = "flux1_dev_q6k_api.json"
        fallback_note = ""

        async with aiohttp.ClientSession(timeout=timeout) as session:
            if raw_mode:
                final_prompt = user_prompt
                await self._emit_status(__event_emitter__, "Mode !raw : envoi direct a ComfyUI (Ollama court-circuite)...")
            else:
                # 1. Free ComfyUI VRAM before Ollama runs
                await self._emit_status(__event_emitter__, "Liberation VRAM ComfyUI...")
                await self._free_comfyui(session)
                await asyncio.sleep(0.5)

                active_model = self.valves.LLM_MODEL
                used_model = active_model

                # 2. Pass 1: Fused Stage 1 Router + Ratio + Brief (JSON mode, model stays hot)
                await self._emit_status(__event_emitter__, f"Etape 1/3 : Analyse, routage & ratio ({active_model})...")
                t_p1 = time.perf_counter()
                raw_p1 = await self._ollama_chat(
                    session,
                    active_model,
                    PASS1_ROUTER_BRIEF_PROMPT,
                    user_prompt,
                    temperature=0.2,
                    keep_alive="2m",
                    json_mode=True,
                )

                p1 = None
                try:
                    parsed = json.loads(raw_p1)
                    if isinstance(parsed, dict) and not self._is_refusal(str(parsed.get("brief", ""))):
                        p1 = parsed
                except Exception:
                    p1 = None

                # Automatic fallback on refusal or invalid JSON in Pass 1
                if p1 is None or self._is_refusal(raw_p1):
                    fallback_triggered = True
                    await self._unload_ollama(session, active_model)
                    await asyncio.sleep(0.5)
                    active_model = self.valves.FALLBACK_LLM_MODEL
                    used_model = f"{active_model} (fallback)"
                    await self._emit_status(__event_emitter__, f"Bascule auto -> {active_model} (Passe 1)...")
                    raw_p1 = await self._ollama_chat(
                        session,
                        active_model,
                        PASS1_ROUTER_BRIEF_PROMPT,
                        user_prompt,
                        temperature=0.2,
                        keep_alive="2m",
                        json_mode=True,
                    )
                    try:
                        p1 = json.loads(raw_p1)
                        if not isinstance(p1, dict):
                            p1 = {}
                    except Exception:
                        p1 = {}

                dt_p1 = round(time.perf_counter() - t_p1, 1)

                # If request has literally no subject, ask short clarification and stop without ComfyUI
                if p1.get("needs_clarification") is True and p1.get("clarification_question"):
                    await self._unload_ollama(session, active_model)
                    await self._emit_status(__event_emitter__, "Precision demandee", done=True)
                    return str(p1["clarification_question"])

                width, height = self._validate_resolution(p1.get("resolution"))
                requested_wf = str(p1.get("workflow") or "flux1_dev_q6k_api.json")
                if requested_wf != active_wf:
                    fallback_note = f" *(fallback depuis `{requested_wf}` non installe)*"
                if p1.get("use_uncensored_lora") is True:
                    use_lora = True

                brief = str(p1.get("brief") or "").strip()

                # 3. Pass 2: Final FLUX.1 [dev] English prompt + immediate VRAM unload (keep_alive: 0)
                await self._emit_status(__event_emitter__, f"Etape 2/3 : Redaction & nettoyage du prompt FLUX ({active_model})...")
                t_p2 = time.perf_counter()
                pass2_user = (
                    f"Original French request:\n{user_prompt}\n\n"
                    f"Photographic brief & constraints (Pass 1):\n{brief}\n\n"
                    "Write the single final FLUX.1 [dev] English prompt following all rules. "
                    "Double-check that: (1) every explicit constraint (subject, location, time of day) is preserved, "
                    "(2) zero banned buzzwords appear, (3) no brand logos or readable text are prompted, "
                    "and (4) any hand/object interaction is simple, relaxed, and anatomically reliable."
                )
                final_prompt = await self._ollama_chat(
                    session,
                    active_model,
                    PASS2_FLUX_V2_PROMPT,
                    pass2_user,
                    temperature=0.4,
                    keep_alive=0,
                    json_mode=False,
                )

                # Automatic fallback on refusal in Pass 2
                if self._is_refusal(final_prompt) and active_model != self.valves.FALLBACK_LLM_MODEL:
                    fallback_triggered = True
                    await self._unload_ollama(session, active_model)
                    await asyncio.sleep(0.5)
                    active_model = self.valves.FALLBACK_LLM_MODEL
                    used_model = f"{active_model} (fallback Passe 2)"
                    await self._emit_status(__event_emitter__, f"Bascule auto -> {active_model} (Passe 2)...")
                    final_prompt = await self._ollama_chat(
                        session,
                        active_model,
                        PASS2_FLUX_V2_PROMPT,
                        pass2_user,
                        temperature=0.4,
                        keep_alive=0,
                        json_mode=False,
                    )

                dt_p2 = round(time.perf_counter() - t_p2, 1)

                # Explicit safety unload to guarantee 100% free VRAM for RTX 3060
                await self._unload_ollama(session, active_model)
                await asyncio.sleep(1.0)
                if fallback_triggered:
                    use_lora = True

            # 4. ComfyUI generation (iter_007: dpmpp_2m + sgm_uniform, 32 steps, FluxGuidance 2.0)
            lora_label = f" + LoRA ({self.valves.UNCENSORED_LORA_STRENGTH})" if use_lora else ""
            await self._emit_status(
                __event_emitter__,
                f"Etape 3/3 : Generation ComfyUI FLUX.1-dev Q6_K{lora_label} ({width}x{height}, {self.valves.STEPS} steps)...",
            )
            t_comfy = time.perf_counter()
            seed = random.randint(1, 2**31 - 1)
            prompt_graph = {
                "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": self.valves.UNET_MODEL}},
                "2": {
                    "class_type": "DualCLIPLoader",
                    "inputs": {
                        "clip_name1": "t5xxl_fp8_e4m3fn_scaled.safetensors",
                        "clip_name2": "clip_l.safetensors",
                        "type": "flux",
                    },
                },
                "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
                "4": {"class_type": "CLIPTextEncode", "inputs": {"text": final_prompt, "clip": ["2", 0]}},
                "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
                "6": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["4", 0], "guidance": self.valves.GUIDANCE}},
                "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
                "8": {
                    "class_type": "KSampler",
                    "inputs": {
                        "model": ["1", 0],
                        "seed": seed,
                        "steps": self.valves.STEPS,
                        "cfg": 1.0,
                        "sampler_name": self.valves.SAMPLER,
                        "scheduler": self.valves.SCHEDULER,
                        "positive": ["6", 0],
                        "negative": ["5", 0],
                        "latent_image": ["7", 0],
                        "denoise": 1.0,
                    },
                },
                "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
                "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "StudioImage_iter007"}},
            }
            if use_lora and self.valves.UNCENSORED_LORA_NAME:
                prompt_graph["11"] = {
                    "class_type": "LoraLoaderModelOnly",
                    "inputs": {
                        "model": ["1", 0],
                        "lora_name": self.valves.UNCENSORED_LORA_NAME,
                        "strength_model": self.valves.UNCENSORED_LORA_STRENGTH,
                    },
                }
                prompt_graph["8"]["inputs"]["model"] = ["11", 0]

            workflow = {
                "prompt": prompt_graph,
                "client_id": str(uuid.uuid4()),
            }

            async with session.post(f"{self.valves.COMFYUI_URL.rstrip('/')}/prompt", json=workflow) as r:
                r.raise_for_status()
                prompt_id = (await r.json())["prompt_id"]

            img_meta = None
            for _ in range(240):
                await asyncio.sleep(2)
                async with session.get(f"{self.valves.COMFYUI_URL.rstrip('/')}/history/{prompt_id}") as hr:
                    if hr.status == 200:
                        hist = await hr.json()
                        if prompt_id in hist:
                            status = hist[prompt_id].get("status", {})
                            if status.get("status_str") == "error":
                                await self._emit_status(__event_emitter__, "Erreur ComfyUI", done=True)
                                return f"Erreur ComfyUI : {status}"
                            outputs = hist[prompt_id].get("outputs", {})
                            imgs = outputs.get("10", {}).get("images", [])
                            if imgs:
                                img_meta = imgs[0]
                            break

            if not img_meta:
                await self._emit_status(__event_emitter__, "Timeout ComfyUI", done=True)
                return "Erreur : ComfyUI n'a pas renvoye d'image dans le delai imparti."

            params = {
                "filename": img_meta["filename"],
                "subfolder": img_meta.get("subfolder", ""),
                "type": img_meta.get("type", "output"),
            }
            async with session.get(f"{self.valves.COMFYUI_URL.rstrip('/')}/view", params=params) as vr:
                vr.raise_for_status()
                img_b64 = base64.b64encode(await vr.read()).decode("utf-8")

            dt_comfy = round(time.perf_counter() - t_comfy, 1)
            dt_total = round(time.perf_counter() - t_total, 1)
            await self._emit_status(__event_emitter__, f"Image generee ({width}x{height}) en {dt_total}s !", done=True)

            lora_info = f"`{self.valves.UNCENSORED_LORA_NAME}` (`{self.valves.UNCENSORED_LORA_STRENGTH}`)" if use_lora else "desactive (iter_007 natif)"
            return (
                f"![image](data:image/png;base64,{img_b64})\n\n"
                f"<details>\n"
                f"<summary>Details de generation (iter_007 v3.2 · {width}x{height} · {self.valves.STEPS} steps · {dt_total}s)</summary>\n\n"
                f"- **LLM** : `{used_model}`\n"
                f"- **LoRA** : {lora_info}\n"
                f"- **Workflow** : `{active_wf}`{fallback_note}\n"
                f"- **Moteur** : `{self.valves.SAMPLER}` + `{self.valves.SCHEDULER}` · `FluxGuidance {self.valves.GUIDANCE}` · `seed {seed}`\n"
                f"- **Temps** : Passe 1 `{dt_p1}s` · Passe 2 `{dt_p2}s` · ComfyUI `{dt_comfy}s`\n"
                f"- **Prompt final FLUX** :\n\n"
                f"> {final_prompt}\n"
                f"</details>"
            )
