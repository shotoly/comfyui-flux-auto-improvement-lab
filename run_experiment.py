#!/usr/bin/env python3
"""
ComfyUI + Ollama Image Generation Optimization Lab Runner.
Zero external dependencies (Python standard library only).

Features:
- Loads BEST_CONFIG.json (or a custom config) and golden_dataset.json
- Optional Ollama LLM pipeline (1-pass or 2-pass) with keep_alive=0 to immediately free RTX 3060 VRAM
- Strips <think>...</think> tags from reasoning models (e.g., qwen3:14b)
- Injects overrides (FluxGuidance, steps, sampler, scheduler, seed, resolution, optional LoRA) into ComfyUI API JSON
- Submits to ComfyUI /prompt, polls /history/{prompt_id}, downloads output PNGs via /view
- Saves full run_report.json + resolved workflows under experiments/<exp_name>/
"""

import argparse
import copy
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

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


def is_refusal(text: str) -> bool:
    low = (text or "").lower()
    return any(pat in low for pat in REFUSAL_PATTERNS)


def http_json(url: str, payload: dict | None = None, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_bytes(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def strip_think_tags(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1]
    return cleaned.strip().strip('"').strip()


def call_ollama(
    ollama_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.4,
    keep_alive: int | str = 0,
) -> tuple[str, float]:
    t0 = time.perf_counter()
    url = f"{ollama_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
        },
    }
    res = http_json(url, payload, timeout=300)
    elapsed = time.perf_counter() - t0
    content = res.get("message", {}).get("content", "")
    return strip_think_tags(content), round(elapsed, 2)


def unload_ollama_model(ollama_url: str, model: str) -> None:
    """Explicitly ensures Ollama releases VRAM before ComfyUI runs."""
    try:
        url = f"{ollama_url.rstrip('/')}/api/generate"
        http_json(url, {"model": model, "prompt": "", "keep_alive": 0}, timeout=30)
    except Exception:
        pass


def free_comfyui_vram(comfyui_url: str) -> None:
    """Asks ComfyUI to unload models and free VRAM before Ollama runs."""
    try:
        url = f"{comfyui_url.rstrip('/')}/free"
        http_json(url, {"unload_models": True, "free_memory": True}, timeout=30)
    except Exception:
        pass


def rewrite_prompt_with_llm(config: dict, user_prompt_fr: str, keep_alive_override: int | str | None = None) -> tuple[str, dict]:
    # Mode Bypass (!raw)
    if user_prompt_fr.strip().lower().startswith("!raw"):
        return user_prompt_fr.strip()[4:].strip(), {"model": "bypass (!raw)", "steps": 0, "timings_sec": []}

    llm_cfg = config["llm_pipeline"]
    ollama_url = config["endpoints"]["ollama_url"]
    model = llm_cfg["model"]
    fallback_model = llm_cfg.get("fallback_model", "huihui_ai/qwen3-abliterated:14b")
    steps = int(llm_cfg.get("steps", 1))
    temperature = float(llm_cfg.get("temperature", 0.4))
    keep_alive = llm_cfg.get("keep_alive", 0) if keep_alive_override is None else keep_alive_override

    sys_prompt_path = BASE_DIR / llm_cfg["system_prompt_file"]
    sys_prompt = sys_prompt_path.read_text(encoding="utf-8").strip()

    meta = {"model": model, "steps": steps, "fallback_used": False, "timings_sec": []}

    if steps == 1:
        final_prompt, dt = call_ollama(
            ollama_url, model, sys_prompt, user_prompt_fr, temperature, keep_alive
        )
        meta["timings_sec"].append(dt)
        if is_refusal(final_prompt) and fallback_model and fallback_model != model:
            unload_ollama_model(ollama_url, model)
            time.sleep(0.5)
            meta["fallback_used"] = True
            meta["model"] = fallback_model
            final_prompt, dt_fb = call_ollama(
                ollama_url, fallback_model, sys_prompt, user_prompt_fr, temperature, keep_alive
            )
            meta["timings_sec"].append(dt_fb)
    else:
        pass1_file = llm_cfg.get("pass1_prompt_file", "prompts/sys_pass1_brief_v1.txt")
        pass1_path = BASE_DIR / pass1_file
        pass1_sys = pass1_path.read_text(encoding="utf-8").strip()

        active_model = model
        notes, dt1 = call_ollama(
            ollama_url, active_model, pass1_sys, user_prompt_fr, temperature, keep_alive="2m"
        )
        meta["timings_sec"].append(dt1)
        if is_refusal(notes) and fallback_model and fallback_model != active_model:
            unload_ollama_model(ollama_url, active_model)
            time.sleep(0.5)
            active_model = fallback_model
            meta["fallback_used"] = True
            meta["model"] = active_model
            notes, dt1_fb = call_ollama(
                ollama_url, active_model, pass1_sys, user_prompt_fr, temperature, keep_alive="2m"
            )
            meta["timings_sec"].append(dt1_fb)
        meta["pass1_notes"] = notes

        pass2_user = (
            f"Original French request:\n{user_prompt_fr}\n\n"
            f"Photographic brief & constraints (Pass 1):\n{notes}\n\n"
            "Write the single final FLUX.1 [dev] English prompt following all rules. "
            "Double-check that: (1) every explicit constraint (subject, location, time of day) is preserved, "
            "(2) zero banned buzzwords appear, (3) no brand logos or readable text are prompted, "
            "and (4) any hand/object interaction is simple, relaxed, and anatomically reliable."
        )
        final_prompt, dt2 = call_ollama(
            ollama_url, active_model, sys_prompt, pass2_user, temperature, keep_alive
        )
        meta["timings_sec"].append(dt2)
        if is_refusal(final_prompt) and fallback_model and fallback_model != active_model:
            unload_ollama_model(ollama_url, active_model)
            time.sleep(0.5)
            active_model = fallback_model
            meta["fallback_used"] = True
            meta["model"] = active_model
            final_prompt, dt2_fb = call_ollama(
                ollama_url, active_model, sys_prompt, pass2_user, temperature, keep_alive
            )
            meta["timings_sec"].append(dt2_fb)

    return final_prompt, meta


def build_comfy_workflow(
    template: dict,
    node_map: dict,
    prompt_en: str,
    overrides: dict,
    filename_prefix: str,
) -> dict:
    wf = copy.deepcopy(template)

    pos_id = node_map["positive_prompt"]
    guid_id = node_map["flux_guidance"]
    lat_id = node_map["latent_image"]
    samp_id = node_map["ksampler"]
    save_id = node_map["save_image"]
    unet_id = node_map["unet_loader"]

    wf[pos_id]["inputs"]["text"] = prompt_en
    wf[guid_id]["inputs"]["guidance"] = float(overrides["flux_guidance"])

    width, height = overrides["resolution"]
    wf[lat_id]["inputs"]["width"] = int(width)
    wf[lat_id]["inputs"]["height"] = int(height)

    samp_inputs = wf[samp_id]["inputs"]
    samp_inputs["seed"] = int(overrides["seed"])
    samp_inputs["steps"] = int(overrides["steps"])
    samp_inputs["cfg"] = float(overrides.get("cfg", 1.0))
    samp_inputs["sampler_name"] = str(overrides["sampler_name"])
    samp_inputs["scheduler"] = str(overrides["scheduler"])

    wf[save_id]["inputs"]["filename_prefix"] = filename_prefix

    # Dynamic LoRA injection if configured
    lora_cfg = overrides.get("lora_realism") or {}
    lora_name = lora_cfg.get("name")
    lora_strength = float(lora_cfg.get("strength", 0.0))
    if lora_name and lora_strength > 0.0:
        lora_node_id = "99"
        wf[lora_node_id] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": [unet_id, 0],
                "lora_name": lora_name,
                "strength_model": lora_strength,
            },
            "_meta": {"title": "Dynamic Realism LoRA"},
        }
        samp_inputs["model"] = [lora_node_id, 0]

    return wf


def submit_and_wait_comfyui(
    comfyui_url: str, workflow: dict, out_dir: Path, base_name: str, poll_interval: float = 1.5
) -> dict:
    client_id = str(uuid.uuid4())
    base_url = comfyui_url.rstrip("/")

    t0 = time.perf_counter()
    res = http_json(
        f"{base_url}/prompt",
        {"prompt": workflow, "client_id": client_id},
        timeout=60,
    )
    prompt_id = res["prompt_id"]

    # Poll /history/{prompt_id}
    history_entry = None
    while True:
        time.sleep(poll_interval)
        hist = http_json(f"{base_url}/history/{prompt_id}", timeout=60)
        if prompt_id in hist:
            history_entry = hist[prompt_id]
            status = history_entry.get("status", {})
            if status.get("completed", False) or status.get("status_str") == "error":
                break

    elapsed = round(time.perf_counter() - t0, 2)
    status = history_entry.get("status", {})
    if status.get("status_str") == "error":
        raise RuntimeError(f"ComfyUI execution failed for {prompt_id}: {status}")

    saved_files = []
    outputs = history_entry.get("outputs", {})
    for node_id, node_out in outputs.items():
        for idx, img_info in enumerate(node_out.get("images", [])):
            qs = urllib.parse.urlencode(
                {
                    "filename": img_info["filename"],
                    "subfolder": img_info.get("subfolder", ""),
                    "type": img_info.get("type", "output"),
                }
            )
            img_bytes = http_bytes(f"{base_url}/view?{qs}")
            suffix = f"_{idx}" if idx > 0 else ""
            out_path = out_dir / f"{base_name}{suffix}.png"
            out_path.write_bytes(img_bytes)
            saved_files.append(str(out_path))

    return {
        "prompt_id": prompt_id,
        "elapsed_sec": elapsed,
        "saved_files": saved_files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ComfyUI + Ollama image generation experiments.")
    parser.add_argument("--config", default="BEST_CONFIG.json", help="Path to config JSON")
    parser.add_argument("--dataset", default="golden_dataset.json", help="Path to golden dataset JSON")
    parser.add_argument("--exp-name", default=None, help="Experiment folder name under experiments/")
    parser.add_argument("--item", action="append", default=None, help="Filter golden dataset by item id (repeatable)")
    parser.add_argument("--prompt", default=None, help="Run a single ad-hoc prompt instead of golden_dataset")
    parser.add_argument("--guidance", type=float, default=None, help="Override FluxGuidance value")
    parser.add_argument("--steps", type=int, default=None, help="Override KSampler steps")
    parser.add_argument("--sampler", default=None, help="Override KSampler sampler_name")
    parser.add_argument("--scheduler", default=None, help="Override KSampler scheduler")
    parser.add_argument("--seed", type=int, default=None, help="Override seed")
    parser.add_argument("--width", type=int, default=None, help="Override image width")
    parser.add_argument("--height", type=int, default=None, help="Override image height")
    parser.add_argument("--use-llm", action="store_true", help="Force enable Ollama LLM prompt rewriting")
    parser.add_argument("--no-llm", action="store_true", help="Force disable Ollama LLM (use fixed_prompt_en)")
    parser.add_argument("--llm-model", default=None, help="Override Ollama model name")
    parser.add_argument("--llm-steps", type=int, choices=[1, 2], default=None, help="Override LLM rewrite passes (1 or 2)")
    parser.add_argument("--sys-prompt", default=None, help="Override LLM system_prompt_file path")
    parser.add_argument("--dry-run", action="store_true", help="Write resolved workflows without calling ComfyUI")
    args = parser.parse_args()

    config_path = (BASE_DIR / args.config) if not Path(args.config).is_absolute() else Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))

    # Apply CLI overrides to config copy
    overrides = config["comfyui"]["overrides"]
    if args.guidance is not None:
        overrides["flux_guidance"] = args.guidance
    if args.steps is not None:
        overrides["steps"] = args.steps
    if args.sampler is not None:
        overrides["sampler_name"] = args.sampler
    if args.scheduler is not None:
        overrides["scheduler"] = args.scheduler
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.width is not None and args.height is not None:
        overrides["resolution"] = [args.width, args.height]
    if args.use_llm:
        config["llm_pipeline"]["enabled"] = True
    if args.no_llm:
        config["llm_pipeline"]["enabled"] = False
    if args.llm_model is not None:
        config["llm_pipeline"]["model"] = args.llm_model
    if args.llm_steps is not None:
        config["llm_pipeline"]["steps"] = args.llm_steps
    if args.sys_prompt is not None:
        config["llm_pipeline"]["system_prompt_file"] = args.sys_prompt

    # Prepare items to run
    if args.prompt:
        items = [
            {
                "id": "adhoc_01",
                "category": "adhoc",
                "resolution": overrides["resolution"],
                "seed": overrides["seed"],
                "raw_user_prompt": args.prompt,
                "fixed_prompt_en": args.prompt,
            }
        ]
    else:
        dataset_path = (BASE_DIR / args.dataset) if not Path(args.dataset).is_absolute() else Path(args.dataset)
        dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
        items = dataset["items"]
        if args.item:
            items = [it for it in items if it["id"] in args.item]
            if not items:
                print(f"No dataset items matched: {args.item}", file=sys.stderr)
                return 1

    # Load workflow template
    wf_template_path = BASE_DIR / config["comfyui"]["workflow_template"]
    wf_template = json.loads(wf_template_path.read_text(encoding="utf-8"))

    # Create experiment output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = args.exp_name or f"{config.get('version', 'exp')}_{timestamp}"
    out_dir = BASE_DIR / "experiments" / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "exp_name": exp_name,
        "timestamp": timestamp,
        "config": config,
        "dry_run": args.dry_run,
        "results": [],
    }

    print(f"=== Experiment: {exp_name} ===")
    print(
        f"Engine: guidance={overrides['flux_guidance']} | steps={overrides['steps']} | "
        f"sampler={overrides['sampler_name']} | scheduler={overrides['scheduler']} | "
        f"llm_enabled={config['llm_pipeline']['enabled']}"
    )

    # Stage A: Rewrite all prompts via Ollama first (avoids VRAM ping-pong with ComfyUI)
    prepared_prompts: dict[str, tuple[str, dict | None]] = {}
    if config["llm_pipeline"]["enabled"]:
        free_comfyui_vram(config["endpoints"]["comfyui_url"])
        time.sleep(1.0)
        for idx, item in enumerate(items):
            item_id = item["id"]
            raw_prompt = item.get("raw_user_prompt") or item.get("user_prompt_fr") or ""
            print(f"[{item_id}] Rewriting French prompt via Ollama ({config['llm_pipeline']['model']}, {config['llm_pipeline']['steps']} pass)...")
            ka = 0 if idx == len(items) - 1 else "2m"
            prompt_en, llm_meta = rewrite_prompt_with_llm(config, raw_prompt, keep_alive_override=ka)
            prepared_prompts[item_id] = (prompt_en, llm_meta)
        unload_ollama_model(config["endpoints"]["ollama_url"], config["llm_pipeline"]["model"])
        time.sleep(1.5)
    else:
        for item in items:
            prepared_prompts[item["id"]] = (item["fixed_prompt_en"], None)

    # Stage B: Generate all images in ComfyUI (FLUX stays hot in VRAM across all items)
    for item in items:
        item_id = item["id"]
        item_overrides = copy.deepcopy(overrides)
        if args.width is None and args.height is None and "resolution" in item:
            item_overrides["resolution"] = item["resolution"]
        if args.seed is None and "seed" in item:
            item_overrides["seed"] = item["seed"]

        raw_prompt = item.get("raw_user_prompt") or item.get("user_prompt_fr") or ""
        prompt_en, llm_meta = prepared_prompts[item_id]

        wf = build_comfy_workflow(
            template=wf_template,
            node_map=config["comfyui"]["node_map"],
            prompt_en=prompt_en,
            overrides=item_overrides,
            filename_prefix=f"{exp_name}_{item_id}",
        )

        # Save resolved workflow JSON for full reproducibility
        (out_dir / f"{item_id}_workflow.json").write_text(
            json.dumps(wf, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        entry = {
            "id": item_id,
            "raw_user_prompt": raw_prompt,
            "final_prompt_en": prompt_en,
            "overrides": item_overrides,
            "llm_meta": llm_meta,
        }

        if args.dry_run:
            print(f"[{item_id}] Dry-run OK -> saved {item_id}_workflow.json")
            entry["status"] = "dry_run"
        else:
            print(f"[{item_id}] Generating in ComfyUI ({item_overrides['resolution'][0]}x{item_overrides['resolution'][1]}, {item_overrides['steps']} steps)...")
            comfy_res = submit_and_wait_comfyui(
                comfyui_url=config["endpoints"]["comfyui_url"],
                workflow=wf,
                out_dir=out_dir,
                base_name=item_id,
            )
            entry["comfyui"] = comfy_res
            entry["status"] = "ok"
            print(f"[{item_id}] Done in {comfy_res['elapsed_sec']}s -> {comfy_res['saved_files']}")

        report["results"].append(entry)
        # Update report incrementally after each image
        (out_dir / "run_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(f"=== Finished: {out_dir / 'run_report.json'} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
