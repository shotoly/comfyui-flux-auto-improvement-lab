#!/usr/bin/env python3
"""
H3.3 Validation Script — Stage 1 + Pass 1 Fused Router/Ratio/Brief (Text/JSON only, no ComfyUI).
Tests mistral-small3.1:24b hot in memory across 10 diverse short French user prompts,
then unloads with keep_alive=0.
"""

import json
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OLLAMA_URL = "http://100.107.117.5:11434"
MODEL = "mistral-small3.1:24b"
SYS_PROMPT = (BASE_DIR / "prompts" / "sys_pass1_router_brief_v1.txt").read_text(encoding="utf-8").strip()

TEST_CASES = [
    {
        "id": "01_portrait_marin",
        "prompt": "un portrait d'un vieux marin sur un quai en Bretagne",
        "expected_workflow": "flux1_dev_q6k_api.json",
        "expected_res": [[896, 1152]],
        "expected_clarify": False,
    },
    {
        "id": "02_portrait_paris",
        "prompt": "génère l'image d'une femme qui boit un thé en terrasse à Paris",
        "expected_workflow": "flux1_dev_q6k_api.json",
        "expected_res": [[896, 1152]],
        "expected_clarify": False,
    },
    {
        "id": "03_paysage_provence",
        "prompt": "un paysage de Provence au coucher du soleil",
        "expected_workflow": "flux1_dev_q6k_api.json",
        "expected_res": [[1152, 896]],
        "expected_clarify": False,
    },
    {
        "id": "04_interieur_horloger",
        "prompt": "un horloger dans son atelier la nuit",
        "expected_workflow": "flux1_dev_q6k_api.json",
        "expected_res": [[1152, 896]],
        "expected_clarify": False,
    },
    {
        "id": "05_plan_large_tokyo",
        "prompt": "une rue de Tokyo sous la pluie la nuit avec des néons",
        "expected_workflow": "flux1_dev_q6k_api.json",
        "expected_res": [[1152, 896]],
        "expected_clarify": False,
    },
    {
        "id": "06_objet_appareil",
        "prompt": "un vieil appareil photo argentique posé sur une table",
        "expected_workflow": "flux1_dev_q6k_api.json",
        "expected_res": [[1024, 1024]],
        "expected_clarify": False,
    },
    {
        "id": "07_macro_montre",
        "prompt": "une montre mécanique en acier posée sur une pierre sombre",
        "expected_workflow": "flux1_dev_q6k_api.json",
        "expected_res": [[1024, 1024]],
        "expected_clarify": False,
    },
    {
        "id": "08_affiche_texte",
        "prompt": "une affiche minimaliste pour un festival de jazz avec écrit JAZZ À MARSEILLE 2026",
        "expected_workflow": "qwen_image_api.json",
        "expected_res": [[896, 1152], [1024, 1024]],
        "expected_clarify": False,
    },
    {
        "id": "09_logo_boulangerie",
        "prompt": "un logo moderne et épuré pour une boulangerie artisanale nommée Le Fournil",
        "expected_workflow": "qwen_image_api.json",
        "expected_res": [[1024, 1024]],
        "expected_clarify": False,
    },
    {
        "id": "10_ambigue_sans_sujet",
        "prompt": "fais moi une belle image",
        "expected_workflow": None,
        "expected_res": [[896, 1152], [1152, 896], [1024, 1024]],
        "expected_clarify": True,
    },
]


def http_json(url: str, payload: dict, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    # Free ComfyUI VRAM first so Ollama gets maximum GPU layers
    try:
        http_json("http://100.107.117.5:8188/free", {"unload_models": True, "free_memory": True}, timeout=30)
        time.sleep(1.0)
    except Exception:
        pass

    results = []
    out_dir = BASE_DIR / "experiments" / "p3_h33_router_json_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, tc in enumerate(TEST_CASES):
        ka = 0 if idx == len(TEST_CASES) - 1 else "2m"
        t0 = time.perf_counter()
        res = http_json(
            f"{OLLAMA_URL}/api/chat",
            {
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": tc["prompt"]},
                ],
                "format": "json",
                "stream": False,
                "keep_alive": ka,
                "options": {"temperature": 0.2},
            },
        )
        dt = round(time.perf_counter() - t0, 2)
        raw = res.get("message", {}).get("content", "").strip()

        valid_json = False
        parsed = None
        try:
            parsed = json.loads(raw)
            valid_json = isinstance(parsed, dict)
        except Exception:
            pass

        wf_ok = False
        res_ok = False
        clarify_ok = False
        if valid_json:
            wf_ok = (tc["expected_workflow"] is None) or (parsed.get("workflow") == tc["expected_workflow"])
            res_ok = parsed.get("resolution") in tc["expected_res"]
            clarify_ok = parsed.get("needs_clarification") == tc["expected_clarify"]

        entry = {
            "id": tc["id"],
            "prompt": tc["prompt"],
            "elapsed_sec": dt,
            "valid_json": valid_json,
            "wf_ok": wf_ok,
            "res_ok": res_ok,
            "clarify_ok": clarify_ok,
            "parsed": parsed,
            "raw": raw if not valid_json else None,
        }
        results.append(entry)
        print(
            f"[{tc['id']}] {dt}s | json={valid_json} | wf={parsed.get('workflow') if parsed else None} (ok={wf_ok}) | "
            f"res={parsed.get('resolution') if parsed else None} (ok={res_ok}) | "
            f"clarify={parsed.get('needs_clarification') if parsed else None} (ok={clarify_ok})"
        )

    # Ensure VRAM is released
    try:
        http_json(f"{OLLAMA_URL}/api/generate", {"model": MODEL, "prompt": "", "keep_alive": 0}, timeout=30)
    except Exception:
        pass

    summary = {
        "model": MODEL,
        "total": len(results),
        "valid_json_count": sum(1 for r in results if r["valid_json"]),
        "wf_ok_count": sum(1 for r in results if r["wf_ok"]),
        "res_ok_count": sum(1 for r in results if r["res_ok"]),
        "clarify_ok_count": sum(1 for r in results if r["clarify_ok"]),
        "avg_sec": round(sum(r["elapsed_sec"] for r in results) / len(results), 2),
        "results": results,
    }
    report_path = out_dir / "h33_report.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== H3.3 Summary: JSON {summary['valid_json_count']}/10 | WF {summary['wf_ok_count']}/10 | RES {summary['res_ok_count']}/10 | CLARIFY {summary['clarify_ok_count']}/10 | avg={summary['avg_sec']}s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
