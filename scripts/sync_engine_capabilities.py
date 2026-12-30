#!/usr/bin/env python3
"""从上游官方仓库同步引擎支持能力清单至 app/engine_capabilities.json（仅 Python 标准库）。

同步来源：
1. leejet/stable-diffusion.cpp（examples/server/recipes/*.json）：全部官方模型 Recipe、必选组件槽位与推荐默认参数；
2. vllm-project/vllm-omni（vllm_omni/diffusion/registry.py）：全部官方支持的 Diffusers Pipeline _class_name。

用法：
  python3 scripts/sync_engine_capabilities.py [--sd-ref 400a530] [--omni-ref main]
"""

import argparse
import datetime
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "app" / "engine_capabilities.json"
UA = "colab-gpu-console/capability-sync"

# 补充常见统一多模态自回归架构（非 Diffusers Pipeline，走 vLLM-Omni config.json architectures）
BUILTIN_OMNI_ARCHITECTURES = [
    "Qwen2_5OmniForConditionalGeneration",
    "Qwen3OmniMoeForConditionalGeneration",
    "BagelForConditionalGeneration",
    "HunyuanImage3ForCausalMM",
    "Lfm3OmniForConditionalGeneration",
    "Lfm3AudioForConditionalGeneration",
    "MingFlashOmniForConditionalGeneration",
]


def _http_get_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _http_get_json(url: str, timeout: int = 20):
    return json.loads(_http_get_text(url, timeout=timeout))


def fetch_vllm_omni_pipelines(ref: str) -> list:
    url = f"https://raw.githubusercontent.com/vllm-project/vllm-omni/{ref}/vllm_omni/diffusion/registry.py"
    text = _http_get_text(url)
    names = sorted(set(re.findall(r'"([A-Za-z0-9_]+Pipeline)"\s*:', text)))
    return names


def _fetch_one_sd_recipe(ref: str, filename: str):
    url = f"https://raw.githubusercontent.com/leejet/stable-diffusion.cpp/{ref}/examples/server/recipes/{filename}"
    raw = _http_get_json(url)
    if not isinstance(raw, dict):
        return None
    rid = str(raw.get("id") or Path(filename).stem).strip()
    if not rid:
        return None
    slots = raw.get("slots") if isinstance(raw.get("slots"), list) else []
    required_slots = []
    optional_slots = []
    for s in slots:
        if not isinstance(s, dict):
            continue
        sid = str(s.get("id") or "").strip()
        if not sid:
            continue
        if s.get("required"):
            required_slots.append(sid)
        else:
            optional_slots.append(sid)
    required_any = []
    for grp in (raw.get("required_any") or []):
        if isinstance(grp, list):
            clean_grp = [str(x).strip() for x in grp if str(x).strip()]
            if clean_grp:
                required_any.append(clean_grp)
    model_url = str(raw.get("model_url") or "").strip()
    repo_slug = ""
    m = re.search(r"huggingface\.co/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)", model_url)
    if m:
        repo_slug = m.group(1)
    raw_defaults = raw.get("defaults") if isinstance(raw.get("defaults"), dict) else {}
    defaults = {}
    for k in ("steps", "cfg_scale", "sampling_method", "distilled_guidance", "width", "height"):
        if raw_defaults.get(k) is not None:
            defaults[k] = raw_defaults[k]
    return {
        "id": rid,
        "name": str(raw.get("name") or rid).strip(),
        "repo": repo_slug,
        "required_slots": required_slots,
        "required_any": required_any,
        "optional_slots": optional_slots,
        "defaults": defaults,
    }


def fetch_sd_recipes(ref: str) -> list:
    idx_url = f"https://api.github.com/repos/leejet/stable-diffusion.cpp/contents/examples/server/recipes?ref={ref}"
    items = _http_get_json(idx_url)
    files = sorted(
        x["name"]
        for x in items
        if isinstance(x, dict) and str(x.get("name") or "").endswith(".json")
    )
    recipes = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(lambda fn: _fetch_one_sd_recipe(ref, fn), files):
            if res:
                recipes.append(res)
    recipes.sort(key=lambda x: x["id"])
    return recipes


def main():
    parser = argparse.ArgumentParser(description="同步上游引擎支持能力清单")
    parser.add_argument("--sd-ref", default="400a530", help="stable-diffusion.cpp Git ref")
    parser.add_argument("--omni-ref", default="main", help="vllm-omni Git ref")
    args = parser.parse_args()

    pipelines = fetch_vllm_omni_pipelines(args.omni_ref)
    recipes = fetch_sd_recipes(args.sd_ref)

    payload = {
        "schema_version": 1,
        "synced_at": datetime.date.today().isoformat(),
        "vllm_omni": {
            "source_ref": args.omni_ref,
            "supported_pipelines": pipelines,
            "supported_architectures": list(BUILTIN_OMNI_ARCHITECTURES),
        },
        "sd_cpp": {
            "source_ref": args.sd_ref,
            "recipes": recipes,
        },
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已同步至 {OUT_PATH}：vLLM-Omni Pipelines={len(pipelines)}，sd.cpp Recipes={len(recipes)}")


if __name__ == "__main__":
    main()
