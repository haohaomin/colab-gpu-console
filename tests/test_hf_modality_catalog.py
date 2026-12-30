#!/usr/bin/env python3
"""轨道 A 单元测试：Hugging Face 三层模态分类、陷阱仓过滤、多精度 Diffusers 变体聚合、
可选 HF_TOKEN 门控解锁与脱敏，以及双引擎（sd.cpp / vllm-omni）严格显存匹配。
"""

import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import model_catalog as mc

GIB = mc.GIB


class TestModalityClassification(unittest.TestCase):
    """S1：三层模态定位器、MODALITY_META 常量与文件名模态识别。"""

    def test_modality_meta_contract(self):
        expected = {
            "text": ("文本对话", "文本", "💬"),
            "vision": ("图文理解", "视觉", "👁️"),
            "image": ("图片生成", "图片", "🎨"),
            "video": ("视频生成", "视频", "🎬"),
            "unknown": ("通用/待识别", "通用", "📦"),
        }
        self.assertEqual(set(mc.MODALITY_META.keys()), set(expected.keys()))
        for key, (label, short, icon) in expected.items():
            item = mc.MODALITY_META[key]
            self.assertEqual(item["id"], key)
            self.assertEqual(item["label"], label)
            self.assertEqual(item["short"], short)
            self.assertEqual(item["icon"], icon)

    def test_layer1_pipeline_tag_classification(self):
        cases = [
            ({"id": "org/a", "pipeline_tag": "text-to-video"}, "video"),
            ({"id": "org/b", "pipeline_tag": "image-to-video"}, "video"),
            ({"id": "org/c", "pipeline_tag": "video-to-video"}, "video"),
            ({"id": "org/d", "pipeline_tag": "text-to-image"}, "image"),
            ({"id": "org/e", "pipeline_tag": "image-to-image"}, "image"),
            ({"id": "org/f", "pipeline_tag": "image-text-to-text"}, "vision"),
            ({"id": "org/g", "pipeline_tag": "visual-question-answering"}, "vision"),
            ({"id": "org/h", "pipeline_tag": "text-generation"}, "text"),
            ({"id": "org/i", "pipeline_tag": "conversational"}, "text"),
        ]
        for meta, expected in cases:
            self.assertEqual(mc.classify_hf_modality(meta), expected, meta)

    def test_layer2_tags_and_library_fallback(self):
        self.assertEqual(
            mc.classify_hf_modality({"id": "custom/repo-1", "tags": ["wan2.2", "diffusers"]}),
            "video",
        )
        self.assertEqual(
            mc.classify_hf_modality({"id": "custom/repo-2", "tags": ["flux", "diffusers"]}),
            "image",
        )
        self.assertEqual(
            mc.classify_hf_modality({"id": "custom/repo-3", "tags": ["vlm", "multimodal"]}),
            "vision",
        )
        self.assertEqual(
            mc.classify_hf_modality({"id": "custom/repo-4", "library_name": "diffusers"}),
            "image",
        )
        self.assertEqual(
            mc.classify_hf_modality({"id": "custom/repo-5", "tags": ["text-generation"]}),
            "text",
        )

    def test_layer3_repo_name_and_file_tree_heuristics(self):
        video_repos = [
            "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "Lightricks/LTX-2",
            "Lightricks/LTX-Video",
            "tencent/HunyuanVideo",
            "THUDM/CogVideoX-5b",
        ]
        for rid in video_repos:
            self.assertEqual(mc.classify_hf_modality({"id": rid}), "video", rid)

        image_repos = [
            "black-forest-labs/FLUX.1-dev",
            "Comfy-Org/Qwen-Image",
            "Tongyi-MAI/Z-Image-Turbo",
            "stabilityai/stable-diffusion-xl-base-1.0",
            "stabilityai/stable-diffusion-3.5-large",
            "HiDream-ai/HiDream-I1-Full",
            "THUDM/GLM-Image",
        ]
        for rid in image_repos:
            self.assertEqual(mc.classify_hf_modality({"id": rid}), "image", rid)

        # 图文理解（含 -vl- 或文件树含 mmproj）
        self.assertEqual(mc.classify_hf_modality({"id": "Qwen/Qwen2.5-VL-7B-Instruct-GGUF"}), "vision")
        self.assertEqual(
            mc.classify_hf_modality(
                {"id": "community/CustomModel-GGUF"},
                siblings=["custom-q4.gguf", "mmproj-model-f16.gguf"],
            ),
            "vision",
        )

        # 普通 LLM GGUF / NInfer
        self.assertEqual(
            mc.classify_hf_modality({"id": "unsloth/Qwen3.8-27B-GGUF"}, siblings=["Qwen3.8-27B-Q4_K_M.gguf"]),
            "text",
        )
        self.assertEqual(
            mc.classify_hf_modality({"id": "tuolaku/qwen4_35b_a3b_uncensored_allowA4.ninfer"}),
            "text",
        )

        # 无法判断的普通未知仓
        self.assertEqual(
            mc.classify_hf_modality({"id": "Org/OnlySafetensors"}, siblings=["model.safetensors"]),
            "unknown",
        )

    def test_classify_filename_modality_and_drive_catalog_annotation(self):
        self.assertEqual(mc.classify_filename_modality("Wan2.1-T2V-1.3B.diffusers"), "video")
        self.assertEqual(mc.classify_filename_modality("sd_xl_base_1.0.safetensors"), "image")
        self.assertEqual(mc.classify_filename_modality("Qwen2.5-VL-7B-Q4_K_M.gguf"), "vision")
        self.assertEqual(mc.classify_filename_modality("Qwen3-8B-Q4_K_M.gguf"), "text")
        self.assertEqual(mc.classify_filename_modality("random_weights.bin"), "unknown")

        fake_scan = {
            "available": True,
            "stale": False,
            "refreshing": False,
            "checked_at": "12:00:00",
            "error": "",
            "quota": {"known": False},
            "files": [
                {"name": "Qwen3-8B-Q4_K_M.gguf", "size": 5 * GIB, "size_gb": 5.0, "kind": "weight", "format": "gguf"},
                {"name": "sd_xl_base_1.0.safetensors", "size": 6 * GIB, "size_gb": 6.0, "kind": "weight", "format": "safetensors"},
                {"name": "Qwen2.5-VL-7B-Q4_K_M.gguf", "size": 5 * GIB, "size_gb": 5.0, "kind": "weight", "format": "gguf"},
            ],
        }
        with mock.patch.object(mc, "scan_drive_files", return_value=fake_scan):
            cat = mc.build_drive_models_catalog("/tmp/fake-private-dir")

        by_file = {f["name"]: f for f in cat["files"]}
        self.assertEqual(by_file["Qwen3-8B-Q4_K_M.gguf"]["modality"], "text")
        self.assertEqual(by_file["Qwen3-8B-Q4_K_M.gguf"]["modality_icon"], "💬")
        self.assertEqual(by_file["sd_xl_base_1.0.safetensors"]["modality"], "image")
        self.assertEqual(by_file["sd_xl_base_1.0.safetensors"]["modality_icon"], "🎨")
        self.assertEqual(by_file["sd_xl_base_1.0.safetensors"]["modality_label"], "图片生成")
        self.assertEqual(by_file["Qwen2.5-VL-7B-Q4_K_M.gguf"]["modality"], "vision")
        self.assertEqual(by_file["Qwen2.5-VL-7B-Q4_K_M.gguf"]["modality_icon"], "👁️")

        by_model = {m["file"]: m for m in cat["models"]}
        self.assertEqual(by_model["sd_xl_base_1.0.safetensors"]["engine"], "sd.cpp")
        self.assertEqual(by_model["sd_xl_base_1.0.safetensors"]["modality"], "image")

    def test_search_hf_models_modality_filter_and_missing_pipeline_tag(self):
        fake_repos = [
            {
                "id": "Comfy-Org/Qwen-Image",
                "downloads": 40000,
                "likes": 300,
                "gated": False,
                "private": False,
                "siblings": [{"rfilename": "model_index.json"}, {"rfilename": "transformer/model.safetensors"}],
            },
            {
                "id": "unsloth/Qwen3.8-27B-GGUF",
                "downloads": 80000,
                "likes": 500,
                "gated": False,
                "private": False,
                "siblings": [{"rfilename": "Qwen3.8-27B-Q4_K_M.gguf"}],
            },
            {
                "id": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                "downloads": 60000,
                "likes": 450,
                "gated": False,
                "private": False,
                "siblings": [{"rfilename": "model_index.json"}, {"rfilename": "transformer/diffusion_pytorch_model.safetensors"}],
            },
        ]
        with mock.patch.object(mc, "_hf_get_json", return_value=fake_repos):
            img_res = mc.search_hf_models("Qwen", modality="image")
            vid_res = mc.search_hf_models("Wan", modality="video")
            txt_res = mc.search_hf_models("Qwen", modality="text")

        self.assertTrue(img_res["ok"])
        self.assertEqual([i["repo"] for i in img_res["items"]], ["Comfy-Org/Qwen-Image"])
        self.assertEqual(img_res["items"][0]["modality"], "image")
        self.assertEqual(img_res["items"][0]["modality_icon"], "🎨")
        self.assertEqual(img_res["items"][0]["engine"], "vllm-omni")
        self.assertTrue(img_res["items"][0]["usable"])

        self.assertEqual([i["repo"] for i in vid_res["items"]], ["Wan-AI/Wan2.2-T2V-A14B-Diffusers"])
        self.assertEqual(vid_res["items"][0]["modality"], "video")
        self.assertEqual(vid_res["items"][0]["modality_icon"], "🎬")

        self.assertEqual([i["repo"] for i in txt_res["items"]], ["unsloth/Qwen3.8-27B-GGUF"])
        self.assertEqual(txt_res["items"][0]["modality"], "text")
        self.assertEqual(txt_res["items"][0]["engine"], "llama.cpp")

        # 空关键词按模态浏览时，应自动携带对应 HF pipeline_tag
        captured_urls = []

        def fake_browse(url, timeout=12):
            captured_urls.append(url)
            return [fake_repos[2]]

        with mock.patch.object(mc, "_hf_get_json", side_effect=fake_browse):
            browse_vid = mc.search_hf_models("", modality="video")
        self.assertTrue(browse_vid["ok"])
        self.assertTrue(any("pipeline_tag=text-to-video" in u for u in captured_urls))


class TestTrapReposAndDiffusersVariants(unittest.TestCase):
    """S2 & S3：陷阱仓过滤（LoRA / 散装缺件 GGUF）与多精度巨型 Diffusers 仓变体聚合。"""

    def test_s2_blocks_lora_and_incomplete_diffusion_gguf_allows_standalone_sd(self):
        fake_repos = [
            {
                "id": "artist/flux-anime-lora",
                "pipeline_tag": "text-to-image",
                "tags": ["lora", "flux"],
                "downloads": 50000,
                "gated": False,
                "private": False,
                "siblings": [{"rfilename": "flux_anime_lora.safetensors"}],
            },
            {
                "id": "city96/FLUX.1-dev-gguf",
                "downloads": 70000,
                "gated": False,
                "private": False,
                "siblings": [{"rfilename": "flux1-dev-Q4_K_S.gguf"}],
            },
            {
                "id": "QuantStack/Wan2.2-T2V-A14B-GGUF",
                "downloads": 30000,
                "gated": False,
                "private": False,
                "siblings": [{"rfilename": "Wan2.2-T2V-A14B-Q4_K_M.gguf"}],
            },
            {
                "id": "RunDiffusion/Juggernaut-XL-v9",
                "pipeline_tag": "text-to-image",
                "downloads": 40000,
                "gated": False,
                "private": False,
                "siblings": [{"rfilename": "Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors"}],
            },
            {
                "id": "sd-community/sdxl-turbo-gguf",
                "pipeline_tag": "text-to-image",
                "downloads": 12000,
                "gated": False,
                "private": False,
                "siblings": [{"rfilename": "sdxl-turbo-Q4_K_M.gguf"}],
            },
        ]
        with mock.patch.object(mc, "_hf_get_json", return_value=fake_repos):
            res = mc.search_hf_models("image", limit=15)

        by_repo = {item["repo"]: item for item in res["items"]}

        # 1. 纯 LoRA 补丁仓必须置灰禁选
        lora_item = by_repo["artist/flux-anime-lora"]
        self.assertFalse(lora_item["usable"])
        self.assertEqual(lora_item["blocked_reason"], "检测到为 LoRA 补丁权重，无法单独部署")
        self.assertEqual(lora_item["trap_type"], "lora")

        # 2. 缺配套编码器/VAE 的 FLUX / Wan 散装 GGUF 仓必须置灰禁选
        flux_gguf = by_repo["city96/FLUX.1-dev-gguf"]
        self.assertFalse(flux_gguf["usable"])
        self.assertIn("缺少配套文本编码器/VAE", flux_gguf["blocked_reason"])

        wan_gguf = by_repo["QuantStack/Wan2.2-T2V-A14B-GGUF"]
        self.assertFalse(wan_gguf["usable"])
        self.assertIn("缺少配套文本编码器/VAE", wan_gguf["blocked_reason"])

        # 3. 完整单文件 SDXL safetensors 与 SDXL GGUF 可走 sd.cpp
        ckpt_item = by_repo["RunDiffusion/Juggernaut-XL-v9"]
        self.assertTrue(ckpt_item["usable"])
        self.assertEqual(ckpt_item["engine"], "sd.cpp")
        self.assertIn("safetensors", ckpt_item["formats"])

        sd_gguf = by_repo["sd-community/sdxl-turbo-gguf"]
        self.assertTrue(sd_gguf["usable"])
        self.assertEqual(sd_gguf["engine"], "sd.cpp")
        self.assertIn("gguf", sd_gguf["formats"])

        # 展开纯 LoRA 仓时同样返回空可用列表与 LoRA 拦截提示
        with mock.patch.object(
            mc,
            "_hf_get_json",
            side_effect=[
                {"id": "artist/flux-anime-lora", "tags": ["lora", "flux"], "gated": False, "private": False},
                [{"type": "file", "path": "flux_anime_lora.safetensors", "size": 200 * 1024 * 1024}],
            ],
        ):
            lora_listed = mc.list_hf_model_files("artist/flux-anime-lora")
        self.assertTrue(lora_listed["ok"])
        self.assertEqual(lora_listed["files"], [])
        self.assertIn("LoRA", lora_listed["msg"])

    def test_s3_multi_precision_giant_diffusers_repo_variant_aggregation(self):
        """模拟 292 GiB 的 Lightricks/LTX-2 仓库，按精度变体拆解而非整仓相加。"""
        fake_meta = {
            "id": "Lightricks/LTX-2",
            "pipeline_tag": "text-to-video",
            "library_name": "diffusers",
            "gated": False,
            "private": False,
        }
        fake_tree = [
            {"type": "file", "path": "model_index.json", "size": 1024},
            {"type": "file", "path": "scheduler/scheduler_config.json", "size": 2048},
            {"type": "file", "path": "tokenizer/tokenizer.json", "size": 4 * 1024 * 1024},
            {"type": "file", "path": "text_encoder/model-00001-of-00002.safetensors", "lfs": {"size": 4 * GIB}},
            {"type": "file", "path": "text_encoder/model-00002-of-00002.safetensors", "lfs": {"size": 4 * GIB}},
            {"type": "file", "path": "vae/diffusion_pytorch_model.safetensors", "lfs": {"size": 1 * GIB}},
            # 多精度变体主权重（整仓远超 96 GiB）
            {"type": "file", "path": "ltx-2-19b-dev-fp8.safetensors", "lfs": {"size": 18 * GIB}},
            {"type": "file", "path": "ltx-2-19b-distilled-fp8.safetensors", "lfs": {"size": 18 * GIB}},
            {"type": "file", "path": "ltx-2-19b-distilled.safetensors", "lfs": {"size": 38 * GIB}},
            {"type": "file", "path": "ltx-2-19b-dev.safetensors", "lfs": {"size": 38 * GIB}},
            {"type": "file", "path": "ltx-2-19b-dev-fp32.safetensors", "lfs": {"size": 170 * GIB}},
        ]

        with mock.patch.object(mc, "_hf_get_json", side_effect=[fake_meta, fake_tree]):
            res = mc.list_hf_model_files("Lightricks/LTX-2")

        self.assertTrue(res["ok"])
        self.assertEqual(res["modality"], "video")
        by_variant = {f["variant"]: f for f in res["files"]}
        self.assertIn("fp8", by_variant)
        self.assertIn("fp8-distilled", by_variant)
        self.assertIn("distilled", by_variant)
        self.assertIn("bf16", by_variant)
        self.assertIn("fp32", by_variant)

        # FP8 变体仅含共享基座（9 GiB）+ fp8 权重（18 GiB）= ~27 GiB，绝非 292 GiB
        fp8 = by_variant["fp8"]
        self.assertEqual(fp8["format"], "diffusers")
        self.assertEqual(fp8["engine"], "vllm-omni")
        self.assertAlmostEqual(fp8["size_gb"], 27.0, delta=0.1)
        self.assertTrue(fp8["usable"])
        self.assertIn("a100", fp8["compatible_gpus"])
        self.assertIn("g4", fp8["compatible_gpus"])
        self.assertNotIn("t4", fp8["compatible_gpus"])

        asset = fp8["assets"][0]
        self.assertEqual(asset["role"], "diffusers_repo")
        self.assertTrue(asset["name"].endswith(".diffusers"))
        self.assertEqual(asset["remote_path"], "model_index.json")
        self.assertEqual(asset["size"], fp8["size_bytes"])
        self.assertIn("ltx-2-19b-dev-fp8.safetensors", asset["allow_patterns"])
        self.assertNotIn("ltx-2-19b-dev-fp32.safetensors", asset["allow_patterns"])
        self.assertNotIn("ltx-2-19b-dev.safetensors", asset["allow_patterns"])

        # FP32 巨型变体（179 GiB）自动标不可用（超 96G）
        self.assertFalse(by_variant["fp32"]["usable"])
        self.assertIn("96G", by_variant["fp32"]["unusable_reason"])

        # 防客户端篡改小体积绕过显存检查：伪造 size=1024 必须被权威缓存覆盖回 ~27 GiB
        forged = dict(fp8)
        forged["assets"] = [dict(asset, size=1024)]
        forged["size_bytes"] = 1024
        match = mc.evaluate_strict_match(forged, ["t4"], strict=True)
        self.assertFalse(match["valid"])
        self.assertGreaterEqual(match["model"]["size_bytes"], 26 * GIB)
        self.assertIn("显存不足", " ".join(match["errors"]))


class TestOptionalHfTokenAndRedaction(unittest.TestCase):
    """S4 & S5：门控仓在有无 HF_TOKEN 下的差异行为、401/403 精确区分与全链路脱敏。"""

    def test_s4_gated_repo_without_and_with_hf_token(self):
        fake_repos = [
            {
                "id": "black-forest-labs/FLUX.1-dev",
                "pipeline_tag": "text-to-image",
                "downloads": 500000,
                "gated": "manual",
                "private": False,
                "siblings": [
                    {"rfilename": "model_index.json"},
                    {"rfilename": "transformer/diffusion_pytorch_model.safetensors"},
                ],
            }
        ]
        # 1. 无 HF_TOKEN：门控拦截
        with mock.patch.object(mc, "_hf_get_json", return_value=fake_repos):
            no_tok = mc.search_hf_models("FLUX.1-dev", modality="image")
        item_blocked = no_tok["items"][0]
        self.assertFalse(item_blocked["usable"])
        self.assertTrue(item_blocked["gated"])
        self.assertTrue(item_blocked["requires_hf_token"])
        self.assertIn("HF_TOKEN", item_blocked["blocked_reason"])

        # 2. 提供 HF_TOKEN：解锁为可用并透传 Authorization Header
        seen_tokens = []

        def fake_authed_search(url, timeout=12, hf_token=""):
            seen_tokens.append(hf_token)
            return fake_repos

        secret_tok = "hf_TestSecretToken1234567890"
        with mock.patch.object(mc, "_hf_get_json", side_effect=fake_authed_search):
            with_tok = mc.search_hf_models("FLUX.1-dev", modality="image", hf_token=secret_tok)
        self.assertEqual(seen_tokens, [secret_tok])
        item_ok = with_tok["items"][0]
        self.assertTrue(item_ok["usable"])
        self.assertTrue(item_ok["gated"])
        self.assertTrue(item_ok["requires_hf_token"])
        self.assertEqual(item_ok["engine"], "vllm-omni")

        # 3. 展开门控仓：无 token 直接拦截；有 token 正常展开并标记 hf_auth_required=True
        fake_meta = {"id": "black-forest-labs/FLUX.1-dev", "pipeline_tag": "text-to-image", "gated": "manual", "private": False}
        fake_tree = [
            {"type": "file", "path": "model_index.json", "size": 512},
            {"type": "file", "path": "transformer/diffusion_pytorch_model.safetensors", "lfs": {"size": 22 * GIB}},
        ]
        with mock.patch.object(mc, "_hf_get_json", return_value=fake_meta):
            blocked_files = mc.list_hf_model_files("black-forest-labs/FLUX.1-dev")
        self.assertFalse(blocked_files["ok"])
        self.assertTrue(blocked_files["gated"])
        self.assertIn("HF_TOKEN", blocked_files["msg"])

        with mock.patch.object(mc, "_hf_get_json", side_effect=[fake_meta, fake_tree]):
            unlocked_files = mc.list_hf_model_files("black-forest-labs/FLUX.1-dev", hf_token=secret_tok)
        self.assertTrue(unlocked_files["ok"])
        self.assertEqual(len(unlocked_files["files"]), 1)
        self.assertTrue(unlocked_files["files"][0]["hf_auth_required"])
        self.assertNotIn(secret_tok, json.dumps(unlocked_files, ensure_ascii=False))

    def test_s5_distinguish_401_vs_403_and_redact_token_everywhere(self):
        secret_tok = "hf_VerySecretLiveToken987654"
        url = "https://huggingface.co/api/models/black-forest-labs/FLUX.1-dev"

        err_401 = urllib.error.HTTPError(url, 401, "Unauthorized", {}, io.BytesIO(b""))
        with mock.patch.object(mc, "_hf_get_json", side_effect=err_401):
            r401 = mc.list_hf_model_files("black-forest-labs/FLUX.1-dev", hf_token=secret_tok)
        self.assertFalse(r401["ok"])
        self.assertEqual(r401["http_status"], 401)
        self.assertEqual(r401["auth_error"], "invalid_token")
        self.assertIn("401", r401["msg"])
        self.assertNotIn(secret_tok, r401["msg"])

        err_403 = urllib.error.HTTPError(url, 403, "Forbidden", {}, io.BytesIO(b""))
        with mock.patch.object(mc, "_hf_get_json", side_effect=err_403):
            r403 = mc.list_hf_model_files("black-forest-labs/FLUX.1-dev", hf_token=secret_tok)
        self.assertFalse(r403["ok"])
        self.assertEqual(r403["http_status"], 403)
        self.assertEqual(r403["auth_error"], "license_required")
        self.assertIn("同意", r403["msg"])
        self.assertIn("403", r403["msg"])
        self.assertNotIn(secret_tok, r403["msg"])

        # 验证 _hf_get_json 真实注入 Authorization 头并在异常时脱敏
        captured_req = {}

        def fake_urlopen(req, timeout=12):
            captured_req["auth"] = req.get_header("Authorization")
            raise RuntimeError(f"boom with token {secret_tok} leaked")

        with mock.patch.object(mc.urllib.request, "urlopen", side_effect=fake_urlopen):
            with self.assertRaises(RuntimeError) as ctx:
                mc._hf_get_json(url, timeout=5, hf_token=secret_tok)
        self.assertEqual(captured_req["auth"], f"Bearer {secret_tok}")
        self.assertNotIn(secret_tok, str(ctx.exception))
        self.assertNotIn("hf_", str(ctx.exception))
        self.assertIn("***", str(ctx.exception))

        # 独立脱敏工具验证
        self.assertEqual(
            mc.redact_hf_token(f"Authorization: Bearer {secret_tok} & hf_AnotherTok1234", secret_tok),
            "Authorization: Bearer *** & ***",
        )


class TestDualEngineMatchingAndDeploySpecV2(unittest.TestCase):
    """S6 & deploy-spec v2：双引擎 6 档 GPU 严格显存匹配、v1/v2 契约与路径安全防注入。"""

    def test_gpu_catalog_supports_dual_media_engines(self):
        for gpu in mc.GPU_CATALOG:
            self.assertIn("sd.cpp", gpu["engines"], gpu["id"])
            self.assertIn("vllm-omni", gpu["engines"], gpu["id"])
        # 确认原有 LLM 引擎边界未破坏
        self.assertNotIn("ninfer", mc.GPU_BY_ID["a100"]["engines"])
        self.assertNotIn("ninfer-all", mc.GPU_BY_ID["l4"]["engines"])
        self.assertNotIn("ninfer-all", mc.GPU_BY_ID["t4"]["engines"])

    def test_s6_strict_vram_matching_across_sd_cpp_and_vllm_omni(self):
        # 1. 低显存 sd.cpp 生图模型（4.5 GiB SDXL Q4 GGUF）→ T4/L4/A100/H100/G4 全 6 档兼容
        sd_small = {
            "id": "sdxl-q4",
            "name": "sdxl-turbo-Q4_K_M.gguf",
            "file": "sdxl-turbo-Q4_K_M.gguf",
            "format": "gguf",
            "engine": "sd.cpp",
            "modality": "image",
            "size_bytes": int(4.5 * GIB),
            "assets": [{"role": "model", "name": "sdxl-turbo-Q4_K_M.gguf", "size": int(4.5 * GIB)}],
        }
        m_sd = mc.evaluate_strict_match(sd_small, ["t4", "l4"], strict=True)
        self.assertTrue(m_sd["valid"], m_sd["errors"])
        self.assertEqual(m_sd["model"]["engine"], "sd.cpp")
        self.assertEqual(set(m_sd["recommended_gpus"]), set(mc.VALID_GPU_IDS))

        # 2. 小体积 vllm-omni 视频模型（Wan2.1-1.3B 约 8 GiB）→ L4 (24G) / T4 (16G) 可跑
        wan_small = {
            "id": "wan21-1.3b",
            "name": "Wan2.1-T2V-1.3B-Diffusers",
            "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
            "file": "wan-ai-wan2.1-t2v-1.3b-diffusers.diffusers",
            "format": "diffusers",
            "engine": "vllm-omni",
            "modality": "video",
            "assets": [{
                "role": "diffusers_repo",
                "name": "wan-ai-wan2.1-t2v-1.3b-diffusers.diffusers",
                "remote_path": "model_index.json",
                "size": 8 * GIB,
                "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "allow_patterns": ["model_index.json", "*.json", "transformer/*"],
            }],
        }
        m_wan_s = mc.evaluate_strict_match(wan_small, ["l4", "t4"], strict=True)
        self.assertTrue(m_wan_s["valid"], m_wan_s["errors"])
        self.assertIn("l4", m_wan_s["recommended_gpus"])
        self.assertIn("t4", m_wan_s["recommended_gpus"])

        # 3. 大型视频模型（Wan2.2-A14B 约 48 GiB）→ min_vram_gb > 40，必须禁选 T4 / L4 / A100-40G
        wan_big = {
            "id": "wan22-a14b",
            "name": "Wan2.2-T2V-A14B-Diffusers",
            "repo": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "file": "wan-ai-wan2.2-t2v-a14b-diffusers.diffusers",
            "format": "diffusers",
            "engine": "vllm-omni",
            "modality": "video",
            "hf_auth_required": True,
            "engine_args": {"precision_variant": "bf16", "vae_tiling": True},
            "assets": [{
                "role": "diffusers_repo",
                "name": "wan-ai-wan2.2-t2v-a14b-diffusers.diffusers",
                "remote_path": "model_index.json",
                "size": 48 * GIB,
                "repo": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                "allow_patterns": ["model_index.json", "*.json", "transformer/*"],
            }],
        }
        m_wan_big_bad = mc.evaluate_strict_match(wan_big, ["a100_std", "l4", "t4"], strict=True)
        self.assertFalse(m_wan_big_bad["valid"])
        self.assertGreater(m_wan_big_bad["model"]["min_vram_gb"], 40)
        for small_gpu in ("t4", "l4", "a100_std"):
            self.assertNotIn(small_gpu, m_wan_big_bad["recommended_gpus"])
        self.assertEqual(m_wan_big_bad["recommended_gpus"], ["g4", "h100", "a100"])

        m_wan_big_ok = mc.evaluate_strict_match(wan_big, ["a100", "h100", "g4"], strict=True)
        self.assertTrue(m_wan_big_ok["valid"], m_wan_big_ok["errors"])

    def test_deploy_spec_v1_backward_compat_and_v2_media_contract(self):
        # 1. 原 LLM 保持 schema_version == 1，向后兼容
        llm_cfg = {
            "selectedModel": mc.BUILTIN_BY_ID["qwen4-35b-a3b-iq3-xxs-v3"],
            "autoCacheDrive": True,
        }
        spec_v1 = mc.build_deploy_spec("g4", llm_cfg)
        self.assertEqual(spec_v1["schema_version"], 1)
        self.assertEqual(spec_v1["engine"], "ninfer-all")
        # 核验原 LLM 显存估算公式数值 100% 不变
        self.assertEqual(mc.estimate_min_vram_gb(9 * GIB, "gguf"), 13)
        self.assertEqual(mc.estimate_min_vram_gb(30 * GIB, "ninfer"), 40)

        # 2. vllm-omni 媒体引擎输出 schema_version == 2，绝不含明文 HF_TOKEN
        media_cfg = {
            "selectedModel": {
                "id": "flux1-dev",
                "name": "FLUX.1-dev · BF16",
                "repo": "black-forest-labs/FLUX.1-dev",
                "file": "black-forest-labs-flux.1-dev.diffusers",
                "format": "diffusers",
                "engine": "vllm-omni",
                "modality": "image",
                "hf_auth_required": True,
                "engine_args": {"precision_variant": "bf16"},
                "assets": [{
                    "role": "diffusers_repo",
                    "name": "black-forest-labs-flux.1-dev.diffusers",
                    "remote_path": "model_index.json",
                    "size": 22 * GIB,
                    "repo": "black-forest-labs/FLUX.1-dev",
                    "allow_patterns": ["model_index.json", "*.json", "transformer/*"],
                }],
            },
            "hfToken": "hf_ShouldNeverEnterDeploySpec1234",
            "autoCacheDrive": True,
        }
        spec_v2 = mc.build_deploy_spec("a100_std", media_cfg)
        self.assertEqual(spec_v2["schema_version"], 2)
        self.assertEqual(spec_v2["engine"], "vllm-omni")
        self.assertEqual(spec_v2["modality"], "image")
        self.assertTrue(spec_v2["hf_auth_required"])
        self.assertEqual(spec_v2["engine_args"]["precision_variant"], "bf16")
        serialized = json.dumps(spec_v2, ensure_ascii=False)
        self.assertNotIn("hf_ShouldNeverEnterDeploySpec1234", serialized)
        self.assertNotIn("hf_token", serialized.lower())

        # 3. sd.cpp 生图单文件输出 schema_version == 2
        sd_cfg = {
            "selectedModel": {
                "id": "juggernaut-xl",
                "name": "Juggernaut-XL.safetensors",
                "file": "Juggernaut-XL.safetensors",
                "format": "safetensors",
                "engine": "sd.cpp",
                "modality": "image",
                "assets": [{"role": "model", "name": "Juggernaut-XL.safetensors", "size": 6 * GIB}],
            }
        }
        spec_sd = mc.build_deploy_spec("t4", sd_cfg)
        self.assertEqual(spec_sd["schema_version"], 2)
        self.assertEqual(spec_sd["engine"], "sd.cpp")
        self.assertEqual(spec_sd["modality"], "image")
        self.assertFalse(spec_sd["hf_auth_required"])

    def test_security_path_traversal_and_injection_still_blocked(self):
        # 路径穿越、前导连字符、非法扩展名、分片 safetensors、恶意 allow_patterns 与未知 engine_args
        self.assertEqual(mc.validate_safe_basename("../evil.safetensors"), "")
        self.assertEqual(mc.validate_safe_basename("-evil.diffusers"), "")
        self.assertEqual(mc.validate_safe_basename("evil.sh"), "")
        self.assertEqual(mc.validate_safe_basename("ok.safetensors\nrm -rf /"), "")
        self.assertEqual(mc.validate_safe_remote_path("../secret/model_index.json", allow_diffusers_index=True), "")
        self.assertEqual(mc.validate_safe_remote_path("--revision=evil/a.safetensors"), "")

        with self.assertRaises(ValueError):
            mc.normalize_selected_model({
                "name": "sharded",
                "assets": [{"role": "model", "name": "model-00001-of-00004.safetensors", "size": 4 * GIB}],
            }, strict=True)

        with self.assertRaises(ValueError):
            mc.normalize_selected_model({
                "name": "bad-patterns",
                "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "assets": [{
                    "role": "diffusers_repo",
                    "name": "wan.diffusers",
                    "remote_path": "model_index.json",
                    "size": 8 * GIB,
                    "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                    "allow_patterns": ["../../etc/passwd"],
                }],
            }, strict=True)

        with self.assertRaises(ValueError):
            mc.normalize_selected_model({
                "name": "bad-args",
                "engine_args": {"extra_cmd": "; rm -rf /"},
                "assets": [{"role": "model", "name": "ok.safetensors", "size": 6 * GIB}],
            }, strict=True)

    def test_s21_versioned_diffusers_slug_unique_no_stem_truncation(self):
        self.assertEqual(mc.slugify_repo_variant("Wan-AI/Wan2.2-TI2V-5B-Diffusers", "default"), "wan2-2-ti2v-5b-diffusers")
        self.assertEqual(mc.slugify_repo_variant("Wan-AI/Wan2.1-T2V-14B-Diffusers", "fp8"), "wan2-1-t2v-14b-diffusers-fp8")
        self.assertEqual(mc.slugify_repo_variant("black-forest-labs/FLUX.1-dev", "fp8"), "flux-1-dev-fp8")
        self.assertEqual(mc.slugify_repo_variant("black-forest-labs/FLUX.1-dev", "bf16"), "flux-1-dev-bf16")
        self.assertEqual(mc.slugify_repo_variant("black-forest-labs/FLUX.1-schnell", "default"), "flux-1-schnell")

        tree_flux = [
            {"type": "file", "path": "model_index.json", "size": 512},
            {"type": "file", "path": "transformer/flux_fp8.safetensors", "size": 12 * GIB},
            {"type": "file", "path": "transformer/flux_bf16.safetensors", "size": 24 * GIB},
            {"type": "file", "path": "vae/diffusion_pytorch_model.safetensors", "size": 1 * GIB},
        ]
        entries = mc._build_diffusers_variant_entries(
            "black-forest-labs/FLUX.1-dev", {"gated": True}, tree_flux, "image", {}
        )
        by_var = {e["variant"]: e for e in entries}
        self.assertIn("fp8", by_var)
        self.assertIn("bf16", by_var)
        self.assertNotEqual(by_var["fp8"]["model_id"], by_var["bf16"]["model_id"])
        self.assertNotEqual(by_var["fp8"]["file"], by_var["bf16"]["file"])
        # 校验权威缓存未互相覆盖：fp8 保持 ~13 GiB，bf16 保持 ~25 GiB
        c_fp8 = mc._get_cached_hf_asset_meta("black-forest-labs/FLUX.1-dev", by_var["fp8"]["file"])
        c_bf16 = mc._get_cached_hf_asset_meta("black-forest-labs/FLUX.1-dev", by_var["bf16"]["file"])
        self.assertIsNotNone(c_fp8)
        self.assertIsNotNone(c_bf16)
        self.assertLess(c_fp8["size"], c_bf16["size"])
        self.assertAlmostEqual(c_fp8["size"], 13 * GIB, delta=1024 * 1024)
        self.assertAlmostEqual(c_bf16["size"], 25 * GIB, delta=1024 * 1024)

    def test_s22_unlocked_gated_model_passes_remote_verify_after_cache_expiry(self):
        repo = "black-forest-labs/FLUX.1-dev"
        asset_name = "flux-1-dev-fp8.diffusers"
        with mc.HF_META_LOCK:
            mc.HF_META_CACHE.pop((repo, asset_name), None)

        def _fake_list_ok(r, drive_files_by_name=None, hf_token=""):
            mc._put_cached_hf_asset_meta(repo, asset_name, 13 * GIB, "")
            return {"ok": True, "gated": True, "files": [{"file": asset_name}], "msg": "共 1 个可用权重"}

        raw_model = {
            "name": "FLUX.1-dev · FP8",
            "model_id": "flux-1-dev-fp8",
            "source": "hf",
            "repo": repo,
            "file": asset_name,
            "format": "diffusers",
            "engine": "vllm-omni",
            "modality": "image",
            "hf_auth_required": True,
            "assets": [{
                "role": "diffusers_repo",
                "name": asset_name,
                "remote_path": "model_index.json",
                "size": 13 * GIB,
                "repo": repo,
                "allow_patterns": ["model_index.json", "transformer/flux_fp8.safetensors"],
            }],
        }
        with mock.patch.object(mc, "list_hf_model_files", side_effect=_fake_list_ok):
            norm = mc.normalize_selected_model(raw_model, strict=True, verify_remote_hf=True, hf_token="hf_ValidUnlockedToken12345")
        self.assertEqual(norm["model_id"], "flux-1-dev-fp8")
        self.assertEqual(norm["assets"][0]["size"], 13 * GIB)

        # 反例：无有效令牌且 listed.ok=False, gated=True 时仍必须拦截
        with mc.HF_META_LOCK:
            mc.HF_META_CACHE.pop((repo, asset_name), None)
        with mock.patch.object(
            mc,
            "list_hf_model_files",
            return_value={"ok": False, "gated": True, "files": [], "msg": "受限门控仓需配置 HF_TOKEN"},
        ):
            with self.assertRaises(ValueError) as ctx:
                mc.normalize_selected_model(raw_model, strict=True, verify_remote_hf=True, hf_token="")
            self.assertIn("HF_TOKEN", str(ctx.exception))

    def test_s23_diffusers_variant_backbone_grouping_and_gpu_adaptive_args(self):
        # 场景 A：主干无后缀 + text_encoder_2 含 fp8/fp16，绝不能生成缺失主干的假变体
        tree_enc_only = [
            {"type": "file", "path": "model_index.json", "size": 512},
            {"type": "file", "path": "transformer/diffusion_pytorch_model.safetensors", "size": 24 * GIB},
            {"type": "file", "path": "text_encoder_2/t5xxl_fp8_e4m3fn.safetensors", "size": 5 * GIB},
            {"type": "file", "path": "text_encoder_2/t5xxl_fp16.safetensors", "size": 9 * GIB},
            {"type": "file", "path": "vae/diffusion_pytorch_model.safetensors", "size": 1 * GIB},
        ]
        entries_a = mc._build_diffusers_variant_entries("org/CustomDiT-1.0", {}, tree_enc_only, "image", {})
        self.assertEqual(len(entries_a), 1)
        # 必须包含 24 GiB 主干，且不双倍叠加两套 t5xxl（应约 34 GiB 而非 39 GiB 或 6 GiB）
        self.assertGreaterEqual(entries_a[0]["size_bytes"], 29 * GIB)
        self.assertLessEqual(entries_a[0]["size_bytes"], 35 * GIB)

        # 场景 B：SDXL 标准仓（unet/vae/text_encoder 均同时有无后缀与 .fp16），不双倍计重
        tree_sdxl = [
            {"type": "file", "path": "model_index.json", "size": 512},
            {"type": "file", "path": "unet/diffusion_pytorch_model.safetensors", "size": 10 * GIB},
            {"type": "file", "path": "unet/diffusion_pytorch_model.fp16.safetensors", "size": 5 * GIB},
            {"type": "file", "path": "vae/diffusion_pytorch_model.safetensors", "size": 2 * GIB},
            {"type": "file", "path": "vae/diffusion_pytorch_model.fp16.safetensors", "size": 1 * GIB},
        ]
        entries_b = mc._build_diffusers_variant_entries("stabilityai/stable-diffusion-xl-base-1.0", {}, tree_sdxl, "image", {})
        by_v = {e["variant"]: e for e in entries_b}
        self.assertIn("fp16", by_v)
        self.assertIn("bf16", by_v)
        self.assertAlmostEqual(by_v["fp16"]["size_bytes"], 6 * GIB, delta=1024 * 1024)
        self.assertAlmostEqual(by_v["bf16"]["size_bytes"], 12 * GIB, delta=1024 * 1024)

        # 场景 C：列表阶段不预填 cpu_offload/vae_tiling，build_deploy_spec 按目标 GPU 显存自适应下发
        fp16_entry = by_v["fp16"]
        self.assertNotIn("cpu_offload", fp16_entry["engine_args"])
        self.assertNotIn("vae_tiling", fp16_entry["engine_args"])
        spec_l4 = mc.build_deploy_spec("l4", {"selectedModel": fp16_entry})
        spec_g4 = mc.build_deploy_spec("g4", {"selectedModel": fp16_entry})
        self.assertTrue(spec_l4["engine_args"].get("cpu_offload"))
        self.assertTrue(spec_l4["engine_args"].get("vae_tiling"))
        self.assertNotIn("cpu_offload", spec_g4["engine_args"])

    def test_r2_root_duplicate_excluded_gated_llm_spec_and_meta_cache_auth(self):
        # 1) Diffusers 仓根目录单文件副本（__root__）与子目录主干并存时，不得重复计重；.gguf 不混入 Diffusers 变体
        tree_with_root_dup = [
            {"type": "file", "path": "model_index.json", "size": 512},
            {"type": "file", "path": "flux1-dev.safetensors", "size": 24 * GIB},
            {"type": "file", "path": "flux1-dev-Q4_K_S.gguf", "size": 7 * GIB},
            {"type": "file", "path": "transformer/diffusion_pytorch_model.safetensors", "size": 24 * GIB},
            {"type": "file", "path": "vae/diffusion_pytorch_model.safetensors", "size": 1 * GIB},
        ]
        entries = mc._build_diffusers_variant_entries("black-forest-labs/FLUX.1-dev", {"gated": True}, tree_with_root_dup, "image", {})
        self.assertEqual(len(entries), 1)
        self.assertAlmostEqual(entries[0]["size_bytes"], 25 * GIB, delta=1024 * 1024)
        pats = entries[0]["assets"][0]["allow_patterns"]
        self.assertNotIn("flux1-dev.safetensors", pats)
        self.assertNotIn("flux1-dev-Q4_K_S.gguf", pats)

        # 2) 门控 LLM（llama.cpp / schema_version=1）在 build_deploy_spec 中也必须保留 hf_auth_required=True
        gated_llm = {
            "name": "Gated-Llama-8B-Q4.gguf",
            "model_id": "gated-llama-8b-q4",
            "source": "hf",
            "repo": "meta-llama/Llama-3.1-8B-GGUF",
            "file": "Gated-Llama-8B-Q4.gguf",
            "format": "gguf",
            "engine": "llama.cpp",
            "modality": "text",
            "hf_auth_required": True,
            "assets": [{"role": "model", "name": "Gated-Llama-8B-Q4.gguf", "size": 5 * GIB, "repo": "meta-llama/Llama-3.1-8B-GGUF"}],
        }
        spec_llm = mc.build_deploy_spec("t4", {"selectedModel": gated_llm})
        self.assertEqual(spec_llm["schema_version"], 1)
        self.assertTrue(spec_llm.get("hf_auth_required"))

        # 3) 门控资产进入 HF_META_CACHE 后，若用户清空 HF_TOKEN，严格校验不得命中旧缓存绕过门控；且权威回填 hf_auth_required
        repo = "black-forest-labs/FLUX.1-dev"
        aname = entries[0]["file"]
        raw_no_flag = {
            "name": "FLUX.1-dev",
            "model_id": "flux-1-dev",
            "source": "hf",
            "repo": repo,
            "file": aname,
            "format": "diffusers",
            "engine": "vllm-omni",
            "modality": "image",
            "assets": [{
                "role": "diffusers_repo",
                "name": aname,
                "remote_path": "model_index.json",
                "size": 25 * GIB,
                "repo": repo,
            }],
        }
        # 客户端即使省略 hf_auth_required，命中带门控标记的权威缓存也必须回填 True
        norm_ok = mc.normalize_selected_model(raw_no_flag, strict=True, verify_remote_hf=True, hf_token="hf_ValidTok1234567890")
        self.assertTrue(norm_ok["hf_auth_required"])

        # 无 HF_TOKEN 时即便缓存未过期也必须重新校验并拦截
        with mock.patch.object(
            mc,
            "list_hf_model_files",
            return_value={"ok": False, "gated": True, "files": [], "msg": "受限门控仓需配置 HF_TOKEN"},
        ):
            with self.assertRaises(ValueError) as ctx:
                mc.normalize_selected_model(raw_no_flag, strict=True, verify_remote_hf=True, hf_token="")
            self.assertIn("HF_TOKEN", str(ctx.exception))

    def test_comfy_multicomponent_sd_bundling_and_split_dit_guard(self):
        """验证 ComfyUI 多组件生图仓（如 MiniMax-H3-Image）自动组装 DiT+LLM+VAE，且残缺拆分仓必须被结构化拦截。"""
        GIB = 1024 ** 3
        repo = "Comfy-Org/MiniMax-H3-Image"
        meta = {
            "id": repo,
            "pipeline_tag": "text-to-image",
            "tags": ["comfyui", "diffusion-single-file"],
            "gated": False,
            "private": False,
            "downloads": 50000,
            "siblings": [
                {"rfilename": "diffusion_models/minimax_h3_image_pruned_bf16.safetensors"},
                {"rfilename": "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors"},
                {"rfilename": "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors"},
                {"rfilename": "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors"},
                {"rfilename": "text_encoders/qwen3.8_27b_minimax_h3_image_pe_w4a8_gptq.safetensors"},
                {"rfilename": "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"},
                {"rfilename": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"},
                {"rfilename": "vae/minimax_h3_image_vae_fp16.safetensors"},
            ],
        }
        tree = [
            {"type": "file", "path": "diffusion_models/minimax_h3_image_pruned_bf16.safetensors", "size": int(37.5 * GIB)},
            {"type": "file", "path": "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors", "size": int(19.5 * GIB)},
            {"type": "file", "path": "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors", "size": int(11.7 * GIB)},
            {"type": "file", "path": "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors", "size": int(6.8 * GIB)},
            {"type": "file", "path": "text_encoders/qwen3.8_27b_minimax_h3_image_pe_w4a8_gptq.safetensors", "size": int(16.1 * GIB)},
            {"type": "file", "path": "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "size": int(25.3 * GIB)},
            {"type": "file", "path": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "size": int(14.6 * GIB)},
            {"type": "file", "path": "vae/minimax_h3_image_vae_fp16.safetensors", "size": int(1.1 * GIB)},
        ]

        # 1) 搜索评估识别为可用 sd.cpp 多组件仓库
        ev = mc._evaluate_hf_search_repo(meta, fmt="all", drive_map={})
        self.assertTrue(ev["usable"], ev)
        self.assertEqual(ev["engine"], "sd.cpp")
        self.assertEqual(ev["modality"], "image")

        # 2) 文件展开自动生成 3 个完整多组件条目（每条包含 diffusion_model + llm + vae），且精准避开 PE 增强器与 gptq
        with mock.patch.object(mc, "_call_hf_get_json", side_effect=[meta, tree]):
            res = mc.list_hf_model_files(repo, drive_files_by_name={})
        self.assertTrue(res["ok"])
        files = res["files"]
        self.assertEqual(len(files), 3)
        by_name = {f["file"]: f for f in files}
        w4a8 = by_name["minimax_h3_image_pruned_w4a8.safetensors"]
        int8 = by_name["minimax_h3_image_pruned_int8_convrot.safetensors"]
        bf16 = by_name["minimax_h3_image_pruned_bf16.safetensors"]

        roles = [a["role"] for a in w4a8["assets"]]
        self.assertEqual(roles, ["diffusion_model", "llm", "vae"])
        self.assertEqual(w4a8["assets"][1]["name"], "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
        self.assertEqual(w4a8["assets"][2]["name"], "minimax_h3_image_vae_fp16.safetensors")
        self.assertIn("l4", w4a8["compatible_gpus"])
        self.assertNotIn("l4", int8["compatible_gpus"])
        self.assertIn("a100_std", int8["compatible_gpus"])
        self.assertNotIn("a100_std", bf16["compatible_gpus"])
        self.assertIn("a100", bf16["compatible_gpus"])

        # 3) build_deploy_spec 对 L4 (24G) 自动补全 offload_to_cpu + clip_on_cpu + vae_tiling + diffusion_fa
        spec_l4 = mc.build_deploy_spec("l4", {"selectedModel": w4a8})
        self.assertEqual(spec_l4["schema_version"], 2)
        self.assertEqual(spec_l4["engine"], "sd.cpp")
        self.assertTrue(spec_l4["engine_args"].get("offload_to_cpu"))
        self.assertTrue(spec_l4["engine_args"].get("clip_on_cpu"))
        self.assertTrue(spec_l4["engine_args"].get("vae_tiling"))
        self.assertTrue(spec_l4["engine_args"].get("diffusion_fa"))

        # 4) 反例：未知家族的残缺拆分 DiT 仓（仅有 diffusion_models/*.safetensors 缺编码器/VAE）必须被拦截，不得放行
        incomplete_repo = "Org/BrandNewGen-Image"
        incomplete_meta = {
            "id": incomplete_repo,
            "pipeline_tag": "text-to-image",
            "tags": ["comfyui"],
            "gated": False,
            "private": False,
            "downloads": 100,
            "siblings": [
                {"rfilename": "diffusion_models/brandnew_dit_w4a8.safetensors"},
                {"rfilename": "vae/brandnew_vae.safetensors"},
            ],
        }
        incomplete_tree = [
            {"type": "file", "path": "diffusion_models/brandnew_dit_w4a8.safetensors", "size": int(10 * GIB)},
            {"type": "file", "path": "vae/brandnew_vae.safetensors", "size": int(1 * GIB)},
        ]
        self.assertFalse(
            mc._is_standalone_sd_checkpoint(
                incomplete_repo,
                "brandnew_dit_w4a8.safetensors",
                "image",
                remote_path="diffusion_models/brandnew_dit_w4a8.safetensors",
            )
        )
        ev_inc = mc._evaluate_hf_search_repo(incomplete_meta, fmt="all", drive_map={})
        self.assertFalse(ev_inc["usable"])
        self.assertTrue(ev_inc["blocked"])
        self.assertEqual(ev_inc["trap_type"], "incomplete_diffusion")

        with mock.patch.object(mc, "_call_hf_get_json", side_effect=[incomplete_meta, incomplete_tree]):
            res_inc = mc.list_hf_model_files(incomplete_repo, drive_files_by_name={})
        self.assertTrue(res_inc["ok"])
        self.assertEqual(len(res_inc["files"]), 1)
        self.assertFalse(res_inc["files"][0]["usable"])
        self.assertIn("缺少配套文本编码器/VAE", res_inc["files"][0]["unusable_reason"])

        # 5) 反例：仅有 Prompt Enhancer (_pe_) 与 VAE、没有真正文本编码器的仓同样拦截
        pe_only_repo = "Org/PeOnly-Image"
        pe_only_meta = {
            "id": pe_only_repo,
            "pipeline_tag": "text-to-image",
            "gated": False,
            "private": False,
            "downloads": 50,
            "siblings": [
                {"rfilename": "diffusion_models/foo_w4a8.safetensors"},
                {"rfilename": "text_encoders/qwen_pe_w4a8.safetensors"},
                {"rfilename": "vae/foo_vae.safetensors"},
            ],
        }
        ev_pe = mc._evaluate_hf_search_repo(pe_only_meta, fmt="all", drive_map={})
        self.assertFalse(ev_pe["usable"])
        self.assertEqual(ev_pe["trap_type"], "incomplete_diffusion")

        # 6) 回归：Qwen-Image 拆分仓（diffusion_models/qwen_image_*.safetensors）不得被文件名里的 qwen 误判成 llm
        qwen_img_repo = "Comfy-Org/Qwen-Image"
        qwen_img_meta = {
            "id": qwen_img_repo,
            "pipeline_tag": "text-to-image",
            "tags": ["comfyui"],
            "gated": False,
            "private": False,
            "downloads": 20000,
            "siblings": [
                {"rfilename": "diffusion_models/qwen_image_fp8_e4m3fn.safetensors"},
                {"rfilename": "text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"},
                {"rfilename": "text_encoders/qwen_pe_helper.gguf"},
                {"rfilename": "vae/qwen_image_vae.safetensors"},
                {"rfilename": "upscale_models/4x_ultrasharp.safetensors"},
            ],
        }
        qwen_img_tree = [
            {"type": "file", "path": "diffusion_models/qwen_image_fp8_e4m3fn.safetensors", "size": int(19.0 * GIB)},
            {"type": "file", "path": "text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "size": int(8.5 * GIB)},
            {"type": "file", "path": "text_encoders/qwen_pe_helper.gguf", "size": int(4.0 * GIB)},
            {"type": "file", "path": "vae/qwen_image_vae.safetensors", "size": int(0.3 * GIB)},
            {"type": "file", "path": "upscale_models/4x_ultrasharp.safetensors", "size": int(0.1 * GIB)},
        ]
        ev_qi = mc._evaluate_hf_search_repo(qwen_img_meta, fmt="all", drive_map={})
        self.assertTrue(ev_qi["usable"], ev_qi)
        self.assertEqual(ev_qi["engine"], "sd.cpp")
        with mock.patch.object(mc, "_call_hf_get_json", side_effect=[qwen_img_meta, qwen_img_tree]):
            res_qi = mc.list_hf_model_files(qwen_img_repo, drive_files_by_name={})
        self.assertTrue(res_qi["ok"])
        self.assertEqual(len(res_qi["files"]), 1)
        qi_entry = res_qi["files"][0]
        self.assertEqual(qi_entry["file"], "qwen_image_fp8_e4m3fn.safetensors")
        self.assertEqual([a["role"] for a in qi_entry["assets"]], ["diffusion_model", "llm", "vae"])
        self.assertEqual(qi_entry["assets"][1]["name"], "qwen_2.5_vl_7b_fp8_scaled.safetensors")
        self.assertEqual(qi_entry["assets"][2]["name"], "qwen_image_vae.safetensors")

        # 7) 反例：仅含辅助目录（upscale_models/）权重的仓不得误判为独立可部署生图模型
        self.assertFalse(
            mc._is_standalone_sd_checkpoint(
                "Org/UpscaleOnly",
                "4x_ultrasharp.safetensors",
                "image",
                remote_path="upscale_models/4x_ultrasharp.safetensors",
            )
        )
        aux_only_meta = {
            "id": "Org/UpscaleOnly",
            "pipeline_tag": "text-to-image",
            "gated": False,
            "private": False,
            "downloads": 10,
            "siblings": [{"rfilename": "upscale_models/4x_ultrasharp.safetensors"}],
        }
        aux_only_tree = [
            {"type": "file", "path": "upscale_models/4x_ultrasharp.safetensors", "size": int(0.1 * GIB)},
        ]
        ev_aux = mc._evaluate_hf_search_repo(aux_only_meta, fmt="all", drive_map={})
        self.assertFalse(ev_aux["usable"])
        with mock.patch.object(mc, "_call_hf_get_json", side_effect=[aux_only_meta, aux_only_tree]):
            res_aux = mc.list_hf_model_files("Org/UpscaleOnly", drive_files_by_name={})
        self.assertEqual(res_aux["files"], [])


if __name__ == "__main__":
    unittest.main()
