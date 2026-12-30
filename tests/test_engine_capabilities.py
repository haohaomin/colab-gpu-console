#!/usr/bin/env python3
"""引擎能力契约、HTTP Range 文件头探针、统一准入守门与前端三态展示离线单测。"""

import http.server
import json
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

import engine_capabilities as ec  # noqa: E402
import model_catalog as mc  # noqa: E402


def _make_safetensors_bytes(header_obj: dict) -> bytes:
    header_raw = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_raw)) + header_raw + b"\x00" * 32


def _make_gguf_header(kv_pairs: list) -> bytes:
    """构造最小合法 GGUF v3 头部字节流（仅支持 string/uint32 KV）。"""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<QQ", 0, len(kv_pairs))
    for k, v in kv_pairs:
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, str):
            vb = v.encode("utf-8")
            buf += struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb
        else:
            buf += struct.pack("<I", 4) + struct.pack("<I", int(v))
    return bytes(buf)


def _start_range_server(file_map: dict):
    class RangeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            blob = file_map.get(self.path)
            if blob is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            rng = self.headers.get("Range") or ""
            m = re.match(r"^bytes=(\d+)-(\d+)$", rng.strip())
            if m:
                start, end = int(m.group(1)), min(int(m.group(2)), len(blob) - 1)
                part = blob[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
                self.send_header("Content-Length", str(len(part)))
                self.end_headers()
                self.wfile.write(part)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    return srv, port


class TestEngineCapabilitiesAndProbes(unittest.TestCase):
    def setUp(self):
        ec.clear_header_probe_cache()
        mc.clear_hf_meta_cache()

    def test_capabilities_json_loaded_and_pipeline_matching(self):
        caps = ec.load_capabilities()
        self.assertGreaterEqual(len(caps["vllm_omni_pipelines"]), 80)
        self.assertGreaterEqual(len(caps["sd_recipes"]), 80)

        ok_wan, name_wan = ec.is_vllm_omni_pipeline_supported("WanPipeline")
        self.assertTrue(ok_wan)
        self.assertEqual(name_wan, "WanPipeline")

        ok_mm, _ = ec.is_vllm_omni_pipeline_supported("MiniMaxH3ImagePipeline")
        self.assertTrue(ok_mm)

        ok_bad, _ = ec.is_vllm_omni_pipeline_supported("SomeExperimentalUnsupportedPipeline")
        self.assertFalse(ok_bad)
        ok_generic, _ = ec.is_vllm_omni_pipeline_supported("DiffusionPipeline")
        self.assertFalse(ok_generic)

        rec_mm = ec.match_sd_recipe("Comfy-Org/MiniMax-H3-Image", "minimax_h3_image_pruned_w4a8.safetensors")
        self.assertIsNotNone(rec_mm)
        self.assertEqual(rec_mm["id"], "minimax-h3-image")
        self.assertEqual(ec.check_sd_recipe_slots(rec_mm, {"diffusion_model", "llm", "vae"}), [])
        self.assertIn("llm", ec.check_sd_recipe_slots(rec_mm, {"diffusion_model", "vae"}))

        rec_flux = ec.match_sd_recipe("black-forest-labs/FLUX.1-dev", "flux1-dev.safetensors")
        self.assertIsNotNone(rec_flux)
        self.assertIn("t5xxl", ec.check_sd_recipe_slots(rec_flux, {"diffusion_model", "clip_l", "vae"}))

    def test_http_range_safetensors_and_gguf_header_probes(self):
        st_ckpt = _make_safetensors_bytes({
            "model.diffusion_model.input_blocks.0.0.weight": {"dtype": "F16", "shape": [320, 4, 3, 3], "data_offsets": [0, 10]},
            "first_stage_model.decoder.conv_out.weight": {"dtype": "F16", "shape": [3, 128, 3, 3], "data_offsets": [10, 20]},
            "cond_stage_model.transformer.text_model.embeddings.weight": {"dtype": "F16", "shape": [10, 10], "data_offsets": [20, 30]},
        })
        st_dit = _make_safetensors_bytes({
            "double_blocks.0.img_attn.qkv.weight": {"dtype": "BF16", "shape": [3072, 3072], "data_offsets": [0, 10]},
            "single_blocks.0.linear1.weight": {"dtype": "BF16", "shape": [3072, 3072], "data_offsets": [10, 20]},
            "img_in.weight": {"dtype": "BF16", "shape": [3072, 64], "data_offsets": [20, 30]},
        })
        st_lora = _make_safetensors_bytes({
            "lora_unet_down_blocks_0.lora_down.weight": {"dtype": "F16", "shape": [16, 320], "data_offsets": [0, 10]},
            "lora_unet_down_blocks_0.lora_up.weight": {"dtype": "F16", "shape": [320, 16], "data_offsets": [10, 20]},
            "lora_te_text_model_0.lora_down.weight": {"dtype": "F16", "shape": [16, 768], "data_offsets": [20, 30]},
        })
        gguf_blob = _make_gguf_header([
            ("general.architecture", "qwen3"),
            ("general.type", "model"),
            ("general.file_type", 15),
        ])

        file_map = {
            "/Org/Ckpt/resolve/main/full.safetensors": st_ckpt,
            "/Org/Dit/resolve/main/backbone.safetensors": st_dit,
            "/Org/Lora/resolve/main/patch.safetensors": st_lora,
            "/Org/Llm/resolve/main/qwen3.gguf": gguf_blob,
        }
        srv, port = _start_range_server(file_map)
        try:
            with mock.patch.object(ec, "HF_RESOLVE_BASE", f"http://127.0.0.1:{port}"):
                r1 = ec.probe_safetensors_header("Org/Ckpt", "full.safetensors")
                self.assertTrue(r1["ok"])
                self.assertEqual(r1["kind"], "standalone_checkpoint")

                r2 = ec.probe_safetensors_header("Org/Dit", "backbone.safetensors")
                self.assertTrue(r2["ok"])
                self.assertEqual(r2["kind"], "dit_backbone")

                r3 = ec.probe_safetensors_header("Org/Lora", "patch.safetensors")
                self.assertTrue(r3["ok"])
                self.assertEqual(r3["kind"], "lora")

                r4 = ec.probe_gguf_header("Org/Llm", "qwen3.gguf")
                self.assertTrue(r4["ok"])
                self.assertEqual(r4["architecture"], "qwen3")
                self.assertEqual(r4["type"], "model")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_large_sdxl_header_over_64kb_not_misclassified_and_truncated_safe(self):
        """150KB+ 大型 SDXL Checkpoint 必须补读完整 Header 判为 standalone_checkpoint；超 512KB 截断时保守返回 unknown。"""
        # 1) UNet 在前（占 >120KB），VAE 与 Conditioner 在末尾
        hdr_unet_first = {
            f"model.diffusion_model.input_blocks.{i}.0.weight": {
                "dtype": "F16",
                "shape": [320, 320, 3, 3],
                "data_offsets": [i * 10, i * 10 + 10],
            }
            for i in range(1500)
        }
        hdr_unet_first["first_stage_model.decoder.conv_out.weight"] = {"dtype": "F16", "shape": [3, 128], "data_offsets": [0, 10]}
        hdr_unet_first["conditioner.embedders.0.transformer.text_model.embeddings.weight"] = {"dtype": "F16", "shape": [10, 10], "data_offsets": [10, 20]}
        blob_unet_first = _make_safetensors_bytes(hdr_unet_first)
        self.assertGreater(len(blob_unet_first), 140 * 1024)

        # 2) Conditioner 在前（占 >120KB），UNet 与 VAE 在末尾
        hdr_cond_first = {
            f"conditioner.embedders.1.model.transformer.resblocks.{i}.attn.in_proj_weight": {
                "dtype": "F16",
                "shape": [1280, 1280],
                "data_offsets": [i * 10, i * 10 + 10],
            }
            for i in range(1300)
        }
        hdr_cond_first["model.diffusion_model.output_blocks.0.0.weight"] = {"dtype": "F16", "shape": [320, 320], "data_offsets": [0, 10]}
        hdr_cond_first["first_stage_model.encoder.conv_in.weight"] = {"dtype": "F16", "shape": [128, 3], "data_offsets": [10, 20]}
        blob_cond_first = _make_safetensors_bytes(hdr_cond_first)
        self.assertGreater(len(blob_cond_first), 140 * 1024)

        # 3) 超大 Header（>560KB，触发 512KB 上限截断），前段只有 UNet 键：必须保守返 unknown 而非误杀为 dit_backbone
        hdr_huge = {
            f"model.diffusion_model.middle_block.{i}.weight": {
                "dtype": "F16",
                "shape": [1280, 1280],
                "data_offsets": [i * 10, i * 10 + 10],
            }
            for i in range(6200)
        }
        hdr_huge["first_stage_model.decoder.conv_out.weight"] = {"dtype": "F16", "shape": [3, 128], "data_offsets": [0, 10]}
        hdr_huge["cond_stage_model.transformer.weight"] = {"dtype": "F16", "shape": [10, 10], "data_offsets": [10, 20]}
        blob_huge = _make_safetensors_bytes(hdr_huge)
        self.assertGreater(len(blob_huge), 560 * 1024)

        file_map = {
            "/Org/SDXL/resolve/main/unet_first.safetensors": blob_unet_first,
            "/Org/SDXL/resolve/main/cond_first.safetensors": blob_cond_first,
            "/Org/SDXL/resolve/main/huge.safetensors": blob_huge,
        }
        srv, port = _start_range_server(file_map)
        try:
            with mock.patch.object(ec, "HF_RESOLVE_BASE", f"http://127.0.0.1:{port}"):
                r1 = ec.probe_safetensors_header("Org/SDXL", "unet_first.safetensors")
                self.assertTrue(r1["ok"])
                self.assertEqual(r1["kind"], "standalone_checkpoint")

                r2 = ec.probe_safetensors_header("Org/SDXL", "cond_first.safetensors")
                self.assertTrue(r2["ok"])
                self.assertEqual(r2["kind"], "standalone_checkpoint")

                r3 = ec.probe_safetensors_header("Org/SDXL", "huge.safetensors")
                self.assertTrue(r3["ok"])
                self.assertEqual(r3["kind"], "unknown")
        finally:
            srv.shutdown()
            srv.server_close()

        # 4) 服务端忽略 Range 返回 200 时，单次读取前 64KB+8B 切片仍零错位
        small_ckpt = _make_safetensors_bytes({
            "model.diffusion_model.in.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [0, 10]},
            "first_stage_model.out.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [10, 20]},
            "cond_stage_model.emb.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [20, 30]},
        })
        with mock.patch.object(ec, "_http_range_get", return_value=(200, small_ckpt)):
            r200 = ec.probe_safetensors_header("Org/NoRange", "ckpt.safetensors")
        self.assertTrue(r200["ok"])
        self.assertEqual(r200["kind"], "standalone_checkpoint")

    def test_range_probe_redirect_strips_auth_and_blocks_private_ssrf(self):
        """跨主机 302 重定向必须剥离 Authorization，并拦截私网/回环/元数据重定向与非法 repo_id。"""
        # 1) 非法 repo_id 直接拒绝不发起请求
        with mock.patch.object(ec, "_http_range_get") as mock_get:
            bad = ec.probe_safetensors_header("evil.com/a/../b", "x.safetensors")
            self.assertFalse(bad["ok"])
            mock_get.assert_not_called()

        # 2) _SafeHfRedirectHandler 跨主机跳转必须剥离 Authorization
        handler = ec._SafeHfRedirectHandler("https://huggingface.co/Org/Repo/resolve/main/a.safetensors")
        orig_req = ec.urllib.request.Request(
            "https://huggingface.co/Org/Repo/resolve/main/a.safetensors",
            headers={"Authorization": "Bearer hf_TopSecretToken999999", "Range": "bytes=0-100"},
        )
        with mock.patch.object(ec, "_is_public_host", return_value=True):
            new_req = handler.redirect_request(
                orig_req, None, 302, "Found", {}, "https://cas-bridge.xethub.hf.co/obj/abc"
            )
        self.assertIsNotNone(new_req)
        all_hdrs = {k.lower() for k in list(new_req.headers.keys()) + list(new_req.unredirected_hdrs.keys())}
        self.assertNotIn("authorization", all_hdrs)

        # 3) 跨主机跳转到私网/回环/HTTP 非 HTTPS 必须拦截抛 HTTPError
        for evil_url in (
            "http://127.0.0.1:18888/api/config",
            "https://169.254.169.254/latest/meta-data/",
            "https://10.0.0.5/internal",
            "http://cas-bridge.xethub.hf.co/downgrade",
        ):
            with self.assertRaises(ec.urllib.error.HTTPError):
                handler.redirect_request(orig_req, None, 302, "Found", {}, evil_url)

    def test_sd_recipe_matching_precision_and_slot_alias_and_half_broken_config(self):
        """禁止单泛词误中 z-image/lens；验证 diffusion_model->model 映射、搜索/展开一致及半残配置强拦截。"""
        # 1) 单泛词仓库绝不能误命中 z-image 或 lens
        self.assertIsNone(ec.match_sd_recipe("Org/Awesome-Image-Gen", "awesome_image_v1.safetensors"))
        self.assertIsNone(ec.match_sd_recipe("Org/My-FLUX-Merge", "flux_image.safetensors"))
        self.assertIsNone(ec.match_sd_recipe("Org/Camera-Lens-Model", "lens_v1.safetensors"))

        # 2) 精确短前缀 z-image 仍能正常命中
        rec_z = ec.match_sd_recipe("Comfy-Org/z_image_turbo", "z_image_turbo_bf16.safetensors")
        self.assertIsNotNone(rec_z)
        self.assertEqual(rec_z["id"], "z-image-turbo")

        # 3) sd35-large 的 required_slots=['model','clip_l','clip_g','t5xxl'] 可由 diffusion_model 满足
        rec_sd35 = ec.match_sd_recipe("Comfy-Org/stable-diffusion-3.5-large", "sd3.5_large.safetensors")
        self.assertIsNotNone(rec_sd35)
        self.assertEqual(rec_sd35["id"], "sd35-large")
        self.assertEqual(
            ec.check_sd_recipe_slots(rec_sd35, {"diffusion_model", "clip_l", "clip_g", "t5xxl", "vae"}),
            [],
        )

        # 4) 未采集槽位（如 tokenizer）不误杀
        rec_lens = ec.match_sd_recipe("microsoft/Lens", "lens.safetensors")
        self.assertIsNotNone(rec_lens)
        self.assertEqual(ec.check_sd_recipe_slots(rec_lens, {"diffusion_model", "llm", "vae"}), [])

        # 5) 搜索页对缺 Recipe 必选槽位的多组件仓（如 FLUX.1-dev 只有 clip_l+vae 缺 t5xxl）与展开页一致标为需补条件
        flux_incomplete = {
            "id": "black-forest-labs/FLUX.1-dev",
            "pipeline_tag": "text-to-image",
            "siblings": [
                {"rfilename": "diffusion_models/flux1-dev.safetensors"},
                {"rfilename": "text_encoders/clip_l.safetensors"},
                {"rfilename": "vae/ae.safetensors"},
            ],
        }
        ev_flux = mc._evaluate_hf_search_repo(flux_incomplete, fmt="all", drive_map={})
        self.assertFalse(ev_flux["usable"])
        self.assertEqual(ev_flux["availability"], "needs_action")
        self.assertEqual(ev_flux["reason_code"], "MISSING_COMPANION_IN_REPO")
        self.assertIn("t5xxl", ev_flux["unusable_reason"])

        # 6) 半残 sd.cpp 配置（role="model" 仅配了 VAE 却无文本编码器）必须被拦截
        half_broken = {
            "engine": "sd.cpp",
            "modality": "image",
            "repo": "Comfy-Org/MiniMax-H3-Image",
            "file": "minimax_h3_image_pruned_w4a8.safetensors",
            "assets": [
                {"role": "model", "name": "minimax_h3_image_pruned_w4a8.safetensors", "remote_path": "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors", "size": 100},
                {"role": "vae", "name": "minimax_h3_image_vae_fp16.safetensors", "remote_path": "vae/minimax_h3_image_vae_fp16.safetensors", "size": 10},
            ],
        }
        comp = mc.validate_sd_cpp_model_completeness(half_broken)
        self.assertFalse(comp["complete"])
        self.assertTrue(comp["legacy_needs_upgrade"])

    def test_unsupported_diffusers_pipeline_and_raw_transformers_classification(self):
        # 1) 不受 vLLM-Omni 支持的 Diffusers Pipeline 必须在搜索与文件展开阶段直接拦截
        unsup_repo = {
            "id": "Org/WeirdVideo-Diffusers",
            "pipeline_tag": "text-to-video",
            "library_name": "diffusers",
            "tags": ["diffusers", "diffusers:WeirdCustomVideoPipeline"],
            "config": {"diffusers": {"_class_name": "WeirdCustomVideoPipeline"}},
            "siblings": [
                {"rfilename": "model_index.json"},
                {"rfilename": "transformer/diffusion_pytorch_model.safetensors"},
            ],
        }
        ev = mc._evaluate_hf_search_repo(unsup_repo, fmt="all", drive_map={})
        self.assertFalse(ev["usable"])
        self.assertEqual(ev["availability"], "unsupported")
        self.assertEqual(ev["reason_code"], "UNSUPPORTED_PIPELINE")
        self.assertIn("WeirdCustomVideoPipeline", ev["unusable_reason"])

        tree = [
            {"type": "file", "path": "model_index.json", "size": 500},
            {"type": "file", "path": "transformer/diffusion_pytorch_model.safetensors", "size": 10 * mc.GIB},
        ]
        with mock.patch.object(mc, "_call_hf_get_json", side_effect=[unsup_repo, tree]):
            listed = mc.list_hf_model_files("Org/WeirdVideo-Diffusers", drive_files_by_name={})
        self.assertEqual(listed["files"], [])
        self.assertEqual(listed["reason_code"], "UNSUPPORTED_PIPELINE")
        self.assertEqual(listed["availability"], "unsupported")

        # 2) 原始未量化文本 LLM .safetensors 仓明确归类 RAW_TRANSFORMERS_WEIGHTS
        raw_llm = {
            "id": "Org/Qwen3-32B-Instruct",
            "pipeline_tag": "text-generation",
            "library_name": "transformers",
            "siblings": [
                {"rfilename": "config.json"},
                {"rfilename": "model-00001-of-00010.safetensors"},
            ],
        }
        ev_llm = mc._evaluate_hf_search_repo(raw_llm, fmt="all", drive_map={})
        self.assertFalse(ev_llm["usable"])
        self.assertEqual(ev_llm["availability"], "unsupported")
        self.assertEqual(ev_llm["reason_code"], "RAW_TRANSFORMERS_WEIGHTS")
        self.assertIn("GGUF", ev_llm["action_hint"])

    def test_unknown_safetensors_uses_range_probe_to_block_dit_or_lora_and_verify_ckpt(self):
        repo = "Community/MysteryArt-v1"
        meta = {
            "id": repo,
            "pipeline_tag": "text-to-image",
            "siblings": [
                {"rfilename": "mystery_a.safetensors"},
                {"rfilename": "mystery_b.safetensors"},
                {"rfilename": "mystery_c.safetensors"},
            ],
        }
        tree = [
            {"type": "file", "path": "mystery_a.safetensors", "size": 6 * mc.GIB},
            {"type": "file", "path": "mystery_b.safetensors", "size": 10 * mc.GIB},
            {"type": "file", "path": "mystery_c.safetensors", "size": 1 * mc.GIB},
        ]

        def fake_probe(_repo, rpath, **_kw):
            if rpath == "mystery_a.safetensors":
                return {"ok": True, "kind": "standalone_checkpoint", "key_count": 300}
            if rpath == "mystery_b.safetensors":
                return {"ok": True, "kind": "dit_backbone", "key_count": 200}
            return {"ok": True, "kind": "lora", "key_count": 100}

        with mock.patch.object(mc, "_call_hf_get_json", side_effect=[meta, tree]), \
             mock.patch.object(ec, "probe_safetensors_header", side_effect=fake_probe):
            res = mc.list_hf_model_files(repo, drive_files_by_name={})
        by_f = {x["file"]: x for x in res["files"]}
        self.assertTrue(by_f["mystery_a.safetensors"]["usable"])
        self.assertTrue(by_f["mystery_a.safetensors"]["header_verified"])
        self.assertEqual(by_f["mystery_a.safetensors"]["availability"], "ready")

        self.assertFalse(by_f["mystery_b.safetensors"]["usable"])
        self.assertEqual(by_f["mystery_b.safetensors"]["availability"], "needs_action")
        self.assertEqual(by_f["mystery_b.safetensors"]["reason_code"], "MISSING_COMPANION_IN_REPO")

        self.assertFalse(by_f["mystery_c.safetensors"]["usable"])
        self.assertEqual(by_f["mystery_c.safetensors"]["availability"], "unsupported")
        self.assertEqual(by_f["mystery_c.safetensors"]["reason_code"], "LORA_OR_ADAPTER")

    def test_legacy_single_file_split_dit_blocked_and_one_click_upgraded(self):
        """复现 v6.5.2 历史遗留单文件 MiniMax-H3-Image 配置：evaluate_strict_match 必须拦截，一键升级后恢复通过。"""
        GIB = mc.GIB
        legacy_model = {
            "id": "hf-minimax-h3-image-minimax_h3_image_pruned_w4a8",
            "name": "MiniMax-H3-Image / minimax_h3_image_pruned_w4a8.safetensors",
            "model_id": "minimax_h3_image_pruned_w4a8",
            "source": "hf",
            "format": "safetensors",
            "engine": "sd.cpp",
            "modality": "image",
            "repo": "Comfy-Org/MiniMax-H3-Image",
            "file": "minimax_h3_image_pruned_w4a8.safetensors",
            "size_bytes": int(11.7 * GIB),
            "assets": [{
                "role": "model",
                "name": "minimax_h3_image_pruned_w4a8.safetensors",
                "remote_path": "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors",
                "size": int(11.7 * GIB),
                "repo": "Comfy-Org/MiniMax-H3-Image",
            }],
        }
        match = mc.evaluate_strict_match(legacy_model, ["l4"], strict=True)
        self.assertFalse(match["valid"])
        self.assertTrue(match["legacy_needs_upgrade"])
        self.assertEqual(match["availability"], "needs_action")
        self.assertEqual(match["reason_code"], "LEGACY_CONFIG_NEEDS_UPGRADE")
        with self.assertRaises(ValueError):
            mc.build_deploy_spec("l4", {"selectedModel": legacy_model})

        # 模拟一键自动升级为全套 3 组件
        meta = {
            "id": "Comfy-Org/MiniMax-H3-Image",
            "pipeline_tag": "text-to-image",
            "siblings": [
                {"rfilename": "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors"},
                {"rfilename": "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"},
                {"rfilename": "vae/minimax_h3_image_vae_fp16.safetensors"},
            ],
        }
        tree = [
            {"type": "file", "path": "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors", "size": int(11.7 * GIB)},
            {"type": "file", "path": "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "size": int(25.3 * GIB)},
            {"type": "file", "path": "vae/minimax_h3_image_vae_fp16.safetensors", "size": int(1.1 * GIB)},
        ]
        with mock.patch.object(mc, "_call_hf_get_json", side_effect=[meta, tree]):
            up = mc.upgrade_legacy_selected_model(legacy_model)
        self.assertTrue(up["ok"], up)
        self.assertTrue(up["upgraded"])
        self.assertEqual([a["role"] for a in up["model"]["assets"]], ["diffusion_model", "llm", "vae"])

        match2 = mc.evaluate_strict_match(up["model"], ["l4"], strict=True)
        self.assertTrue(match2["valid"], match2)
        self.assertFalse(match2["legacy_needs_upgrade"])
        self.assertEqual(match2["availability"], "ready")

    def test_frontend_render_hf_repos_three_tier_availability(self):
        """在 Node vm 中真执行前端 renderHfRepos，验证三态计数条、原因分类与替代建议正确渲染。"""
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        m_fn = re.search(r"function renderHfRepos\(\) \{[\s\S]*?\n\}\n\nasync function refreshMatchPreview", html)
        self.assertIsNotNone(m_fn, "未找到 renderHfRepos")
        fn_src = m_fn.group(0).rsplit("\n\nasync function refreshMatchPreview", 1)[0]

        js = f"""
        const vm = require("vm");
        const el = {{ innerHTML: "", querySelectorAll: () => [] }};
        const sandbox = {{
          App: {{
            hfLoading: false,
            hfModality: "all",
            hfRepos: [
              {{
                repo: "Comfy-Org/MiniMax-H3-Image",
                modality: "image", modality_icon: "🎨", modality_label: "图片生成",
                usable: true, blocked: false, availability: "ready", reason_code: "READY",
                reason_category: "可一键部署", engine: "sd.cpp", formats: ["safetensors"],
                usable_file_count: 3, downloads: 1200, drive_hits: 1
              }},
              {{
                repo: "Org/SplitOnly-Image",
                modality: "image", modality_icon: "🎨", modality_label: "图片生成",
                usable: false, blocked: true, availability: "needs_action", reason_code: "MISSING_COMPANION_IN_REPO",
                reason_category: "缺伴生组件", unusable_reason: "缺少文本编码器/VAE",
                action_hint: "请搜索 Comfy-Org 全套组件仓"
              }},
              {{
                repo: "Org/WeirdVideo",
                modality: "video", modality_icon: "🎬", modality_label: "视频生成",
                usable: false, blocked: true, availability: "unsupported", reason_code: "UNSUPPORTED_PIPELINE",
                reason_category: "Pipeline 暂不支持", pipeline_class: "WeirdPipeline",
                unusable_reason: "Diffusers Pipeline「WeirdPipeline」暂不支持",
                action_hint: "请换主流 WanPipeline 仓"
              }}
            ],
            hfExpandedRepo: "",
            hfFilesByRepo: {{}},
            draftModel: null,
            hfTokenConfigured: false,
          }},
          document: {{ getElementById: (id) => id === "hfRepoList" ? el : null }},
          escapeHtml: (s) => String(s ?? ""),
          getDriveQuota: () => ({{ known: false, free: 0 }}),
          getModalityInfo: () => ({{ icon: "📦", label: "全部" }}),
          modalityBadgeHtml: (m, i, l) => `<span>${{l}}</span>`,
          drivePillHtml: () => "",
          gpuShort: (x) => x,
        }};
        vm.runInNewContext({json.dumps(fn_src)} + "\\nrenderHfRepos();", sandbox);
        console.log(el.innerHTML);
        """
        proc = subprocess.run(["node", "-e", js], text=True, capture_output=True, timeout=10)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = proc.stdout
        self.assertIn("🟢 可一键部署 1", out)
        self.assertIn("🟡 需补条件 1", out)
        self.assertIn("🔴 不可部署 1", out)
        self.assertIn("⚠ 需补条件 · 缺伴生组件", out)
        self.assertIn("✗ 不可部署 · Pipeline 暂不支持", out)
        self.assertIn("WeirdPipeline", out)
        self.assertIn("建议：请搜索 Comfy-Org 全套组件仓", out)


if __name__ == "__main__":
    unittest.main()
