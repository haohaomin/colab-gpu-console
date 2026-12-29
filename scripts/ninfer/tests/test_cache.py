import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import restore_cache as cache


class CacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def package(self, gpu, file, mode=0o755):
        raw = self.root / 'fixture.tar'
        with tarfile.open(raw, 'w' if gpu == 'g4' else 'w:gz') as tar:
            entry = tarfile.TarInfo(file)
            entry.size = 4
            entry.mode = mode
            tar.addfile(entry, io.BytesIO(b'test'))
        if gpu == 'g4':
            output = self.root / 'fixture.tar.zst'
            subprocess.run(['zstd', '-q', str(raw), '-o', str(output)], check=True)
            return output
        return raw

    def test_g4_no_double_build(self):
        name = 'build/rtx5090-release/apps/ninfer-serve'
        dest = self.root / 'ninfer'
        (dest / 'build/rtx5090-release/build').mkdir(parents=True)
        cache.unpack(self.package('g4', name), dest, 'g4')
        self.assertTrue(os.access(dest / name, os.X_OK))
        self.assertFalse((dest / 'build/rtx5090-release' / name).exists())

    def test_a100_path(self):
        name = 'build/apps/ninfer-serve'
        dest = self.root / 'ninfer-all'
        cache.unpack(self.package('a100', name), dest, 'a100')
        self.assertTrue(os.access(dest / name, os.X_OK))

    def test_bad_package_preserves_existing_build(self):
        dest = self.root / 'ninfer-all'
        old = dest / 'build/apps/ninfer-serve'
        old.parent.mkdir(parents=True)
        old.write_bytes(b'prior')
        with self.assertRaises(ValueError):
            cache.unpack(self.package('a100', 'build/apps/ninfer-serve', 0o644), dest, 'a100')
        self.assertEqual(old.read_bytes(), b'prior')

    def test_weight_integrity(self):
        file = self.root / 'weights'
        spec = cache.Asset('weights', 4, hashlib.sha256(b'good').hexdigest(), 'repo')
        for content in (b'', b'g', b'bad!', b'good'):
            file.write_bytes(content)
            self.assertEqual(cache.valid(file, spec), content == b'good')

    def test_load_drive_api_config_handles_permission_error(self):
        restricted = self.root / 'no_access_dir'
        restricted.mkdir(mode=0o700)
        try:
            restricted.chmod(0o000)
            self.assertIsNone(cache.load_drive_api_config(restricted / 'api.json'))
        finally:
            restricted.chmod(0o700)

    def test_download_rejects_wrong_hash_then_falls_back(self):
        asset = cache.Asset('model', 4, hashlib.sha256(b'good').hexdigest(), 'owner/repo')
        drive = self.root / 'MyDrive/LLM_Models'
        drive.mkdir(parents=True)
        (drive / 'model').write_bytes(b'bad!')
        script = self.root / 'hf'
        script.write_text('#!/bin/sh\nprintf good > "$3/$6"\n')
        script.chmod(0o755)
        with patch.dict(os.environ, PATH=f'{self.root}:/bin'):
            cache.fetch(asset, self.root, drive)
            self.assertEqual((self.root / 'model').read_bytes(), b'good')
            (self.root / 'hf').unlink()
            cache.fetch(asset, self.root, drive)  # must reuse verified local copy
            (self.root / 'model').write_bytes(b'old')
            with self.assertRaises(RuntimeError):
                cache.fetch(asset, self.root, drive)
            self.assertEqual((self.root / 'model').read_bytes(), b'old')

    def test_native_drive_cold_and_warm_restore(self):
        drive = self.root / 'drive/MyDrive/LLM_Models'
        drive.mkdir(parents=True)
        vm = self.root / 'content'
        vm.mkdir()
        archive = self.package('g4', 'build/rtx5090-release/apps/ninfer-serve')
        archive = archive.rename(drive / archive.name)
        runtime = cache.Asset(archive.name, archive.stat().st_size,
                              hashlib.sha256(archive.read_bytes()).hexdigest())
        weight = cache.Asset('model', 4, hashlib.sha256(b'good').hexdigest())
        (drive / weight.name).write_bytes(b'good')
        with patch.dict(os.environ, PATH='/bin:/usr/bin:/opt/homebrew/bin'), \
                patch.dict(cache.RUNTIME, g4=runtime), patch.dict(cache.MODELS, g4=[weight]):
            self.assertTrue(cache.restore(vm, 'g4', drive))
            self.assertEqual((vm / 'models/model').read_bytes(), b'good')
            self.assertFalse((vm / 'models/model').samefile(drive / 'model'))
            self.assertTrue(cache.restore(vm, 'g4', False))
            (vm / 'ninfer/build/rtx5090-release/apps/ninfer-serve').unlink()
            self.assertFalse(cache.restore(vm, 'g4', False))
            (vm / 'models/model').write_bytes(b'bad!')
            with self.assertRaises(RuntimeError):
                cache.restore(vm, 'g4', False)

    def test_write_once_and_preserve_conflicts(self):
        src = self.root / 'model'
        src.write_bytes(b'good')
        asset = cache.Asset('model', 4, hashlib.sha256(b'good').hexdigest())
        drive = self.root / 'LLM_Models'
        drive.mkdir()
        cache.publish(src, drive, asset)
        self.assertEqual((drive / 'model').read_bytes(), b'good')
        cache.publish(src, drive, asset)
        (drive / 'model').write_bytes(b'old')
        with self.assertRaises(FileExistsError):
            cache.publish(src, drive, asset)
        self.assertEqual((drive / 'model').read_bytes(), b'old')

    def test_mount_skips_offline_or_unknown_session(self):
        cli = self.root / 'colab'
        cli.write_text('''#!/bin/sh
echo "$1" >> "$HOME/events"
case "$1" in
  sessions) echo '[colab] No active sessions found on server.' ;;
  usage) echo "Active assignments: $COUNT" ;;
esac
''')
        cli.chmod(0o755)
        helper = Path(cache.__file__).with_name('mount-drive.sh')
        for count, message in [('0', '未找到活动会话'), ('1', '状态未知')]:
            result = subprocess.run(['/bin/bash', helper, 'g4-ninfer'], capture_output=True,
                text=True, env=dict(HOME=str(self.root), PATH=f'{self.root}:/usr/bin:/bin', COUNT=count,
                                    LC_ALL=os.environ.get('LC_ALL') or os.environ.get('LANG') or 'en_US.UTF-8'))
            self.assertEqual(result.returncode, 2 if count == '0' else 3, result.stderr)
            self.assertIn('g4-ninfer', result.stderr)
            self.assertIn(message, result.stderr)
            self.assertIn('colab sessions', result.stderr)
        self.assertEqual((self.root / 'events').read_text().splitlines(), ['sessions', 'usage'] * 2)

    def test_mount_requires_remote_confirmation(self):
        cli = self.root / 'colab'
        cli.write_text('''#!/bin/sh
echo "$1" >> "$HOME/events"
case "$1" in
  sessions) echo '[g4-ninfer] vm-1 | Hardware: G4 | Shape: Standard | Variant: GPU' ;;
  ssh) test -f "$HOME/mounted" ;;
  drivemount) if [ "$ALLOW" = yes ]; then touch "$HOME/mounted"; fi ;;
esac
''')
        cli.chmod(0o755)
        helper = Path(cache.__file__).with_name('mount-drive.sh')
        def mount(allow):
            return subprocess.run(['/bin/bash', helper, 'g4-ninfer'], env=dict(
                HOME=str(self.root), PATH=f'{self.root}:/usr/bin:/bin', ALLOW=allow)).returncode
        self.assertNotEqual(mount('no'), 0)
        self.assertEqual(mount('yes'), 0)
        self.assertEqual(mount('yes'), 0)
        self.assertEqual((self.root / 'events').read_text().splitlines().count('drivemount'), 2)

    def test_ninfer_all_never_reuses_sm80_binary_on_g4_or_h100(self):
        """回归防呆：G4(sm120) / H100(sm90) 跑 ninfer-all 绝不能误复用 A100 的 sm80 预编译包。"""
        import json

        drive = self.root / 'drive/MyDrive/LLM_Models'
        drive.mkdir(parents=True)
        vm = self.root / 'content'
        vm.mkdir()

        # 仅在 Drive 放置 A100 sm80 预编译包与合法权重
        sm80_pkg = self.package('a100', 'build/apps/ninfer-serve')
        sm80_pkg = sm80_pkg.rename(drive / 'ninfer-all-build-ubuntu2404-cuda13.0-sm80.tar.gz')
        sm80_asset = cache.Asset(
            sm80_pkg.name,
            sm80_pkg.stat().st_size,
            hashlib.sha256(sm80_pkg.read_bytes()).hexdigest(),
        )
        weight_path = drive / 'model.ninfer'
        weight_path.write_bytes(b'good')
        weight_sha = hashlib.sha256(b'good').hexdigest()

        spec_base = {
            'engine': 'ninfer-all',
            'assets': [{'role': 'model', 'name': 'model.ninfer', 'size': 4, 'sha256': weight_sha}],
        }

        with patch.dict(os.environ, PATH='/bin:/usr/bin:/opt/homebrew/bin'), \
                patch.dict(cache.RUNTIME, a100=sm80_asset):
            # 1) A100 应命中 sm80 预编译包并写入 .gpu-arch=sm80
            spec_a100 = vm / 'spec-a100.json'
            spec_a100.write_text(json.dumps({**spec_base, 'gpu_id': 'a100'}), encoding='utf-8')
            self.assertTrue(cache.restore_from_spec(vm, spec_a100, drive))
            self.assertEqual((vm / 'ninfer-all/build/.gpu-arch').read_text(encoding='utf-8').strip(), 'sm80')

            # 2) G4 (sm120) 即使本地已有 sm80 残留二进制、Drive 有 sm80 包，也必须拒绝复用并清理后回退源码编译（返回 False）
            spec_g4 = vm / 'spec-g4.json'
            spec_g4.write_text(json.dumps({**spec_base, 'gpu_id': 'g4'}), encoding='utf-8')
            self.assertFalse(cache.restore_from_spec(vm, spec_g4, drive))
            self.assertFalse((vm / 'ninfer-all/build/apps/ninfer-serve').exists())

            # 3) H100 (sm90) 同样不能复用 sm80，若 Drive 存在专属 sm90.tar.zst 则应精准恢复并标记 sm90
            sm90_pkg = self.package('g4', 'build/apps/ninfer-serve')
            sm90_pkg = sm90_pkg.rename(drive / 'ninfer-all-build-ubuntu2404-cuda13.0-sm90.tar.zst')
            spec_h100 = vm / 'spec-h100.json'
            spec_h100.write_text(json.dumps({**spec_base, 'gpu_id': 'h100'}), encoding='utf-8')
            self.assertTrue(cache.restore_from_spec(vm, spec_h100, drive))
            self.assertTrue(os.access(vm / 'ninfer-all/build/apps/ninfer-serve', os.X_OK))
            self.assertEqual((vm / 'ninfer-all/build/.gpu-arch').read_text(encoding='utf-8').strip(), 'sm90')
