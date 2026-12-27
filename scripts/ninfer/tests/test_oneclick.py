import shutil
from pathlib import Path
import subprocess
import tempfile
import unittest

ENTRY = Path(__file__).resolve().parents[3] / 'colab.sh'


class OneClick(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.entry = self.home / 'colab.sh'
        shutil.copy(ENTRY, self.entry)
        scripts = self.home / 'scripts/ninfer'
        scripts.mkdir(parents=True)
        for file in ('start_drive.py', 'colab_state.py', 'mount-drive.sh'):
            shutil.copy(ENTRY.parent / 'scripts/ninfer' / file, scripts)
        for gpu in ('g4', 'a100'):
            (scripts / f'deploy-{gpu}.sh').write_text(
                'test -e "$HOME/mounted" || exit 9\n'
                f'echo deploy-{gpu} >> "$HOME/calls"\nexit "${{DEPLOY_RC:-0}}"\n')
        (self.home / 'private/credentials').mkdir(parents=True)
        (self.home / 'private/credentials/ninfer.env').write_text('# fixture\n')
        cli = self.home / '.local/bin/colab'
        cli.parent.mkdir(parents=True)
        cli.write_text('''#!/bin/bash
echo "$*" >> "$HOME/calls"
case "$1" in
 sessions)
   if [ -e "$HOME/vm" ]; then
     if [ "$DELAY" = yes ] && [ ! -f "$HOME/lag" ]; then
       touch "$HOME/lag"; echo '[colab] No active sessions found on server.'; exit 0
     fi
     read -r name hardware < "$HOME/vm"
     echo "[$name] vm | Hardware: $hardware | Shape: Standard | Variant: GPU"
     if [ -n "$SECOND" ]; then echo "[$SECOND] vm2 | Hardware: L4 | Shape: Standard | Variant: GPU"; fi
   else echo '[colab] No active sessions found on server.'; fi ;;
 usage)
   echo "Current balance: ${BALANCE:-10.00} compute units"
   echo 'Usage rate: 0.00/hr'
   if [ -e "$HOME/vm" ]; then echo "Active assignments: ${COUNT:-1}"; else echo "Active assignments: ${COUNT:-0}"; fi ;;
 new)
   if [ "$(grep -c '^new ' "$HOME/calls")" -le "${MISSES:-0}" ]; then
     echo 'HTTP 503' >&2; exit 1
   fi
   echo "$3 ${5:-CPU}" > "$HOME/vm"; exit "${NEW_RC:-0}" ;;
 ssh) test -f "$HOME/mounted" ;;
 drivemount) [ "${FAIL:-0}" = 0 ] && touch "$HOME/mounted" ;;
 stop) touch "$HOME/released" ;;
 *) exit 2 ;;
esac
''')
        cli.chmod(0o700)

    def launch(self, *args, **kw):
        if 'VM' in kw:
            hardware = kw.get('HW', kw['VM'].split('-')[0].upper())
            (self.home / 'vm').write_text(f"{kw['VM']} {hardware}\n")
        (self.home / 'calls').write_text('')
        result = subprocess.run([self.entry, *args], cwd=self.home, capture_output=True, text=True,
                                env=dict(HOME=str(self.home), PATH='/usr/bin:/bin', **kw), timeout=12)
        return result.returncode, (self.home / 'calls').read_text()

    def test_fresh(self):
        rc, calls = self.launch()
        self.assertEqual(rc, 0, calls)
        self.assertEqual(calls.count('new -s g4-ninfer --gpu G4'), 1)
        self.assertIn('drivemount -s g4-ninfer', calls)
        self.assertIn('deploy-g4', calls)
        self.assertNotIn('stop ', calls)

    def test_existing_a100(self):
        rc, calls = self.launch(VM='a100-ninfer')
        self.assertEqual(rc, 0, calls)
        self.assertNotIn('new ', calls)
        self.assertIn('drivemount -s a100-ninfer', calls)
        self.assertIn('deploy-a100', calls)

    def test_retry_then_deploy_once(self):
        rc, calls = self.launch('a100', '--retry-seconds', '1', MISSES='2')
        self.assertEqual(rc, 0, calls)
        self.assertEqual(calls.count('new -s a100-ninfer'), 3)
        self.assertEqual(calls.count('deploy-a100'), 1)
        self.assertGreaterEqual(calls.count('usage'), 3)

    def test_lost_response_reuses_machine(self):
        rc, calls = self.launch('g4', '--retry-seconds', '1', NEW_RC='1')
        self.assertEqual(rc, 0, calls)
        self.assertEqual(calls.count('new -s'), 1)
        self.assertIn('deploy-g4', calls)

    def test_slow_session_listing_does_not_release_new_vm(self):
        rc, calls = self.launch('g4', DELAY='yes')
        self.assertEqual(rc, 0, calls)
        self.assertEqual(calls.count('new -s'), 1)
        self.assertIn('deploy-g4', calls)
        self.assertNotIn('stop -s', calls)

    def test_mount_only(self):
        rc, calls = self.launch('g4', '--mount-only')
        self.assertEqual(rc, 0, calls)
        self.assertNotIn('deploy-', calls)

    def test_deploy_failure_does_not_reallocate(self):
        rc, calls = self.launch('g4', DEPLOY_RC='1')
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls.count('new -s'), 1)
        self.assertIn('stop -s g4-ninfer', calls)

    def test_interrupt_wait(self):
        import signal, time
        with subprocess.Popen([self.entry, 'g4'], cwd=self.home, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, env=dict(HOME=str(self.home),
                              PATH='/usr/bin:/bin', MISSES='99')) as proc:
            try:
                for _ in range(100):
                    if (self.home / 'calls').exists() and 'new -s' in (self.home / 'calls').read_text():
                        break
                    time.sleep(.03)
                time.sleep(.2)
                proc.send_signal(signal.SIGINT)
                proc.communicate(timeout=4)
                self.assertEqual(proc.returncode, 130)
                self.assertEqual((self.home / 'calls').read_text().count('new -s'), 1)
            finally:
                if proc.poll() is None:
                    proc.kill()

    def test_guard(self):
        for kw in [dict(BALANCE='0.00'), dict(COUNT='1'), dict(VM='other')]:
            rc, calls = self.launch(**kw)
            self.assertNotEqual(rc, 0)
            self.assertNotIn('new ', calls)
            self.assertNotIn('drivemount', calls)

    def test_failed_mount_new(self):
        rc, calls = self.launch(FAIL='1')
        self.assertNotEqual(rc, 0)
        self.assertIn('stop -s g4-ninfer', calls)

    def test_failed_mount_existing(self):
        rc, calls = self.launch(VM='g4-ninfer', FAIL='1')
        self.assertNotEqual(rc, 0)
        self.assertNotIn('stop ', calls)

    def test_check_only(self):
        rc, calls = self.launch('--check')
        self.assertEqual(rc, 0)
        self.assertNotIn('new ', calls)
        self.assertNotIn('ssh ', calls)

    def test_types(self):
        for model, flags in [('a100',' --gpu A100 --high-mem'), ('h100',' --gpu H100'),
                             ('L4',' --gpu L4'), ('t4',' --gpu T4'), ('cpu',''),
                             ('v5e1',' --tpu V5E1'), ('v6e1',' --tpu V6E1')]:
            with self.subTest(model=model):
                rc, calls = self.launch(model)
                name = model.lower() + '-ninfer'
                self.assertEqual(rc, 0, calls)
                self.assertIn('new -s ' + name + flags, calls.splitlines())
                self.assertIn('drivemount -s ' + name, calls)
                for file in ('vm','mounted'):
                    (self.home / file).unlink()

    def test_specific_session_among_many(self):
        rc, calls = self.launch('--session', 'my-job', VM='g4-ninfer', SECOND='my-job', COUNT='2')
        self.assertEqual(rc, 0, calls)
        self.assertIn('drivemount -s my-job', calls)
        self.assertNotIn('new ', calls)

    def test_reuse_by_hardware(self):
        rc, calls = self.launch('t4', VM='training', HW='T4')
        self.assertEqual(rc, 0, calls)
        self.assertIn('drivemount -s training', calls)
        self.assertNotIn('new ', calls)

    def test_wrong_type_or_missing_name_never_allocates(self):
        for args, env in [(('--session','missing'), {}), (('g4',), {'VM':'a100-ninfer'}),
                          (('t4',), {'VM':'t4-ninfer', 'HW':'G4'}), (('typo',), {})]:
            rc, calls = self.launch(*args, **env)
            self.assertNotEqual(rc, 0)
            self.assertNotIn('new ', calls)
            self.assertNotIn('drivemount', calls)
            self.assertNotIn('stop ', calls)
