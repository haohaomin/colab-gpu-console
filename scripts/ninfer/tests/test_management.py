"""Offline CLI contract and scheduler tests. No account, GPU or network required."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1]
EMPTY = '[colab] No active sessions found on server.'
G4 = '[g4-ninfer] vm-1 | Hardware: G4 | Shape: Standard | Variant: GPU'
A100 = '[a100-ninfer] vm-2 | Hardware: A100 | Shape: High RAM | Variant: GPU'


class Management(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name)
        self.bin = home / '.local/bin'
        self.bin.mkdir(parents=True)
        (self.bin / 'python3').symlink_to(sys.executable)
        self.scripts = home / 'scripts/ninfer'
        self.scripts.mkdir(parents=True)
        shutil.copy(SRC.parents[1] / 'colab.sh', home)
        shutil.copy(SRC / 'start_drive.py', self.scripts)
        self.private = home / 'private'
        (self.private / 'credentials').mkdir(parents=True)
        (self.private / 'credentials/ninfer.env').write_text('LLM_SUBDOMAIN=example.invalid\n')
        (self.private / 'ninfer-selfheal.state').write_text('1')
        self.events = home / 'events'
        self.events.touch()
        self.env = dict(HOME=str(home), PATH=f'{self.bin}:/usr/bin:/bin', EVENTS=str(self.events),
                        LISTING=G4, COUNT='1', BACKEND='HEALTHY')
        for name in ('colab-selfheal.sh', 'daily-window.sh', 'acquire-gpu.sh', 'colab_state.py'):
            if (SRC / name).exists():
                shutil.copy(SRC / name, self.scripts)
        self.stub('colab', '''echo "${1:-} ${2:-} ${3:-} ${4:-} ${5:-}" | head -n 1 | sed 's/ *$//' >> "$EVENTS"
case "$1" in
 sessions) echo "$LISTING"; exit "${RESULT:-0}" ;;
 usage) echo "Active assignments: $COUNT" ;;
 ssh) echo "$BACKEND"; exit "${SSH_RC:-0}" ;;
 stop) exit "${STOP_RC:-0}" ;;
 *) exit 1 ;;
esac''')
        self.stub('curl', 'exit 1')
        self.stub('sleep', 'exit 0')
        self.stub('pgrep', 'exit 0')
        self.stub('pkill', 'exit 0')

    def stub(self, name, body):
        path = self.bin / name
        path.write_text('#!/bin/bash\n' + body + '\n')
        path.chmod(0o700)

    def invoke(self, *cmd, **env):
        return subprocess.run(cmd, cwd=self.scripts, env={**self.env, **env}, text=True,
                              capture_output=True, timeout=8)

    def check_unchanged(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        events = self.events.read_text().splitlines()
        self.assertIn('sessions', events)
        for event in events:
            self.assertNotIn(event.split()[0], ['stop', 'new', 'restart-kernel', 'exec'], events)
            self.assertNotIn('--force', event)

    def test_query_error_does_not_rebuild(self):
        self.check_unchanged(self.invoke('bash', 'colab-selfheal.sh', LISTING='', RESULT='1'))

    def test_probe_observes_without_ssh_or_restarts(self):
        shutil.copy(SRC / 'probe-a100.sh', self.scripts)
        self.stub('colab', '''echo "$1" >> "$EVENTS"
case "$1" in
 sessions) echo "$LISTING";;
 download) echo "$LINE" > "$5";;
 *) exit 1;;
esac''')
        self.stub('sleep', 'kill -TERM "$PPID"')
        for line, expected in [('[42/100] Building', '42/100'), ('DEPLOY_FAILED', 'FAILED'),
                               ('CACHE stage=hf asset=sample result=downloaded seconds=201', 'downloaded')]:
            self.invoke('bash', 'probe-a100.sh', '--once', LISTING=A100, LINE=line)
            self.assertIn(expected, (self.private / 'probe-a100.status').read_text())
        self.assertEqual(set(self.events.read_text().splitlines()), {'sessions', 'download'})

    def test_untracked_assignment_does_not_rebuild(self):
        self.check_unchanged(self.invoke('bash', 'colab-selfheal.sh', LISTING=G4.replace('g4-ninfer', '?')))

    def test_a100_not_replaced_by_legacy_g4_worker(self):
        self.check_unchanged(self.invoke('bash', 'colab-selfheal.sh', LISTING=A100))

    def test_public_failure_healthy_backend(self):
        self.check_unchanged(self.invoke('bash', 'colab-selfheal.sh'))

    def test_ssh_failure_does_not_restart_kernel(self):
        self.check_unchanged(self.invoke('bash', 'colab-selfheal.sh', SSH_RC='1', BACKEND=''))

    def test_offline_requires_consistent_usage(self):
        self.check_unchanged(self.invoke('bash', 'colab-selfheal.sh', LISTING=EMPTY))

    def test_cli_contract(self):
        for listing, count, result, expected in [
            (G4, '1', '0', 'ONLINE'), (G4, '1', '1', 'UNKNOWN'),
            (A100, '1', '0', 'OFFLINE'), (G4.replace('g4-ninfer', '?'), '1', '0', 'UNKNOWN'),
            ('', '0', '0', 'UNKNOWN'), ('login failed\n'+EMPTY, '0', '0', 'UNKNOWN'),
            (EMPTY, '1', '0', 'UNKNOWN'), (EMPTY, '0', '0', 'OFFLINE'),
            ('[colab] Pruned 1 stale local session(s).\n'+G4, '1', '0', 'ONLINE'),
        ]:
            with self.subTest(listing=listing, result=result):
                p = self.invoke('python3', 'colab_state.py', 'session', 'g4-ninfer',
                                LISTING=listing, COUNT=count, RESULT=result)
                self.assertEqual(p.stdout.strip(), expected, p.stderr)

    def test_acquirer_skips_unconfirmed_absence(self):
        self.stub('date', '''if [ "$1" = +%s ]; then
  if [ -e "$HOME/tick" ]; then echo 200; else touch "$HOME/tick"; echo 1; fi
else /bin/date "$@"; fi''')
        p = self.invoke('bash', 'acquire-gpu.sh', 'g4', 'g4-ninfer', 'G4',
                        LISTING='', RESULT='1', ACQUIRE_DEADLINE='100')
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertEqual(self.events.read_text().splitlines(), ['sessions'])

    def test_window_blocks_allocation_without_balance(self):
        self.stub('colab', '''echo "$1" >> "$EVENTS"
case "$1" in
 sessions) echo '[colab] No active sessions found on server.' ;;
 usage) echo 'Current balance: 0.00 compute units'; echo 'Active assignments: 0' ;;
 new) echo 'Session READY' ;;
esac''')
        self.stub('date', '''if [ "$1" = +%s ]; then
  if [ -f "$HOME/slept" ]; then echo 200; else echo 1; fi
else /bin/date "$@"; fi''')
        self.stub('sleep', 'touch "$HOME/slept"')
        p = self.invoke('bash', 'acquire-gpu.sh', 'g4', 'g4-ninfer', 'G4', ACQUIRE_DEADLINE='100')
        self.assertNotIn('new', self.events.read_text())
        self.assertEqual(p.returncode, 2)

    def test_stop_already_released(self):
        (self.private / 'acquire-gpu.winner').write_text('g4')
        p = self.invoke('bash', 'daily-window.sh', 'stop', LISTING=EMPTY, COUNT='0', STOP_RC='1')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse((self.private / 'acquire-gpu.winner').exists())

    def test_background_dual_retry_deploy_recover_and_stop(self):
        import time
        self.stub('sleep', '/bin/sleep 0.08')
        self.stub('colab', '''echo "$*" >> "$EVENTS"
case "$1" in
 sessions)
   if [ -e "$HOME/online" ]; then echo "$LISTING"; else echo '[colab] No active sessions found on server.'; fi ;;
 usage) echo 'Current balance: 12.00 compute units'; echo 'Active assignments: 0' ;;
 new)
   if [ "$3" = g4-ninfer ]; then touch "$HOME/g4"; exit 1; fi
   if [ ! -e "$HOME/g4" ] || [ ! -e "$HOME/missed" ]; then touch "$HOME/missed"; exit 1; fi
   touch "$HOME/online"; echo '[colab] Session READY.' ;;
 stop) rm -f "$HOME/online"; exit 0 ;;
esac''')
        self.stub('curl', 'exit 0')
        (self.scripts / 'deploy-a100.sh').write_text('echo deployed >> "$EVENTS"\n')
        def run(*args):
            return self.invoke('bash', '../../colab.sh', *args, LISTING=A100, COLAB_ASSIGN_BACKEND='cli')
        def await_event(count):
            for _ in range(150):
                if self.events.read_text().count('deployed') >= count:
                    return
                time.sleep(.05)
            self.fail(self.events.read_text()[-400:])
        result = run('start')
        self.assertEqual(result.returncode, 0, result.stderr)
        try:
            await_event(1)
            self.assertIn('a100-ninfer', run('status').stdout)
            self.assertIn('已在运行', run('start').stdout)
            self.assertIn('后台调度', run('g4').stderr)
            (self.private.parent / 'online').unlink()
            await_event(2)
        finally:
            result = run('stop')
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.events.read_text()
        self.assertIn('new -s g4-ninfer --gpu G4', calls)
        self.assertGreaterEqual(calls.count('new -s a100-ninfer --gpu A100 --high-mem'), 3)
        self.assertIn('stop -s a100-ninfer', calls)
        self.assertFalse((self.private / 'daily-window.pid').exists())

    def test_stop_failure_retains_record(self):
        (self.private / 'acquire-gpu.winner').write_text('g4')
        p = self.invoke('bash', 'daily-window.sh', 'stop', STOP_RC='1')
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('STOP_PENDING', (self.private / 'daily-window.status').read_text())
        self.assertTrue((self.private / 'acquire-gpu.winner').exists())

    def run_window(self, deployment='exit 0', expected_rc=0, **env):
        (self.private / 'acquire-gpu.winner').write_text('g4')
        (self.scripts / 'deploy-g4.sh').write_text(deployment+'\n')
        self.stub('date', '''if [ "$1" = +%s ]; then
  n=$(wc -l < "$EVENTS"); if [ "$n" -ge "${LIMIT:-6}" ]; then echo 200; else echo 1; fi
else /bin/date "$@"; fi''')
        p = self.invoke('bash', 'daily-window.sh', '_run', '100', **env)
        self.assertEqual(p.returncode, expected_rc, p.stderr)
        return self.events.read_text()

    def test_daily_window_preserves_healthy_backend(self):
        calls = self.run_window()
        self.assertNotIn('restart-kernel', calls)
        self.assertNotIn('--force', calls)
        self.assertIn('ssh ', calls)
        self.assertEqual(calls.count('stop -s g4-ninfer'), 1, calls)  # end of window only
        self.assertNotIn('stop -s a100-ninfer', calls)

    def test_two_backend_failures_before_restart(self):
        calls = self.run_window(BACKEND='UNHEALTHY')
        self.assertEqual(calls.count('restart-kernel'), 1, calls)
        self.assertEqual(calls.split('restart-kernel')[0].count('ssh -s '), 2)

    def test_inconclusive_deployment_pauses_before_retry(self):
        calls = self.run_window('echo deploy >> "$EVENTS"; exit 1', BACKEND='UNKNOWN')
        self.assertEqual(calls.count('deploy'), 1, calls)
        self.assertNotIn('restart-kernel', calls)

    def test_two_confirmed_failures_end_window(self):
        calls = self.run_window('echo deploy >> "$EVENTS"; exit 1', expected_rc=1,
                                BACKEND='UNHEALTHY', LIMIT='18')
        self.assertEqual(calls.count('deploy'), 3, calls)
        self.assertEqual(calls.count('stop -s g4-ninfer'), 1, calls)
        self.assertNotIn('new -s', calls)

    def test_backend_curl_classification(self):
        self.stub('colab', 'bash -c "$5"')
        self.stub('curl', 'echo "$HTTP"; exit "$CURL_RC"')
        for code, rc, expected in [('200','0','HEALTHY'), ('503','0','UNHEALTHY'),
                                   ('000','7','UNHEALTHY'), ('000','28','UNKNOWN'), ('401','0','UNKNOWN')]:
            with self.subTest(http=code, rc=rc):
                p = self.invoke('python3', 'colab_state.py', 'backend', 'g4-ninfer', HTTP=code, CURL_RC=rc)
                self.assertEqual(p.stdout.strip(), expected, p.stderr)

    def test_explicit_offline_permits_allocation(self):
        self.invoke('bash', 'colab-selfheal.sh', LISTING=EMPTY, COUNT='0')
        calls = self.events.read_text()
        self.assertIn('new -s g4-ninfer', calls)
        self.assertNotIn('stop -s', calls)
