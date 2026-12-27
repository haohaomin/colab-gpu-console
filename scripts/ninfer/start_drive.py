"""Select a Colab runtime by accelerator or session name and mount Drive."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from colab_state import inventory, query


TYPES = ('G4', 'A100', 'H100', 'L4', 'T4', 'CPU', 'V5E1', 'V6E1')


def account():
    usage = query('usage')
    balance = re.findall(r'^Current balance: (\d+(?:\.\d+)?) compute units$', usage, re.M)
    counts = re.findall(r'^Active assignments: (\d+)$', usage, re.M)
    if len(balance) != 1 or len(counts) != 1:
        return None
    machines = inventory()
    if machines == 'UNKNOWN' or len(machines) != int(counts[0]):
        return None
    return usage, float(balance[0]), machines


def acquire(cmd, name, kind, interval):
    env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES='0', COLAB_CLI_REQUEST_TIMEOUT='60')
    attempt = 0
    while True:
        if attempt:
            print(f'{interval} 秒后复查会话和余额，按 Ctrl+C 停止。', flush=True)
            time.sleep(interval)
            state = account()
            if state is None:
                print('暂时无法确认会话，跳过本轮申请。', flush=True)
                continue
            _, balance, machines = state
            if machines.get(name) == kind:
                print(f'检测到 {name} 已上线，直接接续。', flush=True)
                return False
            if machines or balance <= 0:
                print('其他会话在线或余额不足，继续等待。', flush=True)
                continue
        attempt += 1
        print(f'[{time.strftime("%H:%M:%S")}] 第 {attempt} 次申请 {kind}', flush=True)
        try:
            if subprocess.run(cmd, env=env, timeout=120).returncode == 0:
                return True
        except subprocess.TimeoutExpired:
            print('请求超时，结果待确认。', flush=True)


def start(args):
    window = Path(__file__).with_name('daily-window.sh')
    if args.background:
        sys.exit(subprocess.call(['/bin/bash', str(window), 'start', 'forever', args.background]))
    if not args.check and window.exists() and subprocess.call(
            ['/bin/bash', str(window), '_running'], stdout=subprocess.DEVNULL) == 0:
        sys.exit('后台调度正在运行，请先使用 bash colab.sh status 查看进度。')
    state = account()
    if state is None:
        sys.exit('会话或余额未确认，请核对 colab sessions 和 colab usage。')
    usage, balance, machines = state
    print(usage, flush=True)
    for label, hardware in machines.items():
        print(f'  {label}  {hardware}')
    kind = args.machine or 'G4'
    create = not machines
    if args.session:
        name = args.session
        if name not in machines:
            sys.exit('指定会话未上线，未申请机器。')
    elif create:
        name = kind.lower() + '-ninfer'
        if args.check:
            print(f'当前没有活动机器。普通启动将申请 {kind}，本次仅检查。')
            return
        if balance <= 0:
            sys.exit('CU 余额不足，已跳过申请。')
    elif args.machine:
        matches = [label for label, hw in machines.items() if hw == kind]
        if len(matches) != 1:
            sys.exit('没有唯一匹配的在线机器。请用 --session 指定现有会话，或先释放旧机器。')
        name = matches[0]
    else:
        if args.check:
            return
        if len(machines) != 1:
            sys.exit('有多台机器，请用 --session 指定会话。')
        name, hw = next(iter(machines.items()))
        if hw not in TYPES or name != hw.lower() + '-ninfer':
            sys.exit('请用 --session 指定已有会话。')
    if args.check:
        print(f'匹配会话 {name}，本次仅检查。')
        return

    if not create:
        kind = machines[name]
    deploy = (not args.mount_only and not args.session and kind in ('G4', 'A100')
              and name == kind.lower() + '-ninfer')
    script = Path(__file__).resolve().with_name(f'deploy-{kind.lower()}.sh')
    if deploy and (not script.is_file() or not (script.parents[2] / 'private/credentials/ninfer.env').is_file()):
        sys.exit('缺少部署脚本或 ninfer.env，已停止。仅需挂载请加 --mount-only。')
    created = False
    ready = False
    try:
        if create:
            print(f'正在申请 {kind}，启动后可能消耗已有 CU。', flush=True)
            cmd = ['colab', 'new', '-s', name]
            if kind != 'CPU':
                cmd.extend(['--tpu' if kind in ('V5E1', 'V6E1') else '--gpu', kind])
            if kind == 'A100':
                cmd.append('--high-mem')
            created = acquire(cmd, name, kind, args.retry_seconds)
        print(f'检查并挂载 {name} 的 Google Drive，请按 Google 提示授权。', flush=True)
        helper = Path(__file__).with_name('mount-drive.sh')
        for poll in range(7):
            rc = subprocess.run(['/bin/bash', str(helper), name]).returncode
            if rc not in (2, 3) or not created or poll == 6:
                break
            print('新会话正在同步，5 秒后复查，期间不再申请。', flush=True)
            time.sleep(5)
        if rc:
            sys.exit('挂载未确认。' + ('' if created else '已有会话已保留，可能继续消耗 CU。'))
        print(f'{name} 已挂载 /content/drive/MyDrive。', flush=True)
        if deploy:
            print(f'开始 {kind} 部署，等待模型加载及健康检查。', flush=True)
            env = dict(os.environ, NINFER_SESSION=name, NINFER_PUBLIC_CHECK='1')
            if subprocess.run(['/bin/bash', str(script)], env=env).returncode:
                sys.exit(f'部署未通过，详见 private/logs/deploy-{kind.lower()}.log。' +
                         ('' if created else '已有会话已保留，可能继续消耗 CU。'))
            print('部署完成，健康检查通过。')
        else:
            print('本次仅挂载，未运行 NInfer 部署。')
        ready = True
        print('机器继续运行，可能消耗 CU。')
        print(f'用完后运行 colab stop -s {shlex.quote(name)}')
    finally:
        if created and not ready:
            print('尝试释放本次新建的机器。', flush=True)
            if subprocess.run(['colab', 'stop', '-s', name]).returncode:
                print(f'释放未确认，请运行 colab usage 和 colab stop -s {name}', file=sys.stderr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(prog='bash colab.sh', description='持续申请并挂载 Drive，G4/A100 专用会话自动部署')
    target = parser.add_mutually_exclusive_group()
    target.add_argument('machine', nargs='?', type=str.upper, choices=TYPES, help='指定机型，默认 G4')
    target.add_argument('-s', '--session', help='只挂载指定的现有会话，不新建')
    target.add_argument('--background', choices=('auto', 'g4', 'a100'), help=argparse.SUPPRESS)
    parser.add_argument('--check', action='store_true', help='只查余额和会话，不申请机器或挂载')
    parser.add_argument('--mount-only', action='store_true', help='挂载后跳过模型部署')
    parser.add_argument('--retry-seconds', type=int, default=90, help='申请未成功时的等待秒数，默认 90')
    args = parser.parse_args()
    if args.retry_seconds < 1:
        parser.error('重试间隔至少为 1 秒')
    lock = Path.home() / '.cache/ninfer/start-drive.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('已有启动任务正在执行。')
        try:
            start(args)
        except KeyboardInterrupt:
            print('操作中断，请运行 colab usage 核对计费状态。', file=sys.stderr)
            sys.exit(130)
