"""Read-only checks for google-colab-cli 0.8.1. Never infer absence from errors."""
import argparse
import re
import subprocess
import sys


def unknown(reason):
    print(f'[colab-state] {reason}', file=sys.stderr)
    return 'UNKNOWN'


def occupied(reason):
    print(f'[colab-state] {reason}', file=sys.stderr)
    return 'OCCUPIED'


def query(*args):
    try:
        proc = subprocess.run(['colab', *args], stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=25, check=True)
    except (OSError, UnicodeError, subprocess.SubprocessError) as exc:
        # Do not log raw CLI output, endpoints or authentication details.
        return unknown(f'{args[0]} {type(exc).__name__} rc={getattr(exc, "returncode", "-")}')
    if proc.stderr.strip():
        return unknown(f'{args[0]} unexpected stderr')
    return proc.stdout.strip()


def _inventory_with_untracked(allow_untracked=False, report_occupied=False):
    """返回 ({session: (hardware, shape)}, untracked_count) 或 'UNKNOWN' / 'OCCUPIED'。

    allow_untracked=True 仅用于 multi_allocate 多机并存场景：忽略未占本槽位名的外部 [?] 实例，
    但仍累计 untracked_count 参与 Active assignments 总数一致性校验，防止接口残缺误判。
    report_occupied=True 仅用于 allocate 独占抢卡前检查：明确区分「账号云端已有外部实例」与网络未知错误。
    """
    listing = query('sessions')
    if listing == 'UNKNOWN':
        return listing
    names = {}
    untracked_count = 0
    empty = False
    for line in listing.splitlines():
        if re.fullmatch(r'\[colab\] Pruned \d+ stale local session\(s\)\.', line):
            continue
        if line == '[colab] No active sessions found on server.':
            empty = True
            continue
        row = re.fullmatch(r'\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:\s+([^|]+)\|\s+Shape:\s+([^|]+)\|\s+Variant:\s+\w+', line)
        if not row:
            return unknown('unrecognized sessions response')
        sess_name = row[1].strip()
        endpoint = row[2].strip()
        hw = row[3].strip().upper()
        shape = row[4].strip().upper()
        if sess_name == '?':
            if allow_untracked:
                untracked_count += 1
                continue
            if report_occupied:
                return occupied(f'untracked assignment ({endpoint})')
            return unknown(f'untracked assignment ({endpoint})')
        if sess_name in names:
            return unknown('unrecognized sessions response')
        names[sess_name] = (hw, shape)
    total_found = len(names) + untracked_count
    if empty == bool(total_found):
        return unknown('inconsistent sessions response')
    return names, untracked_count


def inventory_detailed():
    """返回 {session: (hardware, shape)}，供需要校验 HIGHMEM/STANDARD 规格的逻辑使用。"""
    res = _inventory_with_untracked(allow_untracked=False)
    if res == 'UNKNOWN':
        return res
    return res[0]


def inventory():
    """保持既有契约：返回 {session: hardware} 字符串映射（兼容 start_drive.py 等调用方）。"""
    detailed = inventory_detailed()
    if detailed == 'UNKNOWN':
        return detailed
    return {sess: hw for sess, (hw, _shape) in detailed.items()}


def _session_slug(name):
    """兼容单机命名 (g4-ninfer / a100_std-ninfer) 与多槽位命名 (g4-ninfer-2 / a100_std-ninfer-3)。"""
    low = (name or '').strip().lower()
    m = re.match(r'^([a-z0-9_]+)-ninfer(?:-\d+)?$', low)
    if m:
        return m.group(1)
    return low.split('-')[0]


def session(name, exclusive=False, allocating=False, allow_untracked=False, report_occupied=False):
    res = _inventory_with_untracked(allow_untracked=allow_untracked, report_occupied=report_occupied)
    if res in ('UNKNOWN', 'OCCUPIED'):
        return res
    names, untracked_count = res
    other_names = sorted(names.keys() - {name})
    if exclusive and (other_names or untracked_count > 0):
        detail = f'another session is active ({", ".join(other_names)})' if other_names else 'another session is active'
        return occupied(detail) if report_occupied else unknown('another session is active')
    if name in names:
        raw_entry = names[name]
        hw, shape = raw_entry if isinstance(raw_entry, tuple) else (raw_entry, '')
        slug = _session_slug(name)
        expected_hw = slug.split('_')[0].upper()
        if allocating and hw != expected_hw:
            return unknown('dedicated session hardware mismatch')
        if allocating and shape:
            if slug == 'a100' and 'HIGH' not in shape:
                return unknown('dedicated session shape mismatch')
            if slug == 'a100_std' and 'HIGH' in shape:
                return unknown('dedicated session shape mismatch')
        return 'ONLINE'
    # An empty local store + auth error may also produce the normal empty message.
    usage = query('usage')
    counts = re.findall(r'^Active assignments: (\d+)$', usage, re.M)
    if counts != [str(len(names) + untracked_count)]:
        return unknown('usage and sessions disagree')
    if allocating:
        balances = re.findall(r'^Current balance: (\d+(?:\.\d+)?) compute units$', usage, re.M)
        if len(balances) != 1 or float(balances[0]) <= 0:
            return unknown('CU balance missing or empty')
    return 'OFFLINE'


def backend(name):
    # Only the remote command may report a backend failure. SSH errors are inconclusive.
    probe = '''code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18080/health)
case "$?:$code" in
  0:2??) echo HEALTHY ;;
  0:5??|7:000) echo UNHEALTHY ;;
  *) echo UNKNOWN ;;
esac'''
    state = query('ssh', '-s', name, '--', probe)
    return state if state in ('HEALTHY', 'UNHEALTHY') else unknown('backend inconclusive')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('check', choices=('session', 'exclusive', 'backend', 'allocate', 'multi_allocate'))
    parser.add_argument('name')
    args = parser.parse_args()
    print(backend(args.name) if args.check == 'backend' else session(
        args.name,
        exclusive=args.check in ('exclusive', 'allocate'),
        allocating=args.check in ('allocate', 'multi_allocate'),
        allow_untracked=(args.check == 'multi_allocate'),
        report_occupied=(args.check == 'allocate'),
    ))
