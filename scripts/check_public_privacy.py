"""Check public Git text for literal network addresses and credential candidates.

Only paths, line numbers and finding types are reported, never matched values.
Package version pins and explicit dummy credentials aren't secrets. This is a
heuristic guard, not proof that an arbitrary repository has no sensitive data.
"""
import argparse
import ipaddress
import json
from pathlib import Path
import re
import subprocess

IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
IPV6 = re.compile(r"(?<![\w:])(?:[0-9a-fA-F]{0,4}:){2,}[0-9a-fA-F:.%_-]*(?![\w:])")
PACKAGE_PIN = re.compile(r"^\s*[A-Za-z0-9_.-]+(?:\[[^]]+\])?==[0-9][^\s]*\s*$")
PRIVATE_KEY = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")
TOKEN = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{20,})\b")
ASSIGN = re.compile(r'''(?ix)["']?(?:password|passwd|api[_-]?key|access[_-]?token|secret[_-]?key|auth[_-]?token)["']?\s*[:=]\s*["']([^"'\n]+)["']''')
URL_AUTH = re.compile(r"https?://[^\s/@:]+:[^\s/@]+@")
DUMMY = re.compile(r"(?i)^(?:none|null|changeme|dummy.*|fake.*|test.*|example.*|your[_ -].*|<.*>|\$.*|\*+|redacted.*|do-not-print.*)$")


def findings(text):
    output = []
    for line_no, line in enumerate(text.splitlines(), 1):
        kinds = set()
        if not PACKAGE_PIN.fullmatch(line):
            for match in IPV4.finditer(line):
                try:
                    ipaddress.IPv4Address(match.group())
                    kinds.add('ipv4_literal')
                except ValueError:
                    pass
        for match in IPV6.finditer(line):
            value = match.group().rstrip('.,')
            # NumPy/Python strides such as array[::2] aren't IPv6 literals.
            prefix = line[:match.start()]
            if prefix.endswith('[') and not prefix.endswith('://['):
                continue
            # A bare slice/namespace separator is not a network address.
            if value == ':' * 2 and not re.search(r'''["'\[]''' + re.escape(value) + r'''["'\]]''', line):
                continue
            try:
                ipaddress.IPv6Address(value)
                kinds.add('ipv6_literal')
            except ValueError:
                pass
        if PRIVATE_KEY.search(line):
            kinds.add('private_key')
        if TOKEN.search(line):
            kinds.add('token_pattern')
        if URL_AUTH.search(line):
            kinds.add('url_password')
        for match in ASSIGN.finditer(line):
            if not DUMMY.fullmatch(match.group(1)):
                kinds.add('credential_literal_review')
        output.extend({'line': line_no, 'kind': kind} for kind in sorted(kinds))
    return output


def scan_tree(ref):
    entries = subprocess.check_output(['git', 'ls-tree', '-r', '-z', ref]).split(b'\0')
    results = []
    for entry in filter(None, entries):
        meta, path = entry.split(b'\t', 1)
        _mode, kind, oid = meta.split()
        if kind != b'blob':
            continue
        data = subprocess.check_output(['git', 'cat-file', 'blob', oid.decode()])
        if b'\0' in data:
            continue
        for hit in findings(data.decode('utf-8', errors='replace')):
            results.append({'path': path.decode(), **hit})
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tree', default='HEAD')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    results = scan_tree(args.tree)
    report = {'tree': args.tree, 'findings': results,
              'scope': 'tracked text; excludes binary image contents and Git history'}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + '\n')
    if results:
        print(json.dumps(report, indent=2))
        raise SystemExit(1)
    print('Public text privacy check passed: no address/credential candidates.')
