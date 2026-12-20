"""Rebuild candidate-source.zip and the checksums start.sh verifies against.

start.sh stores, per overlay file, the SHA256 of the image's upstream copy and of
our candidate, plus one SHA256 over the whole zip. Replacing any overlay file means
all three move together, so this script does the swap, the repack and the rewrite in
one pass rather than leaving a launcher that refuses to start.

  python3 build_overlay.py --source ../../runs/n5-probe-repo --out dist

Reads the given submission package, swaps in every *.py sitting next to this script
whose name matches an overlay member, and writes the package back out under --out.
"""

import argparse
import hashlib
import io
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ACTIVATE = re.compile(r"^activate\(Path\(sys\.argv\[1\]\), (\{.*\}), '([0-9a-f]{64})'\)$", re.M)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_expected(start_sh: str) -> tuple[dict[str, list[str]], str, re.Match]:
    match = ACTIVATE.search(start_sh)
    if match is None:
        raise SystemExit("start.sh has no activate(...) line to update")
    return json.loads(match.group(1).replace("'", '"')), match.group(2), match


def pack(members: dict[str, bytes]) -> bytes:
    """Deterministic zip: fixed timestamp, sorted members, no directory entries."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, members[name])
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="submission package to start from")
    parser.add_argument("--out", type=Path, required=True, help="directory to write the new package into")
    args = parser.parse_args()

    source = args.source.resolve()
    start_sh = (source / "start.sh").read_text()
    expected, bundle_sha, match = read_expected(start_sh)

    raw = (source / "candidate-source.zip").read_bytes()
    if sha(raw) != bundle_sha:
        raise SystemExit(f"{source}/candidate-source.zip does not match the SHA in its own start.sh")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    if sorted(members) != sorted(expected):
        raise SystemExit("zip members and start.sh checksums disagree before any change")

    replaced = []
    for name in sorted(expected):
        patched = HERE / Path(name).name
        if not patched.is_file():
            continue
        data = patched.read_bytes()
        if sha(data) == expected[name][1]:
            continue
        if sha(data) == expected[name][0]:
            raise SystemExit(f"{patched.name} is the upstream file, not a candidate")
        members[name] = data
        expected[name][1] = sha(data)
        replaced.append((name, expected[name][1]))
    if not replaced:
        raise SystemExit("nothing to replace: no local .py differs from the packaged candidate")

    bundle = pack(members)
    new_bundle_sha = sha(bundle)
    # json.dumps keeps the one-line dict shape the launcher's own writer produced.
    line = (f"activate(Path(sys.argv[1]), {json.dumps(expected, sort_keys=True).replace(chr(34), chr(39))}, "
            f"'{new_bundle_sha}')")

    # A start.sh sitting next to this script wins, so launcher edits ride along with
    # the source edits instead of being copied in by hand afterwards.
    local_launcher = HERE / "start.sh"
    if local_launcher.is_file():
        start_sh = local_launcher.read_text()
        _, _, match = read_expected(start_sh)

    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(source, out)
    (out / "candidate-source.zip").write_bytes(bundle)
    (out / "start.sh").write_text(start_sh[:match.start()] + line + start_sh[match.end():])
    shutil.copymode(source / "start.sh", out / "start.sh")

    # Re-read what we wrote and verify it the way start.sh will.
    check_expected, check_bundle, _ = read_expected((out / "start.sh").read_text())
    written = (out / "candidate-source.zip").read_bytes()
    if sha(written) != check_bundle:
        raise SystemExit("rebuilt zip does not match the SHA just written into start.sh")
    with zipfile.ZipFile(io.BytesIO(written)) as archive:
        if sorted(archive.namelist()) != sorted(check_expected):
            raise SystemExit("rebuilt zip member list does not match start.sh")
        for name, checksums in check_expected.items():
            if sha(archive.read(name)) != checksums[1]:
                raise SystemExit(f"rebuilt zip member {name} does not match its recorded SHA")

    for name, digest in replaced:
        print(f"replaced {name}\n         {digest}")
    print(f"bundle   {bundle_sha}\n      -> {new_bundle_sha}")
    print(f"written  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
