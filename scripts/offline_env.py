"""Run an application check with the locally supplied Python 3.11 wheel lock."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def package_name(name):
    return re.sub(r"[-_.]+", "-", name.lower())


def locate_wheels(source):
    expected = dict(line.split("==", 1) for line in (source / "requirements.lock").read_text().splitlines() if line)
    found = {}
    for wheel in sorted((source / ".wheelhouse").glob("*.whl")):
        raw, version, *_ = wheel.name.split("-")
        key = package_name(raw)
        if key in found:
            raise SystemExit(f"Multiple wheel builds were supplied for {key}.")
        found[key] = (version, wheel)
    if {name: version for name, (version, _) in found.items()} != {
        package_name(name): version for name, version in expected.items()
    }:
        raise SystemExit("Populate .wheelhouse with the complete matching Python 3.11 lock.")
    return [wheel for _, wheel in found.values()]


def unpack(packages, output):
    for package in packages:
        with ZipFile(package) as zipped:
            for entry in zipped.namelist():
                path = Path(entry)
                if path.is_absolute() or ".." in path.parts:
                    raise SystemExit(f"The local wheel {package.name} has an invalid member.")
            zipped.extractall(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("script", help="Python validation script")
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    wheels = locate_wheels(source)
    with TemporaryDirectory(prefix="drawpath-wheel-lock-") as destination:
        unpack(wheels, destination)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([destination, str(source)]),
                   OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, "-B", args.script, *args.script_args], env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
