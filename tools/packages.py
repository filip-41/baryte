#!/usr/bin/env python3
"""Distribution manifests generated from release archives (`release.yml`).

Expected archive naming:
  stury-<VERSION>-<macos|linux|windows>-<x86_64|aarch64>[-musl].<tar.gz|zip>
each accompanied by a `<archive>.sha256` sidecar.

Subcommands:
  python3 tools/packages.py formula DIST        Print the Homebrew formula (Formula/stury.rb).
  python3 tools/packages.py pkgbuild DIST OUT   Write Arch Linux AUR PKGBUILD and .SRCINFO into OUT.
  python3 tools/packages.py scoop DIST          Print the Windows Scoop manifest (stury.json).
  python3 tools/packages.py winget DIST OUT     Write Windows winget 1.6.0 manifests into OUT.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys

REPOSITORY = "filip-41/stury"
PUBLISHER = "filip-41"
MAINTAINER = "Filip Szewczyk <filip-41@users.noreply.github.com>"
WINGET_ID = "filip-41.stury"
WINGET_SCHEMA_VERSION = "1.6.0"
# Homebrew refuses descriptions opening with an article or exceeding 80 characters.
DESC = "Query, schema, and lossless edit tool for 20 formats (sq, jq, SQL, JSONPath)"
ARCHIVE_RE = re.compile(
    r"stury-(\d+\.\d+\.\d+(?:-[A-Za-z0-9.]+)?)-(macos|linux|windows)-(x86_64|aarch64)(?:-(musl))?\.(tar\.gz|zip)"
)


class Archive:
    """Verified release archive and its parsed platform metadata."""

    def __init__(self, path: str) -> None:
        m = ARCHIVE_RE.fullmatch(os.path.basename(path))
        if not m:
            raise ValueError(f"{path} is not a recognized release archive")
        self.path = path
        self.version = m.group(1)
        self.os = m.group(2)
        self.arch = m.group(3)
        self.libc = m.group(4) or ""
        if self.libc and self.os != "linux":
            raise ValueError(f"{path} uses -{self.libc} on non-linux OS {self.os}")

        sha_path = path + ".sha256"
        if not os.path.isfile(sha_path):
            raise ValueError(f"missing checksum sidecar {sha_path}")
        with open(sha_path, encoding="utf-8") as f:
            tokens = f.read().split()
        if not tokens:
            raise ValueError(f"{sha_path} is empty")
        digest = tokens[0].lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{sha_path} has invalid sha256 {digest!r}")

        h = hashlib.sha256()
        with open(path, "rb") as af:
            while chunk := af.read(65536):
                h.update(chunk)
        actual = h.hexdigest()
        if actual != digest:
            raise ValueError(
                f"SHA-256 mismatch for {path}: sidecar={digest}, actual={actual}"
            )
        self.sha256 = digest

    @property
    def is_musl(self) -> bool:
        return self.libc == "musl"

    @property
    def target(self) -> str:
        suffix = f"-{self.libc}" if self.libc else ""
        return f"{self.os}-{self.arch}{suffix}"

    @property
    def stem(self) -> str:
        return f"stury-{self.version}-{self.target}"

    def url(self) -> str:
        return (
            f"https://github.com/{REPOSITORY}/releases/download/"
            f"v{self.version}/{os.path.basename(self.path)}"
        )


def load_archives(dist_dir: str) -> list[Archive]:
    found: list[Archive] = []
    for name in sorted(os.listdir(dist_dir)):
        if ARCHIVE_RE.fullmatch(name):
            found.append(Archive(os.path.join(dist_dir, name)))
    if not found:
        raise SystemExit(f"no release archives found in {dist_dir}")
    versions = {a.version for a in found}
    if len(versions) != 1:
        raise SystemExit(f"mixed versions in {dist_dir}: {sorted(versions)}")
    return found


def render_formula(found: list[Archive]) -> str:
    by = {(a.os, a.arch): a for a in found if not a.is_musl}
    missing = [
        f"{o}-{c}"
        for o in ("macos", "linux")
        for c in ("aarch64", "x86_64")
        if (o, c) not in by
    ]
    if missing:
        raise SystemExit(f"formula needs archives for: {', '.join(missing)}")

    def source(o: str, c: str, indent: int) -> str:
        a = by[(o, c)]
        pad = " " * indent
        return f'{pad}url "{a.url()}"\n{pad}sha256 "{a.sha256}"\n'

    version = found[0].version
    return (
        "class Stury < Formula\n"
        f'  desc "{DESC}"\n'
        f'  homepage "https://github.com/{REPOSITORY}"\n'
        f'  version "{version}"\n'
        '  license "MIT"\n'
        "\n"
        "  on_macos do\n"
        "    on_arm do\n" + source("macos", "aarch64", 6) + "    end\n"
        "    on_intel do\n" + source("macos", "x86_64", 6) + "    end\n"
        "  end\n"
        "\n"
        "  on_linux do\n"
        "    on_arm do\n" + source("linux", "aarch64", 6) + "    end\n"
        "    on_intel do\n" + source("linux", "x86_64", 6) + "    end\n"
        "  end\n"
        "\n"
        "  def install\n"
        '    bin.install "stury"\n'
        '    man1.install "docs/stury.1"\n'
        '    include.install "capi/stury.h" if File.exist?("capi/stury.h")\n'
        '    lib.install Dir["capi/libstury.*"] if Dir.exist?("capi")\n'
        '    prefix.install "LICENSE", "THIRD_PARTY_NOTICES.md"\n'
        "  end\n"
        "\n"
        "  test do\n"
        '    assert_match "stury #{version}", shell_output("#{bin}/stury --version").strip\n'
        '    assert_equal "2", pipe_output("#{bin}/stury \'input.a\'", \'{"a":2}\').strip\n'
        '    assert_equal "2", pipe_output("#{bin}/stury --jq \'.a\'", \'{"a":2}\').strip\n'
        '    assert_equal "2", pipe_output("#{bin}/stury --jsonpath \'$.a\'", \'{"a":2}\').strip\n'
        "  end\n"
        "end\n"
    )


def render_pkgbuild(found: list[Archive]) -> tuple[str, str]:
    linux = {a.arch: a for a in found if a.os == "linux" and not a.is_musl}
    missing = [f"linux-{c}" for c in ("x86_64", "aarch64") if c not in linux]
    if missing:
        raise SystemExit(f"PKGBUILD needs archives for: {', '.join(missing)}")
    x86 = linux["x86_64"]
    arm = linux["aarch64"]
    version = x86.version

    pkgbuild = (
        f"# Maintainer: {MAINTAINER}\n"
        "pkgname=stury-bin\n"
        f"pkgver={version}\n"
        "pkgrel=1\n"
        f'pkgdesc="{DESC}"\n'
        "arch=('x86_64' 'aarch64')\n"
        f'url="https://github.com/{REPOSITORY}"\n'
        "license=('MIT')\n"
        "provides=('stury')\n"
        "conflicts=('stury')\n"
        f'source_x86_64=("stury-${{pkgver}}-linux-x86_64.tar.gz::https://github.com/{REPOSITORY}/releases/download/v${{pkgver}}/stury-${{pkgver}}-linux-x86_64.tar.gz")\n'
        f'source_aarch64=("stury-${{pkgver}}-linux-aarch64.tar.gz::https://github.com/{REPOSITORY}/releases/download/v${{pkgver}}/stury-${{pkgver}}-linux-aarch64.tar.gz")\n'
        f"sha256sums_x86_64=('{x86.sha256}')\n"
        f"sha256sums_aarch64=('{arm.sha256}')\n"
        "\n"
        "package() {\n"
        '  local _dir="${srcdir}/stury-${pkgver}-linux-${CARCH}"\n'
        '  install -Dm755 "${_dir}/stury" "${pkgdir}/usr/bin/stury"\n'
        '  install -Dm644 "${_dir}/docs/stury.1" "${pkgdir}/usr/share/man/man1/stury.1"\n'
        '  install -Dm644 "${_dir}/LICENSE" "${pkgdir}/usr/share/licenses/${pkgname}/LICENSE"\n'
        '  install -Dm644 "${_dir}/THIRD_PARTY_NOTICES.md" "${pkgdir}/usr/share/licenses/${pkgname}/THIRD_PARTY_NOTICES.md"\n'
        "}\n"
    )
    srcinfo = (
        "pkgbase = stury-bin\n"
        f"\tpkgdesc = {DESC}\n"
        f"\tpkgver = {version}\n"
        "\tpkgrel = 1\n"
        f"\turl = https://github.com/{REPOSITORY}\n"
        "\tarch = x86_64\n"
        "\tarch = aarch64\n"
        "\tlicense = MIT\n"
        "\tprovides = stury\n"
        "\tconflicts = stury\n"
        f"\tsource_x86_64 = stury-{version}-linux-x86_64.tar.gz::{x86.url()}\n"
        f"\tsha256sums_x86_64 = {x86.sha256}\n"
        f"\tsource_aarch64 = stury-{version}-linux-aarch64.tar.gz::{arm.url()}\n"
        f"\tsha256sums_aarch64 = {arm.sha256}\n"
        "\n"
        "pkgname = stury-bin\n"
    )
    return pkgbuild, srcinfo


def render_scoop(found: list[Archive]) -> str:
    win = next((a for a in found if a.os == "windows" and a.arch == "x86_64"), None)
    if win is None:
        raise SystemExit("Scoop manifest needs archive for windows-x86_64")
    payload = {
        "version": win.version,
        "description": DESC,
        "homepage": f"https://github.com/{REPOSITORY}",
        "license": "MIT",
        "architecture": {
            "64bit": {
                "url": win.url(),
                "hash": win.sha256,
                "extract_dir": win.stem,
            }
        },
        "bin": "stury.exe",
        "checkver": "github",
        "autoupdate": {
            "architecture": {
                "64bit": {
                    "url": f"https://github.com/{REPOSITORY}/releases/download/v$version/stury-$version-windows-x86_64.zip",
                    "extract_dir": "stury-$version-windows-x86_64",
                    "hash": {"url": "$url.sha256"},
                }
            }
        },
    }
    return json.dumps(payload, indent=2) + "\n"


def render_winget(found: list[Archive]) -> dict[str, str]:
    win = next((a for a in found if a.os == "windows" and a.arch == "x86_64"), None)
    if win is None:
        raise SystemExit("winget manifests need archive for windows-x86_64")
    v = win.version
    sv = WINGET_SCHEMA_VERSION
    return {
        f"{WINGET_ID}.yaml": (
            f"# yaml-language-server: $schema=https://aka.ms/winget-manifest.version.{sv}.schema.json\n"
            f"PackageIdentifier: {WINGET_ID}\n"
            f"PackageVersion: {v}\n"
            "DefaultLocale: en-US\n"
            "ManifestType: version\n"
            f"ManifestVersion: {sv}\n"
        ),
        f"{WINGET_ID}.installer.yaml": (
            f"# yaml-language-server: $schema=https://aka.ms/winget-manifest.installer.{sv}.schema.json\n"
            f"PackageIdentifier: {WINGET_ID}\n"
            f"PackageVersion: {v}\n"
            "InstallerType: zip\n"
            "NestedInstallerType: portable\n"
            "NestedInstallerFiles:\n"
            f"  - RelativeFilePath: {win.stem}\\stury.exe\n"
            "    PortableCommandAlias: stury\n"
            "Installers:\n"
            "  - Architecture: x64\n"
            f"    InstallerUrl: {win.url()}\n"
            f"    InstallerSha256: {win.sha256.upper()}\n"
            "ManifestType: installer\n"
            f"ManifestVersion: {sv}\n"
        ),
        f"{WINGET_ID}.locale.en-US.yaml": (
            f"# yaml-language-server: $schema=https://aka.ms/winget-manifest.defaultLocale.{sv}.schema.json\n"
            f"PackageIdentifier: {WINGET_ID}\n"
            f"PackageVersion: {v}\n"
            "PackageLocale: en-US\n"
            f"Publisher: {PUBLISHER}\n"
            f"PublisherUrl: https://github.com/{PUBLISHER}\n"
            f"PublisherSupportUrl: https://github.com/{REPOSITORY}/issues\n"
            "PackageName: stury\n"
            f"PackageUrl: https://github.com/{REPOSITORY}\n"
            "License: MIT\n"
            f"LicenseUrl: https://github.com/{REPOSITORY}/blob/v{v}/LICENSE\n"
            f"ShortDescription: {DESC}\n"
            "Moniker: stury\n"
            "Tags:\n"
            "  - cli\n"
            "  - csv\n"
            "  - jq\n"
            "  - json\n"
            "  - jsonpath\n"
            "  - parquet\n"
            "  - sql\n"
            "  - toml\n"
            "  - xml\n"
            "  - yaml\n"
            f"ReleaseNotesUrl: https://github.com/{REPOSITORY}/releases/tag/v{v}\n"
            "ManifestType: defaultLocale\n"
            f"ManifestVersion: {sv}\n"
        ),
    }


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "formula":
        sys.stdout.write(render_formula(load_archives(argv[1])))
        return 0
    if len(argv) == 3 and argv[0] == "pkgbuild":
        pkgbuild, srcinfo = render_pkgbuild(load_archives(argv[1]))
        os.makedirs(argv[2], exist_ok=True)
        for name, body in (("PKGBUILD", pkgbuild), (".SRCINFO", srcinfo)):
            path = os.path.join(argv[2], name)
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(body)
            print(path)
        return 0
    if len(argv) == 2 and argv[0] == "scoop":
        sys.stdout.write(render_scoop(load_archives(argv[1])))
        return 0
    if len(argv) == 3 and argv[0] == "winget":
        manifests = render_winget(load_archives(argv[1]))
        os.makedirs(argv[2], exist_ok=True)
        for name, body in manifests.items():
            path = os.path.join(argv[2], name)
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(body)
            print(path)
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
