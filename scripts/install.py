#!/usr/bin/env python3
"""Install everything pnn_align needs, on macOS, Linux or Windows.

    uv run --no-project scripts/install.py                      # everything (or: python3 scripts/install.py)
    uv run --no-project scripts/install.py --check              # only report what this computer has; changes nothing
    uv run --no-project scripts/install.py --only cellpose      # one or more of: pipeline, detector-env, detector, cellpose
    uv run --no-project scripts/install.py --gpu                # Linux: CUDA builds of torch instead of the CPU builds
    uv run --no-project scripts/install.py --recreate           # delete and rebuild environments that have the wrong Python
    uv run --no-project scripts/install.py --uninstall          # delete what was installed here (asks first)

Requirements: git, and either uv (https://docs.astral.sh/uv/) or any Python >= 3.8 to start this script. If uv is not
installed, the script downloads a pinned, checksum-verified copy into .tools/ inside this folder (nothing system-wide).
uv then downloads the exact Python each environment needs into its own folder, so no conda, no particular system Python
and no python3-venv package are required. The script uses only the standard library.

Parts:
  pipeline      .venv/          Python 3.13   envs/pipeline-requirements.txt + this package (editable)
  detector-env  detector-env/   Python 3.8    envs/detector-requirements.txt (torch 1.11)
  detector      detector/       the detector code at the pinned commit + verified pretrained weights (~330 MB)
  cellpose      cellpose-env/   Python 3.12   envs/cellpose-requirements.txt

Afterwards it writes config/my.local.yaml (if there is none) with the environment paths filled in, and runs the tests.
The detector weights URL can be overridden with the WEIGHTS_URL environment variable (e.g. a file:// URL).
"""
import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import re
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENVS = ROOT / "envs"
PARTS = ["pipeline", "detector-env", "detector", "cellpose"]

PIPELINE_PYTHON, DETECTOR_PYTHON, CELLPOSE_PYTHON = "3.13", "3.8", "3.12"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

DETECTOR_REPO = "https://github.com/ciampluca/counting_perineuronal_nets.git"
DETECTOR_COMMIT = "9ea18287b612b8ba6da7cbe614a5f34be5a33292"
DETECTOR_RUN = "pnn_v2_fasterrcnn_640"
WEIGHTS_URL = f"https://github.com/ciampluca/counting_perineuronal_nets/releases/download/v0.5/{DETECTOR_RUN}.zip"
WEIGHTS_SHA256 = "144e6fc436fe932ab9a65921c7a19c0f6fb3f62850a7c2f3d06f9d355ec305e7"   # best.pth inside the zip

# Pins of envs/detector-requirements.txt that may need compiling and that the Faster R-CNN prediction path never imports
# (torchsort: rank-based scoring models; cffi: only reached through tensorboard's google-auth, used in training).
NOT_USED_BY_DETECTION = {"torchsort", "cffi"}

# uv, downloaded into .tools/ only when it is not already installed. Checksums are those of the GitHub release files.
UV = "uv"
UV_VERSION = "0.14.0"
UV_ASSETS = {   # (system, machine) -> (release file, sha256)
    ("Darwin", "arm64"): ("uv-aarch64-apple-darwin.tar.gz", "9f29a3f22aff771cb5695eb5e3f77e359177e6d09ea0278b0aa3928ec6b63fb1"),
    ("Darwin", "x86_64"): ("uv-x86_64-apple-darwin.tar.gz", "07fdb9ee2c47f75a690aa112499a47795d16f4d4c6003e1fb039d129a7f75f45"),
    ("Linux", "x86_64"): ("uv-x86_64-unknown-linux-musl.tar.gz", "faea6f7a44be208b108a0356a889cad02491e558920276c8622cf8c9d2caca08"),
    ("Linux", "aarch64"): ("uv-aarch64-unknown-linux-musl.tar.gz", "b2e6fd5c9810c7a510850c23d53b673c46c38cbdf88c20c20a4e2f2fcc6c699c"),
    ("Windows", "AMD64"): ("uv-x86_64-pc-windows-msvc.zip", "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f"),
    ("Windows", "ARM64"): ("uv-aarch64-pc-windows-msvc.zip", "8499027486706f43a068b484e8ff22cc2eafe84d9207da46de848832544ff404"),
}
UV_HOWTO = ("Install uv, then rerun:\n"
            "  macOS / Linux:  curl -LsSf https://astral.sh/uv/install.sh | sh\n"
            "  Windows:        powershell -ExecutionPolicy ByPass -c \"irm https://astral.sh/uv/install.ps1 | iex\"\n"
            "  (or: pip install uv, brew install uv, winget install astral-sh.uv, conda install -c conda-forge uv)")

MIN_FREE_GB = 15     # three environments ~3-6 GB, detector weights ~0.3 GB, Cellpose weights ~1.2 GB, plus room for outputs
MIN_RAM_GB = 16      # Cellpose-SAM on a whole section; less may work but is untested

COMPILER_HINT = {
    "Darwin": "install the Xcode command line tools:  xcode-select --install",
    "Linux": "install a C++ compiler, e.g.  sudo apt install build-essential",
    "Windows": "install the 'Desktop development with C++' workload of the Visual Studio Build Tools",
}


class InstallError(Exception):
    pass


def say(msg):
    print(f"\n==> {msg}", flush=True)


def run(cmd, **kw):
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def need(tool, how):
    if shutil.which(tool) is None:
        raise InstallError(f"'{tool}' was not found on PATH. {how}")


def download(url, dest):
    request = urllib.request.Request(url, headers={"User-Agent": "pnn_align-install"})
    with urllib.request.urlopen(request) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


def local_uv():
    return ROOT / ".tools" / ("uv.exe" if os.name == "nt" else "uv")


def find_uv():
    """Path of a usable uv (on PATH, or the copy in .tools/), or None."""
    return shutil.which("uv") or (str(local_uv()) if local_uv().is_file() else None)


def ensure_uv():
    """Use the installed uv; if there is none, download the pinned release into .tools/ (inside this folder only)."""
    global UV
    found = find_uv()
    if found:
        UV = found
        return
    key = (platform.system(), platform.machine())
    if key not in UV_ASSETS:
        raise InstallError(f"uv was not found and there is no prebuilt uv for {key[0]} {key[1]} to download. " + UV_HOWTO)
    name, digest = UV_ASSETS[key]
    url = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/{name}"
    say(f"uv is not installed: downloading uv {UV_VERSION} into {local_uv().parent} (used only by this installer)")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / name
            download(url, archive)
            got = sha256(archive)
            if got != digest:
                raise InstallError(f"checksum mismatch for {url}: got {got}. " + UV_HOWTO)
            if name.endswith(".zip"):
                with zipfile.ZipFile(archive) as z:
                    member = next(n for n in z.namelist() if Path(n).name == "uv.exe")
                    data = z.read(member)
            else:
                with tarfile.open(archive) as t:
                    member = next(m for m in t.getmembers() if Path(m.name).name == "uv" and m.isfile())
                    data = t.extractfile(member).read()
            local_uv().parent.mkdir(exist_ok=True)
            local_uv().write_bytes(data)
            local_uv().chmod(0o755)
    except OSError as e:
        raise InstallError(f"could not download uv ({e}). " + UV_HOWTO)
    UV = str(local_uv())


def ram_gb():
    try:
        if platform.system() == "Darwin":
            return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
        if platform.system() == "Windows":
            import ctypes
            kb = ctypes.c_ulonglong(0)
            ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb))
            return kb.value / 2**20
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except Exception:
        return None


def probe_compiler():
    """Can this machine build C and C++ programs? Compiles and links a tiny program with each.
    Returns (status, detail): 'ok', 'missing', 'broken' (a compiler exists but cannot build), or 'unknown' (Windows:
    the Visual Studio compiler is not on PATH even when installed, so it cannot be tested this simply)."""
    if os.name == "nt":
        return "unknown", "not checked on Windows"
    if platform.system() == "Darwin" and subprocess.run(["xcode-select", "-p"], capture_output=True).returncode != 0:
        return "missing", "the Xcode command line tools are not installed"     # do not run the cc stub: it opens a dialog
    tests = (("C", "CC", ("cc", "gcc", "clang"), "t.c", "int main(void) { return 0; }\n"),
             ("C++", "CXX", ("c++", "g++", "clang++"), "t.cpp", "#include <vector>\nint main() { std::vector<int> v(1); return v[0]; }\n"))
    with tempfile.TemporaryDirectory() as tmp:
        for lang, var, names, src, code in tests:
            exe = next((c for c in ([os.environ[var].split()[0]] if os.environ.get(var) else []) + list(names) if shutil.which(c)), None)
            if exe is None:
                return "missing", f"no {lang} compiler found"
            (Path(tmp) / src).write_text(code)
            try:
                r = subprocess.run([exe, src, "-o", "t.out"], cwd=tmp, capture_output=True, text=True, timeout=120)
            except (OSError, subprocess.TimeoutExpired) as e:
                return "broken", f"{exe}: {e}"
            if r.returncode != 0 or not (Path(tmp) / "t.out").exists():
                errors = [l.strip() for l in r.stderr.splitlines() if "error" in l.lower()] or r.stderr.strip().splitlines()
                return "broken", f"{exe} cannot build a {lang} program: {errors[0] if errors else 'no output'}"
    return "ok", ""


COMPILER = ("unknown", "")      # set by preflight()


def preflight(report):
    """Look at this computer. Returns the list of blocking problems. With report=True also lists what is already installed."""
    problems = []

    def line(tag, msg):
        print(f"  [{tag}]  {msg}")
        if tag == "MISSING":
            problems.append(msg)

    print("Computer")
    line(" ok ", f"{platform.system()} {platform.machine()}")
    if platform.system() == "Windows":
        line("warn", "the installer has not been tested on Windows yet")
    free = shutil.disk_usage(ROOT).free / 2**30
    line(" ok " if free >= MIN_FREE_GB else "warn", f"free disk space: {free:.0f} GB ({MIN_FREE_GB} GB recommended for a first install)")
    ram = ram_gb()
    if ram is not None:
        line(" ok " if ram >= MIN_RAM_GB else "warn", f"memory: {ram:.0f} GB ({MIN_RAM_GB} GB recommended for the Cellpose step)")
    print("Tools")
    line(" ok " if shutil.which("git") else "MISSING", "git" if shutil.which("git") else "git (https://git-scm.com/downloads)")
    uv = find_uv()
    if uv:
        line(" ok ", f"uv: {uv}")
    elif (platform.system(), platform.machine()) in UV_ASSETS:
        line(" ok ", f"uv: not installed; the installer will download uv {UV_VERSION} into .tools/ in this folder")
    else:
        line("MISSING", "uv (https://docs.astral.sh/uv/getting-started/installation/)")
    global COMPILER
    COMPILER = probe_compiler()
    unused = ", ".join(sorted(NOT_USED_BY_DETECTION))
    if COMPILER[0] == "ok":
        line(" ok ", "C/C++ compiler: builds and links a test program")
    elif COMPILER[0] == "unknown":
        line("warn", f"C/C++ compiler: {COMPILER[1]} (needed only for {unused} in the detector environment; see --no-compile)")
    else:
        line("warn", f"C/C++ compiler: {'not found' if COMPILER[0] == 'missing' else 'found but not working'} ({COMPILER[1]}). "
                     f"The detector environment will be installed without torchsort (and without cffi where no prebuilt one "
                     f"exists), which PNN detection does not use. "
                     f"To fix: {COMPILER_HINT.get(platform.system(), 'install a C/C++ compiler')}")
    line(" ok ", "Python 3.13, 3.8 and 3.12: uv uses a copy already on this machine or downloads a private one (nothing system-wide)")
    if report:
        print("Already installed here")
        for what, path in (("pipeline environment (.venv)", env_python(ROOT / ".venv")),
                           ("detector environment (detector-env)", env_python(ROOT / "detector-env")),
                           ("detector code + weights (detector/)", ROOT / "detector" / "pretrained" / DETECTOR_RUN / "best.pth"),
                           ("Cellpose environment (cellpose-env)", env_python(ROOT / "cellpose-env")),
                           ("config/my.local.yaml", ROOT / "config" / "my.local.yaml")):
            line(" ok " if path.exists() else "warn", what if path.exists() else f"{what}: not yet")
        cached = list((Path.home() / ".cellpose" / "models").glob("cpsam*"))
        line(" ok " if cached else "warn", "Cellpose weights cached in ~/.cellpose/models" if cached
             else "Cellpose weights: downloaded by Cellpose on the first run (~1.2 GB)")
    return problems


def write_config():
    """config/my.local.yaml = config/example.yaml with the two environment paths filled in. Never overwrites."""
    target = ROOT / "config" / "my.local.yaml"
    det, cp = env_python(ROOT / "detector-env"), env_python(ROOT / "cellpose-env")
    if target.exists():
        print(f"  {target.relative_to(ROOT)} exists; not overwriting.")
        return
    if not (det.exists() and cp.exists()):
        print("  not writing config/my.local.yaml yet: the detector and Cellpose environments are not both installed.")
        return
    text = (ROOT / "config" / "example.yaml").read_text()
    text, n1 = re.subn(r"(?m)^(detector:\n(?:[ \t]+.*\n)*?[ \t]+python: )\S+", lambda m: m.group(1) + det.as_posix(), text, count=1)
    text, n2 = re.subn(r"(?m)^(dapi:\n(?:[ \t]+.*\n)*?[ \t]+python: )\S+", lambda m: m.group(1) + cp.as_posix(), text, count=1)
    if n1 != 1 or n2 != 1:
        raise InstallError("could not find detector.python / dapi.python in config/example.yaml to fill in")
    target.write_text(text)
    print(f"  wrote {target.relative_to(ROOT)} (git-ignored). Still to set by you: paths.subject.")


def env_python(env):
    return env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def pins(requirements, *names):
    """The 'name==version' lines of a requirements file for the given package names (so versions live in one place)."""
    found = {}
    for line in requirements.read_text().splitlines():
        name = line.split("==")[0].strip().lower().replace("_", "-")
        if name in names:
            found[name] = line.strip()
    missing = [n for n in names if n not in found]
    if missing:
        raise InstallError(f"{requirements.name} has no pin for: {', '.join(missing)}")
    return [found[n] for n in names]


def make_env(env, version, recreate):
    """Create the environment with exactly this Python (downloaded by uv if needed). An existing one is reused if it matches."""
    py = env_python(env)
    if py.exists():
        have = subprocess.run([str(py), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
                              capture_output=True, text=True).stdout.strip()
        if have == version:
            print(f"  reusing {env} (Python {have})")
            return py
        if not recreate:
            raise InstallError(f"{env} exists but uses Python {have or '?'}; this part needs Python {version}. "
                               f"Delete that folder or rerun with --recreate to rebuild it.")
        shutil.rmtree(env)
    elif env.exists() and any(env.iterdir()):
        if not recreate:
            raise InstallError(f"{env} exists but is not a working environment. Delete it or rerun with --recreate.")
        shutil.rmtree(env)
    if subprocess.run([UV, "python", "find", version], capture_output=True).returncode != 0:
        print(f"  Python {version} is not on this machine: uv downloads a private copy into its own folder "
              f"(nothing system-wide changes)", flush=True)
    run([UV, "venv", "--python", version, env])
    return py


def pip_install(py, *args):
    run([UV, "pip", "install", "--python", py, *args])


def install_torch(py, requirements, gpu):
    """torch + torchvision at the pinned versions. PyPI's Linux x86_64 wheels bundle CUDA (several GB); unless --gpu is
    given we take the CPU builds from the PyTorch index instead. They go in first and alone (--no-deps) so that the
    PyTorch index is never consulted for any other package."""
    torch = pins(requirements, "torch", "torchvision")
    if platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64") and not gpu:
        pip_install(py, "--no-deps", "--index-url", TORCH_CPU_INDEX, *torch)
    else:
        pip_install(py, *torch)


def part_pipeline(a):
    say(f"pipeline environment (.venv, Python {PIPELINE_PYTHON})")
    py = make_env(ROOT / ".venv", PIPELINE_PYTHON, a.recreate)
    pip_install(py, "-r", ENVS / "pipeline-requirements.txt")
    pip_install(py, "--no-deps", "-e", ROOT)
    run([py, "-c", "import pnn_align, zarr, tifffile; print('pnn_align', pnn_align.__version__, '| zarr', zarr.__version__)"])


def part_detector_env(a):
    say(f"detector environment (detector-env, Python {DETECTOR_PYTHON}, torch 1.11)")
    req = ENVS / "detector-requirements.txt"
    py = make_env(ROOT / "detector-env", DETECTOR_PYTHON, a.recreate)
    install_torch(py, req, a.gpu)
    probe = subprocess.run([str(py), "-c", "import torch"], capture_output=True, text=True)
    if probe.returncode != 0 and "executable stack" in probe.stderr:
        # torch 1.11's libraries are marked as needing an executable stack, which glibc >= 2.41 (Debian 13, Ubuntu 25.04,
        # Fedora 42, ...) refuses to load. They do not actually need one, so clear the marker.
        print("  this system refuses libraries marked 'executable stack'; clearing that marker on the torch libraries")
        for lib in sorted((ROOT / "detector-env").rglob("*.so*")):
            if lib.is_file() and not lib.is_symlink() and clear_execstack(lib):
                print(f"    patched {lib.relative_to(ROOT)}")
    pip_install(py, *pins(req, "setuptools", "wheel"))
    skipped = []
    if COMPILER[0] in ("ok", "unknown") and not a.no_compile:
        # The complete environment. torchsort has no wheels and its setup.py imports torch, so it is built inside this
        # environment (after torch) and not in an isolated build environment. The compiler was tested beforehand, so a
        # failure here is a real error and is not papered over.
        try:
            pip_install(py, "-r", req, "--no-build-isolation-package", "torchsort")
        except subprocess.CalledProcessError:
            hint = ("" if COMPILER[0] == "ok" else " The compiler could not be tested on this system; if the output shows a "
                    "compiler problem, " + COMPILER_HINT.get(platform.system(), "install a C/C++ compiler")
                    + ", or rerun with --no-compile to leave out the packages that need one.")
            raise InstallError("installing the detector requirements failed (see the output above)." + hint)
    else:
        # No working compiler (tested in the computer check), or --no-compile. Leave out the pins that may need compiling
        # and that the Faster R-CNN prediction path never imports. The file is a complete freeze, so --no-deps is safe.
        why = "--no-compile was given" if a.no_compile else f"no working C/C++ compiler ({COMPILER[1]})"
        print(f"  {why}: installing without the packages that need compiling, which PNN detection does not use", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            reduced = Path(tmp) / "detector-requirements-reduced.txt"
            reduced.write_text("\n".join(l for l in req.read_text().splitlines()
                                         if l.split("==")[0].strip().lower().replace("_", "-") not in NOT_USED_BY_DETECTION) + "\n")
            pip_install(py, "--no-deps", "-r", reduced)
        skipped = ["torchsort"]           # source-only: always needs the compiler
        try:                              # cffi has prebuilt wheels on most platforms: take one if there is one
            pip_install(py, "--no-deps", "--only-binary", ":all:", *pins(req, "cffi"))
        except subprocess.CalledProcessError:
            print("  (no prebuilt cffi for this platform and Python; leaving it out)")
            skipped.append("cffi")
    # what predict.py needs for the Faster R-CNN run
    run([py, "-c", "import torch, torchvision, hydra, omegaconf, skimage, pandas, prefetch_generator; "
                   "print('torch', torch.__version__, '| torchvision', torchvision.__version__)"])
    return skipped


def clear_execstack(path):
    """Clear the 'executable' flag of the PT_GNU_STACK program header of a 64-bit little-endian ELF file. True if changed."""
    import struct
    with open(path, "r+b") as f:
        head = f.read(64)
        if len(head) < 64 or head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
            return False
        phoff, = struct.unpack_from("<Q", head, 32)
        phentsize, phnum = struct.unpack_from("<HH", head, 54)
        for i in range(phnum):
            f.seek(phoff + i * phentsize)
            p_type, p_flags = struct.unpack("<II", f.read(8))
            if p_type == 0x6474E551 and p_flags & 1:          # PT_GNU_STACK with PF_X
                f.seek(phoff + i * phentsize + 4)
                f.write(struct.pack("<I", p_flags & ~1))
                return True
    return False


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def part_detector(a):
    say(f"detector code (detector/, commit {DETECTOR_COMMIT[:8]}) and pretrained weights")
    need("git", "Install git (https://git-scm.com/downloads) and rerun.")
    target = ROOT / "detector"
    if not (target / ".git").is_dir():
        if target.exists() and any(target.iterdir()):
            raise InstallError(f"{target} exists but is not a git clone (an interrupted earlier run?). "
                               f"Delete that folder and rerun with --only detector.")
        run(["git", "clone", DETECTOR_REPO, target])
    run(["git", "-C", target, "checkout", "--quiet", DETECTOR_COMMIT])

    best = target / "pretrained" / DETECTOR_RUN / "best.pth"
    if not best.is_file():
        url = os.environ.get("WEIGHTS_URL", WEIGHTS_URL)
        print(f"  downloading {url} (~330 MB)", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "weights.zip"
            download(url, archive)
            with zipfile.ZipFile(archive) as z:
                z.extractall(target / "pretrained")
    got = sha256(best)
    if got != WEIGHTS_SHA256:
        raise InstallError(f"weights checksum mismatch for {best}: got {got}, expected {WEIGHTS_SHA256}. "
                           f"Delete {best.parent} and rerun.")
    print("  weights verified")


def part_cellpose(a):
    say(f"Cellpose environment (cellpose-env, Python {CELLPOSE_PYTHON})")
    req = ENVS / "cellpose-requirements.txt"
    py = make_env(ROOT / "cellpose-env", CELLPOSE_PYTHON, a.recreate)
    install_torch(py, req, a.gpu)
    pip_install(py, "-r", req)
    run([py, "-c", "import importlib.metadata as m, torch; print('cellpose', m.version('cellpose'), '| torch', torch.__version__)"])


RUN = {"pipeline": part_pipeline, "detector-env": part_detector_env, "detector": part_detector, "cellpose": part_cellpose}


PART_DIRS = {"pipeline": ".venv", "detector-env": "detector-env", "detector": "detector", "cellpose": "cellpose-env"}


def uninstall(parts, yes):
    """Delete what this installer created inside this folder (for the chosen parts). Asks first unless --yes."""
    names = [PART_DIRS[n] for n in PARTS if n in parts] + ([".tools"] if set(parts) == set(PARTS) else [])
    targets = [ROOT / n for n in names if (ROOT / n).exists()]
    if not targets:
        print("Nothing to remove: none of the installed folders exist.")
    else:
        print("This deletes these folders:")
        for t in targets:
            print(f"  {t}")
        if not yes:
            try:
                answer = input(f"Delete {len(targets)} folder(s)? [y/N] ").strip().lower()
            except EOFError:
                answer = ""
            if answer not in ("y", "yes"):
                print("Nothing was deleted.")
                return 1
        failed = False
        for t in targets:
            try:
                shutil.rmtree(t)
                print(f"  removed {t.relative_to(ROOT)}")
            except OSError as e:
                failed = True
                print(f"  could not remove {t.relative_to(ROOT)}: {e}", file=sys.stderr)
        if failed:
            return 1
    uv = find_uv()
    print(f"""
Left in place on purpose (delete by hand if you want):
  config/*.local.yaml, data/, output/      your settings, inputs and results
  ~/.cellpose/models                       Cellpose weights (~1.2 GB), shared with any other Cellpose install
  uv's downloaded Pythons and cache        shared with other uv projects{f"; remove with:  uv python uninstall {DETECTOR_PYTHON} {CELLPOSE_PYTHON} {PIPELINE_PYTHON}  and  uv cache clean" if uv else ""}
  uv itself, if you installed it           see https://docs.astral.sh/uv/getting-started/installation/#uninstallation""")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="only report what this computer has and what is installed; change nothing")
    p.add_argument("--uninstall", action="store_true",
                   help="delete the environments, detector/ and .tools/ created here (with --only: just those parts); asks first")
    p.add_argument("--yes", action="store_true", help="with --uninstall: do not ask for confirmation")
    p.add_argument("--only", default=",".join(PARTS), help="comma-separated parts to install (default: all)")
    p.add_argument("--gpu", action="store_true", help="Linux x86_64: install the CUDA builds of torch (default: CPU builds)")
    p.add_argument("--no-compile", action="store_true",
                   help="detector environment: leave out the packages that need a C/C++ compiler (PNN detection does not use them)")
    p.add_argument("--recreate", action="store_true", help="delete and rebuild an environment that has the wrong Python")
    p.add_argument("--no-test", action="store_true", help="do not run the test suite at the end")
    a = p.parse_args()
    parts = [s.strip() for s in a.only.split(",") if s.strip()]
    unknown = [s for s in parts if s not in PARTS]
    if unknown:
        p.error(f"unknown part(s): {', '.join(unknown)} (choose from {', '.join(PARTS)})")

    if a.uninstall:
        return uninstall(parts, a.yes)

    say("Checking this computer")
    problems = preflight(report=a.check)
    if a.check:
        print("\nEverything required is present." if not problems else "\nSomething required is missing (see [MISSING] above).")
        return 1 if problems else 0
    if problems:
        print("\nERROR: fix the [MISSING] items above, then run this again.", file=sys.stderr)
        return 1

    done, notes = [], []
    try:
        if any(s != "detector" for s in parts):
            ensure_uv()
        for name in PARTS:
            if name in parts:
                skipped = RUN[name](a)
                done.append(name)
                if skipped:
                    notes.append(f"NOTE: {name} was installed without {', '.join(skipped)} (no working C/C++ compiler, or --no-compile). "
                                 f"PNN detection does not use them. To get the complete environment, "
                                 f"{COMPILER_HINT.get(platform.system(), 'install a C/C++ compiler')}, "
                                 f"then rerun with --only {name}.")
        say("Config")
        write_config()
        pipeline_py = env_python(ROOT / ".venv")
        if not a.no_test and pipeline_py.exists():
            say("Self-test (synthetic data)")
            try:
                run([pipeline_py, "-m", "pytest", "-q"], cwd=ROOT)
            except subprocess.CalledProcessError:
                raise InstallError("the environments were installed, but the test suite failed (output above).")
    except (InstallError, subprocess.CalledProcessError) as e:
        msg = e if isinstance(e, InstallError) else f"command failed with exit code {e.returncode} (see the output above)"
        print(f"\nERROR: {msg}", file=sys.stderr)
        if done:
            print(f"Finished before the error: {', '.join(done)}. It is safe to rerun; "
                  f"use --only to redo just the failed part.", file=sys.stderr)
        return 1

    for note in notes:
        print("\n" + note)
    pnn = (ROOT / ".venv" / ("Scripts/pnn_align.exe" if os.name == "nt" else "bin/pnn_align")).relative_to(ROOT)
    print(f"""
Done ({', '.join(done)}).

Next: put your data in data/<subject>/ (see data/README.md), set paths.subject in config/my.local.yaml, then run
  {pnn} --config config/my.local.yaml
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
