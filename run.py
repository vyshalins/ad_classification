"""Set up and start the classifier: python run.py

The first run creates a private environment in .venv and installs the packages.
Written for old Python versions too, so that it can explain what is needed.
"""

import os
import shutil
import socket
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(HERE, ".venv")
WINDOWS = os.name == "nt"
PYTHON = os.path.join(VENV, "Scripts", "python.exe") if WINDOWS else os.path.join(VENV, "bin", "python")
REQUIREMENTS = os.path.join(HERE, "requirements.txt")
DONE = os.path.join(VENV, "installed.txt")
CHECK = "import sys; sys.exit(not ((3, 11) <= sys.version_info[:2] <= (3, 14) and sys.maxsize > 2**32))"


def suitable(command):
    try:
        return subprocess.call(command + ["-c", CHECK], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL) == 0
    except OSError:
        return False


def find_python():
    if suitable([sys.executable]):
        return [sys.executable]
    for minor in (13, 12, 14, 11):
        if WINDOWS:
            command = ["py", "-3.%d" % minor]
        else:
            command = [shutil.which("python3.%d" % minor) or "python3.%d" % minor]
        if suitable(command):
            return command
    sys.exit("This needs 64-bit Python 3.11, 3.12, 3.13 or 3.14. You have %s.\n"
             "Install Python 3.13 from https://www.python.org/downloads/ and run this again."
             % sys.version.split()[0])


def install():
    with open(REQUIREMENTS) as handle:
        wanted = handle.read()
    if os.path.exists(DONE) and suitable([PYTHON]):
        with open(DONE) as handle:
            if handle.read() == wanted:
                return
    print("First run: installing packages. This needs an internet connection.", flush=True)
    python = find_python()
    if subprocess.call(python + ["-m", "venv", "--clear", VENV]) != 0:
        sys.exit("Could not create the environment. On Ubuntu or Debian, run: "
                 "sudo apt install python3-venv")
    if subprocess.call([PYTHON, "-m", "pip", "install", "--disable-pip-version-check", "--quiet",
                        "--only-binary", ":all:", "-r", REQUIREMENTS]) != 0:
        sys.exit("The packages could not be installed. Check the internet connection and run this again.")
    with open(DONE, "w") as handle:
        handle.write(wanted)


def free_port():
    for port in range(8000, 8020):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return port
    sys.exit("Ports 8000 to 8019 are all in use. Close another program and try again.")


if __name__ == "__main__":
    install()
    try:
        sys.exit(subprocess.call(
            [PYTHON, "app.py", "--open", "--port", str(free_port())], cwd=HERE))
    except KeyboardInterrupt:
        print("Stopped.")
