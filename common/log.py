"""Small helpers shared by the processing scripts (logging, shell commands)."""

import datetime as dt
import subprocess


def log(message):
    """Timestamped progress message (same format as the original `PrintLog`)."""
    print(f"# {dt.datetime.now():%m/%d %H:%M:%S}: {message}    ####", flush=True)


def run(command):
    """Run a shell command and return its standard output (original `RunSysCommand`)."""
    if isinstance(command, (list, tuple)):
        command = " ".join(str(c) for c in command)
    return subprocess.run(command, shell=True, stdout=subprocess.PIPE).stdout
