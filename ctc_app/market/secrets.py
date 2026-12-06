"""API keys: from an environment variable or the macOS Keychain, never from
files in the project."""

import os
import subprocess

KEYCHAIN_SERVICE = "ctc-executioner"


def get_secret(account, env_var):
    value = os.environ.get(env_var)
    if value:
        return value
    try:
        out = subprocess.run(
            ["security", "find-generic-password", "-a", account, "-s", KEYCHAIN_SERVICE, "-w"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def tardis_api_key():
    return get_secret("tardis", "TARDIS_API_KEY")
