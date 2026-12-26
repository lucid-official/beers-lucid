"""``python -m beers_lucid.server``: serve on this machine's Tailscale address only."""

import argparse
import ipaddress
import shutil
import subprocess

import uvicorn

from beers_lucid.server.app import create_app, weights_folder

TAILNET = ipaddress.ip_network("100.64.0.0/10")


def tailscale_ip() -> str | None:
    """This machine's tailnet IPv4 address, if Tailscale is running."""
    exe = (
        shutil.which("tailscale")
        or "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
    )
    try:
        out = subprocess.run(
            [exe, "ip", "-4"], capture_output=True, text=True, timeout=10, check=True
        ).stdout
        return out.split()[0]
    except OSError, subprocess.SubprocessError, IndexError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m beers_lucid.server")
    parser.add_argument(
        "--host", help="a tailnet or loopback address (default: the Tailscale IP)"
    )
    parser.add_argument("--port", type=int, default=7870)
    args = parser.parse_args()
    host = args.host or tailscale_ip()
    if host is None:
        print("Tailscale is not running, so only this machine can connect.")
        host = "127.0.0.1"
    address = ipaddress.ip_address(host)
    if not (address.is_loopback or address in TAILNET):
        parser.error(f"{host} would open the app beyond the tailnet")
    print(f"\n  Beers on Lucid: http://{host}:{args.port}\n", flush=True)
    uvicorn.run(
        create_app(weights_folder()), host=host, port=args.port, log_level="warning"
    )


if __name__ == "__main__":
    main()
