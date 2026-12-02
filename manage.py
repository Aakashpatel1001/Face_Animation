#!/usr/bin/env python3
"""Project manager entry point for Face Animation."""
import os
import sys

from src.web import serve


def _parse_addr(addr):
    if ":" in addr:
        host, port_str = addr.rsplit(":", 1)
        return host or "0.0.0.0", int(port_str)
    if addr.isdigit():
        return "0.0.0.0", int(addr)
    return addr, int(os.environ.get("PORT", 8000))


def main():
    args = sys.argv[1:]
    if not args or args[0] == "runserver":
        env_port = os.environ.get("PORT")
        default_host = "0.0.0.0" if env_port else "127.0.0.1"
        host = os.environ.get("HOST", default_host)
        port = int(env_port or 8000)
        if len(args) > 1:
            host, port = _parse_addr(args[1])
        serve(host=host, port=port)
        return

    if args[0] == "run":
        from face_animation import main as run_animation
        run_animation(args[1:])
        return

    print("Usage:")
    print("  python manage.py              # start web UI")
    print("  python manage.py runserver    # start web UI (optional [host:]port)")
    print("  python manage.py run [args]   # run Face Animation directly from CLI")


if __name__ == "__main__":
    main()

