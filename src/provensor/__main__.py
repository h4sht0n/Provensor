from .cli import main

if __name__ == "__main__":  # also keeps parallel worker processes from re-running the CLI
    raise SystemExit(main())
