"""python -m refusal_balance and the refusal-balance command: run the tool's own command line."""
import pathlib
import runpy
import sys


def run():
    """Run refusal_balance's command line exactly as `python refusal_balance.py` would."""
    init = pathlib.Path(__file__).with_name("__init__.py")
    if sys.argv[1:] in (["-h"], ["--help"]) and "argparse" not in init.read_text():
        # this tool's command line is hand-written and has no --help: show its documentation instead
        import refusal_balance
        print(refusal_balance.__doc__)
        return 0
    try:
        runpy.run_path(str(pathlib.Path(__file__).with_name("__init__.py")), run_name="__main__")
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return 0


if __name__ == "__main__":
    sys.exit(run())
