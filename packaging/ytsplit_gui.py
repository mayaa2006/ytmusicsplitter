"""PyInstaller entry point for the ytsplit desktop app.

    ytsplit.exe                 open the app
    ytsplit.exe --cli ARGS...   run the command-line tool instead (same options as `ytsplit`)
"""
import sys

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        import multiprocessing

        multiprocessing.freeze_support()
        from ytsplit.gui.app import _add_bundled_tools_to_path, _fix_frozen_streams

        _fix_frozen_streams()
        _add_bundled_tools_to_path()
        from ytsplit.cli import main as cli_main

        raise SystemExit(cli_main(sys.argv[2:]))
    from ytsplit.gui.app import main

    raise SystemExit(main())
