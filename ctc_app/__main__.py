import sys

from ctc_app.ui.app import main

# The guard matters: job processes are spawned and re-import this module.
if __name__ == "__main__":
    sys.exit(main())
