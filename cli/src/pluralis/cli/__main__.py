"""`python -m pluralis.cli`: the command, for a caller that can't name it, a workflow or a test that starts it in a
process of its own, since the command's name stays out of code and configuration."""

import sys

from pluralis.cli.dispatch import main

sys.exit(main())
