"""The help text must name the tool and show a command that actually runs.

A --help screen is the first thing a reader types. If its example is stale, the reader
finds out instead of us, so the first example is executed here.

The epilog starts with a setup line (python examples/make_demo.py ...) because the demo
artifacts are generated, not committed. Setup lines are executed first, in the repo.
"""

import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = 'weight_witness'
PROG = 'weight-witness'
SOURCE = ROOT / 'src'
IN_REPO = True


def run(args, cwd):
    env = dict(os.environ, PYTHONPATH=str(SOURCE), PYTHONIOENCODING='utf-8')
    return subprocess.run([sys.executable, '-m', MODULE, *args], cwd=cwd, env=env,
                          capture_output=True, text=True, encoding='utf-8', timeout=180)


def run_setup(line):
    """Run a 'python script.py ...' example line in the repository.

    make_demo.py refuses to overwrite an existing directory, so a checkout that already
    has artifacts/demo (a developer's machine) skips the step instead of failing.
    """
    parts = shlex.split(line)
    if parts[0] == 'python':
        parts[0] = sys.executable
    if '--output' in parts:
        target = ROOT / parts[parts.index('--output') + 1]
        if target.exists():
            return None
    env = dict(os.environ, PYTHONPATH=str(SOURCE), PYTHONIOENCODING='utf-8')
    return subprocess.run(parts, cwd=ROOT, env=env, capture_output=True, text=True,
                          encoding='utf-8', timeout=180)


class HelpTests(unittest.TestCase):
    def test_help_shows_a_runnable_example(self):
        help_text = run(['--help'], ROOT)
        self.assertEqual(help_text.returncode, 0, help_text.stderr)
        self.assertIn('usage: ' + PROG, help_text.stdout)
        self.assertIn('examples:', help_text.stdout)

        lines = [line.strip() for line in help_text.stdout.splitlines()]
        first = next(i for i, line in enumerate(lines) if line.startswith(PROG + ' '))
        # Setup lines precede the first CLI example and must succeed on a clean checkout.
        for line in lines[:first]:
            if line.startswith('python '):
                setup = run_setup(line)
                if setup is not None:
                    self.assertEqual(setup.returncode, 0, setup.stderr)

        example = lines[first]
        parts = example.split()[1:]
        if IN_REPO:
            ran = run(parts, ROOT)
            self.assertEqual(ran.returncode, 0, ran.stderr)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                ran = run(parts, tmp)
                self.assertEqual(ran.returncode, 0, ran.stderr)


if __name__ == '__main__':
    unittest.main()
