#!/usr/bin/env bash
# update_autoquant.sh - gets (or updates) the Veltra repo with the autoquant tool and runs its self-test (Linux / macOS / Git Bash).
# Safe by design: never forces, never discards local changes, runs nothing from the download except the tool's own offline self-test.
#   bash update_autoquant.sh [DIR] [BRANCH]      defaults: ~/veltra-public  autoquant   (use "main" once the pull request is merged)
set -euo pipefail
DIR="${1:-$HOME/veltra-public}"
BRANCH="${2:-autoquant}"
REPO="https://github.com/MrRetslav/veltra-public.git"
command -v git >/dev/null || { echo "git is not installed"; exit 1; }
PY=$(command -v python3 || command -v python) || { echo "python is not installed"; exit 1; }

if [ ! -d "$DIR/.git" ]; then
  echo "Cloning $REPO into $DIR"
  git clone --branch "$BRANCH" "$REPO" "$DIR"
else
  cd "$DIR"
  if [ -n "$(git status --porcelain)" ]; then echo "Local changes in $DIR: commit or stash them yourself first; this script will not touch them."; exit 1; fi
  git fetch origin
  git checkout "$BRANCH"
  git pull --ff-only origin "$BRANCH"
fi
cd "$DIR"
echo "At commit: $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"
"$PY" -m pip install --quiet numpy tokenizers
echo "Running the offline self-test of the tool..."
"$PY" tools/autoquant/test_autoquant.py || { echo "autoquant self-test FAILED: do not use the tool until this is fixed"; exit 1; }
echo "OK. Next: give Claude the text in tools/autoquant/friend/CLAUDE_PROMPT.md"
