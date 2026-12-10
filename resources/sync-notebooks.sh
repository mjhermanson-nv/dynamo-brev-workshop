#!/bin/bash
# Regenerate the lab notebooks (.ipynb) from their markdown sources (.md).
# The markdown files are authoritative; never edit the .ipynb files directly.
#
# Usage (from anywhere in the repo):
#   resources/sync-notebooks.sh                                # all labs
#   resources/sync-notebooks.sh 01-dynamo-deployment-guide.md  # one lab

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if ! command -v jupytext &> /dev/null; then
    echo "❌ jupytext not found. Install it with: pip install jupytext"
    exit 1
fi

if [ $# -eq 0 ]; then
    FILES=(0[0-9]-*.md)
else
    FILES=("$@")
fi

for f in "${FILES[@]}"; do
    echo "🔄 $f -> ${f%.md}.ipynb"
    jupytext --to notebook "$f"
done

echo ""
echo "✓ Notebooks regenerated from markdown"
echo "💡 Commit the .md and .ipynb files together"
