# Editing the Labs

This page is for workshop authors and instructors who change the lab content.

## The `.md` files are the source

Each lab exists twice:

| File | Role |
|------|------|
| `0N-<name>.md` | **The source.** Plain Markdown, easy to read and review in git diffs. Edit this one. |
| `0N-<name>.ipynb` | Generated from the `.md` file by [Jupytext](https://jupytext.readthedocs.io). This is what students open in JupyterLab. |

Never edit the `.ipynb` by hand: the next regeneration overwrites it.

## Workflow

1. Edit the `.md` file in any editor.
2. Regenerate the notebook(s):
   ```bash
   resources/sync-notebooks.sh                                # all labs
   resources/sync-notebooks.sh 02-monitoring-and-observability.md   # one lab
   ```
   This needs `jupytext` (`pip install jupytext`).
3. Test the changed cells on a Brev instance (see *Testing* below).
4. Commit the `.md` and `.ipynb` files together:
   ```bash
   git add 0*-*.md 0*-*.ipynb
   ```

The generated notebooks contain **no outputs**, so diffs stay small. If you run a notebook in JupyterLab and save it, the outputs are saved into the `.ipynb`: run `resources/sync-notebooks.sh` again before committing.

## How Markdown becomes notebook cells

| In the `.md` file | In the notebook |
|-------------------|-----------------|
| Text, headings, tables | Markdown cell |
| A ` ```bash ` fence | Code cell starting with `%%bash`: the cell runs as a shell script |
| A ` ```python ` fence | Python code cell |
| A plain ` ``` ` fence (or ` ```yaml `, ` ```text `) | Stays inside the markdown cell as read-only text: use it for example output, YAML excerpts and diagrams |

Other fence languages (for example `sh`, `html`, `javascript`) can also turn into runnable cells, so stick to the four above.

The YAML header at the top of each `.md` file holds the Jupytext settings. Keep it.

## Conventions for lab cells

- **Every `%%bash` cell is a new shell.** Variables don't carry over between cells, so each cell sets what it needs with a default, e.g. `export NAMESPACE=${NAMESPACE:-dynamo}`.
- **Python cells share state** within a lab (helpers defined in one cell are used in later cells). Say so in the text when a cell depends on an earlier one.
- **Show success clearly.** End checks with a `✅ ...` or `❌ ...` line that says what to do next.
- **Nothing long-running in cells.** Waits have a timeout and print progress. Benchmarks run in a terminal (`resources/run-benchmark.sh`).
- **Write files to `artifacts/`** (gitignored), so students can open what the lab generated in the file browser.
- **Explain before doing.** Every step says what it does and why, then shows the command, then says what to look for in the output.
- **No secrets.** The labs need no NGC key and no Hugging Face token (the model is public). Never print a token.
- **`python3` in bash cells is the first one on the JupyterLab server's `PATH`.** On current Brev images that is the kernel's venv (Python 3.12); elsewhere it may be the system Python (3.10). Keep `python3 -c` snippets 3.10-compatible: no backslashes inside f-string braces.
- **The kernel's venv has no pip.** Brev creates it with uv. Install packages with `~/.local/bin/uv pip install --python sys.executable <package>` (Lab 1 does this for `openai`), and command-line tools with `uv tool install` (Lab 1 does this for AIPerf, whose dependencies would otherwise downgrade JupyterLab's `pyzmq`).
- **Programs started from Python cells print colors.** The kernel sets `FORCE_COLOR=1` and `CLICOLOR_FORCE=1`, so command output that a cell parses may contain ANSI escape codes. Turn colors off (`--color never` for uv) or strip them (`re.sub(r"\x1b\[[0-9;]*m", "", text)`, as Lab 3 does for pod logs).
- **The kernel has no Pillow.** Send the bundled pictures in `resources/images/` as base64 data URLs; to make new pictures in a cell, write PNG bytes with `zlib` and `struct` (Lab 2, Section 3, Step 6).

## Testing

Run each changed lab top to bottom on a fresh instance. To run a whole notebook unattended from a terminal on the instance:

```bash
cd ~/dynamo-brev-workshop
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 \
    --output-dir /tmp/executed 01-dynamo-deployment-guide.ipynb
```

`nbconvert` stops at the first cell that fails. Checks that print `❌` don't fail the cell, so also scan the outputs:

```bash
python3 - /tmp/executed/01-dynamo-deployment-guide.ipynb <<'EOF'
import json, sys
cells = json.load(open(sys.argv[1]))["cells"]
for number, cell in enumerate(cells, 1):
    for output in cell.get("outputs", []):
        text = "".join(output.get("text", ""))
        for line in text.splitlines():
            if "❌" in line or "⚠️" in line:
                print(f"cell {number}: {line}")
EOF
```

Labs build on each other (Lab 2 uses the Lab 1 deployment; Lab 3 replaces it), so run them in order. The benchmark steps run in a terminal and are not part of the notebook run.
