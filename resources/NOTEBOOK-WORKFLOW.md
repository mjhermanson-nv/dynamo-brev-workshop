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
- **`python3 -c` in bash cells runs the system Python (3.10).** Don't put backslashes inside f-string braces there; that needs Python 3.12.

## Testing

Run each changed lab top to bottom on a fresh instance. To run a whole notebook unattended from a terminal on the instance:

```bash
cd ~/dynamo-grove-brev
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
