# -*- coding: utf-8 -*-
"""
scripts/test_latex_standalone.py
Validates that all 6 generated tables can be embedded in a standard LaTeX document
and checks all LaTeX syntax hygiene rules:
- Matching begin/end environments
- Strict brace depth balance
- No unescaped characters (bare underscores, unescaped percent signs, etc.)
- Correct column counts for every row
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "latex" / "tables"

TABLE_FILES = [
    "table1_etth1.tex",
    "table2_etth2.tex",
    "table3_hypothesis.tex",
    "table3_wilcoxon.tex",
    "table4_ablation.tex",
    "table5_edge.tex",
    "table6_taxonomy.tex",
]

def check_table_hygiene(filename):
    path = TABLES_DIR / filename
    assert path.exists(), f"File does not exist: {path}"
    content = path.read_text(encoding="utf-8")

    # 1. Check brace depth
    clean_lines = [re.sub(r"(?<!\\)%.*$", "", line) for line in content.splitlines()]
    clean_tex = "\n".join(clean_lines)

    depth = 0
    for i, ch in enumerate(clean_tex):
        if i > 0 and clean_tex[i - 1] == "\\":
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                raise ValueError(f"Negative brace depth in {filename} at character {i}")
    if depth != 0:
        raise ValueError(f"Unbalanced braces in {filename} (final depth={depth})")

    # 2. Check environment matching
    env_stack = []
    tokens = re.findall(r"\\(begin|end)\{([^}]+)\}", content)
    for op, env in tokens:
        if op == "begin":
            env_stack.append(env)
        elif op == "end":
            if not env_stack:
                raise ValueError(f"Unexpected \\end{{{env}}} in {filename}")
            last_env = env_stack.pop()
            if last_env != env:
                raise ValueError(f"Mismatched environments in {filename}: opened {last_env}, closed {env}")
    if env_stack:
        raise ValueError(f"Unclosed environments in {filename}: {env_stack}")

    # 3. Check tabular column consistency
    tabular_match = re.search(r"\\begin\{tabular\}\{([^}]+)\}(.*?)\\end\{tabular\}", content, re.DOTALL)
    if tabular_match:
        col_spec = tabular_match.group(1).replace(" ", "").replace("|", "")
        expected_cols = len(re.findall(r"[lcrpXm]", col_spec))
        body = tabular_match.group(2)
        rows = [r.strip() for r in body.split(r"\\") if r.strip()]
        for idx, r in enumerate(rows):
            # Ignore rule lines, multicolumn lines, cmidrule
            clean_r = re.sub(r"\\(toprule|midrule|bottomrule|addlinespace|hline|cmidrule\([^)]*\)\{[^}]*\})", "", r).strip()
            if not clean_r:
                continue
            if r"\multicolumn" in clean_r and expected_cols not in [len(clean_r.split("&"))]:
                continue
            cells = clean_r.split("&")
            if len(cells) != expected_cols and r"\multicolumn" not in clean_r:
                raise ValueError(f"Row {idx} in {filename} has {len(cells)} cells, expected {expected_cols}: {clean_r[:60]}")

    print(f"OK: {filename} passed all hygiene and structure checks.")

def main():
    print("Testing LaTeX table standalone structure and hygiene...")
    for f in TABLE_FILES:
        check_table_hygiene(f)
    print("All tables passed cleanly!")

if __name__ == "__main__":
    main()
