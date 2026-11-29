#!/usr/bin/env python3
"""Create clean and marked author-review copies without changing scientific inputs.

The canonical, fully generated manuscript remains immutable.  Existing author
revision marks are retained in the marked copy.  Current prose changes against
the saved pre-MIT/NTT-ResNet source receive literal \\textbf / \\sout markup.
Changed figures, equations, tables and headings retain the final structure;
their source changes are recorded as comments in manuscript_changes.tex.
"""
from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
SOURCE = HERE / "manuscript"
OUT = HERE / "review_versions"
BASE = BUNDLE / "integrated_revision/manuscript/main.tex"
BASE_SHA = "fb366f6361e05a85c07e3d28bf86f031d498e8c870b3f0706db9ef43cef99ba4"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise RuntimeError(message)


def without_comments(text):
    lines = []
    for line in text.splitlines(keepends=True):
        i = 0
        while i < len(line):
            if line[i] == "\\":
                i += 2
                continue
            if line[i] == "%":
                line = line[:i] + ("\n" if line.endswith("\n") else "")
                break
            i += 1
        lines.append(line)
    return "".join(lines)


def group_end(text, start):
    require(text[start] == "{", "Expected a TeX argument")
    depth = 1
    i = start + 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise RuntimeError("Unbalanced TeX revision argument")


def accept_edits(text):
    """Accept only explicit edit macros; mathematical/structural TeX is preserved."""
    text = without_comments(text)
    pieces = []
    i = 0
    while i < len(text):
        match = re.match(r"\\(sout|textbf)\s*\{", text[i:])
        if match:
            start = i + match.end() - 1
            end = group_end(text, start)
            if match.group(1) == "textbf":
                pieces.append(accept_edits(text[start + 1:end]))
            i = end + 1
        else:
            # Escaped percent/braces/backslashes cannot begin a revision macro.
            width = 2 if text[i] == "\\" and i + 1 < len(text) and not text[i + 1].isalpha() else 1
            pieces.append(text[i:i + width])
            i += width
    result = "".join(pieces)
    result = re.sub(r"\\(?:sub)*section\*?\s*\{\s*\}", "", result)
    result = re.sub(r"\{\s*\\(?:large|Large|small|normalsize)\s*\}", "", result)
    return result


def body(text):
    marker = r"\begin{document}"
    require(text.count(marker) == 1, "Expected a single document body")
    start = text.index(marker) + len(marker)
    return text[:start], text[start:]


def normalized_accepted(text):
    return re.sub(r"\s+", " ", accept_edits(body(text)[1])).strip()


OPAQUE = re.compile(r"\\begin\{(figure\*?|table\*?|equation\*?|align\*?|alignat\*?|gather\*?|multline\*?|itemize|enumerate|description|tabular\*?|longtable|verbatim|comment)\}")
BOUNDARY = re.compile(r"^\s*\\(?:(?:sub)*section\*?\b|(?:sub)?paragraph\b|label\b|begin\{abstract\}|end\{abstract\}|end\{document\}|maketitle\b|appendix\b|bibliography\b|bibliographystyle\b|pacs\b|title\b|author\b|email\b|affiliation\b|altaffiliation\b|date\b)")
STRUCTURE = re.compile(r"\\(?:begin|end|section|subsection|subsubsection|paragraph|subparagraph|label|item|input|include|includegraphics|caption|bibliography|bibliographystyle|newcommand|renewcommand|def|maketitle|appendix|pacs|author|email|affiliation|altaffiliation|title|date|footnote)\b|\\\[|\\\]")


def blocks(text):
    """Keep structural environments indivisible; mark only ordinary paragraphs."""
    out, current = [], []
    lines = text.splitlines(keepends=True)
    i = 0

    def flush():
        if current:
            out.append("".join(current))
            current.clear()

    while i < len(lines):
        line = lines[i]
        opaque = OPAQUE.search(without_comments(line))
        if opaque:
            flush()
            environment = opaque.group(1)
            part = [line]
            finish = r"\end{" + environment + "}"
            while finish not in without_comments("".join(part)):
                i += 1
                require(i < len(lines), f"Unclosed environment {environment}")
                part.append(lines[i])
            out.append("".join(part))
        elif not line.strip():
            current.append(line)
            flush()
        elif BOUNDARY.match(line):
            flush()
            out.append(line)
        else:
            current.append(line)
        i += 1
    flush()
    require("".join(out) == text, "TeX block segmentation changed source")
    return out


def prose(block):
    stripped = without_comments(block).strip()
    if not stripped or STRUCTURE.search(stripped):
        return False
    if stripped.startswith(("{\\", "\\hline", "\\toprule", "\\midrule", "\\bottomrule", "\\multicolumn", "\\vspace", "\\clearpage", "\\FloatBarrier")):
        return False
    return bool(re.search(r"[A-Za-z]{3,}", accept_edits(stripped)))


def wrap(block, macro):
    content = block.rstrip()
    trailing = block[len(content):]
    if macro == "sout":
        # Keep expansion-heavy references in one unit for ulem. The entire
        # deletion is removed by accept_edits, so accepted content is unchanged.
        content = re.sub(r"\\(?:eqref|ref|cite[a-zA-Z]*)(?:\[[^\]]*\])*\{[^{}]*\}",
                         lambda match: r"\mbox{" + match.group(0) + "}", content)
    # A final TeX comment must not swallow the closing markup brace.
    return "\\" + macro + "{" + content + "\n}" + (trailing or "\n")


def make_marked(old, new):
    prefix, newbody = body(new)
    oldbody = body(old)[1]
    before, after = blocks(oldbody), blocks(newbody)
    # Exact matching retains every byte from the final canonical source.
    matcher = difflib.SequenceMatcher(a=before, b=after, autojunk=False)
    marked, snippets, changes = [], [], []
    for tag, i, j, k, l in matcher.get_opcodes():
        if tag == "equal":
            marked.extend(after[k:l])
            continue
        number = len(changes) + 1
        deleted, added, structural = [], [], []
        snippets.append(f"\n% ===== Current revision change {number} =====\n")
        for block in before[i:j]:
            accepted = accept_edits(block).strip()
            if prose(block) and accepted:
                display = wrap(accepted + "\n\n", "sout")
                deleted.append(display)
                marked.append(display)
                snippets.append(display)
            elif block.strip():
                structural.append({"operation": "removed_structure", "source": block})
                snippets.append("% Removed structure (review only; do not paste both versions):\n")
                snippets.extend("% " + line + "\n" for line in block.splitlines())
        for block in after[k:l]:
            if prose(block):
                display = wrap(block, "textbf")
                marked.append(display)
                added.append(display)
                snippets.append(display)
            else:
                marked.append(block)
                if block.strip():
                    structural.append({"operation": "added_structure", "source": block})
                    snippets.append("% Final structure (copy from main_clean.tex if needed):\n")
                    snippets.extend("% " + line + "\n" for line in block.splitlines())
        changes.append({"change": number, "operation": tag,
                        "deleted_prose_blocks": len(deleted), "added_prose_blocks": len(added),
                        "structural_changes": structural})
    return prefix + "".join(marked), "".join(snippets), changes


def compile_copy(name, compiler):
    build = HERE / "build" / ("review_" + name)
    build.mkdir(parents=True, exist_ok=True)
    for source in OUT.rglob("*"):
        if not source.is_file() or source.suffix.lower() not in {".tex", ".bib", ".pdf", ".png", ".cls", ".sty", ".rtx", ".bst"}:
            continue
        if source.name in {"main_clean.pdf", "main_marked.pdf"}:
            continue
        target = build / source.relative_to(OUT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for filename in ("pdflatex.fmt", "mf.base", "pdftex.map"):
        candidate = HERE / "build" / filename
        if candidate.exists() and not (build / filename).exists():
            shutil.copy2(candidate, build / filename)
    compiler.BUILD = build
    env = compiler.runtime_environment()
    runtime = compiler.prepare_runtime(env)
    latex = ["pdflatex", "-fmt=./pdflatex.fmt", "-interaction=nonstopmode", "-halt-on-error", name + ".tex"]
    commands = []
    stages = [("pass1", latex)]
    if r"\bibliography{" in (OUT / (name + ".tex")).read_text():
        stages.append(("bibtex", ["bibtex", name]))
    stages += [("pass2", latex), ("pass3", latex)]
    for stage, command in stages:
        log = build / ("build_" + stage + ".log")
        with log.open("wb") as stream:
            result = subprocess.run(command, cwd=build, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
        commands.append({"stage": stage, "command": command, "exit_code": result.returncode})
        if result.returncode:
            raise RuntimeError(f"{name} {stage} failed:\n" + log.read_text(errors="replace")[-7000:])
    log = (build / (name + ".log")).read_text(errors="replace")
    require(not re.search(r"LaTeX Warning: (?:Citation|Reference) .* undefined|There were undefined (?:references|citations)", log), f"Unresolved references in {name}")
    require(sha(build / (name + ".tex")) == sha(OUT / (name + ".tex")), f"Source changed while compiling {name}")
    for extension in (".pdf", ".bbl"):
        if (build / (name + extension)).exists():
            shutil.copy2(build / (name + extension), OUT / (name + extension))
    return {"name": name, "commands": commands, "runtime": runtime,
            "warnings": [line for line in log.splitlines() if any(x in line for x in ("Warning", "Overfull", "Underfull"))]}


def literal_tex(text):
    replacements = {
        "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "&": r"\&", "%": r"\%",
        "#": r"\#", "_": r"\_", "$": r"\$", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "–": "--", "—": "---", "±": r"\ensuremath{\pm}", "−": "-",
    }
    return "".join(replacements.get(char, char) for char in text)


def response_document(text):
    paragraphs = re.split(r"\n\s*\n", text.strip())
    out = [r"\documentclass[11pt]{article}", r"\usepackage[T1]{fontenc}",
           r"\usepackage[margin=25mm]{geometry}", r"\usepackage{amsmath}",
           r"\setlength{\parindent}{0pt}", r"\setlength{\parskip}{0.65em}",
           r"\begin{document}", r"\begin{center}\Large\bfseries Response to the Editor and Reviewer\end{center}",
           r"\begin{center}AML26-AR-00172 --- Author-review draft\end{center}",
           r"\noindent Fixed-Range Precision Recovery via Weight-Stationary Input Decomposition in MZI-Based Optical Neural Networks\par"]
    for paragraph in paragraphs[1:]:
        compact = " ".join(paragraph.split())
        if compact == "General response" or re.match(r"^[1-7]\. ", compact):
            out.append(r"\subsection*{" + literal_tex(compact) + "}")
        elif compact.startswith("Evidence: "):
            # Allow natural breaks between long artifact names without changing
            # their text or introducing hyphens into the filenames.
            out.append(r"{\raggedright " + literal_tex(compact) + r"\par}")
        else:
            out.append(literal_tex(compact) + "\n")
    out.append(r"\end{document}")
    return "\n\n".join(out) + "\n"


def main():
    require(sha(BASE) == BASE_SHA, "Author-review baseline changed")
    provenance = json.loads((SOURCE / "generation_provenance.json").read_text())
    build_receipt = json.loads((HERE / "build_receipt.json").read_text())
    require(provenance.get("all_conditions_complete") is True and provenance.get("primary_conditions") == 704, "Full scientific manuscript is required")
    require(build_receipt.get("status") == "compiled" and build_receipt["source_sha256"] == sha(SOURCE / "main.tex"), "Compile the canonical manuscript first")
    old, new = BASE.read_text(), (SOURCE / "main.tex").read_text()
    prefix, newbody = body(new)
    clean = prefix + "\n% Author-review clean copy: accepted additions; deletions removed.\n" + accept_edits(newbody)
    marked, snippets, changes = make_marked(old, new)
    require(normalized_accepted(clean) == normalized_accepted(new), "Clean copy changed accepted scientific content")
    require(normalized_accepted(marked) == normalized_accepted(new), "Marked copy changed accepted scientific content")
    OUT.mkdir(exist_ok=True)
    dependencies = {}
    for source in SOURCE.rglob("*"):
        if not source.is_file() or "source_snapshot" in source.parts:
            continue
        if source.suffix.lower() not in {".bib", ".pdf", ".png", ".cls", ".sty", ".rtx", ".bst", ".tex"} or source.name == "main.tex" or source.name == "main.pdf":
            continue
        target = OUT / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        dependencies[target.relative_to(OUT).as_posix()] = sha(source)
    (OUT / "main_clean.tex").write_text(clean)
    (OUT / "main_marked.tex").write_text(marked)
    response_path = SOURCE / "reviewer_response.txt"
    (OUT / "reviewer_response_draft.tex").write_text(response_document(response_path.read_text()))
    (OUT / "manuscript_changes.tex").write_text(
        "% Paste-ready prose proposals for the current MIT/NTT + ResNet revision.\n"
        "% Requires \\usepackage[normalem]{ulem}. This is a fragment, not a standalone manuscript.\n"
        "% Added prose: \\textbf{...}; removed prose: \\sout{...}.\n"
        "% Baseline: integrated_revision/manuscript/main.tex (prior author-review version).\n"
        "% Earlier author revision marks are retained in main_marked.tex.\n" + snippets)
    (OUT / "change_inventory.json").write_text(json.dumps(changes, indent=2) + "\n")
    (OUT / "README_review.txt").write_text(
        "著者確認用のTeX案\n\n"
        "main_clean.tex / PDF: 採用する本文。削除案と変更表示用の太字を除去。\n"
        "main_marked.tex / PDF: 既存の著者による変更表示を保持し、今回の本文追加を\\textbf、削除を\\soutで表示。\n"
        "manuscript_changes.tex: 今回の変更だけを抜き出した貼付用断片。図・表・数式・節見出しの置換はコメントとして併記。\n"
        "reviewer_response_draft.tex / PDF: 査読コメント7項目に元の順番で対応する英文回答案。\n"
        "比較基準は今回のMIT/NTT・ResNet追加評価直前の著者確認稿であり、初回投稿稿との差分ではありません。\n"
        "図・表は最終データで置換したものを両版に表示します。旧版の図表を重複挿入してはいません。\n"
        "両版の採用本文はcanonical manuscript/main.texと一致することを機械照合しています。\n"
        "科学データ、集計、校正条件、canonical原稿は変更していません。\n"
        "図2・3はTorchONN-compatibleを上段(a)(b)、in-houseを下段(c)(d)に配置しています。\n\n"
        "TeXのコンパイル（このフォルダで、通常のTeX環境から順に実行）:\n"
        "pdflatex main_clean.tex\n"
        "bibtex main_clean\n"
        "pdflatex main_clean.tex\n"
        "pdflatex main_clean.tex\n"
        "変更表示版は上記のmain_cleanをmain_markedに置き換えてください。\n"
        "査読回答はpdflatex reviewer_response_draft.texで生成できます（BibTeX不要）。\n"
        "必要な図・表・参考文献・付属スタイルは同梱しています。\n")
    spec = importlib.util.spec_from_file_location("shared_review_compiler", BUNDLE / "compile_integrated_revision.py")
    compiler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compiler)
    builds = [compile_copy(name, compiler) for name in ("main_clean", "main_marked", "reviewer_response_draft")]
    require(sha(SOURCE / "main.tex") == build_receipt["source_sha256"], "Canonical source changed during author-review generation")
    output_names = ["main_clean.tex", "main_clean.pdf", "main_clean.bbl", "main_marked.tex", "main_marked.pdf", "main_marked.bbl", "manuscript_changes.tex", "reviewer_response_draft.tex", "reviewer_response_draft.pdf", "change_inventory.json", "README_review.txt"]
    receipt = {
        "status": "complete", "canonical_source_sha256": sha(SOURCE / "main.tex"),
        "baseline": BASE.relative_to(BUNDLE).as_posix(), "baseline_sha256": BASE_SHA,
        "generator_sha256": sha(__file__), "accepted_content_equivalent": True,
        "accepted_content_equivalence_passed": True,
        "accepted_content_sha256": hashlib.sha256(normalized_accepted(new).encode()).hexdigest(),
        "canonical_generation_provenance_sha256": sha(SOURCE / "generation_provenance.json"),
        "canonical_build_receipt_sha256": sha(HERE / "build_receipt.json"),
        "reviewer_response_source_sha256": sha(response_path),
        "change_count": len(changes), "deleted_prose_blocks": sum(x["deleted_prose_blocks"] for x in changes),
        "added_prose_blocks": sum(x["added_prose_blocks"] for x in changes),
        "dependencies": dependencies, "builds": builds, "visual_review_status": "pending",
        "outputs": [{"path": name, "sha256": sha(OUT / name), "bytes": (OUT / name).stat().st_size} for name in output_names],
    }
    (OUT / "provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("status", "change_count", "deleted_prose_blocks", "added_prose_blocks", "accepted_content_equivalent")}))


if __name__ == "__main__":
    main()
