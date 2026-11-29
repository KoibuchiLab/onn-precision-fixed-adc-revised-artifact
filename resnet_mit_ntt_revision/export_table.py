#!/usr/bin/env python3
"""Export the verified final 28-row Table II as a readable two-page PDF.

Requires the complete analysis, final figures/table and manuscript generation
provenance. This program does not change their sources or certify visual review.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
MANUSCRIPT = HERE / "manuscript"
sys.path.insert(0, str(HERE))
import build_figures as shared


def require(condition, message):
    if not condition:
        raise shared.InputError(message)


def relative(path):
    return Path(path).resolve().relative_to(BUNDLE).as_posix()


def pin(path, expected, evidence):
    shared.pinned_file(Path(path), expected, evidence)


def recorded_path(base, name):
    path = Path(name)
    require(not path.is_absolute() and ".." not in path.parts, f"Invalid recorded path: {name}")
    result = base / path
    require(result.resolve().is_relative_to(base), f"Recorded path escapes its root: {name}")
    return result


def values(data, simulator, environment, dataset):
    return [
        data.accuracy[simulator,environment,dataset,"fixed_direct_q4"],
        data.accuracy[simulator,environment,dataset,"fixed_sx2_q4"],
        data.accuracy[simulator,environment,dataset,"fixed_direct_q5"],
        data.accuracy[simulator,environment,dataset,"fixed_direct_q6"],
        data.gains[simulator,environment,dataset,4,"sx2"],
    ]


def load_verified_table():
    data = shared.load_data(HERE / "analysis")
    require(getattr(shared, "PLOT_SIMULATORS", ()) == ("torchonn", "inhouse"),
            "Final figures must place TorchONN-compatible in panels (a,b)")
    evidence = dict(data.input_hashes)
    figure_path = MANUSCRIPT / "combined_figure_manifest.json"
    figure = shared.read_json(figure_path)
    require(figure.get("status") == "complete" and figure.get("all_conditions_complete") is True
            and figure.get("source_conditions") == 704 and figure.get("table_rows") == 28,
            "Final figure/table generation is incomplete")
    pin(figure_path, shared.sha256(figure_path), evidence)
    pin(HERE / "build_figures.py", figure.get("generator_sha256"), evidence)
    require(figure.get("inputs") == data.input_hashes, "The final table uses different analysis inputs")
    outputs = {}
    for item in figure.get("outputs", []):
        require(item["path"] not in outputs, "Duplicate figure/table output record")
        outputs[item["path"]] = item["sha256"]
        pin(recorded_path(MANUSCRIPT,item["path"]),item["sha256"],evidence)
    source_csv = MANUSCRIPT / "tables/fixed_adc_noise_table.csv"
    require("tables/fixed_adc_noise_table.csv" in outputs, "Table II CSV is absent from the figure receipt")

    provenance_path = MANUSCRIPT / "generation_provenance.json"
    provenance = shared.read_json(provenance_path)
    require(provenance.get("status") == "complete" and provenance.get("all_conditions_complete") is True
            and provenance.get("primary_conditions") == 704 and provenance.get("resnet_conditions") == 128
            and provenance.get("newly_executed_resnet_conditions") == 112
            and provenance.get("table_rows") == 28, "Final manuscript provenance is incomplete")
    pin(provenance_path, shared.sha256(provenance_path), evidence)
    pin(HERE / "update_manuscript.py", provenance.get("generator_sha256"), evidence)
    require(provenance.get("inputs", {}).get(relative(figure_path)) == shared.sha256(figure_path),
            "Manuscript provenance does not bind the final figure/table receipt")
    for name, expected in provenance.get("inputs", {}).items():
        pin(recorded_path(BUNDLE,name), expected, evidence)
    for item in provenance.get("outputs", []):
        pin(recorded_path(MANUSCRIPT,item["path"]), item["sha256"], evidence)

    with source_csv.open(newline="",encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 28, "Table II CSV must contain exactly28 rows")
    found = set()
    for row in rows:
        key = tuple(row[k] for k in ("simulator","environment","dataset"))
        s,e,d = key
        require(s in shared.SIMULATORS and e in shared.ENVIRONMENTS and d in shared.DATASETS
                and key not in found, f"Unexpected or duplicated table row: {key}")
        found.add(key)
        compared = values(data,s,e,d)
        expected_counts = (compared[0].n, compared[0].checkpoint_n,
                           compared[0].realizations, shared.TEST_N[d])
        require(tuple(int(row[k]) for k in ("n","checkpoint_count","realizations_per_checkpoint","test_n"))
                == expected_counts, f"Wrong Table II replication metadata: {key}")
        for prefix, unit, value in zip(
                ("direct_q4","sx2_q4","direct_q5","direct_q6","gain_q4"),
                ("pct","pct","pct","pct","pp"), compared):
            shared.close(float(row[f"{prefix}_mean_{unit}"])/100, value.mean, f"Table II mean {key}/{prefix}")
            sd = row[f"{prefix}_sample_sd_{unit}"]
            if value.n == 1:
                require(sd == "", f"n=1 must not show a sample SD: {key}")
            else:
                shared.close(float(sd)/100,value.sd,f"Table II sample SD {key}/{prefix}")
    require(found == {(s,e,d) for s in shared.SIMULATORS for e in shared.ENVIRONMENTS for d in shared.DATASETS},
            "Table II is missing a workload/path/environment")
    return data, evidence, rows


def formatted(value, signed=False):
    text = format(100*value.mean,"+.2f" if signed else ".2f")
    return text + (f" ± {100*value.sd:.2f}" if value.n > 1 else "")


def draw_pdf(data, target):
    import matplotlib
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4,landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
    font_dir = Path(matplotlib.get_data_path()) / "fonts/ttf"
    fonts = {"TableSans":font_dir/"DejaVuSans.ttf",
             "TableSansBold":font_dir/"DejaVuSans-Bold.ttf"}
    for name,path in fonts.items():
        pdfmetrics.registerFont(TTFont(name,str(path)))
    pdfmetrics.registerFontFamily("TableSans",normal="TableSans",bold="TableSansBold")
    page_size = landscape(A4)
    doc = SimpleDocTemplate(str(target),pagesize=page_size,leftMargin=30,rightMargin=30,
                            topMargin=27,bottomMargin=28,title="Table II - fixed-range accuracy and paired gain",
                            author="Verified simulation results",
                            subject="Seven workloads, two simulator paths, clean and MIT/NTT; complete study")
    title = ParagraphStyle("title",fontName="TableSansBold",fontSize=14,leading=18,textColor=colors.HexColor("#182D3D"))
    subtitle = ParagraphStyle("subtitle",fontName="TableSans",fontSize=8.2,leading=11,textColor=colors.HexColor("#4B5660"))
    note = ParagraphStyle("note",fontName="TableSans",fontSize=8.2,leading=11,textColor=colors.HexColor("#35434F"))
    story = []
    for page,s in enumerate(shared.SIMULATORS):
        if page:
            story.append(PageBreak())
        story.extend([
            Paragraph("Table II | "+shared.SIMULATOR_LABEL[s],title),Spacer(1,4),
            Paragraph("Fixed ADC range | Clean and MIT/NTT | Seven workloads",subtitle),Spacer(1,5),
            Paragraph("Accuracy in %; paired two-pass gain in percentage points. Means ± sample SD where n > 1.",subtitle),
            Spacer(1,11)])
        cells = [["Workload","n","Direct q=4\n(%)","2-pass q=4\n(%)","Direct q=5\n(%)",
                  "Direct q=6\n(%)","2-pass - Direct q=4\n(pp)"]]
        group_rows, resnet_rows = [], []
        for e in shared.ENVIRONMENTS:
            group_rows.append(len(cells))
            cells.append(["Clean" if e=="clean" else "MIT/NTT static amplitude-error model","","","","","",""])
            for d in shared.DATASETS:
                row_values = values(data,s,e,d)
                if d in shared.RESNET_DATASETS:
                    resnet_rows.append(len(cells))
                cells.append([shared.DATASET_LABEL[d],str(row_values[0].n)]
                             + [formatted(v,signed=(i==4)) for i,v in enumerate(row_values)])
        table = Table(cells,colWidths=[172,28,108,108,108,108,136],
                      rowHeights=[29]+[22 if i in group_rows else 21 for i in range(1,len(cells))],
                      hAlign="LEFT")
        commands = [
            ("FONTNAME",(0,0),(-1,-1),"TableSans"),("FONTSIZE",(0,1),(-1,-1),9.6),
            ("FONTNAME",(0,0),(-1,0),"TableSansBold"),("FONTSIZE",(0,0),(-1,0),8.8),
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#203E53")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
            ("ALIGN",(1,0),(-1,-1),"RIGHT"),("ALIGN",(1,0),(1,-1),"CENTER"),
            ("ALIGN",(0,0),(0,-1),"LEFT"),("ALIGN",(2,0),(-1,0),"CENTER"),
            ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),8),
            ("RIGHTPADDING",(0,0),(-1,-1),8),("LINEBELOW",(0,-1),(-1,-1),.55,colors.HexColor("#8193A0"))]
        for i in range(1,len(cells)):
            if i not in group_rows:
                commands.extend([
                    ("BACKGROUND",(0,i),(-1,i),colors.HexColor("#F6F8FA") if i%2==0 else colors.white),
                    ("LINEBELOW",(0,i),(-1,i),.25,colors.HexColor("#E5EAF0"))])
        for i in group_rows:
            commands.extend([("SPAN",(0,i),(-1,i)),("BACKGROUND",(0,i),(-1,i),colors.HexColor("#E8EFF4")),
                             ("FONTNAME",(0,i),(-1,i),"TableSansBold"),("FONTSIZE",(0,i),(-1,i),9.1)])
        for i in resnet_rows:
            commands.append(("BACKGROUND",(0,i),(-1,i),colors.HexColor("#FCF6E6")))
        table.setStyle(TableStyle(commands))
        story.extend([table,Spacer(1,12),
            Paragraph("<b>Replication.</b> HAR/ISOLET: three checkpoints (clean n=3; MIT/NTT n=9, three gain realizations per checkpoint). "
                      "Other workloads: one checkpoint (clean n=1; MIT/NTT n=3). ResNet SD describes three fixed-gain realizations "
                      "conditional on one checkpoint, not training-seed variation. n=1 entries have no SD. "
                      "Gain SD uses matched differences.",note),Spacer(1,5),
            Paragraph("<b>Evaluation.</b> Each ResNet condition uses all 10,000 test images with the original weights and frozen ADC ranges. "
                      "MIT/NTT denotes an intensity-derived static amplitude-error proxy. The same gain realization is retained "
                      "across compared modes. Direct q=6 is a reference, not an assumed nonnegative upper bound.",note)])
    def footer(canvas,document):
        canvas.saveState();canvas.setFont("TableSans",7.5);canvas.setFillColor(colors.HexColor("#6D7780"))
        canvas.drawString(30,14,"Table II | 28 rows across two pages | negative gains retained")
        canvas.drawRightString(page_size[0]-30,14,f"{document.page} / 2")
        canvas.restoreState()
    def deterministic_canvas(*args,**kwargs):
        kwargs["invariant"] = True
        return Canvas(*args,**kwargs)
    doc.build(story,onFirstPage=footer,onLaterPages=footer,canvasmaker=deterministic_canvas)
    return {name:shared.sha256(path) for name,path in fonts.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only",action="store_true")
    args = parser.parse_args(argv)
    try:
        data,evidence,rows = load_verified_table()
        if args.validate_only:
            print(json.dumps(dict(status="validated",table_rows=len(rows),outputs_written=False)))
            return 0
        out = HERE / "exports"
        out.mkdir(exist_ok=True)
        pdf = out / "TableII_accuracy.pdf"
        fonts = draw_pdf(data,pdf)
        from pypdf import PdfReader
        pages = len(PdfReader(pdf).pages)
        require(pages==2,"The readable standalone Table II should have two pages")
        receipt = dict(schema_version=1,status="complete",table_rows=28,pdf_pages=2,
                       complete_study_verified=True,primary_conditions=704,resnet_conditions=128,
                       newly_executed_resnet_conditions=112,generator_sha256=shared.sha256(Path(__file__)),
                       shared_helper_sha256=shared.sha256(HERE/"build_figures.py"),
                       input_sha256=evidence,embedded_font_sha256=fonts,
                       table_order=list(shared.SIMULATORS),figure_panel_order=list(shared.PLOT_SIMULATORS),
                       visual_review_status="pending",
                       outputs=[dict(path=pdf.relative_to(out).as_posix(),bytes=pdf.stat().st_size,sha256=shared.sha256(pdf))])
        path = out / "table_export_receipt.json"
        path.write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(dict(status="complete",pdf=relative(pdf),pdf_pages=pages,table_rows=28,
                              sha256=shared.sha256(pdf),receipt=relative(path)),indent=2))
        return 0
    except (shared.InputError,OSError,ValueError,KeyError,ImportError) as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
