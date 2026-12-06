"""สร้าง notebook โค้ดตัวอย่างของบทเรียน: content/modules/module-XX.md -> content/notebooks/examples/

แต่ละบทถูกแบ่งเป็น 3-5 notebook ตามหัวข้อ (##) ที่มีโค้ด notebook มีเฉพาะโค้ด (บล็อก ```python)
และหัวข้อสั้น ๆ คั่น คำอธิบายอยู่ในหน้าบทเรียน ทุก notebook รันได้ด้วยตัวเอง: สคริปต์วิเคราะห์ว่าโค้ด
ของแต่ละส่วนใช้ชื่อ (ตัวแปร ฟังก์ชัน import) ใดจากหัวข้อก่อนหน้า แล้วใส่โค้ดเหล่านั้นไว้ต้น notebook

รัน:  python scripts/build_example_notebooks.py        (ต้องใช้ Python 3.10+ ไม่ต้องติดตั้งไลบรารีเพิ่ม)
ผลลัพธ์ถูก commit ลง repo เพราะขั้น build บน Vercel ไม่มี Python
การปรับแต่งรายบท (ข้ามบล็อก บังคับจุดแบ่ง ฯลฯ) อยู่ที่ scripts/example-notebooks.config.json
"""
import ast
import builtins
import json
import re
import symtable
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES = ROOT / "content" / "modules"
DATASETS = ROOT / "content" / "datasets"
OUT = ROOT / "content" / "notebooks" / "examples"
CONFIG = json.loads((ROOT / "scripts" / "example-notebooks.config.json").read_text(encoding="utf-8"))
REPO = CONFIG["repo"]
RAW = f"https://raw.githubusercontent.com/{REPO}/main/content/datasets/"
SITE = CONFIG["site"]

BUILTINS = set(dir(builtins)) | {"__file__", "__name__", "get_ipython", "display"}
# เมธอดที่เปลี่ยนสถานะของออบเจ็กต์ ถ้าหัวข้อก่อนหน้าเรียกเมธอดเหล่านี้กับชื่อที่ต้องใช้ ต้องนำบล็อกนั้นมาด้วย
MUTATORS = {
    "fit", "fit_transform", "fit_predict", "partial_fit", "compile", "build", "adapt", "add", "append",
    "extend", "update", "insert", "pop", "popleft", "remove", "sort", "reverse", "clear", "setdefault",
    "seed", "set_weights", "load_weights", "train_on_batch", "reset", "step", "fill", "shuffle",
    "download", "register_envs", "set_index", "drop_duplicates", "appendleft", "discard", "push",
}
PIP = {"pythainlp": "pythainlp", "ale_py": "gymnasium[atari]"}   # ไลบรารีที่ Colab ไม่มีมาให้


def strip_magics(code):
    return "\n".join("pass" if re.match(r"\s*[!%]", line) else line for line in code.split("\n"))


def root_name(node):
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


class Block:
    def __init__(self, code, h2, h3, line):
        self.code, self.h2, self.h3, self.line = code, h2, h3, line
        tree = ast.parse(strip_magics(code))
        self.imports = {}                      # ชื่อ -> ข้อความ import
        binds, loads_before_bind = set(), set()

        def module_scope(node):               # เดินเฉพาะโค้ดที่รันทันทีใน module scope
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    continue
                yield child
                yield from module_scope(child)

        def stmt_binds(stmt):
            out = set()
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(stmt.name)
            for n in [stmt, *module_scope(stmt)]:
                if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                    out.add(n.id)
                elif isinstance(n, (ast.Import, ast.ImportFrom)):
                    for a in n.names:
                        name = (a.asname or a.name).split(".")[0]
                        out.add(name)
                        self.imports[name] = ast.unparse(n)
                elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    out.add(n.name)
                elif isinstance(n, ast.ExceptHandler) and n.name:
                    out.add(n.name)
            return out

        def bound_first(stmt):                # ชื่อที่ถูกผูกก่อนถูกอ่านภายในคำสั่งเดียวกัน
            nodes = [stmt, *module_scope(stmt)]
            if isinstance(stmt, (ast.For, ast.While, ast.If, ast.With, ast.Try, ast.ClassDef)):
                return stmt_binds(stmt)       # คำสั่งประกอบ: ถือว่าตัวแปรในบล็อกถูกกำหนดก่อนใช้
            out = set()
            for n in nodes:
                if isinstance(n, ast.comprehension):
                    out |= {t.id for t in ast.walk(n.target) if isinstance(t, ast.Name)}
                elif isinstance(n, ast.NamedExpr):
                    out.add(n.target.id)
            return out

        for stmt in tree.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                known = binds | bound_first(stmt)
                for n in [stmt, *module_scope(stmt)]:
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in known:
                        loads_before_bind.add(n.id)
                if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id not in binds:
                    loads_before_bind.add(stmt.target.id)
            binds |= stmt_binds(stmt)

        def nested_globals(table):            # ชื่อระดับ global ที่ถูกอ่านในฟังก์ชัน/คลาส/comprehension
            out = set()
            for child in table.get_children():
                for s in child.get_symbols():
                    if s.is_global() and s.is_referenced():
                        out.add(s.get_name())
                out |= nested_globals(child)
            return out

        table = symtable.symtable(strip_magics(code), "<block>", "exec")
        self.defs = binds
        self.ext = (loads_before_bind | (nested_globals(table) - binds)) - BUILTINS
        self.touches = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in MUTATORS:
                self.touches.add(root_name(n.func.value))
            elif isinstance(n, (ast.Assign, ast.AugAssign, ast.Delete)):
                targets = n.targets if not isinstance(n, ast.AugAssign) else [n.target]
                for t in targets:
                    if isinstance(t, (ast.Subscript, ast.Attribute)):
                        self.touches.add(root_name(t))
        self.touches -= {None} | set(self.imports)
        self.modules = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
                       {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}


def parse_module(md, skip_lines):
    blocks, h2, h3, lines, i = [], None, None, md.split("\n"), 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            lang, start, body = line[3:].strip(), i + 1, []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                body.append(lines[i])
                i += 1
            if lang in ("python", "py") and start not in skip_lines:
                blocks.append(Block("\n".join(body), h2, h3, start))
        elif line.startswith("## "):
            h2, h3 = line[3:].strip(), None
        elif line.startswith("### "):
            h3 = line[4:].strip()
        i += 1
    return blocks


def partition(sizes, k):
    """แบ่งลำดับเป็น k ช่วงต่อเนื่อง ให้ช่วงที่ใหญ่ที่สุดเล็กที่สุด (linear partition)"""
    n = len(sizes)
    prefix = [0]
    for s in sizes:
        prefix.append(prefix[-1] + s)
    INF = float("inf")
    cost = [[INF] * (k + 1) for _ in range(n + 1)]
    cut = [[0] * (k + 1) for _ in range(n + 1)]
    cost[0][0] = 0
    for i in range(1, n + 1):
        for j in range(1, min(i, k) + 1):
            for x in range(j - 1, i):
                c = max(cost[x][j - 1], prefix[i] - prefix[x])
                if c < cost[i][j]:
                    cost[i][j], cut[i][j] = c, x
    bounds, i = [], n
    for j in range(k, 0, -1):
        bounds.append((cut[i][j], i))
        i = cut[i][j]
    return bounds[::-1]


def dependencies(blocks, start, end, mode):
    """บล็อกก่อนหน้า (index) ที่ส่วน [start, end) ต้องใช้ และ import ที่ต้องยกมา"""
    if mode == "prefix":
        return list(range(start)), []
    need, have = set(), set()
    for b in blocks[start:end]:
        need |= b.ext - have
        have |= b.defs
    deps, imports = [], []
    for j in range(start - 1, -1, -1):
        b = blocks[j]
        touches = b.touches if mode == "smart" else (b.touches | (b.ext - set(b.imports)))
        code_names = (b.defs - set(b.imports)) | touches
        if code_names & need:
            deps.append(j)
            need = (need - (b.defs - b.ext)) | b.ext
        else:
            for name in sorted(need & set(b.imports)):
                imports.append(b.imports[name])
                need.discard(name)
    return sorted(deps), sorted(set(imports))


def md_cell(text):
    lines = text.split("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in lines[:-1]] + [lines[-1]]}


def code_cell(text):
    cell = md_cell(text.rstrip("\n"))
    cell.update(cell_type="code", execution_count=None, outputs=[])
    return cell


def section_no(title):
    m = re.match(r"(\d+)\.", title or "")
    return m.group(1) if m else None


def build_module(mid, title_th):
    cfg = CONFIG.get("modules", {}).get(mid, {})
    md = (MODULES / f"module-{mid}.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    blocks = parse_module(md, set(cfg.get("skip_lines", [])))
    units = []                                           # [(h2, [block index])]
    for i, b in enumerate(blocks):
        if units and units[-1][0] == b.h2:
            units[-1][1].append(i)
        else:
            units.append((b.h2, [i]))
    k = cfg.get("parts") or (3 if len(blocks) <= 8 else 4 if len(blocks) <= 14 else 5)
    k = min(k, len(units))
    bounds = partition([len(u[1]) for u in units], k)
    fixtures = CONFIG.get("fixtures", {})
    parts = []
    for p, (u0, u1) in enumerate(bounds, 1):
        start, end = units[u0][1][0], units[u1 - 1][1][-1] + 1
        mode = cfg.get("mode", {}).get(str(p), "smart")
        deps, dep_imports = dependencies(blocks, start, end, mode)
        used = [blocks[j] for j in deps] + blocks[start:end]
        all_code = "\n".join(b.code for b in used)
        titles = [units[u][0] for u in range(u0, u1)]
        nos = [n for n in map(section_no, titles) if n]
        label = f"หัวข้อ {nos[0]}" + (f"–{nos[-1]}" if len(nos) > 1 else "") if nos else titles[0]

        cells = [md_cell(
            f"# บทที่ {mid}: {title_th} — โค้ดตัวอย่าง ส่วนที่ {p}/{k}\n\n"
            f"**EN-012-314 ปัญญาประดิษฐ์ (Artificial Intelligence)** · {label}\n\n"
            + "\n".join(f"- {t}" for t in titles) + "\n\n"
            f"Notebook นี้มีเฉพาะโค้ดตัวอย่างของบทเรียน คำอธิบายและการตีความผลอยู่ที่ [{SITE}/module/{mid}]({SITE}/module/{mid}) "
            f"รันจากบนลงล่างได้ทันที (Runtime → Run all) หากต้องการบันทึกการแก้ไขให้เลือก File → Save a copy in Drive")]

        setup = []
        modules = set().union(*(b.modules for b in used))
        pip = sorted({PIP[m] for m in modules if m in PIP and PIP[m].split("[")[0] not in re.sub(r"[^\n]*#[^\n]*", "", "\n".join(re.findall(r"^\s*[!%]pip[^\n]*", all_code, flags=re.M)))})
        if pip:
            setup.append("!pip install -q " + " ".join(f'"{x}"' for x in pip))
        csvs = sorted({f for f in re.findall(r"[\"']([\w\-.]+\.csv)[\"']", all_code) if (DATASETS / f).exists()})
        if csvs:
            setup.append("# ดาวน์โหลดไฟล์ข้อมูลของรายวิชา (ถ้ายังไม่มีในโฟลเดอร์ปัจจุบัน)\nimport os\nimport urllib.request\n\n"
                         f"for name in {csvs!r}:\n    if not os.path.exists(name):\n"
                         f"        urllib.request.urlretrieve(\"{RAW}\" + name, name)\n        print(\"ดาวน์โหลด\", name)")
        for fname, fx in fixtures.items():
            if fname in all_code:
                setup.append("\n".join(fx))
        if dep_imports:
            setup.append("\n".join(dep_imports))
        if setup:
            cells.append(md_cell("## เตรียมสภาพแวดล้อม"))
            cells += [code_cell(s) for s in setup]
        if deps:
            cells.append(md_cell("## โค้ดจากหัวข้อก่อนหน้าที่ส่วนนี้ต้องใช้\n\nรันเซลล์กลุ่มนี้ก่อน (เป็นโค้ดชุดเดียวกับในส่วนก่อนหน้าของบท)"))
            cells += [code_cell(f"# จากหัวข้อ: {blocks[j].h3 or blocks[j].h2}\n{blocks[j].code}") for j in deps]
        h2 = h3 = None
        for b in blocks[start:end]:
            if b.h2 != h2:
                h2, h3 = b.h2, None
                cells.append(md_cell(f"## {h2}"))
            if b.h3 and b.h3 != h3:
                h3 = b.h3
                cells.append(md_cell(f"### {h3}"))
            cells.append(code_cell(b.code))

        name = f"module-{mid}-part{p}.ipynb"
        # notebook ที่ใช้ Keras / TensorFlow / PyTorch ให้ Colab เปิดด้วย GPU T4 (รุ่นที่ใช้ได้ในแผนฟรี)
        gpu = bool(modules & {"tensorflow", "keras", "torch"})
        metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                    "language_info": {"name": "python"}, "colab": {"provenance": []}}
        if gpu:
            metadata["accelerator"] = "GPU"
            metadata["colab"]["gpuType"] = "T4"
        notebook = {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}
        (OUT / name).write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        parts.append({"part": p, "file": name, "label": label, "sections": titles,
                      "codeCells": sum(c["cell_type"] == "code" for c in cells), "gpu": gpu})
        print(f"{name}: {label} | โค้ดของส่วนนี้ {end - start} บล็อก, จากหัวข้อก่อนหน้า {len(deps)} บล็อก ({mode}){' GPU T4' if gpu else ''}")
    return parts


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = (ROOT / "lib" / "modules-data.ts").read_text(encoding="utf-8")
    titles = dict(re.findall(r'id: "(\d+)",\s*week: "[^"]*",\s*titleTh: "([^"]+)"', data))
    only = sys.argv[1:]
    index_path = OUT / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() and only else {}
    for mid in sorted(titles):
        if only and mid not in only:
            continue
        for old in OUT.glob(f"module-{mid}-part*.ipynb"):
            old.unlink()
        index[mid] = build_module(mid, titles[mid])
    index_path.write_text(json.dumps(dict(sorted(index.items())), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
