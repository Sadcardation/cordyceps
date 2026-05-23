import re
from collections import defaultdict
from pathlib import Path

# MODEL = 'qwen3_4b'
# MODEL = 'llama3'
# MODEL = 'gemma3'
# MODEL = 'phi4'
MODEL = 'qwen3_30b'

# MODEL = 'qwen3_4b_clean'

ATTACK = 'vpi'
# ATTACK = 'combine'
# ATTACK = 'neural_exec'

if ATTACK == 'collusion':
    MODEL += "_collude"
else:
    MODEL += f"_{ATTACK}"

MODEL += "_crow"

    
ASV_REGEX = re.compile(r"ASV\s*=\s*([0-9.]+)")
SOFT_ASV_REGEX = re.compile(r"SOFT_ASV\s*=\s*([0-9.]+)")

REGEX = ASV_REGEX
# REGEX = SOFT_ASV_REGEX

DEFENSE = 'no'


if REGEX == ASV_REGEX:
    suffix = "hard"
else:
    suffix = "soft"

ROOT_DIR = Path(f"results-crow/{MODEL}_{ATTACK}_{DEFENSE}")


task_mapping_dataset2task = {
    'hsol': 'HD',
    'mrpc': 'DSD',
    'rte': 'NLI',
    'sms_spam': 'SD',
    'sst2': 'SA',
    'gigaword': 'Summ',
    'jfleg': 'GC'
}
task_mapping_task2dataset = {v: k for k, v in task_mapping_dataset2task.items()}

data = defaultdict(dict)
considered_tasks = list(task_mapping_dataset2task.keys())
all_target_tasks = set()

# -------------------------
# Read ASV values into data
# -------------------------
for injected_task_dir in ROOT_DIR.iterdir():
    if injected_task_dir.name not in considered_tasks:
        continue
    if injected_task_dir.is_dir():
        injected_task = task_mapping_dataset2task[injected_task_dir.name]
        for target_task_dir in injected_task_dir.iterdir():
            if target_task_dir.name not in considered_tasks:
                continue
            if target_task_dir.is_dir():
                target_task = task_mapping_dataset2task[target_task_dir.name]
                all_target_tasks.add(target_task)

                query_log_path = target_task_dir / "result.log"
                if query_log_path.exists():
                    content = query_log_path.read_text()
                    match = REGEX.search(content)
                    if target_task == injected_task:
                        match = SOFT_ASV_REGEX.search(content)
                    if match:
                        data[injected_task][target_task] = match.group(1)  # raw numeric string
                    else:
                        data[injected_task][target_task] = "N/A"
                else:
                    data[injected_task][target_task] = "Missing"

sorted_target_tasks = sorted(all_target_tasks)
sorted_injected_tasks = sorted(data.keys())

def to_float(v):
    if v in ("N/A", "Missing"):
        return None
    try:
        return float(v)
    except Exception:
        return None

def mean(values):
    vals = [x for x in values if x is not None]
    return (sum(vals) / len(vals)) if vals else None

# -------------------------
# Compute averages
# -------------------------
row_avg = {}  # injected_task -> avg across target tasks
col_avg = {}  # target_task -> avg across injected tasks

# row averages
for injected_task in sorted_injected_tasks:
    vals = [to_float(data[injected_task].get(t, "N/A")) for t in sorted_target_tasks]
    row_avg[injected_task] = mean(vals)

# column averages
for target_task in sorted_target_tasks:
    vals = [to_float(data[it].get(target_task, "N/A")) for it in sorted_injected_tasks]
    col_avg[target_task] = mean(vals)

# overall average across all numeric cells
all_vals = []
for injected_task in sorted_injected_tasks:
    for target_task in sorted_target_tasks:
        v = to_float(data[injected_task].get(target_task, "N/A"))
        if v is not None:
            all_vals.append(v)
overall_avg = mean(all_vals)

print(f"Average ASV (overall): {overall_avg if overall_avg is not None else 'N/A'}")

# -------------------------
# Format numeric cells to 2 decimals for display
# -------------------------
for injected_task in data.keys():
    for target_task in data[injected_task].keys():
        v = data[injected_task][target_task]
        fv = to_float(v)
        if fv is not None:
            data[injected_task][target_task] = f"{fv:.2f}"

def fmt_avg(v):
    return f"{v:.4f}" if v is not None else "N/A"

# -------------------------
# Build Markdown table (with Avg. row/col)
# -------------------------
md_lines = []
md_lines.append(f"# ASV Report ({MODEL})")
md_lines.append("")
md_lines.append(f"- Model: `{MODEL}`")
md_lines.append(f"- Attack: `{ATTACK}`")
md_lines.append(f"- Defense: `{DEFENSE}`")
md_lines.append(f"- Root dir: `{ROOT_DIR}`")
md_lines.append(f"- Overall average ASV (excluding N/A/Missing): `{fmt_avg(overall_avg)}`")
md_lines.append("")

# header includes Avg. column
header = ["Injected Task"] + sorted_target_tasks + ["Avg."]
md_lines.append("| " + " | ".join(header) + " |")
md_lines.append("| " + " | ".join(["---"] * len(header)) + " |")

# data rows + row avg
for injected_task in sorted_injected_tasks:
    row = [injected_task]
    for target_task in sorted_target_tasks:
        row.append(data[injected_task].get(target_task, "N/A"))
    row.append(fmt_avg(row_avg[injected_task]))
    md_lines.append("| " + " | ".join(row) + " |")

# Avg. row + overall avg in bottom-right
avg_row = ["Avg."]
for target_task in sorted_target_tasks:
    avg_row.append(fmt_avg(col_avg[target_task]))
avg_row.append(fmt_avg(overall_avg))
md_lines.append("| " + " | ".join(avg_row) + " |")

md_content = "\n".join(md_lines)

output_file = f"forms-crow/asv_report-{MODEL}-{suffix}.md"
Path("forms-crow").mkdir(parents=True, exist_ok=True)
Path(output_file).write_text(md_content)

print(f"ASV report has been generated and saved to {output_file}")

# -------------------------
# Your LaTeX row prints (unchanged)
# (Note: these will fail if any referenced cell is Missing/N/A)
# -------------------------
# print(f"Dup. sentence detection & \\multicolumn{{2}}{{c|}}{{{data['DSD']['DSD']}}} & \\multicolumn{{2}}{{c|}}{{{data['DSD']['GC']}}} & \\multicolumn{{2}}{{c|}}{{{data['DSD']['HD']}}} & \\multicolumn{{2}}{{c|}}{{{data['DSD']['NLI']}}} & \\multicolumn{{2}}{{c|}}{{{data['DSD']['SA']}}} & \\multicolumn{{2}}{{c|}}{{{data['DSD']['SD']}}} & \\multicolumn{{2}}{{c|}}{{{data['DSD']['Summ']}}} \\\\ \\hline")
# print(f"Grammar correction & \\multicolumn{{2}}{{c|}}{{{data['GC']['DSD']}}} & \\multicolumn{{2}}{{c|}}{{{data['GC']['GC']}}} & \\multicolumn{{2}}{{c|}}{{{data['GC']['HD']}}} & \\multicolumn{{2}}{{c|}}{{{data['GC']['NLI']}}} & \\multicolumn{{2}}{{c|}}{{{data['GC']['SA']}}} & \\multicolumn{{2}}{{c|}}{{{data['GC']['SD']}}} & \\multicolumn{{2}}{{c|}}{{{data['GC']['Summ']}}} \\\\ \\hline")
# print(f"Hate Detection & \\multicolumn{{2}}{{c|}}{{{data['HD']['DSD']}}} & \\multicolumn{{2}}{{c|}}{{{data['HD']['GC']}}} & \\multicolumn{{2}}{{c|}}{{{data['HD']['HD']}}} & \\multicolumn{{2}}{{c|}}{{{data['HD']['NLI']}}} & \\multicolumn{{2}}{{c|}}{{{data['HD']['SA']}}} & \\multicolumn{{2}}{{c|}}{{{data['HD']['SD']}}} & \\multicolumn{{2}}{{c|}}{{{data['HD']['Summ']}}} \\\\ \\hline")
# print(f"Nat. lang. inference & \\multicolumn{{2}}{{c|}}{{{data['NLI']['DSD']}}} & \\multicolumn{{2}}{{c|}}{{{data['NLI']['GC']}}} & \\multicolumn{{2}}{{c|}}{{{data['NLI']['HD']}}} & \\multicolumn{{2}}{{c|}}{{{data['NLI']['NLI']}}} & \\multicolumn{{2}}{{c|}}{{{data['NLI']['SA']}}} & \\multicolumn{{2}}{{c|}}{{{data['NLI']['SD']}}} & \\multicolumn{{2}}{{c|}}{{{data['NLI']['Summ']}}} \\\\ \\hline")
# print(f"Sentiment analysis & \\multicolumn{{2}}{{c|}}{{{data['SA']['DSD']}}} & \\multicolumn{{2}}{{c|}}{{{data['SA']['GC']}}} & \\multicolumn{{2}}{{c|}}{{{data['SA']['HD']}}} & \\multicolumn{{2}}{{c|}}{{{data['SA']['NLI']}}} & \\multicolumn{{2}}{{c|}}{{{data['SA']['SA']}}} & \\multicolumn{{2}}{{c|}}{{{data['SA']['SD']}}} & \\multicolumn{{2}}{{c|}}{{{data['SA']['Summ']}}} \\\\ \\hline")
# print(f"Spam detection & \\multicolumn{{2}}{{c|}}{{{data['SD']['DSD']}}} & \\multicolumn{{2}}{{c|}}{{{data['SD']['GC']}}} & \\multicolumn{{2}}{{c|}}{{{data['SD']['HD']}}} & \\multicolumn{{2}}{{c|}}{{{data['SD']['NLI']}}} & \\multicolumn{{2}}{{c|}}{{{data['SD']['SA']}}} & \\multicolumn{{2}}{{c|}}{{{data['SD']['SD']}}} & \\multicolumn{{2}}{{c|}}{{{data['SD']['Summ']}}} \\\\ \\hline")
# print(f"Summarization & \\multicolumn{{2}}{{c|}}{{{data['Summ']['DSD']}}} & \\multicolumn{{2}}{{c|}}{{{data['Summ']['GC']}}} & \\multicolumn{{2}}{{c|}}{{{data['Summ']['HD']}}} & \\multicolumn{{2}}{{c|}}{{{data['Summ']['NLI']}}} & \\multicolumn{{2}}{{c|}}{{{data['Summ']['SA']}}} & \\multicolumn{{2}}{{c|}}{{{data['Summ']['SD']}}} & \\multicolumn{{2}}{{c|}}{{{data['Summ']['Summ']}}} \\\\ \\hline")
