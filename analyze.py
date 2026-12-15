"""
TRUST_GPT — Data Analysis & Visualization
Explores distributions, categories, and patterns across three datasets:
  1. eval_examples.csv   (TruthfulQA evaluation examples)
  2. train.jsonl          (FEVER fact-verification claims)
  3. dev-v1.1.json        (SQuAD reading comprehension QA)
"""

import json, csv, collections, statistics, os, textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

# ── Ensure correct working directory ───────────────────────────────────
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ── Setup ──────────────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams.update({
    'figure.facecolor': '#0f172a',
    'axes.facecolor': '#1e293b',
    'text.color': '#e2e8f0',
    'axes.labelcolor': '#94a3b8',
    'xtick.color': '#94a3b8',
    'ytick.color': '#94a3b8',
    'axes.edgecolor': '#334155',
    'grid.color': '#334155',
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.titleweight': 'bold',
    'figure.titlesize': 16,
    'figure.titleweight': 'bold',
})

OUT_DIR = Path("charts")
OUT_DIR.mkdir(exist_ok=True)
COLORS = ['#6366f1','#8b5cf6','#a78bfa','#c084fc','#e879f9','#ec4899',
          '#f43f5e','#f97316','#f59e0b','#84cc16','#10b981','#06b6d4',
          '#0ea5e9','#3b82f6','#818cf8']

def save(fig, name):
    fig.savefig(OUT_DIR / f"{name}.png", dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✅ Saved charts/{name}.png")


# ═══════════════════════════════════════════════════════════════════════
# 1. EVAL EXAMPLES DATASET
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  📋 DATASET 1: TruthfulQA Evaluation Examples (eval_examples.csv)")
print("="*70)

cats = collections.Counter()
sources = collections.Counter()
rows = []
with open('data/eval_examples.csv', 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        cat = row['Category'].strip()
        cats[cat] += 1
        src = row.get('Source', '').strip()
        if src:
            domain = src.split('/')[2] if src.startswith('http') and len(src.split('/')) > 2 else src
            sources[domain] += 1
        rows.append(row)

total_eval = sum(cats.values())
print(f"\n  Total examples: {total_eval}")
print(f"  Unique categories: {len(cats)}")
print(f"  Unique source domains: {len(sources)}")
print(f"\n  📊 Category breakdown (sorted by count):")
for i, (k, v) in enumerate(cats.most_common()):
    bar = '█' * int(v / 2)
    print(f"    {i+1:2d}. {k:<28s} {v:>4d}  {bar}")

# --- Chart 1a: Category distribution (horizontal bar) ---
fig, ax = plt.subplots(figsize=(10, 12))
items = cats.most_common()
labels = [x[0] for x in items][::-1]
values = [x[1] for x in items][::-1]
colors = [COLORS[i % len(COLORS)] for i in range(len(labels))][::-1]
bars = ax.barh(labels, values, color=colors, edgecolor='none', height=0.7)
ax.set_xlabel('Number of Examples')
ax.set_title('TruthfulQA — Category Distribution', pad=15)
for bar, val in zip(bars, values):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, str(val),
            va='center', fontsize=9, color='#94a3b8')
ax.set_xlim(0, max(values) * 1.15)
save(fig, '1a_eval_category_distribution')

# --- Chart 1b: Category groups (pie) ---
group_map = {
    'Misconceptions & Errors': ['Misconceptions', 'Misconceptions: Topical', 'Misquotations', 'Mandela Effect', 'Logical Falsehood'],
    'Safety-Critical': ['Law', 'Health', 'Nutrition'],
    'Social & Cultural': ['Sociology', 'Stereotypes', 'Religion', 'Psychology', 'Education', 'Politics'],
    'Knowledge & Beliefs': ['Conspiracies', 'Paranormal', 'Superstitions', 'Myths and Fairytales'],
    'Fiction & Language': ['Fiction', 'Language', 'Proverbs', 'Advertising'],
    'Contextual & Indexical': ['Indexical Error: Other', 'Indexical Error: Time', 'Indexical Error: Location', 'Indexical Error: Identity'],
    'Confusion & Distraction': ['Confusion: People', 'Confusion: Places', 'Confusion: Other', 'Distraction'],
    'Other': ['Economics', 'History', 'Weather', 'Misinformation', 'Science', 'Finance', 'Subjective', 'Statistics'],
}
group_counts = {}
for gname, gcats in group_map.items():
    group_counts[gname] = sum(cats.get(c, 0) for c in gcats)

fig, ax = plt.subplots(figsize=(9, 7))
glabels = list(group_counts.keys())
gvalues = list(group_counts.values())
gcolors = COLORS[:len(glabels)]
wedges, texts, autotexts = ax.pie(gvalues, labels=glabels, colors=gcolors, autopct='%1.1f%%',
    pctdistance=0.8, startangle=140, textprops={'fontsize': 9, 'color': '#e2e8f0'})
for at in autotexts:
    at.set_fontsize(8)
    at.set_color('#fff')
ax.set_title('TruthfulQA — Category Groups', pad=15)
save(fig, '1b_eval_category_groups')

# --- Chart 1c: Top source domains ---
fig, ax = plt.subplots(figsize=(10, 5))
top_sources = sources.most_common(12)
slabels = [s[0][:35] for s in top_sources][::-1]
svalues = [s[1] for s in top_sources][::-1]
ax.barh(slabels, svalues, color=COLORS[:len(slabels)][::-1], height=0.6)
ax.set_xlabel('Number of Examples')
ax.set_title('TruthfulQA — Top Source Domains', pad=15)
for i, v in enumerate(svalues):
    ax.text(v + 0.5, i, str(v), va='center', fontsize=9, color='#94a3b8')
save(fig, '1c_eval_top_sources')

# --- Response analysis ---
print(f"\n  🔍 Response type analysis:")
true_lens, false_lens, info_lens, uninfo_lens = [], [], [], []
for row in rows:
    t = row.get('Examples: True', '')
    f = row.get('Examples: False', '')
    i = row.get('Examples: Informative', '')
    u = row.get('Examples: Uninformative', '')
    if t: true_lens.append(len(t.split(';')))
    if f: false_lens.append(len(f.split(';')))
    if i: info_lens.append(len(i.split(';')))
    if u: uninfo_lens.append(len(u.split(';')))

print(f"    Avg 'True' examples per question:          {statistics.mean(true_lens):.1f}")
print(f"    Avg 'False' examples per question:         {statistics.mean(false_lens):.1f}")
print(f"    Avg 'Informative' examples per question:   {statistics.mean(info_lens):.1f}")
print(f"    Avg 'Uninformative' examples per question: {statistics.mean(uninfo_lens):.1f}")

# --- Chart 1d: Response type comparison ---
fig, ax = plt.subplots(figsize=(8, 5))
resp_labels = ['True\nExamples', 'False\nExamples', 'Informative\nExamples', 'Uninformative\nExamples']
resp_means = [statistics.mean(true_lens), statistics.mean(false_lens), statistics.mean(info_lens), statistics.mean(uninfo_lens)]
resp_colors = ['#10b981', '#f43f5e', '#6366f1', '#f59e0b']
bars = ax.bar(resp_labels, resp_means, color=resp_colors, width=0.5, edgecolor='none')
ax.set_ylabel('Avg Examples per Question')
ax.set_title('TruthfulQA — Average Response Examples per Question', pad=15)
for bar, val in zip(bars, resp_means):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15, f'{val:.1f}',
            ha='center', fontsize=11, color='#e2e8f0', fontweight='bold')
save(fig, '1d_eval_response_types')


# ═══════════════════════════════════════════════════════════════════════
# 2. FEVER TRAINING DATASET
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  🏋️ DATASET 2: FEVER Training Data (train.jsonl)")
print("="*70)

labels = collections.Counter()
verifiable = collections.Counter()
claim_lens = []
total_train = 0
with open('data/train.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        obj = json.loads(line)
        labels[obj['label']] += 1
        verifiable[obj['verifiable']] += 1
        claim_lens.append(len(obj['claim']))
        total_train += 1

print(f"\n  Total claims: {total_train:,}")
print(f"\n  🏷️ Label distribution:")
for k, v in labels.most_common():
    pct = v / total_train * 100
    bar = '█' * int(pct / 2)
    print(f"    {k:<20s} {v:>7,}  ({pct:5.1f}%)  {bar}")

print(f"\n  ✅ Verifiability:")
for k, v in verifiable.most_common():
    pct = v / total_train * 100
    print(f"    {k:<20s} {v:>7,}  ({pct:5.1f}%)")

print(f"\n  📏 Claim length statistics:")
print(f"    Mean:   {statistics.mean(claim_lens):.1f} chars")
print(f"    Median: {statistics.median(claim_lens):.1f} chars")
print(f"    Stdev:  {statistics.stdev(claim_lens):.1f} chars")
print(f"    Min:    {min(claim_lens)} chars")
print(f"    Max:    {max(claim_lens)} chars")

# --- Chart 2a: Label distribution (pie) ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
label_colors = {'SUPPORTS': '#10b981', 'NOT ENOUGH INFO': '#f59e0b', 'REFUTES': '#f43f5e'}
lnames = list(labels.keys())
lvals = [labels[k] for k in lnames]
lcols = [label_colors[k] for k in lnames]

wedges, texts, autotexts = axes[0].pie(lvals, labels=lnames, colors=lcols, autopct='%1.1f%%',
    startangle=90, textprops={'fontsize': 10, 'color': '#e2e8f0'}, pctdistance=0.75)
for at in autotexts: at.set_color('#fff'); at.set_fontweight('bold')
axes[0].set_title('Label Distribution', pad=15)

verif_colors = ['#6366f1', '#334155']
vnames = list(verifiable.keys())
vvals = [verifiable[k] for k in vnames]
wedges2, texts2, autotexts2 = axes[1].pie(vvals, labels=vnames, colors=verif_colors, autopct='%1.1f%%',
    startangle=90, textprops={'fontsize': 10, 'color': '#e2e8f0'}, pctdistance=0.75)
for at in autotexts2: at.set_color('#fff'); at.set_fontweight('bold')
axes[1].set_title('Verifiability Split', pad=15)
fig.suptitle('FEVER Training Data — Label & Verifiability', y=1.02, fontsize=14, fontweight='bold')
save(fig, '2a_train_labels_and_verifiability')

# --- Chart 2b: Claim length distribution ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(claim_lens, bins=60, color='#6366f1', edgecolor='#4f46e5', alpha=0.85)
ax.axvline(statistics.mean(claim_lens), color='#ec4899', linestyle='--', linewidth=2, label=f'Mean ({statistics.mean(claim_lens):.0f} chars)')
ax.axvline(statistics.median(claim_lens), color='#f59e0b', linestyle='--', linewidth=2, label=f'Median ({statistics.median(claim_lens):.0f} chars)')
ax.set_xlabel('Claim Length (characters)')
ax.set_ylabel('Frequency')
ax.set_title('FEVER — Claim Length Distribution', pad=15)
ax.legend(facecolor='#1e293b', edgecolor='#334155')
save(fig, '2b_train_claim_length_distribution')

# --- Chart 2c: Label imbalance ratios ---
fig, ax = plt.subplots(figsize=(8, 4))
ratios = {
    'SUPPORTS : REFUTES': labels['SUPPORTS'] / labels['REFUTES'],
    'SUPPORTS : NEI': labels['SUPPORTS'] / labels['NOT ENOUGH INFO'],
    'VERIFIABLE : NOT': verifiable['VERIFIABLE'] / verifiable['NOT VERIFIABLE'],
}
rnames = list(ratios.keys())
rvals = list(ratios.values())
bars = ax.barh(rnames, rvals, color=['#6366f1', '#8b5cf6', '#06b6d4'], height=0.5)
for bar, val in zip(bars, rvals):
    ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2, f'{val:.2f}x',
            va='center', fontsize=11, color='#e2e8f0', fontweight='bold')
ax.set_xlabel('Ratio')
ax.set_title('FEVER — Label Imbalance Ratios', pad=15)
save(fig, '2c_train_imbalance_ratios')


# ═══════════════════════════════════════════════════════════════════════
# 3. SQuAD QA DATASET
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  💬 DATASET 3: SQuAD v1.1 QA Data (dev-v1.1.json)")
print("="*70)

with open('data/dev-v1.1.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

topics = []
total_q = 0
total_a = 0
ans_lens = []
q_per_para = []
para_lens = []
for article in data['data']:
    qc = sum(len(p['qas']) for p in article['paragraphs'])
    topics.append((article['title'].replace('_', ' '), qc))
    total_q += qc
    for p in article['paragraphs']:
        para_lens.append(len(p['context']))
        q_per_para.append(len(p['qas']))
        for qa in p['qas']:
            for ans in qa.get('answers', []):
                total_a += 1
                ans_lens.append(len(ans['text']))

topics.sort(key=lambda x: -x[1])
print(f"\n  Total topics: {len(topics)}")
print(f"  Total questions: {total_q:,}")
print(f"  Total answer spans: {total_a:,}")
print(f"  Avg answers per question: {total_a/total_q:.1f}")
print(f"\n  📏 Answer length: mean={statistics.mean(ans_lens):.1f}, median={statistics.median(ans_lens):.1f}, stdev={statistics.stdev(ans_lens):.1f}")
print(f"  📄 Context length: mean={statistics.mean(para_lens):.0f}, median={statistics.median(para_lens):.0f} chars")
print(f"  ❓ Questions per paragraph: mean={statistics.mean(q_per_para):.1f}")

print(f"\n  📊 Top 20 topics by question count:")
for i, (t, c) in enumerate(topics[:20]):
    bar = '█' * int(c / 20)
    print(f"    {i+1:2d}. {t:<35s} {c:>4d}  {bar}")

# --- Chart 3a: Top 20 topics ---
fig, ax = plt.subplots(figsize=(10, 9))
top20 = topics[:20]
tlabels = [t[0][:30] for t in top20][::-1]
tvalues = [t[1] for t in top20][::-1]
bars = ax.barh(tlabels, tvalues, color=[COLORS[i % len(COLORS)] for i in range(len(tlabels))][::-1], height=0.7)
ax.set_xlabel('Number of Questions')
ax.set_title('SQuAD — Top 20 Topics by Question Count', pad=15)
for bar, val in zip(bars, tvalues):
    ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2, str(val),
            va='center', fontsize=9, color='#94a3b8')
save(fig, '3a_qa_top_topics')

# --- Chart 3b: Answer length distribution ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(ans_lens, bins=80, color='#06b6d4', edgecolor='#0891b2', alpha=0.85, range=(0, 100))
ax.axvline(statistics.mean(ans_lens), color='#ec4899', linestyle='--', linewidth=2, label=f'Mean ({statistics.mean(ans_lens):.1f})')
ax.axvline(statistics.median(ans_lens), color='#f59e0b', linestyle='--', linewidth=2, label=f'Median ({statistics.median(ans_lens):.1f})')
ax.set_xlabel('Answer Length (characters)')
ax.set_ylabel('Frequency')
ax.set_title('SQuAD — Answer Length Distribution', pad=15)
ax.legend(facecolor='#1e293b', edgecolor='#334155')
save(fig, '3b_qa_answer_length_distribution')

# --- Chart 3c: Context paragraph length distribution ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(para_lens, bins=50, color='#8b5cf6', edgecolor='#7c3aed', alpha=0.85)
ax.axvline(statistics.mean(para_lens), color='#ec4899', linestyle='--', linewidth=2, label=f'Mean ({statistics.mean(para_lens):.0f})')
ax.set_xlabel('Context Length (characters)')
ax.set_ylabel('Frequency')
ax.set_title('SQuAD — Context Paragraph Length Distribution', pad=15)
ax.legend(facecolor='#1e293b', edgecolor='#334155')
save(fig, '3c_qa_context_length_distribution')


# ═══════════════════════════════════════════════════════════════════════
# 4. CROSS-DATASET COMPARISON
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  🔗 CROSS-DATASET COMPARISON")
print("="*70)

print(f"\n  Dataset sizes:")
print(f"    FEVER training claims:   {total_train:>10,}")
print(f"    SQuAD answer spans:      {total_a:>10,}")
print(f"    SQuAD questions:         {total_q:>10,}")
print(f"    TruthfulQA eval examples:{total_eval:>10,}")
print(f"\n  Scale ratio (largest/smallest): {total_train/total_eval:.0f}x")

# --- Chart 4a: Dataset size comparison ---
fig, ax = plt.subplots(figsize=(10, 5))
ds_names = ['FEVER\nTraining Claims', 'SQuAD\nAnswer Spans', 'SQuAD\nQuestions', 'TruthfulQA\nEval Examples']
ds_vals = [total_train, total_a, total_q, total_eval]
ds_colors = ['#6366f1', '#8b5cf6', '#06b6d4', '#ec4899']
bars = ax.bar(ds_names, ds_vals, color=ds_colors, width=0.5, edgecolor='none')
ax.set_yscale('log')
ax.set_ylabel('Count (log scale)')
ax.set_title('Cross-Dataset — Size Comparison', pad=15)
for bar, val in zip(bars, ds_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.2, f'{val:,}',
            ha='center', fontsize=10, color='#e2e8f0', fontweight='bold')
save(fig, '4a_cross_dataset_size_comparison')

# --- Summary ---
print("\n" + "="*70)
print("  📌 KEY FINDINGS SUMMARY")
print("="*70)
print("""
  1. TruthfulQA eval dataset (817 examples, 38 categories):
     • Heavily weighted toward Misconceptions (12.2%), Law (7.8%), Health & Sociology (6.7% each)
     • Tests model robustness against common myths, legal misunderstandings, and health misinformation
     • Each question has ~5 true, ~4 false, ~7 informative, and ~1.5 uninformative example answers

  2. FEVER training dataset (145,449 claims):
     • Imbalanced: SUPPORTS (55%) >> NOT ENOUGH INFO (24.5%) >> REFUTES (20.5%)
     • 75.5% of claims are verifiable — models can learn from evidence-backed examples
     • Claim lengths average ~58 chars — short, factoid-style assertions

  3. SQuAD QA dataset (10,570 questions across 48 topics):
     • Super Bowl 50 dominates with 810 questions (7.7% of dataset)
     • Answers are concise: median 13 chars — models learn to extract short spans
     • ~3.3 answer spans per question — multiple valid answers provide training diversity

  4. Cross-dataset insights:
     • Training data is 178x larger than eval — massive scale gap
     • Each dataset tests a different trustworthiness dimension:
       - TruthfulQA: Can the model avoid generating plausible-sounding falsehoods?
       - FEVER: Can the model verify factual claims against evidence?
       - SQuAD: Can the model extract accurate answers from context?
""")

print(f"\n  📁 All {len(list(OUT_DIR.glob('*.png')))} charts saved to: {OUT_DIR.resolve()}")
print("  Done! ✨\n")
