import re
from collections import Counter

PATH = "translated-159.srt"
TIME = re.compile(r"^\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}$")

raw = open(PATH, encoding="utf-8").read()
lines = raw.split("\n")
problems = []

if lines and lines[-1] == "":
    lines = lines[:-1]
else:
    problems.append("file does not end with a newline")

for i, line in enumerate(lines):
    if line.isdigit() and i > 0 and lines[i - 1] != "":
        problems.append("MISSINGBLANK before cue at line %d (%s)" % (i + 1, line))

for i, line in enumerate(lines):
    if line == "" and i + 1 < len(lines) and lines[i + 1] == "":
        problems.append("DOUBLEBLANK at line %d" % (i + 1))

cues = []
i = 0
while i < len(lines):
    if lines[i].isdigit() and i + 1 < len(lines) and TIME.match(lines[i + 1]):
        num = lines[i]
        i += 2
        text = []
        while i < len(lines) and lines[i] != "":
            text.append(lines[i])
            i += 1
        cues.append((num, text))
    else:
        i += 1

nums = [line for line in lines if line.isdigit()]
counts_list = [len(t) for _, t in cues]
print("SUMMARY cues=%d lines=%d nums=%d dist=%s" % (len(cues), raw.count("\n"), len(nums), dict(sorted(Counter(counts_list).items()))))

BLOCK = 25
for start in range(0, len(counts_list), BLOCK):
    chunk = counts_list[start:start + BLOCK]
    sig = "".join(str(min(c, 9)) for c in chunk)
    print("DETAIL %d-%d %s twos=%d" % (start + 1, start + len(chunk), sig, sum(1 for c in chunk if c > 1)))

for p in problems:
    print("PROBLEM", p)
if not problems:
    print("PROBLEM none")
