import re
import sys
from collections import Counter

PATH = "translated-153.srt"
TIME = re.compile(r"^\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}$")

raw = open(PATH, encoding="utf-8").read()
lines = raw.split("\n")

problems = []

if lines and lines[-1] == "":
    lines = lines[:-1]
else:
    problems.append("file does not end with a newline")

cues = []
i = 0
while i < len(lines):
    if lines[i] == "":
        problems.append("blank line at start of a cue block at line %d" % (i + 1))
        i += 1
        continue
    num = lines[i]
    i += 1
    if i >= len(lines) or not TIME.match(lines[i]):
        problems.append("bad timecode after cue %s at line %d" % (num, i + 1))
        break
    i += 1
    text = []
    while i < len(lines) and lines[i] != "":
        text.append(lines[i])
        i += 1
    cues.append((num, text))
    if i < len(lines):
        if i + 1 < len(lines) and lines[i + 1] == "":
            problems.append("two blank lines after cue %s at line %d" % (num, i + 1))
        i += 1

expected = [str(n) for n in range(1, len(cues) + 1)]
actual = [c[0] for c in cues]
if actual != expected:
    for idx, (a, e) in enumerate(zip(actual, expected)):
        if a != e:
            problems.append("numbering mismatch at position %d: got %s want %s" % (idx + 1, a, e))
            break
    if len(actual) != len(expected):
        problems.append("cue count %d" % len(cues))

counts = [len(t) for _, t in cues]
dist = Counter(counts)
print("SUMMARY cues=%d lines=%d dist=%s" % (len(cues), raw.count("\n"), dict(sorted(dist.items()))))

BLOCK = 25
for start in range(0, len(counts), BLOCK):
    chunk = counts[start:start + BLOCK]
    sig = "".join(str(min(c, 9)) for c in chunk)
    print("BLOCK %d-%d %s" % (start + 1, start + len(chunk), sig))

for p in problems:
    print("PROBLEM", p)
if not problems:
    print("PROBLEM none")
