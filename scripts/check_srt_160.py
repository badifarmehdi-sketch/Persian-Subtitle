import re
from collections import Counter

PATH = "translated-160.srt"

data = open(PATH, encoding="utf-8").read()
lines = data.split("\n")
while lines and lines[-1] == "":
    lines.pop()

print("lines:", len(lines))

blocks = []
cur = []
for i, line in enumerate(lines):
    if line.strip() == "":
        if cur:
            blocks.append(cur)
            cur = []
    else:
        cur.append((i + 1, line))
if cur:
    blocks.append(cur)

print("blocks:", len(blocks))

errs = 0
tc_re = re.compile(r"^\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}$")

for bi, b in enumerate(blocks):
    if b[0][1] != str(bi + 1):
        print("BADNUMBER block", bi + 1, "has", b[0][1])
        errs += 1
    if len(b) < 3:
        print("SHORT block", bi + 1, "lines", len(b))
        errs += 1
        continue
    if not tc_re.match(b[1][1]):
        print("BADTIME block", bi + 1, repr(b[1][1]))
        errs += 1

for i in range(len(lines) - 1):
    if lines[i].strip() == "" and lines[i + 1].strip() == "":
        print("DOUBLEBLANK at line", i + 1)
        errs += 1

for i, line in enumerate(lines):
    if re.match(r"^\d+$", line) and i > 0 and lines[i - 1].strip() != "":
        print("MISSINGBLANK before cue", line, "at line", i + 1)
        errs += 1

counts = Counter(len(b) - 2 for b in blocks)
print("textline counts:", sorted(counts.items()))
print("long cues:", [i + 1 for i, b in enumerate(blocks) if len(b) - 2 > 2])
print("empty cues:", [i + 1 for i, b in enumerate(blocks) if len(b) - 2 < 1])

print("errors:", errs)
