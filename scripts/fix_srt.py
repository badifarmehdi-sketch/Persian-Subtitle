import re, sys

path = 'translated-142.srt'
raw = open(path, encoding='utf-8').read()
raw = raw.replace('\r\n', '\n')
blocks = [b for b in re.split(r'\n[ \t]*\n', raw.strip()) if b.strip()]

def start_ms(tc):
    m = re.match(r'(\d{2}):(\d{2}):(\d{2}),(\d{3})', tc)
    if not m:
        return None
    h, mi, s, ms = map(int, m.groups())
    return ((h * 60 + mi) * 60 + s) * 1000 + ms

out = []
issues = []
prev = -1
for i, b in enumerate(blocks, 1):
    lines = b.split('\n')
    tc = None
    text = []
    for ln in lines:
        if tc is None and '-->' in ln:
            tc = ln.strip()
            continue
        text.append(ln)
    if text and re.fullmatch(r'\d{1,4}', text[0].strip()):
        text = text[1:]
    while text and text[0].strip() == '':
        text = text[1:]
    if not tc:
        issues.append('block %d: missing timecode, text=%r' % (i, (text[:1] or [''])[0]))
        continue
    st = start_ms(tc)
    if st is None:
        issues.append('block %d: bad timecode %r' % (i, tc))
        continue
    if st < prev:
        issues.append('block %d: non-monotonic timecode %r' % (i, tc))
    prev = st
    out.append('%d\n%s\n%s' % (i, tc, '\n'.join(text)))

print('blocks:', len(blocks), 'written:', len(out))
print('timecodes with -->:', raw.count('-->'))
print('issues:', issues[:40])

if issues:
    print('NOT WRITING, fix issues first')
    sys.exit(1)

open(path, 'w', encoding='utf-8').write('\n\n'.join(out) + '\n')
print('done, cues:', len(out))
