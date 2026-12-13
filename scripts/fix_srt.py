import re

path = 'translated-142.srt'
raw = open(path, encoding='utf-8').read().replace('\r\n', '\n')
blocks = [b for b in re.split(r'\n[ \t]*\n', raw.strip()) if b.strip()]

def start_ms(tc):
    m = re.match(r'(\d{2}):(\d{2}):(\d{2}),(\d{3})', tc)
    if not m:
        return None
    h, mi, s, ms = map(int, m.groups())
    return ((h * 60 + mi) * 60 + s) * 1000 + ms

def show(tag, i, lines):
    print('=== %s block %d (%d lines)' % (tag, i, len(lines)))
    for ln in lines:
        print('   |' + ln)

prev = None
prev_i = None
prev_tc = None
for i, b in enumerate(blocks, 1):
    lines = b.split('\n')
    tcs = [ln for ln in lines if '-->' in ln]
    if len(tcs) > 1:
        show('MULTI-TC', i, lines)
    if not tcs:
        show('NO-TC', i, lines)
        continue
    tc = tcs[0].strip()
    st = start_ms(tc)
    if st is None:
        show('BAD-TC', i, lines)
        continue
    if prev is not None and st < prev:
        show('BACKWARDS (previous block %d = %r)' % (prev_i, prev_tc), i, lines)
    prev, prev_i, prev_tc = st, i, tc

print('blocks:', len(blocks), 'arrow lines:', raw.count('-->'))


print('DIAGNOSTIC RUN: not writing')
raise SystemExit(1)
