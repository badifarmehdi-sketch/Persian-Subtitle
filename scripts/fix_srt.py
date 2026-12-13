import re, sys

path = 'translated-142.srt'
raw = open(path, encoding='utf-8').read().replace('\r\n', '\n')
blocks = [b for b in re.split(r'\n[ \t]*\n', raw.strip()) if b.strip()]

TC = re.compile(r'^(\d{2}):(\d{2}):(\d{2}),(\d{3})[ \t]*-->[ \t]*(\d{2}):(\d{2}):(\d{2}),(\d{3})$')
NUM = re.compile(r'^\s*\d{1,5}\s*$')

def to_ms(g):
    h, mi, s, ms = (int(x) for x in g)
    return ((h * 60 + mi) * 60 + s) * 1000 + ms

def fmt(ms):
    h, r = divmod(ms, 3600000)
    mi, r = divmod(r, 60000)
    s, ms = divmod(r, 1000)
    return '%02d:%02d:%02d,%03d' % (h, mi, s, ms)

problems = []
cues = []

for i, b in enumerate(blocks, 1):
    lines = b.split('\n')
    arrows = [j for j, l in enumerate(lines) if '-->' in l]
    if len(arrows) == 1:
        cues.append(lines)
    elif len(arrows) == 2:
        k = arrows[1] - 1
        while k > arrows[0] and not NUM.match(lines[k]):
            k -= 1
        if k == arrows[0] or not NUM.match(lines[k]):
            problems.append('block %d: cannot split second timecode at %r' % (i, lines))
            continue
        first = lines[:k]
        while first and not first[-1].strip():
            first.pop()
        print('split block %d at %r' % (i, lines[k].strip()))
        cues.append(first)
        cues.append(lines[k:])
    else:
        problems.append('block %d: %d timecode lines' % (i, len(arrows)))

prev = -1
shifted = 0
out = []
nums = []

for i, lines in enumerate(cues, 1):
    ti = next(j for j, l in enumerate(lines) if '-->' in l)
    m = TC.match(lines[ti].strip())
    if not m:
        problems.append('cue %d: bad timecode %r' % (i, lines[ti]))
        continue
    st = to_ms(m.groups()[:4])
    en = to_ms(m.groups()[4:])
    while st < prev:
        st += 3600000
        en += 3600000
        shifted += 1
    if en <= st:
        problems.append('cue %d: end <= start %r' % (i, lines[ti]))
    prev = st
    body = lines[:ti] + lines[ti + 1:]
    if body and NUM.match(body[0]):
        nums.append(body[0].strip())
        body = body[1:]
    else:
        problems.append('cue %d: no cue number, first body line %r' % (i, (body[:1] or [''])[0]))
    while body and not body[0].strip():
        body.pop(0)
    while body and not body[-1].strip():
        body.pop()
    out.append('%d\n%s --> %s\n%s' % (i, fmt(st), fmt(en), '\n'.join(body)))

for a, b in zip(nums, nums[1:]):
    if int(b) != int(a) + 1:
        print('number gap: %s -> %s' % (a, b))
print('cue numbers: %s..%s collected %d' % (nums[0] if nums else '-', nums[-1] if nums else '-', len(nums)))

print('blocks:', len(blocks), 'cues:', len(out))
print('hours added:', shifted)
print('problems:', problems[:20])
print('first cue:', out[0].replace('\n', ' | '))
print('last cue:', out[-1].replace('\n', ' | '))

if problems:
    print('NOT WRITING')
    sys.exit(1)

open(path, 'w', encoding='utf-8').write('\n\n'.join(out) + '\n')
print('written cues:', len(out))
