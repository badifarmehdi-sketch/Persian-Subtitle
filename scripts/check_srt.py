import re, sys

path = 'translated-145.srt'
raw = open(path, encoding='utf-8').read().replace('\r\n', '\n')
blocks = [b for b in re.split(r'\n[ \t]*\n', raw.strip()) if b.strip()]

TC = re.compile(r'^(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2}):(\d{2}):(\d{2}),(\d{3})$')

def ms(g):
    h, mi, s, m = (int(x) for x in g)
    return ((h * 60 + mi) * 60 + s) * 1000 + m

prev = -1
nums = []
total_text = 0
for i, b in enumerate(blocks, 1):
    lines = b.split('\n')
    if len(lines) < 2:
        print('short block %d: %r' % (i, lines))
        continue
    if not re.fullmatch(r'\d+', lines[0].strip()):
        print('block %d has no number line, first=%r' % (i, lines[0]))
        continue
    nums.append(int(lines[0].strip()))
    if not TC.match(lines[1].strip()):
        print('block %d bad timecode %r' % (i, lines[1]))
        continue
    st = ms(TC.match(lines[1].strip()).groups()[:4])
    if st < prev:
        print('backwards at block %d: %r' % (i, lines[1]))
    prev = st
    text = len(lines) - 2
    total_text += text
    if text > 2:
        print('MANY LINES block %d (number %s, %d text lines): %r' % (i, lines[0], text, lines[2:]))

for a, b in zip(nums, nums[1:]):
    if b != a + 1:
        print('number gap: %d -> %d' % (a, b))

print('blocks:', len(blocks), 'text lines:', total_text)
print('first number:', nums[0] if nums else None, 'last number:', nums[-1] if nums else None)
print('DIAGNOSTIC RUN')
sys.exit(1)
