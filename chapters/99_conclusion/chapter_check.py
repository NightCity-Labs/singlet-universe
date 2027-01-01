"""Checks of the conclusion, chapter.tex: python3 chapter_check.py. Tests that what it takes from other chapters still stands there."""
import glob
import os
import re

here = os.path.dirname(os.path.abspath(__file__))
read = lambda path: re.sub(r'\s+', ' ', open(path, encoding='utf8').read())
text = read(os.path.join(here, 'chapter.tex'))
chapter = lambda k: read(glob.glob(os.path.join(here, '..', f'{k:02d}_*', 'chapter.tex'))[0])
bad = 0


def check(name, good):
    global bad
    bad += not good
    print(('ok   ' if good else 'FAIL ') + name)


quotes = [
    ('80.361', 11, '80.361'), (r'$80.3625\pm0.0077$', 20, '80.3625(77)'), ('206.768 times as heavy', 20, r'$206.768\pm0.001$ & 206.7683'), (r'$1/(384\pi^2)$', 13, r'$1/(384\pi^2)$'),
    (r'$\sin^2\theta_{12}=0.3181$', 20, '0.3181'), (r'$7.1\times10^{30}$', 18, r'$7.1\times10^{30}$'), (r'$7.65\times10^{-14}$', 18, r'$7.65\times10^{-14}$'), ('$56.7(3)$ km/s/Mpc', 18, '56.7(3)'), ('$56.9(3)$ km/s/Mpc', 20, '56.9(3)'),
    ('side of 3.4 meters', 17, 'side of 3.4 m'), ('every possible history', 2, 'It is positive for every history whose amplitude is not zero'), ('squared and multiplied by', 8, r"S'=\frac{S^2}a"), ('24 of them lie within two errors', 20, 'and 24 within two'),
]
for a, k, b in quotes:
    check(f'chapter {k}: {a}', a in text and b in chapter(k))
S = 3.141592653589793                                               # entropy of the first horizon, chapter 8: S' = S^2/a with a = 9/16
for _ in range(4):
    S = S * S / (9 / 16)
check(f'four steps from pi: {S:.2e}, five hundred billion', 4.7e11 < S < 5.3e11)
check('nothing about the author', not re.search(r"\b(I|my|me|mine|myself)\b", re.sub(r'\\begin\{thebibliography.*', '', text.split(r'\maketitle')[1])))
names = set(re.findall(r'\\setchapter\{(\w+)\}', open(os.path.join(here, '..', 'numbering.tex')).read()))
check('all chapter names exist', set(re.findall(r'\\ch\{(\w+)\}', text)) <= names)
print('conclusion: ' + ('all statements hold' if not bad else f'{bad} FAILED'))
raise SystemExit(bool(bad))
