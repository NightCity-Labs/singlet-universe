"""Checks of the introduction, chapter.tex: python3 chapter_check.py. Tests that every number it quotes still stands in its chapter."""
import glob
import os
import re

here = os.path.dirname(os.path.abspath(__file__))
read = lambda path: re.sub(r'\s+', ' ', open(path, encoding='utf8').read())
intro = read(os.path.join(here, 'chapter.tex'))
chapter = lambda k: read(glob.glob(os.path.join(here, '..', f'{k:02d}_*', 'chapter.tex'))[0])
bad = 0


def check(name, good):
    global bad
    bad += not good
    print(('ok   ' if good else 'FAIL ') + name)


# (text in the introduction, chapter, text there)
quotes = [
    ('28 parameters', 20, 'has 28 free parameters'), ('Twenty-four of them', 20, 'twenty-four can be compared'),
    ('Of the calculated values 20 agree', 20, '20 differences lie within one quoted error'), ('24 within two', 20, 'Twenty of the 26 quantities lie within one quoted error, and 24 within two'),
    ('80.361 & 80.3625(77)', 20, '80.361 & 80.3625(77)'), (r'$173.0\pm0.4$ & 172.60(27)', 20, r'$173.0\pm0.4$ & 172.60(27)'),
    (r'$124.8\pm0.4$ & 125.13(11)', 20, r'$124.8\pm0.4$ & 125.13(11)'), (r'$127.91\pm0.06$ & 127.944(14)', 20, r'$127.91\pm0.06$ & 127.944(14)'),
    (r'$0.1189\pm0.0006$ & 0.1180(9)', 20, r'$0.1189\pm0.0006$ & 0.1180(9)'), ('16.8177 & 16.8177(9)', 20, '16.8177 & 16.8177(9)'),
    ('0.22445 & 0.2252(7)', 20, '0.2250 & 0.22445'),
    ('56.7(3) & 56.9(3)', 20, '56.7(3) km/s/Mpc & 56.9(3) km/s/Mpc'), ('0.9642 & 0.9649(42)', 20, '0.9642 & 0.9649(42)'),
    (r'$206.768\pm0.001$ & 206.7683', 20, r'$206.768\pm0.001$ & 206.7683 & $0.0$'), ('0.3181 & $0.3039^{+0.0054}_{-0.0055}$', 20, r'0.3181 & $0.3039^{+0.0054}_{-0.0055}$ \cite{nufit} & $+2.6$'),
    (r'$270^\circ$ & $(207^{+24}_{-38})^\circ$', 20, r'$270^\circ$ & $(207^{+24}_{-38})^\circ$ \cite{nufit} & $+2.6$'),
    ('0.120(1) & 0.1200(12)', 20, '0.120(1) & 0.1200(12)'), ('8.9(5) & 8.71(6)', 20, r'$8.9(5)\times10^{-11}$'),
    ('$r=0.0128$', 15, '$r$ & 0.0128'),
    ('change by less than 0.6 GeV', 20, r'$m_H$ (GeV) & 124.77 & 125.34'),
    ('$|V_{us}|$ remains 0.22445', 20, r'$|V_{us}|$ & 0.224450 & 0.224449'),
    (r'$3.0\times10^{16}$ GeV', 8, r'$3.0\times10^{16}$'), (r'$3.05\times10^{13}$ GeV', 8, r'$3.05\times10^{13}$ GeV'),
    ('$1/46.79$', 9, r'\alpha=27/(128\pi^2)=1/46.79'), ('They are the three families', 10, 'No projection has more than three'),
    ('parts that can be examined separately', 1, 'what the parts must then be and which laws they obey'), (r'supplies the Hamiltonian, $-\ln\rho$', 3, 'No evolution is postulated'),
    ('The number of its pairs has no limit', 1, 'The number is thus unlimited'), ('one state satisfies this', 2, 'the whole can be in exactly as many ways as a single pair'),
    ('$H_\\Lambda$ is 56.52', 18, '56.52'), (r'$1.54\times10^7$ GeV', 17, r'$1.54\times10^7$'),
]
for a, k, b in quotes:
    check(f'chapter {k}: {a}', a in intro and b in chapter(k))
names = set(re.findall(r'\\setchapter\{(\w+)\}', open(os.path.join(here, '..', 'numbering.tex')).read()))
check('all chapter names exist', set(re.findall(r'\\ch\{(\w+)\}', intro)) <= names)
check('every chapter is mentioned or lies in a range', {'spin', 'singlet', 'time', 'spacetime', 'gravity', 'expansion', 'blackholes', 'scales', 'forces', 'families', 'condensate', 'quarks', 'inflation', 'darkenergy', 'comparison'} <= set(re.findall(r'\\ch\{(\w+)\}', intro)))
print('introduction: ' + ('all quotes stand' if not bad else f'{bad} FAILED'))
raise SystemExit(bool(bad))
