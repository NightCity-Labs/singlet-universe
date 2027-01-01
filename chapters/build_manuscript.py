"""Build the manuscript from the chapters: python3 build_manuscript.py

Every folder NN_name here is a chapter, 00 the introduction and 99 the conclusion. Their chapter.tex files are not changed: this script takes
the text of each, gives it the layout of one volume, and joins them. A change in a chapter is in the manuscript after the next build.
What it does to a chapter: its macros hold in this chapter alone; labels get the number of the chapter; equations, sections, figures and tables
are counted by chapter (theorems keep their plain numbers, since the texts say "Theorem 1 of chapter 9"); numbers of other chapters that are typed
in the text are changed to those of the manuscript; the references of all chapters become one list. The notation (NOTATION.md, sections 1 to 4) and
the relations between observables (manuscript/assumptions.tex) are the two appendices.
Writes manuscript/manuscript.tex and manuscript/manuscript.pdf, which are not edited by hand. The build stops at an undefined reference or citation.
"""
import glob
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.realpath(__file__))

TITLE = 'The Singlet Universe'
WORDS = {'eight': '08', 'nine': '09', 'ten': '10', 'eleven': '11', 'twelve': '12', 'thirteen': '13', 'fourteen': '14', 'fifteen': '15', 'sixteen': '16',
         'seventeen': '17', 'eighteen': '18', 'nineteen': '19'}
ROMAN = {r: i + 1 for i, r in enumerate('I II III IV V VI VII VIII IX X XI XII XIII XIV XV'.split())}
os.chdir(HERE)


def group(s, i):
    """The end of the braces that open at s[i]."""
    n = 0
    for j in range(i, len(s)):
        if s[j] == '\\':
            continue
        if s[j] in '{}' and (j == 0 or s[j - 1] != '\\'):
            n += 1 if s[j] == '{' else -1
            if n == 0:
                return j + 1
    raise ValueError('open brace: ' + s[i:i + 80])


# ---- references ----
REFS, ORDER = {}, []


def identity(t):
    a = re.search(r'\\arx\{([^}]*)\}|arxiv\.org/abs/([^}]*)\}', t)
    j = re.search(r'\\textbf\{([^}]*)\}[^,]*,\s*(?:no\. \d+, )?([A-Z]?[\dA-Za-z().]+)', t)
    return ('arx:' + (a[1] or a[2]) if a else 'j:' + j[1] + ':' + j[2] if j else 'raw:' + re.sub(r'\W', '', t)[:80])


def bibliography(num, bib, head):
    keys = {}
    for m in re.finditer(r'\\newcommand\{(\\\w+)\}(?=\{)', head):  # the chapter's own macros, written out, as the list stands outside of it
        body = head[m.end():group(head, m.end())]
        bib = re.sub(re.escape(m[1]) + r'(?![A-Za-z])', lambda _: body, bib)
    for k, t in re.findall(r'\\bibitem\{([^}]*)\}(.*?)(?=\\bibitem|\Z)', re.sub(r'(?m)(?<!\\)%.*$', '', bib), re.S):
        i = identity(t)
        if i not in REFS:
            REFS[i] = (num + ':' + k, ' '.join(t.split()))
        keys[k] = REFS[i][0]
    return keys


# ---- a chapter ----
def macros(head, num):
    """The macros of a chapter, to be set again inside its group."""
    out = []
    for m in re.finditer(r'\\newcommand\{(\\\w+)\}(\[\d\])?(?=\{)|\\DeclareMathOperator\{(\\\w+)\}(?=\{)', head):
        body = head[m.end():group(head, m.end())]
        name = m[1] or m[3]
        w = re.match(r'\\(' + '|'.join(sorted(WORDS, key=len, reverse=True)) + r')[A-Z]', name)
        if w:  # the number of a statement in another chapter, with its label in the comment
            label = re.search(r'%.*?((?:th|prop|tab|eq|sec|fig|lem):\w+)', head[m.end():].split('\n')[0])
            body = r'{\ref{%s:%s}}' % (WORDS[w[1]], label[1])
        elif m[3]:
            body = r'{\operatorname{%s}}' % body[1:-1]
        elif name == r'\arx':
            continue
        out.append(r'\providecommand{%s}{}\renewcommand{%s}%s%s' % (name, name, m[2] or '', body))
    return '\n'.join(out)


def columns(spec):
    """The columns of a table, each as (what stands before it, kind, width), without the space between columns."""
    out, i, pre = [], 0, ''
    while i < len(spec):
        c = spec[i]
        if c in '@!<':
            i = group(spec, i + 1)
        elif c == '>':
            j = group(spec, i + 1)
            pre, i = spec[i:j], j
        elif c in 'pmb':
            j = group(spec, i + 1)
            w = re.match(r'\{\s*([\d.]+)\\(?:linewidth|textwidth)\s*\}', spec[i + 1:j])
            out.append((pre, 'p', float(w[1])) if w else (pre, 'p' + spec[i + 1:j], None))  # a width in cm stays as it is
            pre, i = '', j
        else:
            if c in 'lcr':
                out.append((pre, c, None))
                pre = ''
            elif not c.isspace() and c != '|':
                sys.exit('a table has columns that are not known here: ' + spec)
            i += 1
    return out


def tables(t):
    """The tables of the journal style for a page of one column. Tables of text take the whole width, and long ones go on over pages.
    Tables of numbers keep their own width, or are made smaller if they are wider than the text."""
    pos = 0
    while True:
        m = re.compile(r'\\begin\{(table\*?)\}(?:\[[^]]*\])?').search(t, pos)
        if not m:
            return t
        end = '\\end{%s}' % m[1]
        b = t.index(end, m.end())
        inner = re.sub(r'\\(begin|end)\{ruledtabular\}', '', t[m.end():b])
        ruled = r'\begin{ruledtabular}' in t[m.end():b]
        if inner.count(r'\begin{tabular}') != 1:
            sys.exit('a table float without one table in it: ' + inner[:200])
        i = inner.index(r'\begin{tabular}')
        j = group(inner, i + len(r'\begin{tabular}'))
        e = inner.index(r'\end{tabular}')
        cols = columns(inner[i + len(r'\begin{tabular}') + 1:j - 1])
        rows = inner[j:e].strip()
        if ruled:
            rows = r'\hline\hline\noalign{\vskip2pt}' + '\n' + re.sub(r'\\\\\s*(\[[^]]*\])?\s*$', '', rows) + r' \\[2pt]\hline\hline'
        before, after = inner[:i], inner[e + len(r'\end{tabular}'):]
        if all(k == 'p' and w for _, k, w in cols):
            total = sum(w for _, _, w in cols)
            spec = '@{}' + ''.join(r'%sp{%.4f\linewidth}' % (p or r'>{\raggedright\arraybackslash}', (1 - .02 * (len(cols) - 1)) * w / total) for p, _, w in cols) + '@{}'
            spec = spec.replace(r'>{\raggedright}', r'>{\raggedright\arraybackslash}')
            if len(rows) > 1700:
                k = before.index(r'\caption')
                stop = group(before, before.index('{', k))
                label = re.search(r'\\label\{[^}]*\}', before + after)
                # Repeat the column names on continuation pages. The caption
                # and its link target belong only to the first page.
                header = re.match(r'.*?\\\\\s*(?:\\hline(?:\\noalign\{[^}]*\})?)?', rows, re.S)
                if header and '&' in header[0]:
                    rows = (header[0] + r'\endfirsthead' + '\n'
                            + header[0] + r'\endhead' + '\n' + rows[header.end():])
                new = (r'{\small\setlength{\tabcolsep}{.01\linewidth}\begin{longtable}{%s}' % spec + '\n' + before[k:stop] + (label[0] if label else '') + r'\\' + '\n'
                       + rows + '\n' + r'\end{longtable}}')
            else:
                new = r'\begin{table}[tbp]' + before + r'\setlength{\tabcolsep}{.01\linewidth}\begin{tabular}{%s}' % spec + rows + r'\end{tabular}' + after + r'\end{table}'
        else:
            spec = ''.join((p + ('p{%.3f\\linewidth}' % w if w else k)) for p, k, w in cols)
            new = r'\begin{table}[tbp]' + before + r'\centering\begin{adjustbox}{max width=\linewidth}\begin{tabular}{%s}' % spec + rows + r'\end{tabular}\end{adjustbox}' + after + r'\end{table}'
        t = t[:m.start()] + new + t[b + len(end):]
        pos = m.start() + len(new)


def chapter(folder):
    num = folder[:2]
    s = open(os.path.join(folder, 'chapter.tex')).read()
    head, body = s.split(r'\begin{document}', 1)
    body = body.split(r'\end{document}')[0]
    m = re.search(r'\\begin\{thebibliography\}\{[^}]*\}(.*?)\\end\{thebibliography\}', body, re.S)
    keys = bibliography(num, m[1], head)
    body = body[:m.start()] + body[m.end():]
    i = body.index(r'\title') + len(r'\title')
    title = body[i + 1:group(body, i) - 1]
    title = title.replace(r'$\frac12$', r'\texorpdfstring{$\frac12$}{1/2}')
    summary = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', body, re.S)
    body = body[body.index(r'\maketitle') + len(r'\maketitle'):]
    if summary and r'\begin{abstract}' in body:
        body = re.sub(r'\\begin\{abstract\}.*?\\end\{abstract\}', '', body, flags=re.S)
    if summary:
        body = '\\begin{opening}\n' + summary[1].strip() + '\n\\end{opening}\n' + body
    # labels and citations
    body = re.sub(r'\\(label|ref|eqref|pageref)\{([^}]*)\}', lambda m: r'\%s{%s:%s}' % (m[1], num, m[2]), body)

    def cite(m):
        new = []
        for k in m[1].split(','):
            key = keys[k.strip()]
            new.append(key)
            if key not in ORDER:
                ORDER.append(key)
        return r'\cite{%s}' % ','.join(dict.fromkeys(new))
    body = re.sub(r'\\cite\{([^}]*)\}', cite, body)
    # typed numbers of sections and equations of other chapters
    sec = lambda c, r, a: r'Sec.~\ch{%s}.%d%s' % (c, ROMAN[r], '.%d' % (ord(a) - 64) if a else '')  # noqa: E731
    body = re.sub(r'chapter[ ~]\\ch\{(\w+)\}(,? )(\(?)Sec\.~([IVX]+)(?:\\,([A-Z]))?', lambda m: r'chapter~\ch{%s}%s%s' % (m[1], m[2], m[3]) + sec(m[1], m[4], m[5]), body)
    if num == '08':  # "zero if it is outside (Sec. IV D there)", of the chapter on the expansion
        body = re.sub(r'Sec\.~([IVX]+)\\,([A-Z]) there', lambda m: sec('expansion', m[1], m[2]), body)
    body = re.sub(r'Eq\.~\((\d+)\) of chapter[ ~]\\ch\{(\w+)\}', r'Eq.~(\\ch{\2}.\1)', body)
    left = re.search(r'(?:Eqs?\.|Secs?\.|Figs?\.|Tables?|Sections?|Appendix)[ ~]+\(?(?:\d|[IVX]+\b|[A-H]\b).{0,40}', body)
    if left:
        sys.exit(f'{folder}: a number is typed in the text that the manuscript counts in another way: {left[0]}')
    body = tables(body.replace(r'\colrule', r'\hline').replace(r'\columnwidth', r'\linewidth'))
    body = re.sub(r'(\\begin\{figure\*?\})(?:\[[^]]*\])?', r'\1[tbp]', body).replace('{figure*}', '{figure}')
    # figures made for one column of the journal keep a size at which their letters fit the text
    body = re.sub(r'\\includegraphics\[width=(?:[\d.]*)\\linewidth\]', r'\\includegraphics[width=.68\\linewidth]', body)
    if r'\newtheorem*{theorem}' in head:
        body = body.replace(r'\begin{theorem}', r'\begin{theoremstar}').replace(r'\end{theorem}', r'\end{theoremstar}')
    colors = '\n'.join(re.findall(r'\\definecolor.*', head))
    front = num in ('00', '99')
    start = ((r'\chapter*{%s}\addcontentsline{toc}{chapter}{%s}\markboth{%s}{%s}' % ((title,) * 4) + '\n' + r'\setcounter{section}{0}\setcounter{table}{0}\setcounter{figure}{0}\setcounter{equation}{0}' + '\n'
              r'\renewcommand{\thesection}{\arabic{section}}\renewcommand{\thetable}{\arabic{table}}\renewcommand{\thefigure}{\arabic{figure}}\renewcommand{\theequation}{\arabic{equation}}' + '\n'
              + ''.join(r'\renewcommand{\theH%s}{%s.\arabic{%s}}' % (c, num, c) for c in ('section', 'table', 'figure', 'equation')))
             if front else r'\chapter{%s}' % title)
    return (f'\n%%%%%%%% {folder}\n\\begingroup\n\\graphicspath{{{{../{folder}/}}}}\n{colors}\n{macros(head, num)}\n{start}\n{body.strip()}\n\\par\\endgroup\n')


# ---- an appendix from Markdown ----
def inline(t):
    keep = []

    def hold(m):
        keep.append(m[0])
        return '\0%d\0' % (len(keep) - 1)
    t = re.sub(r'\$\$.+?\$\$|\$[^$]+\$', hold, t, flags=re.S)
    t = re.sub(r'\[([^]]+)\]\([^)]+\)', r'\1', t)
    t = re.sub(r'([&%#_])', r'\\\1', t)
    t = re.sub(r'`([^`]+)`', r'\\texttt{\1}', t)
    t = re.sub(r'\*\*(.+?)\*\*', r'\\textbf{\1}', t)
    t = re.sub(r'\*(.+?)\*', r'\\textit{\1}', t)
    for a, b in (('×', r'$\times$'), ('−', '$-$'), ('≈', r'$\approx$'), ('·', r'$\cdot$'), ('½', r'$\frac12$'), ('≥', r'$\ge$'), ('≤', r'$\le$'), ('→', r'$\to$')):
        t = t.replace(a, b)
    for i in reversed(range(len(keep))):
        t = t.replace('\0%d\0' % i, keep[i])
    return t


def cells(row):
    return [c.strip() for c in re.split(r'(?<!\\)\|', row.strip().strip('|'))]


def md(path, sections):
    s = open(path).read()
    parts = re.split(r'(?m)^## (\d+)\. ', s)
    out = []
    for n, part in zip(parts[1::2], parts[2::2]):
        if int(n) not in sections:
            continue
        title, text = part.split('\n', 1)
        out.append(r'\section{%s}' % inline(title.strip()))
        lines, i, items = text.split('\n'), 0, False
        while i < len(lines):
            x = lines[i]
            item = re.match(r'- (.*)', x)
            if items and not item and x.strip() and not x.startswith('  '):
                out.append(r'\end{itemize}')
                items = False
            if x.startswith('### '):
                out.append(r'\subsection*{%s}' % inline(x[4:]))
            elif x.startswith('|'):
                rows = []
                while i < len(lines) and lines[i].startswith('|'):
                    rows.append(lines[i])
                    i += 1
                width = [max(3, c.count('-')) for c in cells(rows[1])]  # as wide as the dashes under the head, as Markdown tables here are
                body = [cells(r) for r in rows[2:]]
                w = [max([min(len(r[k]), 400) for r in body if k < len(r)] + [4]) for k in range(len(width))]
                if len(set(width)) > 1:
                    w = width
                w = [max(x_, .07 * sum(w)) for x_ in w]
                widths = [.97 * x_ / sum(w) - .02 for x_ in w]
                # The last column can contain only digits but has a word as its heading.
                if cells(rows[0])[-1] in ('Chapter', 'Results') and widths[-1] < .09:
                    widest = widths.index(max(widths))
                    widths[widest] -= .09 - widths[-1]
                    widths[-1] = .09
                spec = ''.join(r'>{\raggedright\arraybackslash}p{%.3f\linewidth}' % x_ for x_ in widths)
                row = lambda r: ' & '.join(inline(c) for c in r) + r' \\'  # noqa: E731
                out.append(r'{\small\setlength{\tabcolsep}{.01\linewidth}\begin{longtable}{@{}%s@{}}\hline\hline\noalign{\vskip2pt}%s\hline\noalign{\vskip2pt}\endhead\hline\endfoot\hline\hline\endlastfoot' % (spec, row(cells(rows[0]))))
                out += [row(r + [''] * (len(width) - len(r))) + r'[2pt]' for r in body]
                out.append(r'\end{longtable}}')
                continue
            elif item:
                if not items:
                    out.append(r'\begin{itemize}')
                    items = True
                out.append(r'\item ' + inline(item[1]))
            else:
                out.append(x if x.strip().startswith('$$') else inline(x.strip()))
            i += 1
        if items:
            out.append(r'\end{itemize}')
    return '\n'.join(out)


PREAMBLE = r"""% Made by chapters/build_manuscript.py from the chapters. Not edited by hand.
\documentclass[11pt,a4paper,oneside,openany]{book}
\usepackage[a4paper,margin=1.15in,top=1.15in,bottom=1.2in,headheight=14pt]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amsthm,amssymb,graphicx,array,booktabs,longtable,xcolor,tikz,enumitem,textcomp,adjustbox}
\usetikzlibrary{arrows.meta}
\newif\ifbooklibertinus
\IfFileExists{libertinus.sty}{\IfFileExists{libertinust1math.sty}{\booklibertinustrue}{}}{}
\ifbooklibertinus
  \usepackage{libertinus}
  \usepackage{libertinust1math}
  \newcommand{\booksmallcaps}{\scshape}
\else
  \usepackage{lmodern}
  \newcommand{\booksmallcaps}{\fontfamily{lmr}\selectfont\scshape}
  \AtBeginDocument{\raggedbottom}
\fi
\usepackage[numbers,sort&compress]{natbib}
\usepackage{microtype}
\usepackage{titlesec}
\titleformat{\chapter}[display]{\normalfont\raggedright\hyphenpenalty=10000\relax}{\large\booksmallcaps\color{blue!45!black}\chaptertitlename~\thechapter}{0.5em}{\Huge\bfseries}
\titlespacing*{\chapter}{0pt}{1.5em}{1.6em}
\titleformat{\section}{\Large\bfseries}{\thesection}{0.7em}{}
\titleformat{\subsection}{\normalsize\bfseries\itshape}{\thesubsection}{0.7em}{}
\setcounter{secnumdepth}{2}
\setcounter{tocdepth}{1}
\usepackage{tocloft}
\setlength{\cftbeforechapskip}{0.5em}\setlength{\cftbeforesecskip}{0pt}\setlength{\cftchapnumwidth}{2em}\setlength{\cftsecnumwidth}{3em}\setlength{\cftsecindent}{2em}
\usepackage{caption}
\captionsetup{font=small,labelfont=bf,margin=1em}
\setlist{itemsep=0.25em,topsep=0.4em}
\linespread{1.05}
\usepackage{fancyhdr}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}
\renewcommand{\chaptermark}[1]{\markboth{#1}{}}
\renewcommand{\sectionmark}[1]{\markright{#1}}
\fancyhead[L]{\small\itshape\nouppercase{\leftmark}}\fancyhead[R]{\small\itshape\nouppercase{\rightmark}}
\fancyfoot[C]{\small\thepage}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\small\thepage}}
\newenvironment{opening}{\begin{quote}\small\noindent\ignorespaces}{\end{quote}\vspace{0.6em}}
\newtheorem{theorem}{Theorem}[chapter]\newtheorem{proposition}{Proposition}[chapter]\newtheorem{lemma}{Lemma}[chapter]\newtheorem{corollary}{Corollary}[chapter]
\renewcommand{\thetheorem}{\arabic{theorem}}\renewcommand{\theproposition}{\arabic{proposition}}\renewcommand{\thelemma}{\arabic{lemma}}\renewcommand{\thecorollary}{\arabic{corollary}}
\newtheorem*{theoremstar}{Theorem}\newtheorem*{maintheorem}{Theorem}\newtheorem*{fieldtheorem}{Field theorem}\newtheorem*{blocktheorem}{Block theorem}
\AtBeginEnvironment{table}{\small}
\setlength{\emergencystretch}{3em}\setcounter{topnumber}{4}\setcounter{totalnumber}{6}\renewcommand{\topfraction}{.9}\renewcommand{\textfraction}{.05}\renewcommand{\floatpagefraction}{.8}
\allowdisplaybreaks
\usepackage[colorlinks=true,linkcolor=blue!55!black,citecolor=blue!55!black,urlcolor=blue!55!black,bookmarksnumbered=true]{hyperref}
\hypersetup{pdftitle={TITLE},pdfauthor={Carlos Stein Brito}}
\providecommand{\theHproposition}{}\providecommand{\theHlemma}{}\providecommand{\theHcorollary}{}\providecommand{\theHtheorem}{}\renewcommand{\theHtheorem}{\thechapter.\arabic{theorem}}\renewcommand{\theHproposition}{\thechapter.\arabic{proposition}}\renewcommand{\theHlemma}{\thechapter.\arabic{lemma}}\renewcommand{\theHcorollary}{\thechapter.\arabic{corollary}}
\newcommand{\arx}[1]{\href{https://arxiv.org/abs/#1}{arXiv:#1}}
\newcommand{\openone}{\mathbf 1}
% \appendix within a chapter: its sections go on as A, B, ...
\let\bookappendix\appendix
\renewcommand{\appendix}{\setcounter{section}{0}\renewcommand{\thesection}{\thechapter.\Alph{section}}\renewcommand{\theHsection}{\thechapter.\Alph{section}}}
\input{../numbering}
\begin{document}
\frontmatter
\hypersetup{pageanchor=false}
% the page with the title alone, and its empty back
\thispagestyle{empty}\vspace*{.22\textheight}
\begin{center}{\Large The Singlet Universe\par}\end{center}
\clearpage\thispagestyle{empty}\null\clearpage
\begin{titlepage}
\centering
\vspace*{0.26\textheight}
{\fontsize{34}{40}\selectfont\bfseries TITLE\par}
\vspace{4.5em}
{\large Carlos Stein Brito\par}
\vspace{0.4em}
{\small NightCity Labs\par}
\vspace{0.4em}
{\small \href{mailto:carlos.stein@nightcitylabs.ai}{carlos.stein@nightcitylabs.ai}\par}
\vfill
{\small DAY\par}
\vspace{3em}
\end{titlepage}
\hypersetup{pageanchor=true}
{\small\linespread{1}\selectfont\setlength{\parskip}{0pt}\tableofcontents}
"""


def build():
    folders = [d[:-1] for d in sorted(glob.glob('[0-9][0-9]_*/'))]
    last = 0
    for f in folders:
        n = int(f[:2])
        if n not in (0, 99) and n != last + 1:
            sys.exit(f'chapter {last + 1} is missing before {f}')
        last = n if n != 99 else last
    text = {f: chapter(f) for f in folders}
    day = '1 January 2027'          # the date of the manuscript
    out = PREAMBLE.replace('TITLE', TITLE).replace('DAY', day)
    out += text[folders[0]] + '\\mainmatter\n' + ''.join(text[f] for f in folders[1:])
    out += '\n\\bookappendix\n\\chapter{Notation and words}\n' + md('NOTATION.md', (1, 2, 3, 4))
    out += '\n\\chapter{Relations between observables}\n' + open('manuscript/assumptions.tex', encoding='utf8').read()
    by = {k: t for k, t in REFS.values()}
    out += '\n\\backmatter\n\\cleardoublepage\\phantomsection\\addcontentsline{toc}{chapter}{References}\n\\renewcommand{\\bibname}{References}\n{\\small\n\\begin{thebibliography}{999}\n'
    out += '\n'.join(r'\bibitem{%s} %s' % (k, by[k]) for k in ORDER) + '\n\\end{thebibliography}}\n\\end{document}\n'
    os.makedirs('manuscript', exist_ok=True)
    open('manuscript/manuscript.tex', 'w').write(out)
    tmp = os.environ.get('TMPDIR', '/tmp') + '/singlet_manuscript'
    os.makedirs(tmp, exist_ok=True)
    here = 'manuscript.tex'  # started in this folder and not in manuscript/, since LaTeX may read only below the folder it starts in
    open(here, 'w').write(out.replace('{../', '{./'))
    for _ in range(4):  # the long tables find their widths in the last passes
        p = subprocess.run(['pdflatex', '-no-shell-escape', '-interaction=nonstopmode', '-halt-on-error', '-output-directory=' + tmp, here], capture_output=True, text=True, errors='replace')
        if p.returncode:
            i = p.stdout.find('\n!')
            os.remove(here)
            sys.exit(p.stdout[i:i + 900] if i >= 0 else p.stdout[-900:])
    os.remove(here)
    log = open(tmp + '/manuscript.log', errors='replace').read()
    bad = sorted(set(re.findall(r"(?:Reference|Citation) `[^']*'[^.]*undefined", log.replace('\n', ' ')))) + re.findall(r"Label `[^']*' multiply defined", log)
    bad += re.findall(r'Float too large for page by [\d.]+pt on input line \d+', log)
    if bad:
        sys.exit('\n'.join(bad))
    os.replace(tmp + '/manuscript.pdf', 'manuscript/manuscript.pdf') if os.stat(tmp).st_dev == os.stat('manuscript').st_dev else subprocess.run(['cp', tmp + '/manuscript.pdf', 'manuscript/manuscript.pdf'], check=True)
    wide = [float(x) for x in re.findall(r'Overfull \\hbox \(([\d.]+)pt', log)]
    pages = re.search(r'Output written on .*?\((\d+) pages', log.replace('\n', ''))[1]
    print(f'manuscript/manuscript.pdf: {pages} pages, {len(folders)} chapters with introduction and conclusion, {len(ORDER)} references; lines wider than the text by more than 10 pt: {sum(w > 10 for w in wide)}, the worst {max(wide + [0]):.0f} pt')


if __name__ == '__main__':
    build()
