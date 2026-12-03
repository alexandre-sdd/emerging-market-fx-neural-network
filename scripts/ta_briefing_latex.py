"""Typeset the briefing in LaTeX, with Seaborn charts and native equations."""
import re
import shutil
import subprocess
from pathlib import Path


def escape(value):
    chars = {'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$',
             '#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}',
             '^':r'\textasciicircum{}','−':'-','×':r'$\times$','²':r'$^2$'}
    return ''.join(chars.get(c,c) for c in str(value))


def text(value):
    return ''.join(r'\textbf{'+escape(p[2:-2])+'}' if p.startswith('**') else escape(p)
                   for p in re.split(r'(\*\*.*?\*\*)',str(value)))


def write(pages, root, pdf, md, prefix):
    source = root/'docs/reports'/f'{prefix}.tex'
    build = root/'tmp/latex'/prefix
    build.mkdir(parents=True,exist_ok=True)
    preamble = r'''\documentclass[11pt,letterpaper]{article}
\usepackage[margin=0.65in,top=0.57in,bottom=0.60in,footskip=22pt]{geometry}
\usepackage[T1]{fontenc}
\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}
\usepackage{amsmath,amssymb,graphicx,tabularx,array}
\usepackage[table]{xcolor}
\usepackage[most]{tcolorbox}
\usepackage{fancyhdr,hyperref}
\definecolor{ink}{HTML}{193747}\definecolor{teal}{HTML}{087F7A}
\definecolor{blue}{HTML}{245B91}\definecolor{orange}{HTML}{A94B22}
\definecolor{muted}{HTML}{4C616F}\definecolor{pale}{HTML}{EBF3F5}
\color{ink}\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}
\renewcommand{\footrulewidth}{0.4pt}
\fancyfoot[L]{\footnotesize\color{muted}FX forecasting / TA discussion / 1 December 2026}
\fancyfoot[R]{\footnotesize\color{muted}\thepage\ / 6}
\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}
\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.14}
\setlength{\emergencystretch}{2em}\raggedbottom\raggedright
\hyphenpenalty=10000\exhyphenpenalty=10000
\hypersetup{colorlinks=true,urlcolor=blue,pdftitle={FX forecasting: TA briefing}}
\newcommand{\subhead}[1]{\par\vspace{3pt}{\large\bfseries #1}\par\vspace{-2pt}}
\newtcolorbox{callout}{colback=white,colframe=teal,boxrule=0pt,leftrule=2pt,
  sharp corners,left=8pt,right=3pt,top=3pt,bottom=3pt,before skip=5pt,after skip=6pt}
\tcbset{before upper=\raggedright}
\begin{document}
'''
    output=[preamble.replace(r'\thepage\ / 6',r'\thepage\ / '+str(len(pages)))]
    markdown=['# FX forecasting: weekly presentation briefing','',f'1 December 2026 | {len(pages)} pages | LaTeX report; Seaborn plots','']
    formulas=[
        r'\mathbf{x}^{\mathrm{on}}_{it}=\left[\mathbf{x}^{\mathrm{off}}_{it},\ \log C_{q-2},\ 100\log\!\left(\frac{C_{q-2}}{C_{q-6}}\right)\right]',
        r'\widehat y^{(h)}_{it}=f_{\theta}(\mathbf{x}_{it})',
        r'\widehat y^{(h)}_{it}=f_{\theta}([\mathbf{x}_{it},\mathbf e_i]),\qquad \mathbf e_i\in\mathbb R^2',
        r'\widehat y^{(h)}_{it}=f_{\theta_i}(\mathbf{x}_{it})',
        r'\text{inputs }\mathbf z\ \longrightarrow\ 8\text{ tanh units}\ \longrightarrow\ 1\text{ linear forecast}',
        r'f(\mathbf z)=b_{\mathrm{out}}+\mathbf w_{\mathrm{out}}^{\mathsf T}\tanh(W\mathbf z+\mathbf b_{\mathrm{hidden}})',
    ]
    formula_index=0
    for n,(section,title,deck,blocks) in enumerate(pages,1):
        if n>1: output.append(r'\newpage')
        output.append(r'\fontsize{10}{12.5}\selectfont' if section.startswith('07') else r'\fontsize{10.5}{13.2}\selectfont')
        output.append(r'{\small\color{teal}\bfseries '+text(section)+r'}\par\vspace{7pt}')
        output.append(r'{\fontsize{24}{27}\selectfont\bfseries '+text(title)+r'}\par')
        output.append(r'{\color{muted} '+text(deck)+r'}\par\vspace{3pt}')
        markdown += [f'## Page {n}: {title}','',deck,'']
        for kind, content in blocks:
            if kind in ('paragraph','note'):
                output.append(('{' + (r'\small\color{muted} ' if kind=='note' else '') +text(content)+r'\par}'))
                markdown += [content,'']
            elif kind=='subhead':
                output.append(r'\subhead{'+text(content)+'}')
                markdown += ['### '+content,'']
            elif kind=='callout':
                output.append(r'\begin{callout}\color{blue}'+text(content)+r'\end{callout}')
                markdown += ['> '+content,'']
            elif kind=='step':
                num,heading,detail=content
                output.append(r'\textcolor{teal}{\large\bfseries '+num+r'.}\quad\textbf{'+text(heading)+r'}\par\vspace{-3pt}'+text(detail)+r'\par')
                markdown += [f'### {num}. {heading}','',detail,'']
            elif kind in ('formula','math'):
                if kind=='math':equation=content
                else:equation=formulas[formula_index];formula_index+=1
                output.append(r'\begingroup\setlength{\abovedisplayskip}{4pt}\setlength{\belowdisplayskip}{4pt}\[ '+equation+r' \]\endgroup\par')
                markdown += ['$$',equation,'$$','']
            elif kind=='metric_strip':
                cards=[]
                for value,label,color in content:
                    colorname='teal' if color=='#087F7A' else 'orange' if color=='#A94B22' else 'muted'
                    cards.append(r'\begin{minipage}[t]{0.49\linewidth}\begin{tcolorbox}[colback=pale,boxrule=0pt,arc=4pt,left=9pt,right=9pt,top=7pt,bottom=7pt,height=63pt]'
                                 +r'{\fontsize{24}{26}\selectfont\bfseries\color{'+colorname+'}'+text(value)+r'}\par\vspace{-1pt}{\small\color{muted}'+text(label)+r'}\end{tcolorbox}\end{minipage}')
                output.append(r'\noindent'+r'\hfill'.join(cards)+r'\par')
                markdown += [f'- **{value}** {label}' for value,label,_ in content]+['']
            elif kind=='table':
                headers,rows,widths=content
                columns=r'>{\raggedright\arraybackslash}p{'+f'{widths[0]/sum(widths)-.025:.3f}'+r'\linewidth}'+r'>{\raggedright\arraybackslash}X'*(len(headers)-1)
                output.append(r'{\fontsize{9.3}{11.4}\selectfont\rowcolors{2}{white}{pale}\begin{tabularx}{\linewidth}{@{}'+columns+r'@{}}\rowcolor{pale}')
                output.append(' & '.join(r'\textbf{'+text(h)+'}' for h in headers)+r'\\[2pt]')
                output += [' & '.join(text(v) for v in row)+r'\\[2pt]' for row in rows]
                output.append(r'\end{tabularx}\par}')
                markdown += ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
                markdown += ['| '+' | '.join(str(v) for v in row)+' |' for row in rows]+['']
            elif kind=='figure':
                path,caption,height=content
                if 'target_timeline' in path.name:
                    stages=[('Past training row','October 2019 origin ends January 2020'),('Fit and forecast','January 2020 origin uses matured outcomes'),('Score after the fact','April 2020 outcome resolves the forecast')]
                    output.append(r'\vspace{6pt}\noindent')
                    output.append(r'\hfill'.join(r'\begin{minipage}[t]{.31\linewidth}\begin{tcolorbox}[colback=pale,boxrule=0pt,height=83pt,left=8pt,right=8pt]'
                                  +r'\textbf{'+head+r'}\par\small '+body+r'\end{tcolorbox}\end{minipage}' for head,body in stages))
                else:
                    chosen=path
                    output.append(r'\begin{center}\includegraphics[width=\linewidth,height='+str(height)+r'pt,keepaspectratio]{'+str(chosen.relative_to(root)).replace('\\','/')+r'}\end{center}\vspace{-5pt}')
                output.append(r'{\small\color{muted}'+text(caption)+r'\par}')
                markdown += [f'![{caption}](assets/{path.name})','',caption,'']
    output.append(r'\end{document}')
    source.write_text('\n'.join(output)+'\n')
    markdown += ['---','','Sources: [weekly review and presenter notes](weekly_review_2026-12-01.md), '
                 '[core results and technical appendix](neural_project_2026-12-01.md), '
                 '[clustering screen](clustering_iteration_2026-11-30.md), '
                 '[longer-window diagnostics](forecast_diagnostics_2026-11-30.md), '
                 '[policy/interaction screen](literature_check_2026-11-30.md). Same frozen forecasts; no refitting.','']
    md.write_text('\n'.join(markdown))
    command=['/Library/TeX/texbin/pdflatex','-interaction=nonstopmode','-halt-on-error','-no-shell-escape',
             '-output-directory='+str(build),str(source)]
    for _ in range(2):
        result=subprocess.run(command,cwd=root,text=True,capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stdout[-5000:])
    log=(build/f'{prefix}.log').read_text()
    warnings=[line for line in log.splitlines() if 'Overfull' in line]
    if warnings: raise ValueError('LaTeX layout warnings: '+'; '.join(warnings))
    shutil.copy2(build/f'{prefix}.pdf',pdf)
    return source,build/f'{prefix}.log'
