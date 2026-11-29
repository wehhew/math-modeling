% !Mode:: "TeX:UTF-8"
%%
%% Class file for the 2026 APMCM LaTeX Thesis Template
%%
%% apmcmthesis.cls
%% V1.0
%% 2026/11/26
%% Adapted for pure-English XeLaTeX/pdfLaTeX compilation
%%

\NeedsTeXFormat{LaTeX2e}[1995/12/01]
\ProvidesClass{apmcmthesis}[2019/11/11 v1.0 LaTeX Template for APMCM]
%% Initial Code
\newif\if@tzmcm@bwprint\@tzmcm@bwprintfalse
\newif\if@tzmcm@preface\@tzmcm@prefacetrue
% tokens definition
%%%% Control Sheet tokens
\newcommand\tzmcm@tokens@keywords{}
\newcommand*\tzmcm@tokens@tihao{}
\newcommand*\tzmcm@tokens@baominghao{}
\newcommand*\tzmcm@tokens@schoolname{}
\newcommand*\tzmcm@tokens@membera{}
\newcommand*\tzmcm@tokens@memberb{}
\newcommand*\tzmcm@tokens@memberc{}
\newcommand*\tzmcm@tokens@supervisor{}
\newcommand*\tzmcm@tokens@yearinput{}
\newcommand*\tzmcm@tokens@monthinput{}
\newcommand*\tzmcm@tokens@dayinput{}
\newcommand*\tzmcm@tokens@date{}
%% Declaration of Options
\DeclareOption{colorprint}{\@tzmcm@bwprintfalse}
\DeclareOption{withoutpreface}{\@tzmcm@prefacefalse}
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
%% Executing of Options
\ExecuteOptions{colorprint}
\ProcessOptions\relax
%% Loading Class
\LoadClass[a4paper,11pt]{article}

%% Loading Packages
\RequirePackage{ifxetex}

% Page geometry
\RequirePackage{geometry}
\geometry{top=17.5mm,bottom=17.5mm,left=19mm,right=19mm}
\renewcommand*{\baselinestretch}{1.04}

% Math packages
\RequirePackage{amsmath}
\RequirePackage{amsfonts}
\RequirePackage{amssymb}
\RequirePackage{bm}
\RequirePackage{titlesec}
\RequirePackage{titletoc}

% Color support
\RequirePackage[x11names,svgnames,dvipsnames]{xcolor}
% Graphics support
\RequirePackage{graphicx}
% Tables and last page reference
\RequirePackage{array,lastpage}
\RequirePackage{longtable,tabularx}
\RequirePackage{booktabs}
\RequirePackage{multirow}
\RequirePackage{bigstrut}

% Verbatim and code listings
\RequirePackage{cprotect}
\RequirePackage{listings}

\ifxetex
\RequirePackage{fontspec}
\setmainfont{Times New Roman}
\setmonofont[Scale=MatchLowercase]{Consolas}
\else
\RequirePackage[T1]{fontenc}
\RequirePackage{mathptmx}
\fi

\definecolor{dkgreen}{rgb}{0,0.6,0}
\definecolor{gray}{rgb}{0.5,0.5,0.5}
\definecolor{mauve}{rgb}{0.58,0,0.82}

\lstset{
  frame=tb,
  aboveskip=3mm,
  belowskip=3mm,
  showstringspaces=false,
  columns=flexible,
  framerule=1pt,
  rulecolor=\color{gray!35},
  backgroundcolor=\color{gray!5},
  basicstyle={\small\ttfamily},
  numbers=none,
  numberstyle=\tiny\color{gray},
  keywordstyle=\color{blue},
  commentstyle=\color{dkgreen},
  stringstyle=\color{mauve},
  breaklines=true,
  breakatwhitespace=true,
  tabsize=3,
}

% Float captions
\RequirePackage{caption}
\captionsetup{aboveskip=4pt,belowskip=1pt}
% List environments
\RequirePackage{enumitem}
% Underlining (preserve italic \emph)
\RequirePackage[normalem]{ulem}
% Dimension calculations
\RequirePackage{calc}

\RequirePackage[titletoc,title]{appendix}

% Adjust tabular row spacing
\let\tzmcm@oldtabular\tabular
\let\tzmcm@endoldtabular\endtabular
\renewenvironment{tabular}%
	{\bgroup%
	\renewcommand{\arraystretch}{1.08}%
	\tzmcm@oldtabular}%
	{\tzmcm@endoldtabular\egroup}

% Paragraph indentation and compact float spacing
\setlength\parindent{1.5em}
\setlength{\textfloatsep}{6.5pt plus 2pt minus 2pt}
\setlength{\floatsep}{5pt plus 2pt minus 2pt}
\setlength{\intextsep}{5.5pt plus 2pt minus 2pt}
\AtBeginDocument{%
  \setlength{\abovedisplayskip}{5.5pt plus 1.5pt minus 1.5pt}%
  \setlength{\belowdisplayskip}{5.5pt plus 1.5pt minus 1.5pt}%
  \setlength{\abovedisplayshortskip}{3pt plus 1pt minus 1pt}%
  \setlength{\belowdisplayshortskip}{4pt plus 1.5pt minus 1.5pt}%
}

% Running headers and footers
\newcommand{\team}{Team \#\,\tzmcm@tokens@baominghao\ (Problem \tzmcm@tokens@tihao)}
\RequirePackage{fancyhdr}
\pagestyle{fancy}
\setlength{\headheight}{15pt}

\fancypagestyle{frontmatterstyle}{% style for frontmatter
    \fancyhf{}% clear fields
\lhead{\small \team}
\rhead{}
}
\fancypagestyle{mainmatterstyle}{% style for mainmatter
\fancyhf{}
\lhead{\small \team}
\rhead{\small Page \thepage\ of \pageref{MainLastPage}}
}
\fancypagestyle{appendixstyle}{% style for appendix
\fancyhf{}
\lhead{\small \team}
\rhead{\small Appendix --- Page \thepage}
}

% Mathematical theorem environments
\newtheorem{definition}{\tzmcm@cap@definition}
\newtheorem{theorem}{\tzmcm@cap@theorem}
\newtheorem{lemma}{\tzmcm@cap@lemma}
\newtheorem{corollary}{\tzmcm@cap@corollary}
\newtheorem{assumption}{\tzmcm@cap@assumption}
\newtheorem{conjecture}{\tzmcm@cap@conjecture}
\newtheorem{axiom}{\tzmcm@cap@axiom}
\newtheorem{principle}{\tzmcm@cap@principle}
\newtheorem{problem}{\tzmcm@cap@problem}
%\newtheorem{example}{\tzmcm@cap@example}
\newtheorem{proof}{\tzmcm@cap@proof}
\newtheorem{solution}{\tzmcm@cap@solution}

% Float placement tuning
\renewcommand*{\textfraction}{0.05}
\renewcommand*{\topfraction}{0.9}
\renewcommand*{\bottomfraction}{0.8}
\renewcommand*{\floatpagefraction}{0.85}

% Graphics search extensions and paths
\DeclareGraphicsExtensions{.pdf,.eps,.jpg,.png}
\graphicspath{{figures/}{figure/}{pictures/}%
  {picture/}{pic/}{pics/}{image/}{images/}}

% Figure and table caption styling
\DeclareCaptionFont{minusfour}{\small}
\captionsetup{aboveskip=4pt,belowskip=2pt}
\captionsetup[figure]{%
	format=hang,
	labelsep=space,
	font={minusfour,bf},
	position=bottom
}
\captionsetup[table]{%
	format=hang,
	labelsep=quad,
	font={minusfour,bf},
	position=top
}

% List layout tuning
\setlist{%
	topsep=0.3em,
	partopsep=0pt,
	itemsep=0ex plus 0.1ex,
	parsep=0pt,
	leftmargin=2em,
	rightmargin=0em,
	labelsep=0.5em,
	labelwidth=2em
}

\lstnewenvironment{tcode}
  {
    \lstset{basicstyle = \small\ttfamily,
        language=TeX,
        tabsize = 4,
        frame = single,
        escapechar = `,
        breaklines = true,
        breakatwhitespace = true,
        frameround = tttt,
    }
  }
  {}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Document Markup

% Control sheet generator
\newcommand{\makecontrolsheet}{\par
	\begingroup
      \newpage
      \global\@topnum\z@   % Prevents figures from going at top of page.
      \@maketitle
    \endgroup
  \global\let\thanks\relax
  \global\let\maketitle\relax
  \global\let\@maketitle\relax
  \global\let\@thanks\@empty
  \global\let\@author\@empty
  \global\let\@date\@empty
  \global\let\@title\@empty
  \global\let\title\relax
  \global\let\author\relax
  \global\let\date\relax
  \global\let\and\relax
}
\def\@maketitle{%
  \thispagestyle{empty}%
  \begin{center}%
    {\huge\bfseries \tzmcm@numberpage@string@titlea \par}%
  \end{center}
    {\linespread{1.5}\selectfont \tzmcm@commit@string@contents \par}

     \begin{tabularx}{13.8cm}{@{}l@{}X}
    \tzmcm@commit@string@problemnum &{\hspace{1em}\tzmcm@tokens@tihao\hfill}\\
    \cline{2-2}
    \end{tabularx}

    \medskip%
     \begin{tabularx}{13.8cm}{@{}l@{}X}
    \tzmcm@commit@string@signupnum &{\hspace{1em}\tzmcm@tokens@baominghao\hfill}\\
    \cline{2-2}
    \end{tabularx}

    \medskip%
     \begin{tabularx}{13.8cm}{@{}l@{}X}
    \tzmcm@commit@string@schoolname &{\hspace{1em}\tzmcm@tokens@schoolname\hfill}\\[-2pt]
    \cline{2-2}
    \end{tabularx}

    \medskip%
     \begin{tabularx}{13.8cm}{@{}l@{}l@{\ }X}
    \tzmcm@commit@string@membername &1. &{\hspace{.5em}\tzmcm@tokens@membera\hfill} \\[-2pt]
    \cline{3-3}
    &2.& {\hspace{.5em}\tzmcm@tokens@memberb\hfill} \\[-2pt]
    \cline{3-3}
    &3.& {\hspace{.5em}\tzmcm@tokens@memberc\hfill} \\[-2pt]
    \cline{3-3}
    \end{tabularx}

    \medskip%
    \begin{tabularx}{13.8cm}{@{}l@{}X}
    \tzmcm@commit@string@supervisorname &{\hspace{.5em}\tzmcm@tokens@supervisor\hfill}\\[-2pt]
    \cline{2-2}
    \end{tabularx}

    (Please check the above content carefully, \textbf{fill in English}, and will not be
allowed to make any changes after submission. Such as fill in error, the thesis may be
canceled qualification awards.)

  \null\hfill\begin{tabularx}{5.8cm}{@{}l@{}X}
    Date: &{\hspace{.5em}\tzmcm@tokens@date\hfill}\\[-2pt]
    \cline{2-2}
    \end{tabularx}
	}

% Section and float caption bindings
\renewcommand\contentsname{\tzmcm@cap@contentsname}
\renewcommand\refname{\tzmcm@cap@refname}
\renewcommand\indexname{\tzmcm@cap@indexname}
\renewcommand\figurename{\tzmcm@cap@figurename}
\renewcommand\tablename{\tzmcm@cap@tablename}
\renewcommand\appendixname{\tzmcm@cap@appendixname}
\renewcommand\abstractname{\tzmcm@cap@abstractname}

% Section numbering and formatting
\setcounter{secnumdepth}{3}
\setcounter{tocdepth}{2}
\renewcommand\thesubsection{\arabic{section}.\arabic{subsection}}
\renewcommand\thesubsubsection{\thesubsection.\arabic{subsubsection}}

\titleformat{\section}
{\centering\normalfont\Large\bfseries}{\thesection.}{.5em}{}
\titleformat{\subsection}
{\normalfont\large\bfseries}{\thesubsection}{.5em}{}
\titleformat{\subsubsection}
{\normalfont\normalsize\bfseries\itshape}{\normalfont\bfseries\textrm{\thesubsubsection}}{.5em}{}
\titleformat{\paragraph}[runin]
{\normalfont\normalsize\bfseries}{\theparagraph}{.5em}{}
\titlespacing*{\section} {0pt}{2.3ex plus 0.6ex minus .2ex}{1.3ex plus .2ex}
\titlespacing*{\subsection} {0pt}{1.9ex plus 0.5ex minus .2ex}{0.9ex plus .2ex}
\titlespacing*{\subsubsection}{0pt}{1.5ex plus 0.4ex minus .2ex}{0.7ex plus .2ex}

% Table of contents styling
\titlecontents{section}[0pt]{\bfseries}
{{\thecontentslabel}.\enspace }{}{\titlerule*[0.5pc]{.}\contentspage}
\titlecontents{subsection}[13pt]{\rmfamily}
{\thecontentslabel\hskip.5em}{}{\titlerule*[0.5pc]{.}\contentspage}
\titlecontents{subsubsection}[35pt]{\itshape}
{{\normalfont\textrm{\thecontentslabel}}\hskip.5em}{}{\titlerule*[0.5pc]{.}\normalfont\textrm{\contentspage}}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Define new environment and command
%% Summary Sheet (abstract) environment
\def\abstract{%
    \if@twocolumn
      \begin{center}  \the\year\ APMCM summary sheet \end{center}%
    \else
	\newpage
\begin{center}
\begin{tabularx}{8cm}{|l|X|}
\hline%
Team Number:&\tzmcm@tokens@baominghao\\
\hline%
Problem Chosen:& \tzmcm@tokens@tihao\\
\hline%
\end{tabularx}
\end{center}
\noindent\rule{\textwidth}{2pt}
    \begin{center}  \the\year\ APMCM summary sheet \end{center}%
    \fi}
\def\endabstract{\vspace{0.6em}\par\if@twocolumn\endquotation\else\fi
    \normalsize\rm}

\newcommand\keywords[1]{%
	\renewcommand{\tzmcm@tokens@keywords}{#1}
	\par
	\vskip1ex
	{\noindent\bfseries\tzmcm@cap@keywordsname:}~{\tzmcm@tokens@keywords}
	}

\renewenvironment{quotation}
	{\list{}{\listparindent 2em%
	 \itemindent \listparindent
	 \rightmargin\z@
	 \leftmargin\z@
	 \parsep \z@ \@plus\p@}%
	\item\relax}
	{\endlist}

% Bibliography formatting
\renewenvironment{thebibliography}[1]
     {\section{\refname}%
      \@mkboth{\MakeUppercase\refname}{\MakeUppercase\refname}%
      \list{\@biblabel{\@arabic\c@enumiv}}%
           {\settowidth\labelwidth{\@biblabel{#1}}%
            \leftmargin\labelwidth
            \advance\leftmargin\labelsep
            \@openbib@code
            \usecounter{enumiv}%
            \let\p@enumiv\@empty
            \renewcommand\theenumiv{\@arabic\c@enumiv}}%
      \sloppy
      \clubpenalty4000
      \@clubpenalty \clubpenalty
      \widowpenalty4000%
      \sfcode`\.\@m}
     {\def\@noitemerr
       {\@latex@warning{Empty `thebibliography' environment}}%
      \endlist}

\newcommand*\tihao[1]{%
	\renewcommand{\tzmcm@tokens@tihao}{#1}}
\newcommand*\baominghao[1]{%
	\renewcommand{\tzmcm@tokens@baominghao}{#1}}
\newcommand*\schoolname[1]{%
	\renewcommand{\tzmcm@tokens@schoolname}{#1}}
\newcommand*\membera[1]{%
	\renewcommand{\tzmcm@tokens@membera}{#1}}
\newcommand*\memberb[1]{%
	\renewcommand{\tzmcm@tokens@memberb}{#1}}
\newcommand*\memberc[1]{%
	\renewcommand{\tzmcm@tokens@memberc}{#1}}
\newcommand*\supervisor[1]{%
	\renewcommand{\tzmcm@tokens@supervisor}{#1}}
\newcommand*\filldate[1]{%
	\renewcommand{\tzmcm@tokens@date}{#1}}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Load default configuration at document begin
\AtBeginDocument{\makeatletter\input{apmcmthesis.cfg}\makeatother}

\endinput
