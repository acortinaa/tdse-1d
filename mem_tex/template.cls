% template.cls
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{template}[2025/10/07 Plantilla personalizada de Álvaro Cortina]

\LoadClass[12pt]{article}

% Paquetes básicos
\RequirePackage[utf8]{inputenc}
\RequirePackage[T1]{fontenc}
\RequirePackage[spanish,es-nodecimaldot]{babel}
\RequirePackage{geometry}
\RequirePackage{graphicx}
\RequirePackage{mathptmx}
\RequirePackage{amsmath, amssymb, amsthm}
\RequirePackage{float}
\RequirePackage{subcaption}
\RequirePackage{parskip}
\RequirePackage{fancyhdr}
\RequirePackage{lastpage}
\RequirePackage{xcolor}
\RequirePackage{caption}
\RequirePackage{setspace}
\RequirePackage{titlesec}
\RequirePackage{authblk}
\RequirePackage{ragged2e}
\RequirePackage{booktabs}
\RequirePackage{hyperref}
\RequirePackage[htt]{hyphenat}
\RequirePackage[backend=biber, style=numeric]{biblatex}
\hypersetup{
    colorlinks=true,
    linkcolor=cyan,
    filecolor=magenta,
    urlcolor=cyan,
    pdftitle={Trabajo Fin de Máster},
}
% Permitir guiones automáticos y ajuste de tolerancia
\hyphenpenalty=500
\exhyphenpenalty=500
\tolerance=2000
%\emergencystretch=2em

% Estilo de secciones
\titleformat{\section}{\large\bfseries}{\thesection}{1em}{}
\titleformat{\subsection}{\normalsize\bfseries}{\thesubsection}{1em}{}

% Encabezado y pie de página
\pagestyle{fancy}
\fancyhfoffset[L,R]{0pt}
\setlength{\headwidth}{\textwidth}
\fancyhf{}
\lhead{\textit{Álvaro Cortina Piedra}}
\rhead{Trabajo Final HCAM}
\rfoot{Página \thepage\ de \pageref{LastPage}}
\lfoot{Simulación numérica de la ecuación de Schrödinger dependiente del tiempo}
\renewcommand{\headrulewidth}{1pt}
\renewcommand{\footrulewidth}{1pt}
\RequirePackage{xcolor}
\RequirePackage{caption}
\RequirePackage{setspace}
\RequirePackage{titlesec}
\RequirePackage{authblk}
\RequirePackage[most]{tcolorbox} % Para crear cajas coloreadas y personalizadas
% -----------------------------
% Entorno para notas teóricas
% -----------------------------
\newtcolorbox{NotaTeorica}[1][]{
  colback=gray!10,       % color de fondo (10% saturación)
  colframe=gray!50,      % color del borde
  coltitle=black,        % color del título
  fonttitle=\bfseries,   % título en negrita
  title=#1,              % permite pasar un título opcional
  boxrule=0.8pt,         % grosor del borde
  arc=3mm,               % bordes redondeados
  left=3mm, right=3mm, top=2mm, bottom=2mm, % márgenes internos
  breakable             % permite que la caja se divida en varias páginas
}

\newtheorem{theorem}{Teorema}[section]   % 'section' opcional para numeración por sección
\newtheorem{corollary}[theorem]{Corolario}

% Configuración de geometría
\geometry{a4paper, margin=1in}

% Hiperv
