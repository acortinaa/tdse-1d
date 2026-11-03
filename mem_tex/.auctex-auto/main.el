;; -*- lexical-binding: t; -*-

(TeX-add-style-hook
 "main"
 (lambda ()
   (TeX-add-to-alist 'LaTeX-provided-class-options
                     '(("article" "11pt")))
   (TeX-add-to-alist 'LaTeX-provided-package-options
                     '(("inputenc" "utf8") ("fontenc" "T1") ("graphicx" "") ("longtable" "") ("wrapfig" "") ("rotating" "") ("ulem" "normalem") ("amsmath" "") ("amssymb" "") ("capt-of" "") ("hyperref" "")))
   (add-to-list 'LaTeX-verbatim-macros-with-braces-local "href")
   (add-to-list 'LaTeX-verbatim-macros-with-braces-local "hyperimage")
   (add-to-list 'LaTeX-verbatim-macros-with-braces-local "hyperbaseurl")
   (add-to-list 'LaTeX-verbatim-macros-with-braces-local "nolinkurl")
   (add-to-list 'LaTeX-verbatim-macros-with-braces-local "url")
   (add-to-list 'LaTeX-verbatim-macros-with-braces-local "path")
   (add-to-list 'LaTeX-verbatim-macros-with-delims-local "path")
   (TeX-run-style-hooks
    "latex2e"
    "article"
    "art11"
    "inputenc"
    "fontenc"
    "graphicx"
    "longtable"
    "wrapfig"
    "rotating"
    "ulem"
    "amsmath"
    "amssymb"
    "capt-of"
    "hyperref")
   (LaTeX-add-labels
    "sec:org06aff50"
    "sec:orgfecd3c4"
    "sec:org2b7657d"
    "eq:schrodinger-time-depend"
    "eq:normalization"
    "sec:orgfc494de"
    "eq:schrodinger-1d"
    "eq:schrodinger-free"
    "sec:org6016ebb"
    "eq:schrodinger-dimensionless"
    "eq:schrodinger-dimensionless-free"
    "eq:plane-wave"
    "eq:dispersion"
    "sec:orgf9bdb2a"
    "eq:gaussian-initial"
    "eq:gaussian-solution"
    "eq:mean-position"
    "eq:wavepacket-width"
    "sec:org65ff0bf"
    "eq:second-derivative"
    "eq:crank-nicolson"
    "eq:matrix-system"
    "sec:orga53091b"
    "sec:org6dea3c1"))
 :latex)

