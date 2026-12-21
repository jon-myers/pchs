# All figure PDFs are included, so building the article needs only LaTeX.
.PHONY: pdf figures
pdf:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

figures:
	uv run --extra notation python figures.py
