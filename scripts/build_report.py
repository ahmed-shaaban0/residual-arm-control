"""Compile paper/report.typ to paper/report.pdf."""

from pathlib import Path

import typst

ROOT = Path(__file__).resolve().parents[1]


def main():
    paper = ROOT / "paper"
    typst.compile(paper / "report.typ", output=paper / "report.pdf", root=ROOT)


if __name__ == "__main__":
    main()
