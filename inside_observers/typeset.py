"""Usage: python typeset.py /directory/with/NotoSansCJKsc-fonts"""
from pathlib import Path
import sys
import typst
root=Path(__file__).resolve().parent
typst.compile(str(root/'report.typ'),output=str(root/'report.pdf'),font_paths=sys.argv[1:])
