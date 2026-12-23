"""Rewrite a TorchScript archive without *.debug_pkl (they embed source paths of the build machine). usage: strip_debug.py in.pt out.pt"""
import sys, zipfile
src, dst = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zo:
    for it in zi.infolist():
        if it.filename.endswith(".debug_pkl"): continue
        zo.writestr(it, zi.read(it.filename))
print("kept", len(zipfile.ZipFile(dst).namelist()), "of", len(zipfile.ZipFile(src).namelist()))
