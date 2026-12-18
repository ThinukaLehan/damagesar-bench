# IEEE Access manuscript (main)

Since 18 Dec 2026 `main.tex` here is the **main manuscript** (paper v11, target venue IEEE Access) and is edited
directly. It started as the output of `make_access.py` from the JSTARS file (paper v10); that script is retired and
refuses to run, and `../jstars/main.tex` is superseded. Figures, photos and `refs.bib` are still read from
`../jstars/`. Every number comes from `../CLAIMS_LEDGER.md`.

## Build

Copy the official IEEE Access template files into this folder (`ieeeaccess.cls`, `IEEEtran.cls`, `IEEEtran.bst`,
`logo.png`, `notaglinelogo.png`, `bullet.png`; not redistributed here, see `.gitignore`), then:

```
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The references and figures are read from `../jstars/`. Author photos are framed placeholders until the photos exist.
