# Image_Subtraction_ILMT

A standalone image-subtraction tool for the **International Liquid Mirror Telescope (ILMT)**. You give it a science image, a reference image and a sky coordinate. It cuts out the same region from both images, matches their PSFs with a fitted convolution kernel, and writes the difference image with a WCS header.

The subtraction is the same method used by the ILMT transient detection pipeline, [PyLMT](https://github.com/kumarpranshu/PyLMT), packaged here as a command-line tool for making difference images of individual targets. Examples are follow-up of a transient, checking a candidate, or producing figures.

## Features

- Cuts out square or rectangular regions at the same sky position in both images, using each image's own WCS.
- Background subtraction with `photutils.Background2D`.
- Automatic selection of isolated, unsaturated, well-shaped stars for fitting the kernel.
- Three kernel models:
  - **Bramich**: a free pixel-grid kernel (default)
  - **Alard–Lupton**: Gaussians multiplied by polynomial terms
  - **Double-Gaussian**
- Kernel fit weighted by the noise in each pixel (background noise plus Poisson noise from the gain).
- Optional fine alignment of the science image to the reference (`finetune` in `WCS_align.py`).
- Output: the difference image and both cutouts, with WCS headers, bundled in one zip file.

## Files

| File | Purpose |
|---|---|
| `subtract.py` | Command-line tool: cutouts, kernel fitting, subtraction, output |
| `WCS_align.py` | `Align()` for WCS-based alignment of full frames, and `finetune()` for fine alignment from star positions |

## Requirements

- Python 3.9–3.11
- Packages listed in `requirements.txt`

```bash
conda create -n ilmtsub python=3.10
conda activate ilmtsub
pip install -r requirements.txt
```

The science and reference images must be **astrometrically calibrated**. The headers need a `CD` matrix (`CD1_1`, `CD1_2`, `CD2_1`, `CD2_2`), `CTYPE1/2`, `CUNIT1/2` and a `DATE` keyword.

## Usage

```bash
python subtract.py -s SCIENCE.fits -r REFERENCE.fits -c hhmmss.s:ddmmss.s -v OUTPUT_DIR/
```

Example:

```bash
mkdir -p diff_cutouts
python subtract.py -s science.fits -r reference.fits -c 123456.7:291234.5 -v diff_cutouts/
```

| Option | Default | Description |
|---|---|---|
| `-s`, `--sci` | — | Science image (required) |
| `-r`, `--ref` | — | Reference image (required) |
| `-c`, `--coord` | — | Target position as `hhmmss.s:ddmmss.s`, e.g. `123456.7:291234.5` (required) |
| `-v`, `--save` | ILMT path | Output folder. Always set this; the folder must exist |
| `-o`, `--out` | auto | Name of the difference image (include `.fits`) |
| `-e`, `--size` | `2048` | Side of a square cutout, in pixels |
| `-d`, `--rect` | `0:0` | Rectangular cutout as `rows:columns`, e.g. `1024:4096`. Overrides `--size` |
| `-p`, `--peak` | `1500` | Peak threshold (counts) for finding stars to fit the kernel |
| `-k`, `--kernel` | `7` | Kernel size in pixels (odd number) |
| `-n`, `--stamps` | `50` | Maximum number of stars used to fit the kernel |
| `-m`, `--method` | `Bramich` | `Bramich`, `Alard-Lupton` or `Double-Gaussian` |

If the run stops with *"No stars found"*, lower `--peak` or use a larger cutout.

## Output

In the output folder, the tool writes one zip file per run, named `<science>_<reference>-S-<size>-C-<coord>-D-<date>.zip`. It contains:

- the difference image (science minus convolved reference)
- the science cutout
- the reference cutout

All three have a WCS header centred on the requested coordinate.

## Customisation

The code was written for ILMT images, and its settings are tuned for them. Users can customise the code for their own data and needs. The most useful settings are the arguments of the `subtraction()` function in `subtract.py`:

- **`gain`:** detector gain in e⁻/ADU (default `4`). Set it for your detector.
- **`background_grid_size`:** background box size (default `512×512` pixels). Use smaller boxes for small cutouts.
- **`sigma_thresh_low`, `sigma_thresh_up`, `full_well_cap`:** star-selection cuts on width and saturation.
- **`isolated_stars`:** use only isolated stars for the kernel fit.
- **`fine_align`:** run `finetune()` before subtraction.
- **`align_images`:** run `astroalign` registration before subtraction.

The coordinate parser expects two-digit hours and degrees in the format above, as used for the ILMT field.

## Citation

If you use this code, please cite:

Pranshu, K., Misra, K., Ailawadhi, B., Dubey, M., Dukiya, N., Filali, S., Hickson, P., Kumar, B., Negi, V., Surdej, J. (2025).
*PyLMT: a transient detection pipeline for the 4-m International Liquid Mirror Telescope.*
MNRAS, 538(1), 133–152. [doi:10.1093/mnras/staf206](https://doi.org/10.1093/mnras/staf206) · [arXiv:2502.00556](https://arxiv.org/abs/2502.00556)

```bibtex
@article{2025MNRAS.538..133P,
  author  = {Pranshu, Kumar and Misra, Kuntal and Ailawadhi, Bhavya and Dubey, Monalisa and
             Dukiya, Naveen and Filali, Sara and Hickson, Paul and Kumar, Brajesh and
             Negi, Vibhore and Surdej, Jean},
  title   = {{PyLMT: a transient detection pipeline for the 4-m International Liquid Mirror Telescope}},
  journal = {Monthly Notices of the Royal Astronomical Society},
  year    = {2025},
  volume  = {538},
  number  = {1},
  pages   = {133--152},
  doi     = {10.1093/mnras/staf206},
  eprint  = {2502.00556},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.IM}
}
```

The Bramich and Alard–Lupton methods are described in:
- Alard, C. & Lupton, R. H. (1998), ApJ, 503, 325
- Bramich, D. M. (2008), MNRAS, 386, L77


## Acknowledgements

Thanks to the ILMT collaboration. The `FunArray` padded-slicing helper is adapted from a Stack Overflow answer by M. Seifert.

## License

Released under the MIT License; see [`LICENSE`](LICENSE).
