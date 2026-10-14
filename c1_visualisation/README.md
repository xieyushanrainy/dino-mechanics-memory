# PhysTrace C1 rigid gallery

This is a separate local-first static gallery for the selected B4 + C1 rigid
diffusion model.  It deliberately does not share hosting identity, deployment
configuration, Git metadata, or writable output paths with `../visualisation`.

The object population and layout are inherited read-only from the original
PhysTrace gallery: 34 rigid objects across train, validation and test, with four
floor and four box rollouts per object.

## Build locally

From the repository root:

```bash
PYTHONPATH=src:. python -m experiments.realistic_box_support_diffusion_v1.export_c1_gallery
python c1_visualisation/scripts/render_c1_gallery.py
python c1_visualisation/scripts/build_site.py
python c1_visualisation/scripts/validate_site.py
python -m http.server 4173 --directory c1_visualisation/dist
```

Open `http://localhost:4173/`.

No publication command or Cloudflare/Sites project identifier is stored here.
