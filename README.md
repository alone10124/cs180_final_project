# CS 180 Final Project report: Relive the Moment: 3D Room Reconstruction from a Christmas Ball

This branch (`gh-pages`) is the project website, served by GitHub Pages at
https://alone10124.github.io/cs180_final_project/

Everyone with write access to this repository can edit the page.

## Editing

- The whole report is one file: `index.html`. Edit it on GitHub (pencil icon) or locally, then commit to `gh-pages`. The site updates about a minute after each push.
- Styles: `assets/style.css`. 360° viewer and contents highlighting: `assets/viewer.js` (no dependencies).
- Smooth scrolling: `assets/project-page-effects.js` with the vendored `assets/lenis.min.js`. Light/dark toggle: `assets/theme.js`.
- Figures: `assets/img/` (JPEG, at most 2048 px wide). Videos: `assets/video/` (H.264 MP4).
- The pipeline diagram is inline SVG in `index.html` (section "Pipeline at a glance").
- Team reflections: replace the placeholder text in section 7 ("Team reflections").

## Preview locally

```
python -m http.server 8000
```

then open http://localhost:8000. (Opening `index.html` directly from disk works too, but the 360° viewer needs a server.)

## Sources

- Christmas-ball code and outputs: branch `the_working_final`
- Soda-can pipeline: branch `sodacan-pipeline`
- Flow-matching / SDEdit experiments: branch `xiang`
