# Research page and README assets

## Rarefaction–shock animation

[`interaction-case9.gif`](interaction-case9.gif) (1440 × 810) and
[`interaction-case9.mp4`](interaction-case9.mp4) (1920 × 1080) show the
representative interaction of Figures 2 and 5: Case 9, with initial shock
velocity m = 0.25, jump A = 1 and separation g = 1/16, on 256 periodic cells at
target Courant number 1.6 (actual Δt/Δx = 2). Each of the 33 frames is one
stored state, from t/t<sub>a</sub> = 0 to 2 in steps of 1/16. Nothing is
interpolated between steps.

| Panel | Data | Source |
|---|---|---|
| Velocity near the shock | Cell averages of the exact entropy solution, the learned flux (arm 0) and the same model with every candidate weight set to 1/6 (arm 1); x is measured from the analytical front in cells | [`case9_cfl1.6.npz`](../../study/history/case9_cfl1.6.npz) |
| States on either side of the front | One-sided states fitted at the tracked front (selected-profile extraction; all 33 times accepted) and the analytical states | [`all_motion.csv`](../../study/motion/selected/all_motion.csv) |
| Departure from the initial straight path | (x<sub>s</sub> − x<sub>s,0</sub> − m t)/Δx for the fitted front and the analytical solution, Eq. (3) | same files |

At t/t<sub>a</sub> = 2 the fitted learned front lies 0.056 cells from the
analytical front (Table XXV reports 0.05551). The uniform-weight run has no
front measurement, so it appears in the left panel only. The animation was
drawn from these files with Matplotlib; it adds no data.
[`interaction-case9-poster.png`](interaction-case9-poster.png) is its final frame,
shown on the research page before the video plays.

## Figures

`figure-01.png`, `figure-03.png` and `figure-05.png` are Figures 1, 3 and 5 of
*Linking State Transport to Shock Motion Using a Conservative Learned Flux*,
rendered at 300 dpi from the manuscript PDF and cropped to the figure.
`figure-02.svg` and `figure-04.svg` are the authors' vector files of Figures 2
and 4. Their plotted data, panel labels and appearance have not been changed.
The research page shows single panels by cropping the unchanged files with CSS;
`social-card.png` (the link-preview image) places a rendering of panel (a) of
Figure 2 beside the study title. The repository's source-code license does not
determine the paper's publication license.

## Fonts and page

The locally served Hanken Grotesk and Newsreader fonts come from Google Fonts
and keep their SIL Open Font License files. They are served as WOFF2 files
converted from the original TTF files without other changes. Local fonts keep
the research page independent of third-party font requests. The static page
needs no JavaScript, analytics or application server.

`favicon.svg`, `favicon-32.png` and `apple-touch-icon.png` show a rarefaction
ramp followed by a shock drop.
