# Demo Run

This project includes a rendered demo sketchbook video:

![Demo summary](assets/summary.gif)

[Watch demo video (MP4)](assets/sketchbook.mp4)

Direct link: [assets/sketchbook.mp4](assets/sketchbook.mp4)

## Reproduce This Demo

Generate the 100-step wide left-to-right sketchbook:

`uv run python apps/cli.py sketchbook-agent --input input/Leban/flick.png --count 100 --width 3840 --height 1024 --left-to-right --output-dir output/meta_run_100 --start dab`

Curate PNG frames into MP4:

`uv run python apps/cli.py curate-sketchbook --input-dir output/meta_run_100 --output output/meta_run_100/sketchbook.mp4 --fps 12`
