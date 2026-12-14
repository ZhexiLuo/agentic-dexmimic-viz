# Agentic DexMimic

Static evaluation dashboard for GitHub Pages. Serve this directory with
`python3 -m http.server 8000 --bind 127.0.0.1` and open the local site.
All viewer assets, recordings and displayed source files are served from this repository.

GPT-6 Extra and Claude Opus 5.5 use the launch identifiers `gpt-6.3-astra`
and `claude-opus-5-5`. The datasets are TACO, HOT3D, DexterHand, OakInk2 and ARCTIC.
The table summarizes seeds 100–104. Each interactive replay shows seed 100.
Interrupted sessions show the origin of the scores and do not affect the averages.
The source panel opens the algorithm first. Each tab shows a separate file
from the selected solution, including the controller entry point.

For manual updates, add the recording and shared `hands-<task_id>.json` under `data/`, its preview under `thumbs/`,
and the original scripts under `source/<id>/`. Add a matching record to
`cases.json` using a unique ID. Check the local preview before publishing to main.

The viewer adapts DexRetargetBench. Its bundled runtime and hand geometry
notices are included in the replay page. See lucide-license.txt for icon credits.
