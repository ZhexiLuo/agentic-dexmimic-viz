# Agentic DexMimic

Static evaluation dashboard for GitHub Pages. Serve this directory with
`python3 -m http.server 8000 --bind 127.0.0.1` and open the local site.
All viewer assets, recordings and displayed Python files are served from this repository.

The TACO run shown as GPT-6 Extra used the launch identifier `gpt-6.3-astra`.
The table summarizes seeds 100–104. Each interactive replay shows seed 100.
The source panel opens the algorithm first. Each tab shows a separate file
from the selected solution, including the controller entry point.

For manual updates, add the recording under `data/`, its preview under `thumbs/`,
and the original scripts under `source/<id>/`. Add a matching record to
`cases.json` using a unique ID. Check the local preview before publishing to main.

The viewer adapts DexRetargetBench. Its bundled runtime and hand geometry
notices are included in the replay page. See lucide-license.txt for icon credits.
