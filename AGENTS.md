# Publishing rules

- Maintain this static GitHub Pages site by hand. Keep all runtime assets local and use relative URLs.
- Give each dataset, trajectory and model combination a unique ID. Preserve published replay URLs.
- Use official MuJoCo sim-dr scores for seeds 100 through 104. Mark success only for 5/5. Report missing evaluations separately. Show the seed 100 recording when available.
- Label any post-hoc evaluation of an interrupted run, identify added code and exclude the run from averages.
- In `cases.json`, list the files from the selected run in reading order. Start with the actual planner, optimizer or controller, include its relevant helpers, and keep the execution entry point last. Show one tab per file.
- Preserve the algorithm and object poses. Exclude unrelated experiments, logs, credentials, private links and machine paths.
- Keep the model, status and dataset filters and a single 3D Replay action per recorded case. Test playback and file switching on desktop and mobile.
- Publish new results together after the requested batch finishes. Check the diff, verify the public site and keep all evaluation work outside this repository.
