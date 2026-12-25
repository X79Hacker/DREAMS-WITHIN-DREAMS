# Dreams Within Dreams: Adaptive Geometric Memory for Embodied Intelligence

Phiroj Pandey | Research code and evidence archive | December 2026

## Scope
This archive documents exploratory experiments on compact, persistent geometric representations of observed environmental boundaries. It contains experimental summaries, terminal transcripts, protocols and figures. Original Python implementations are included under src/. This is an exploratory research archive, not a peer-reviewed publication or a fully reproducible release.

## Experimental evidence
- `simulation/`: original simulation poster and its raster preview. V96b evaluated 14 episodes across four shared layouts, with 2,404 updates per budget (120, 256, 512 bytes).
- `physical/trial_05/`: separate full (142 frames) and smoke evaluations, each with 12 methods and eight budgets. Each summary contains 96 method-budget rows.
- `comparative_benchmarks/`: supplied combined simulation and physical summary and regenerated plots.
- `temporal_retention/`: retention by age, preserving the original weighting and axis fields.
- `robustness/`: V78b pose perturbation, paired comparisons and episode displacement tables recovered from terminal output.
- `representation/`: V81c paired geometric representation comparisons recovered from terminal output.
- `protocols/` and `archive/`: original protocols, transcripts and archival copies. The legacy plotting script is preserved for reference; its paths refer to the previous archive layout.

## Selected findings
At 256 bytes in the V96b simulation poster, cost-aware Fourier achieved 98.2841% F1 and 96.4514% historical recall, compared with 98.1086% and 96.0725% for optimized quadratic Bézier. The paired F1 difference was +0.1755 percentage points (exploratory 95% bootstrap interval 0.0993–0.2467). Mean update latency was 6.79 versus 5.28 ms.

At 32 bytes in physical Trial 05, quadratic-one achieved 94.6439% F1 and 80.0245% historical recall; Fourier-one achieved 94.6033% and 80.0245%. These results do not establish universal Fourier superiority.

## Provenance and limitations
Original source files are preserved byte-for-byte under descriptive filenames. `evidence_file_manifest.csv` records their previous paths and SHA-256 digests. CSV blocks extracted from terminal logs may not represent complete original files. Benchmark plots were regenerated from recovered summary tables with AI-assisted archival tooling; they are not original camera images or newly measured results. The original poster is unchanged.

Observed-history agreement is not independent physical ground truth. The packet budget excludes working RAM. The simulation comparisons are exploratory, not independent held-out validation. Dream II predictive reasoning is proposed, not established here. Processed observations for Trials 02/04/05, calibration assets and physical comparison videos are included in V5. Raw camera recordings, original simulation inputs and complete later benchmark outputs are not included. Original reported experiments were not rerun; separate synthetic verification checks were executed. Review logs for local paths and private information before publishing.

## Related research platforms
- https://github.com/X79Hacker/VISOMETRA
- https://github.com/X79Hacker/DYNORA

## Implementation and verification
The 278 uploaded Python files are preserved byte-for-byte in `src/simulation/` and `src/physical/`, including historical versions and duplicates to retain dependencies. `source_inventory.csv` records SHA-256 digests, syntax checks and static imports. V96b is the principal implementation associated with the simulation poster; V98–V102 are later investigations, not interchangeable with the poster protocol.

From `src/simulation/`, run `python dwd_v96b.py --self-test`, `python dwd_v98.py --self-test`, `python dwd_v99.py --self-test`, and `python dwd_v101_retention.py --self-test`. All four passed during archive preparation. V102 also completed a small synthetic smoke run at 32 bytes, 3 frames and seed 1. Its output is isolated under `verification/`, not mixed with original results.

Full simulation replay requires the original manifest, episode datasets and frozen reference outputs. Physical replay requires processed observations and calibration data. Example from `src/physical/`: `python evaluate_physical_all_controls.py --v96b ../simulation/dwd_v96b.py --observations /path/to/observations.jsonl --out /path/to/new_output`. Some historical scripts have local paths and additional dependencies; no portability guarantee is made. Review source and logs for private information before public release.

## V5 original experimental assets
- `physical/calibration/`: three original calibration directories, including nine NPZ files, calibration photographs and scripts. Python bytecode caches were omitted.
- `physical/processed_observations/`: nine processing variants of Trials 02, 04 and 05. These are derived observations, not nine independent trials or raw camera recordings. JSONL records were parsed successfully; see `verification/physical_observation_inventory.csv`.
- `simulation/original_visualizations/`: seven V93 visualization runs with original PNG, SVG, NPZ, CSV and protocol files. These are distinct from regenerated benchmark plots.
- `physical/demonstrations/`: three original MP4 archive entries. Two share the filename comparison.mp4; the second is stored under archive_entry_2 to avoid overwriting. Camera/non-camera provenance is not inferred from archive order.
- All 278 scripts in the newly uploaded source ZIP match V4 byte-for-byte.

V5 checks cover ZIP CRC integrity, source equality and JSONL parsing, not independent experimental reproduction, calibration accuracy or video content validation. Original directory inventories were used for discovery but excluded from the public-facing archive because they contain machine-specific information. Review all assets for privacy and permissions before publication. Original simulation videos were listed locally but not uploaded.
