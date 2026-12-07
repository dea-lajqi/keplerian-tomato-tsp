#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=4
R=reproduction
mkdir "$R"
P=prior_inputs
python -B geometry.py > "$R/geometry.log"
python -B phase_lock.py --span 3 --step .003 --passes 2 --out "$R/phase_lock_candidate.json" > "$R/phase_lock.log"
python -B joint_terminal.py --anchor anchor.json --step .0625 --low-step .03125 --low-span 6 --width 500 --low-width 700 --out "$R/joint_terminal_coarse.json" > "$R/joint_terminal_coarse.log"
# Original fine-grid attempt was externally interrupted after its high atlas.
# python -B joint_terminal.py --anchor anchor.json --out "$R/joint_terminal_candidate.json"
python -B independent_sweep.py --reverse --extra C1 --width 12 --dense-width 12 --seconds 40 --out "$R/reverse_C1.json" > "$R/reverse_C1.log"
python -B energy_atlas.py --phases 64 --batch 12 --out "$R/energy_c1_64.jsonl" > "$R/energy_c1_64.log"
python -B energy_atlas.py --phases 192 --batch 12 --out "$R/energy_c1_192.jsonl" > "$R/energy_c1_192.log"
python -B energy_atlas.py --lo 112 --hi 138 --phases 192 --batch 12 --out "$R/energy_c2_192.jsonl" > "$R/energy_c2_192.log"
python -B resource_frontier.py medium.kttsp seed.json "$R/energy_c1_frontier.json" --atlas "$P/dense_c1.json" --jsonl "$P/phase_events.jsonl" --jsonl "$P/normal_c1.jsonl" --jsonl "$P/extra_c1.jsonl" --jsonl "$P/plane25.jsonl" --jsonl "$R/energy_c1_192.jsonl" --lo 41 --hi 69 --budget 1 --width 5000 --seconds 20 > "$R/energy_c1_frontier.log"
python -B resource_frontier.py medium.kttsp seed.json "$R/energy_c2_frontier.json" --atlas "$P/dense_c2.json" --jsonl "$P/phase_events.jsonl" --jsonl "$P/normal_c2.jsonl" --jsonl "$P/plane25.jsonl" --jsonl "$R/energy_c2_192.jsonl" --lo 112 --hi 138 --budget 0 --seconds 20 > "$R/energy_c2_frontier.log"
python -B staged_energy_sweep.py --reverse --extra C1 --out "$R/reverse_energy" --stages 2 --phases 48 --low-phases 48 --cross-phases 48 --dense-width 250 > "$R/reverse_energy_0.log"
python -B staged_energy_sweep.py --reverse --extra C1 --out "$R/reverse_energy" --resume --stages 2 --phases 64 --low-phases 48 --cross-phases 48 --dense-width 400 --width 1200 --extra-phases 48 > "$R/reverse_energy_2.log"
python -B staged_energy_sweep.py --reverse --extra C1 --out "$R/reverse_energy" --resume --stages 3 --phases 64 --low-phases 64 --cross-phases 48 --dense-width 400 --width 1200 --extra-phases 48 > "$R/reverse_energy_4.log"
python -B staged_energy_sweep.py --reverse --extra C1 --out "$R/reverse_energy" --resume --stages 2 --phases 64 --low-phases 64 --cross-phases 48 --dense-width 400 --width 1200 > "$R/reverse_energy_7.log"
python -B staged_energy_sweep.py --extra C0 --out "$R/forward_energy" --stages 2 --phases 64 --low-phases 64 --cross-phases 48 --dense-width 400 > "$R/forward_energy_0.log"
python -B staged_energy_sweep.py --extra C0 --out "$R/forward_energy" --resume --stages 2 --phases 192 --low-phases 64 --cross-phases 64 --dense-width 400 --width 2200 --extra-phases 96 > "$R/forward_energy_2.log"
python -B staged_energy_sweep.py --extra C0 --out "$R/forward_energy" --resume --stages 2 --phases 64 --low-phases 64 --cross-phases 64 --dense-width 500 --width 1200 > "$R/forward_energy_4.log"
python -B staged_energy_sweep.py --extra C0 --out "$R/forward_energy" --resume --stages 3 --phases 96 --low-phases 64 --cross-phases 64 --dense-width 500 --width 1200 > "$R/forward_energy_6.log"
python -B suffix_energy_profiles.py --kind high --phases 128 --out "$R/suffix_high.jsonl" > "$R/suffix_high.log"
python -B suffix_energy_profiles.py --kind cross --phases 96 --out "$R/suffix_cross.jsonl" > "$R/suffix_cross.log"
python -B suffix_energy_profiles.py --kind low --phases 96 --out "$R/suffix_low.jsonl" > "$R/suffix_low.log"
# Original 3000-width suffix run was externally interrupted; successful 600-width run:
python -B recombine.py medium.kttsp seed.json "$R/suffix_energy_candidate.json" --anchor anchor.json --jsonl "$R/suffix_high.jsonl" --jsonl "$R/suffix_cross.jsonl" --jsonl "$R/suffix_low.jsonl" --lo 138 --hi 180 --width 600 --band 43 --budget 1 --seconds 30 > "$R/suffix_energy_search_600.log"
python -B backward_deadline.py --lo 112 --hi 138 --budget 0 --atlas "$P/dense_c2.json" --jsonl "$P/phase_events.jsonl" --jsonl "$P/normal_c2.jsonl" --jsonl "$P/plane25.jsonl" --jsonl "$R/energy_c2_192.jsonl" --out "$R/backward_c2.json" > "$R/backward_c2.log"
python -B backward_deadline.py --lo 41 --hi 69 --budget 1 --width 6000 --atlas "$P/dense_c1.json" --jsonl "$P/phase_events.jsonl" --jsonl "$P/normal_c1.jsonl" --jsonl "$P/extra_c1.jsonl" --jsonl "$P/plane25.jsonl" --jsonl "$R/energy_c1_192.jsonl" --out "$R/backward_c1.json" > "$R/backward_c1.log"
python -B recombine.py medium.kttsp seed.json "$R/global_energy_candidate.json" --atlas "$P/dense_c1.json" --atlas "$P/dense_c2.json" --jsonl "$P/phase_events.jsonl" --jsonl "$P/extra_c1.jsonl" --jsonl "$P/extra_c2.jsonl" --jsonl "$P/middle_partition.jsonl" --jsonl "$P/plane25.jsonl" --jsonl "$R/energy_c1_192.jsonl" --jsonl "$R/energy_c2_192.jsonl" --jsonl "$R/suffix_high.jsonl" --jsonl "$R/suffix_cross.jsonl" --jsonl "$R/suffix_low.jsonl" --anchor "$P/anchor155.json" --anchor "$P/anchor153586.json" --anchor "$P/anchor153342.json" --anchor "$P/anchor_band.json" --width 350 --band 24 --resource-strata --seconds 24 > "$R/global_energy.log"
