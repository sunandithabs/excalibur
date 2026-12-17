# excalibur

code for "excalibur: a lifecycle threat model for adaptive can intrusion detection".

an attacker who controls can timing during calibration can poison the baseline an adaptive ids learns. this repo measures what that costs in detection on the road dataset.

## history

the original code for the first version of the paper was lost. this repo is a rebuild from the paper's method, extended with a harm test on labeled attacks, a second detector, defenses and statistics. the shift values from table ii reproduce. the early-window flag counts do not.

## setup

    python -m venv .venv && . .venv/bin/activate
    pip install numpy pandas scipy numba matplotlib

download road from the ornl site and unzip it to `data/road/`. data is git-ignored.

## files

- `excalibur.py`: baseline ewma/z-score ids, poisoning, table ii check
- `harm.py`: calibrate on clean vs poisoned ambient data, score labeled attack logs
- `step2.py`: robustids ablation, cusum, drift sweep
- `step3.py`: auc, calibration length, drift in units of sigma
- `step4.py`: calibration fits (std, trimmed, iqr, mad) with ewma and cusum
- `step5.py`: bootstrap cis, latex tables, figure

run in order. each takes a seed count, for example `python step4.py 5`. output goes to `results/`.

## findings

- shift in the calibrated mean equals budget times drift. this holds by construction.
- the loss comes from sigma inflation. at drift 0.005 s and budget 0.5, calibrated sigma is 4.6x larger and the mean moves 1.2x.
- ranking quality (auc) stays the same under poisoning. a fixed threshold stops working.
- ewma with std loses most of its f1 at large drift and high budget.
- trimmed fits keep f1 up at 1 sigma drift. they still fail at 2 sigma.
- cusum with reset is the most stable detector across all settings.
- the original median/mad robustids is unstable on short windows. it is not a defense.
- masquerade attacks keep the original timing, so a timing-only ids gets about 0 recall on them even with clean calibration. they are left out of the later steps.

## limits

- timing-only features on three road ids (0xd0, 0x6e0, 0x4e7).
- the clean early-window flag count from the paper (7/200) does not reproduce. the shift values do.
- coolant (0x4e7) is a low-rate id and is excluded from summaries.
