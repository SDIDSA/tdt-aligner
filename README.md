# TDT forced aligner

Code for *Can a Token-and-Duration Transducer Align as Well as It Transcribes?*
(Z. Teyar, M. H. Tazir, NCITIS'26): forced alignment with a Token-and-Duration Transducer,
using only its TDT head, and the experiments that measure how accurate it is.

## Install

    pip install -r requirements.txt

Models are downloaded from Hugging Face on first use. A CUDA GPU is recommended; the experiments
ran on an RTX 3060 Ti (8 GB) under Windows 11.

## Align one file

    python align.py speech.wav "The transcript of the recording." --out alignment.json

`--model` selects the TDT checkpoint (default `nvidia/parakeet-tdt-0.6b-v3`) and
`--compare-greedy` also prints NeMo's decoding timestamps. Write the transcript in the model's
own style (casing, punctuation). The search is O(T·U·|D|) in time and O(T·U) in memory, so cut
long recordings into segments first.

From Python, `tdt_viterbi.tdt_forced_align(tok_lp, blank_lp, dur_lp, durations)` works on
log-probabilities alone and needs only NumPy.

## Tests

    python -m pytest -q tests revision/test_posterior.py

The aligner and the posteriors are compared with enumeration of every path on small lattices,
and the summed score with NeMo's TDT loss (this last check needs a GPU and is skipped without one).

## Reproducing the paper

**Data.** LibriSpeech test-clean with MFA word times is downloaded automatically
(`gilkeyio/librispeech-alignments`). The [IFA corpus](https://zenodo.org/records/14904090)
(GPL-3.0) is not included; unpack it so that you have

    data/ifa/audio/<speaker>/...                         audio files
    data/ifa/labels/sentences/<speaker>/phoneme/*.phoneme   hand-segmented TextGrids

**1. Main systems and baselines** (from this folder):

    python eval_librispeech.py
    python eval_mms_librispeech.py
    python eval_ifa.py

**2. Boundary read-outs, other checkpoints, left-out utterances** (from `revision/`):

    bash run_all.sh

or one run at a time: `python run.py --model {v3,v2,tdt1b,hybrid110} --set {ls,ifa}`, then
`python dropped.py`.

**3. Tables, offsets and confidence intervals:**

    python evaluate.py > report.txt

Run steps 1 and 2 before step 3. Offsets are the median error of the other fold (two folds of
utterances on LibriSpeech, of speakers on IFA); intervals are bootstraps over utterances.

## Files

| File | What it does |
| --- | --- |
| `tdt_viterbi.py` | The aligner: max (Viterbi) and sum forms of the TDT lattice |
| `align.py` | Model loading, lattice log-probabilities, command-line alignment |
| `ctc_viterbi.py` | CTC Viterbi baseline |
| `eval_*.py` | Evaluation on LibriSpeech and IFA |
| `revision/posterior.py` | Forward-backward token posteriors |
| `revision/run.py`, `dropped.py`, `evaluate.py` | Further experiments and the tables |

## License

MIT, see [LICENSE](LICENSE). The models and datasets it downloads or reads carry their own licenses.
