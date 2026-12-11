"""Forced-align a transcript to audio with a Parakeet-TDT model, using only its TDT head.

    python align.py data/sample.wav "The cat sat on the mat." --out outputs/sample.json

Optionally also prints NeMo's own greedy-decoding word timestamps (--compare-greedy)
for a side-by-side look.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import librosa
import numpy as np
import torch

from tdt_viterbi import tdt_forced_align, words_from_tokens

SAMPLE_RATE = 16000


def load_model(name: str, device: str):
    import nemo.collections.asr as nemo_asr

    model = nemo_asr.models.ASRModel.from_pretrained(name, map_location=device)
    model.eval()
    return model


def model_durations(model) -> list[int]:
    cfg = model.cfg
    for path in (("model_defaults", "tdt_durations"), ("loss", "tdt_kwargs", "durations")):
        node = cfg
        try:
            for key in path:
                node = node[key]
            return [int(d) for d in node]
        except (KeyError, TypeError, AttributeError):
            continue
    raise ValueError("model has no TDT durations in its config; is it a TDT model?")


def frame_shift_seconds(model) -> float:
    stride = float(model.cfg.preprocessor.window_stride)
    factor = getattr(model.encoder, "subsampling_factor", None) or model.cfg.encoder.subsampling_factor
    return stride * int(factor)


@torch.inference_mode()
def tdt_logprobs(model, audio: np.ndarray, token_ids: list[int], durations: list[int],
                 device: str, chunk_frames: int = 64):
    """Return tok_lp (T, U), blank_lp (T, U+1), dur_lp (T, U+1, K) as float64 numpy arrays."""
    K = len(durations)
    sig = torch.tensor(audio, dtype=torch.float32, device=device)[None]
    sig_len = torch.tensor([sig.shape[1]], device=device)
    feats, feat_len = model.preprocessor(input_signal=sig, length=sig_len)
    enc, enc_len = model.encoder(audio_signal=feats, length=feat_len)      # (1, D, T)
    T = int(enc_len[0])
    enc = enc[:, :, :T].transpose(1, 2)                                    # (1, T, D)

    U = len(token_ids)
    y = torch.tensor([token_ids], dtype=torch.long, device=device)
    g, _, _ = model.decoder(targets=y, target_length=torch.tensor([U], device=device))  # (1, D, U+1)
    f = model.joint.project_encoder(enc)                                   # (1, T, H)
    gp = model.joint.project_prednet(g.transpose(1, 2))                    # (1, U+1, H)

    blank_id = model.decoder.blank_idx
    ids = torch.tensor(token_ids, device=device)
    tok_lp = np.empty((T, U))
    blank_lp = np.empty((T, U + 1))
    dur_lp = np.empty((T, U + 1, K))
    for a in range(0, T, chunk_frames):
        b = min(a + chunk_frames, T)
        logits = model.joint.joint_after_projection(f[:, a:b], gp)[0].float()  # (tb, U+1, V+1+K)
        # log_softmax is shift-invariant, so this is right whether or not the joint
        # already applied a log-softmax over the whole output.
        label = torch.log_softmax(logits[..., :-K], dim=-1)
        dur = torch.log_softmax(logits[..., -K:], dim=-1)
        blank_lp[a:b] = label[:, :, blank_id].double().cpu().numpy()
        tok_lp[a:b] = label[:, torch.arange(U, device=device), ids].double().cpu().numpy()
        dur_lp[a:b] = dur.double().cpu().numpy()
    return tok_lp, blank_lp, dur_lp


def greedy_word_timestamps(model, audio_path: str):
    """NeMo's own TDT decoding timestamps (baseline). Returns (text, words) or None."""
    try:
        hyp = model.transcribe([audio_path], timestamps=True, verbose=False)[0]
        words = [{"word": w["word"], "start": round(w["start"], 3), "end": round(w["end"], 3)}
                 for w in hyp.timestamp["word"]]
        return hyp.text, words
    except Exception as e:  # API differs across NeMo versions
        print(f"[greedy timestamps unavailable: {type(e).__name__}: {e}]")
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("text", help="reference transcript (match the model's casing/punctuation style)")
    ap.add_argument("--model", default="nvidia/parakeet-tdt-0.6b-v3")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", help="write the alignment as JSON here")
    ap.add_argument("--compare-greedy", action="store_true", help="also print NeMo's greedy-decoding timestamps")
    args = ap.parse_args()

    model = load_model(args.model, args.device)
    durations = model_durations(model)
    shift = frame_shift_seconds(model)
    audio, _ = librosa.load(args.audio, sr=SAMPLE_RATE, mono=True)

    token_ids = model.tokenizer.text_to_ids(args.text)
    pieces = model.tokenizer.ids_to_tokens(token_ids)

    t0 = time.perf_counter()
    tok_lp, blank_lp, dur_lp = tdt_logprobs(model, audio, token_ids, durations, args.device)
    t1 = time.perf_counter()
    ali = tdt_forced_align(tok_lp, blank_lp, dur_lp, durations)
    t2 = time.perf_counter()

    words = words_from_tokens(pieces, ali.token_frames, ali.token_durations, shift)
    T, U = tok_lp.shape
    print(f"model={args.model} durations={durations} frame_shift={shift * 1000:.0f} ms")
    print(f"audio={len(audio) / SAMPLE_RATE:.2f} s  T={T} frames  U={U} tokens  "
          f"logprobs={t1 - t0:.2f} s  viterbi={t2 - t1:.2f} s  score={ali.score:.2f}")
    print(f"\n{'word':<20}{'start':>8}{'end':>8}")
    for w in words:
        print(f"{w['word']:<20}{w['start']:>8.2f}{w['end']:>8.2f}")

    result = {
        "audio": args.audio, "text": args.text, "model": args.model,
        "durations": durations, "frame_shift": shift, "score": ali.score,
        "tokens": [{"piece": p, "frame": int(f), "duration": int(d)}
                   for p, f, d in zip(pieces, ali.token_frames, ali.token_durations)],
        "words": words,
    }

    if args.compare_greedy:
        greedy = greedy_word_timestamps(model, args.audio)
        if greedy:
            text, gwords = greedy
            result["greedy"] = {"text": text, "words": gwords}
            print(f"\nNeMo greedy decoding: {text!r}")
            for w in gwords:
                print(f"{w['word']:<20}{w['start']:>8.2f}{w['end']:>8.2f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
