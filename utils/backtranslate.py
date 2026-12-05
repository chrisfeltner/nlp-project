"""Back-translate Hungarian speeches HU -> EN -> HU with OPUS-MT tc-big and score the round trip with chrF/BLEU.

    python utils/backtranslate.py                                   # the test set
    python utils/backtranslate.py --input data/ood_speech_dataframe.pkl --out results/backtranslation_ood.csv

backtranslation.ipynb calls translate_speeches() directly and then runs the sentence checks; this command
line does only the translation step.

Models: Helsinki-NLP/opus-mt-tc-big-hu-en and Helsinki-NLP/opus-mt-tc-big-en-hu (MarianMT, 512-token input
limit, so speeches are translated sentence by sentence). Needs sentencepiece and sacrebleu.

Sentences come from the ParlaMint-HU CoNLL-U files (the "# text" lines of each utterance), the same
segmentation speech_preprocessing.ipynb joined to build the speeches, so " ".join(sentences) is the speech.

The output CSV has one row per speech: metadata, the original and back-translated text, the English pivot,
chrF/BLEU of the back-translation against the original, and the sentence-aligned lists as JSON
(sents_hu, sents_en, sents_bt). Rows are appended as they finish, so an interrupted run resumes where it
stopped when rerun with the same output file.

Sentences from `chunk` speeches are pooled and sorted by length before batching, so batches are full and
padding is small; that is about twice as fast as translating one speech at a time.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import sacrebleu
import torch
from transformers import MarianMTModel, MarianTokenizer

MODELS = {
    "hu-en": "Helsinki-NLP/opus-mt-tc-big-hu-en",
    "en-hu": "Helsinki-NLP/opus-mt-tc-big-en-hu",
}
CONLLU_DIR = Path(__file__).resolve().parent.parent / "Dataset/ParlaMint-HU/ParlaMint-HU.conllu"


def default_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def parlamint_sentences(join_keys, conllu_dir=CONLLU_DIR):
    """Sentences of each utterance from the ParlaMint-HU CoNLL-U files, in speech order: {join_key: [str]}.

    Utterances start at "# newdoc id = <join_key>" and each sentence has a "# text = ..." line. Only the
    files for the sitting dates in the join keys are read (u2019-03-19-29 -> ParlaMint-HU_2019-03-19.conllu;
    days with two sittings have one file each, ParlaMint-HU_2021-03-17-1.conllu and -2.conllu).
    """
    wanted = set(join_keys)
    files_by_date = {}
    for p in Path(conllu_dir).rglob("ParlaMint-HU_*.conllu"):
        files_by_date.setdefault(p.stem.split("_", 1)[1][:10], []).append(p)
    sentences = {}
    for date in sorted({k[1:11] for k in wanted}):
        for path in sorted(files_by_date.get(date, [])):
            current = None
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.startswith("# "):
                        continue
                    if line.startswith("# newdoc id = "):
                        current = line[len("# newdoc id = "):].strip()
                        if current in wanted:
                            sentences[current] = []
                    elif line.startswith("# text = ") and current in wanted:
                        sentences[current].append(line[len("# text = "):].rstrip("\n"))
    missing = wanted - sentences.keys()
    if missing:
        raise KeyError(f"{len(missing)} join keys not found in {conllu_dir}, e.g. {sorted(missing)[:3]}")
    return sentences


def scores(hyp, ref):
    return {
        "chrF": sacrebleu.sentence_chrf(hyp, [ref]).score,
        "BLEU": sacrebleu.sentence_bleu(hyp, [ref]).score,
    }


class BackTranslator:
    def __init__(self, device=None):
        self.device = device or default_device()
        self.models = {}
        for direction, mid in MODELS.items():
            tok = MarianTokenizer.from_pretrained(mid)
            model = MarianMTModel.from_pretrained(mid).to(self.device).eval()
            model.generation_config.max_length = None  # config sets 512; max_new_tokens below takes over
            self.models[direction] = (tok, model)

    def translate(self, sentences, direction, batch_size=32, num_beams=4, no_repeat_ngram_size=4):
        tok, model = self.models[direction]
        out = []
        for i in range(0, len(sentences), batch_size):
            batch = tok(sentences[i : i + batch_size], return_tensors="pt", padding=True,
                        truncation=True, max_length=512).to(self.device)
            with torch.inference_mode():
                # no_repeat_ngram_size stops the loops Marian falls into on some long sentences
                # ("the party's opposition to the party's opposition to ..."); it applies within a sentence
                generated = model.generate(**batch, num_beams=num_beams, max_new_tokens=512,
                                           no_repeat_ngram_size=no_repeat_ngram_size or 0)
            out.extend(tok.batch_decode(generated, skip_special_tokens=True))
        return out

    def back_translate(self, sentence_lists, **kw):
        """HU -> EN -> HU for several speeches, each given as a list of sentences. Sentences are pooled across
        speeches and sorted by length so batches are full. Returns one DataFrame (hu, en, hu_bt) per speech."""
        flat = [(i, s) for i, ss in enumerate(sentence_lists) for s in ss]
        order = sorted(range(len(flat)), key=lambda k: len(flat[k][1]), reverse=True)

        def run(src, direction):
            out = [None] * len(src)
            for k, r in zip(order, self.translate([src[k] for k in order], direction, **kw)):
                out[k] = r
            return out

        hu = [s for _, s in flat]
        en = run(hu, "hu-en")
        hu_bt = run(en, "en-hu")
        frames = [{"hu": [], "en": [], "hu_bt": []} for _ in sentence_lists]
        for (i, s), e, h in zip(flat, en, hu_bt):
            frames[i]["hu"].append(s)
            frames[i]["en"].append(e)
            frames[i]["hu_bt"].append(h)
        return [pd.DataFrame(f) for f in frames]


def translate_speeches(df, out, sentences=None, chunk=16, bt=None, **kw):
    """Back-translate every speech in df (needs join_key, speech and the metadata columns) into the CSV `out`.

    Speeches already in `out` are skipped, so an interrupted run resumes. `sentences` maps join_key to its
    sentences (default: parlamint_sentences). Returns the full CSV as a DataFrame, in df's order.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out, usecols=["join_key"])["join_key"]) if out.exists() else set()
    todo = df[~df["join_key"].isin(done)]
    print(f"{len(df)} speeches, {len(df) - len(todo)} already in {out}, {len(todo)} to translate", flush=True)

    if len(todo):
        if sentences is None:
            sentences = parlamint_sentences(todo["join_key"])
        # the speeches were built as " ".join(sentences), so this must hold
        bad = [k for k, s in zip(todo["join_key"], todo["speech"]) if " ".join(sentences[k]) != s]
        if bad:
            raise ValueError(f"{len(bad)} speeches don't match their ParlaMint sentences, e.g. {bad[:3]}")
        bt = bt or BackTranslator()
        t0, n_done = time.time(), 0
        for start in range(0, len(todo), chunk):
            part = todo.iloc[start : start + chunk]
            frames = bt.back_translate([sentences[k] for k in part["join_key"]], **kw)
            rows = []
            for (_, r), b in zip(part.iterrows(), frames):
                speech, speech_bt = " ".join(b["hu"]), " ".join(b["hu_bt"])
                rows.append({
                    "join_key": r["join_key"], "Date": r["Date"], "Speaker_name": r["Speaker_name"],
                    "Speaker_party": r["Speaker_party"], "Party_orientation": r["Party_orientation"],
                    "n_sentences": len(b), "n_chars": len(speech),
                    **scores(speech_bt, speech),
                    "speech": speech, "speech_en": " ".join(b["en"]), "speech_bt": speech_bt,
                    # sentence-aligned lists (JSON) for sentence-level checks
                    "sents_hu": json.dumps(b["hu"].tolist(), ensure_ascii=False),
                    "sents_en": json.dumps(b["en"].tolist(), ensure_ascii=False),
                    "sents_bt": json.dumps(b["hu_bt"].tolist(), ensure_ascii=False),
                })
            pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
            n_done += len(rows)
            el = time.time() - t0
            print(f"{n_done}/{len(todo)}  {el / n_done:.1f}s/speech  ~{el / n_done * (len(todo) - n_done) / 60:.0f} min left",
                  flush=True)

    res = pd.read_csv(out).set_index("join_key")
    return res.loc[df["join_key"]].reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/test_speech_dataframe.pkl")
    ap.add_argument("--out", default="results/backtranslation_test_parlamint.csv")
    ap.add_argument("--chunk", type=int, default=16, help="speeches whose sentences are batched together")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--no-repeat-ngram", type=int, default=4, help="0 turns it off")
    args = ap.parse_args()

    res = translate_speeches(pd.read_pickle(args.input), args.out, chunk=args.chunk, batch_size=args.batch_size,
                             num_beams=args.num_beams, no_repeat_ngram_size=args.no_repeat_ngram)
    print(f"\n{len(res)} speeches in {args.out}")
    print(res[["chrF", "BLEU"]].describe().round(1))
    print(res.groupby("Party_orientation")[["chrF", "BLEU"]].mean().round(1))


if __name__ == "__main__":
    main()
