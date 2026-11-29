"""Downloads and loads every model INTERVAI uses, so the computer serving the web
demo never has to download anything while a visitor waits. Run it once on the
demo laptop before the demo.

    python scripts/download_models.py           # download + load all models
    python scripts/download_models.py --check   # only load them; fail if one is missing (no downloads)

Models:
  Agent 1   our trained spaCy NER model (models/resume_ner, in git) + spaCy en_core_web_sm (pip)
  Agent 3   sentence-transformers/all-MiniLM-L6-v2 (~90 MB, Hugging Face cache)
  Agent 4   Whisper base.en (~140 MB, ~/.cache/whisper) and the two MediaPipe
            models (~10 MB, models/mediapipe/)
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "agents"))


def step(name, load):
    started = time.time()
    load()
    print(f"OK  {name} ({time.time() - started:.1f} s)", flush=True)


def main(check_only=False):
    if check_only:
        os.environ["HF_HUB_OFFLINE"] = "1"          # MiniLM must already be in the cache

    def ner():
        import resume_parser
        resume_parser._load_ner_model()

    def spacy_small():
        import spacy
        spacy.load("en_core_web_sm")

    def minilm():
        import embeddings
        embeddings.embed(["warm up"])

    def whisper():
        import interview_speech
        if check_only:
            path = os.path.join(os.path.expanduser("~"), ".cache", "whisper",
                                f"{interview_speech.SPEECH_CONFIG['model']}.pt")
            if not os.path.isfile(path):
                raise SystemExit(f"Whisper model missing: {path}")
        interview_speech._load_whisper_model()

    def mediapipe():
        import interview_vision
        for name in interview_vision.MODEL_URLS:
            path = os.path.join(interview_vision.MODEL_DIR, name)
            if check_only and not os.path.isfile(path):
                raise SystemExit(f"MediaPipe model missing: {path}")
            interview_vision.ensure_model(name)
        interview_vision._make_detectors()

    for name, load in (("Agent 1: NER model", ner), ("Agent 1: spaCy en_core_web_sm", spacy_small),
                       ("Agent 3: MiniLM embeddings", minilm), ("Agent 4: Whisper", whisper),
                       ("Agent 4: MediaPipe face + pose", mediapipe)):
        step(name, load)
    print("All models ready.")


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
