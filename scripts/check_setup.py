"""Run:  python scripts/check_setup.py          (checks everything)
        python scripts/check_setup.py --chat   (also sends a test prompt to your local Llama)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configuration.settings import get_settings  # noqa: E402
from services.health_service import check_all  # noqa: E402
from services.llm_service import LocalLlama  # noqa: E402


def main() -> int:
    s = get_settings()
    print(f"Ollama host : {s.ollama_host}\nLlama model : {s.ollama_model}\nWhisper     : {s.whisper_model}\n")
    ok_all = True
    for c in check_all(s):
        ok_all &= c["ok"]
        print(f"[{'OK' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    if "--chat" in sys.argv:
        print("\nAsking the local model a test question ...")
        try:
            print("Model replied:", LocalLlama(s).chat_text("You are concise.", "Reply with the single word: ready"))
        except Exception as exc:  # noqa: BLE001
            ok_all = False
            print("Chat test failed:", exc)
    print("\nAll good - run:  streamlit run app.py" if ok_all else "\nFix the FAIL items above (see README troubleshooting), then run this again.")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
