from accent_agent.database import Database


def test_roundtrip(tmp_path):
    db = Database(tmp_path / "t.db")
    db.init()
    rid = db.create_run("https://youtu.be/abcdefg")
    db.log_event(rid, "video_processing", "ok", "hello", {"a": 1})
    db.save_transcript(rid, "en", 0.99, "hello world", [{"start": 0, "end": 1, "text": "hello world"}])
    db.finish_run(rid, {"status": "completed", "detected_accent": "Indian", "confidence": 0.8,
                        "metadata": {"validation_status": "validated", "attempts": 1}}, "# md")
    runs = db.list_runs()
    assert runs[0]["detected_accent"] == "Indian" and runs[0]["status"] == "completed"
    bundle = db.get_run_bundle(rid)
    assert bundle["segments"][0]["text"] == "hello world"
    assert bundle["events"][0]["agent"] == "video_processing"
    db.delete_run(rid)
    assert db.get_run_bundle(rid) is None
