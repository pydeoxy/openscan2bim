"""API smoke tests (no LLM needed)."""

from fastapi.testclient import TestClient

from openscan2bim.api.app import app


def test_projects_and_files(tmp_path, monkeypatch):
    from openscan2bim.config import get_settings

    monkeypatch.setattr(get_settings(), "workspace", tmp_path)
    with TestClient(app) as c:
        p = c.post("/api/projects", json={"title": "t"}).json()
        assert any(x["id"] == p["id"] for x in c.get("/api/projects").json())
        r = c.post(f"/api/projects/{p['id']}/files", files=[("files", ("notes.txt", b"SmartLab is a lab.", "text/plain"))])
        assert r.json()["added"][0]["kind"] == "document"
        assert c.post(f"/api/projects/{p['id']}/files",
                      files=[("files", ("x.exe", b"MZ", "application/octet-stream"))]).status_code == 415
        info = c.get(f"/api/projects/{p['id']}").json()
        assert info["inputs"][0]["name"] == "notes.txt"
        assert c.get(f"/api/projects/{p['id']}/files/ifc").status_code == 404
        leak = c.get(f"/api/projects/{p['id']}/viewer/..%2Fproject.json")
        assert leak.status_code == 404 and '"stages"' not in leak.text
        assert c.get(f"/api/projects/{p['id']}/viewer/..%5Cproject.json").status_code == 404
        assert c.get(f"/api/projects/{p['id']}/messages").json() == []
        assert c.delete(f"/api/projects/{p['id']}").json()["ok"]
        assert c.get("/api/projects/notanid").status_code == 404
