"""走 FastAPI 真实路由验证。文件和权限使用临时目录，只有云服务由本地 HTTP 替身提供。"""
import io
import json
import shutil
import httpx
import pytest
from docx import Document
from fastapi.testclient import TestClient

from edumind.api import create_app
from edumind.config import ROOT, Settings
from edumind.library import Library
from edumind.parsing import parse


def make(tmp, **kwargs):
    return TestClient(create_app(Settings(root=tmp, **kwargs)))


def events(client, question, **kwargs):
    r = client.post("/api/ask", json=dict(question=question, **kwargs))
    assert r.status_code == 200
    rows = [json.loads(line.removeprefix("data: ")) for line in r.text.splitlines() if line]
    assert rows[0]["type"] == "retrieval" and rows[-1]["type"] == "done"
    return rows


def put(c, name, value, access="public"):
    return c.post("/api/documents", files={"file": (name, value)}, data={"access": access})


def test_demo(tmp_path):
    shutil.copytree(ROOT / "knowledge", tmp_path / "knowledge")
    c = make(tmp_path)
    assert c.get("/api/status").json()["mode"] == "offline"
    data = events(c, "哪一节讲了四分之一？")
    assert "02:10" in data[0]["sources"][0]["location"]
    assert "四分之一" in data[1]["text"] and "[1]" in data[1]["text"]
    assert "210" in events(c, "那半年呢？", previous_question="数学年卡多少钱？")[1]["text"]
    for q in ("数学年卡买了五天可以退款吗？", "我昨天买的课开通了吗？"):
        assert events(c, q)[-1]["mode"] == "refused"
    result = c.post("/api/compare", json={"question": "数学半年卡包含月度答疑吗？", "top_k": 1}).json()
    assert set(result) == {"bm25", "hybrid", "vector"}
    for v in result.values():
        assert len(v["sources"]) == 1
        assert "SQ-M06" in v["sources"][0]["text"]


def test_document_lifecycle_and_permissions(tmp_path):
    c = make(tmp_path, password="本地密码")
    assert put(c, "私有.txt", "天台").status_code == 403
    assert c.post("/api/login", json={"password": "bad"}).status_code == 401
    assert c.post("/api/login", json={"password": "本地密码"}).json()["admin"]
    def upload(raw):
        return put(c, "教研资料.md", raw, "admin")
    old = upload("观察站值班电话是 0001。").json()
    key = old["id"]
    path = "/api/documents/" + key
    assert upload("观察站值班电话是 0001。").json()["version"] == 1
    assert upload("").status_code == 400
    assert "0001" in events(c, "观察站值班电话")[0]["prompt"]
    assert upload("观察站值班电话是 0002。").json()["version"] == 2
    assert "0001" not in events(c, "观察站值班电话")[0]["prompt"]
    assert c.patch(path, json={"active":False}).json()["active"] is False
    assert events(c, "观察站值班电话")[0]["sources"] == []
    assert Library(tmp_path).chunks(True) == []
    c.patch(path, json={"active":True})
    assert len(Library(tmp_path).chunks(True)) == 1
    assert not c.post("/api/logout").json()["admin"]
    assert c.get(path).status_code == 404
    assert c.get("/api/documents").json() == []
    assert c.patch(path, json={"active":False}).status_code == 403
    assert not events(c, "观察站值班电话")[0]["sources"]
    assert "0002" not in c.post("/api/compare",json={"question":"观察站值班电话"}).text


def test_formats_and_invalid_input(tmp_path):
    c = make(tmp_path)
    doc = Document()
    doc.add_heading("代数练习", level=1)
    doc.add_paragraph("相同的未知数用同一个字母表示。")
    buffer = io.BytesIO()
    doc.save(buffer)
    assert put(c, "练习.docx", buffer.getvalue()).json()["chunks"] == 1
    assert put(c, "小课.json", '[{"text":"星空笔记"}]').json()["chunks"] == 1
    assert put(c, "非法.json", '[{}]').status_code == 400
    assert put(c, "错误.pdf", b"not pdf").status_code == 400
    assert put(c, "非字幕.srt", "格式错误").status_code == 400
    assert put(c, "../逃逸.txt", "不可用").status_code == 400
    assert put(c, "test.exe", b"xx").status_code == 400
    assert c.post("/api/ask", json={"question":"   "}).status_code == 422
    assert c.post("/api/ask", json={"question":"练习","top_k":99}).status_code == 422
    assert c.post("/api/ask", headers={"origin":"https://other.example"}, json={"question":"hi"}).status_code == 403
    assert len(parse("资料.txt", ("练习一。" * 250).encode())) >= 2


def test_provider_and_cache(tmp_path, monkeypatch):
    c = make(tmp_path, embedding_key="ali-secret", chat_key="deepseek-secret", cloud_embedding=True)
    payloads = []
    def provider(self, request):
        body = json.loads(request.content)
        payloads.append(body)
        if "input" in body:
            assert str(request.url) == "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
            assert request.headers["Authorization"] == "Bearer ali-secret"
            assert body["model"] == "text-embedding-v3"
            return httpx.Response(200, json={"data":[{"index":i,"embedding":[0,1]} for i in range(len(body["input"]))]})
        assert str(request.url) == "https://api.deepseek.com/chat/completions"
        assert request.headers["Authorization"] == "Bearer deepseek-secret"
        assert body["model"] == "deepseek-flash" and body["stream"]
        assert body["thinking"] == {"type": "disabled"}
        assert "[1]" in body["messages"][1]["content"]
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"三楼"}}]}\n\ndata: {"choices":[{"delta":{"content":" [1]"}}]}\n\ndata: [DONE]\n')
    # 只替代发往互联网的最后一步，实际构造请求并验证域名、认证头与模型名。
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", provider)
    assert put(c, "课堂.txt", "科学教室位于三楼。").status_code == 200
    assert len(payloads) == 1 and payloads[0]["input"] == ["课堂\n科学教室位于三楼。"]
    for _ in range(2):
        rows = events(c, "科学教室在哪")
        assert rows[-1]["mode"] == "cloud" and rows[0]["embedding"] == "text-embedding-v3"
        assert "".join(r["text"] for r in rows if r["type"] == "delta") == "三楼 [1]"
        assert "-secret" not in str(rows)
    # 两轮提问，文档只编码一次，两个查询分别编码。
    assert sum("input" in b for b in payloads) == 3
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self,r: httpx.Response(401))
    rows = events(c, "科学教室在哪")
    assert "TF-IDF" in rows[0]["embedding"] and rows[-1]["mode"] == "fallback"
    assert "三楼" in rows[1]["text"] and "-secret" not in str(rows)
    assert "百炼" in rows[-1]["warning"] and "DeepSeek" in rows[-1]["warning"]


@pytest.mark.parametrize("ali,deepseek,enabled", [
    (False, False, True), (True, False, True), (False, True, True),
    (True, True, True), (True, True, False),
])
def test_independent_providers(tmp_path, monkeypatch, ali, deepseek, enabled):
    # 使用真实的配置读取入口，覆盖旧版 .env 和分开配置两把密钥的情况。
    (tmp_path / ".env").write_text(
        f"DASHSCOPE_API_KEY={'ali-secret' if ali else ''}\n"
        f"DEEPSEEK_API_KEY={'deepseek-secret' if deepseek else ''}\n"
        f"CLOUD_EMBEDDING={enabled}\nCHAT_MODEL=qwen-plus\n", encoding="utf8")
    c = TestClient(create_app(Settings.read(tmp_path)))
    status = c.get("/api/status").json()
    assert status["cloud_embedding"] == (ali and enabled)
    assert status["mode"] == ("cloud" if deepseek else "offline")
    assert status["model"] == ("deepseek-flash" if deepseek else "本地原文")
    assert "-secret" not in str(status)
    calls = []
    def record(self, request):
        calls.append(request.url.host)
        if request.url.host == "api.deepseek.com":
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"三楼 [1]"}}]}\n\ndata: [DONE]\n')
        return httpx.Response(200, json={"data":[{"index":0, "embedding":[1,0]}]})
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", record)
    assert put(c, "楼层.txt", "科学教室位于三楼。").status_code == 200
    assert calls == (["dashscope.aliyuncs.com"] if ali and enabled else [])
    rows = events(c, "科学教室在哪")
    assert rows[-1]["mode"] == status["mode"]
    expected = ["dashscope.aliyuncs.com"] * 2 if ali and enabled else []
    assert calls == expected + (["api.deepseek.com"] if deepseek else [])
    calls.clear()
    events(c, "科学教室在哪", generate=False, method="bm25")
    assert not calls
    c.post("/api/compare", json={"question":"科学教室在哪"})
    assert calls == expected[:1]


@pytest.mark.parametrize("failed_host", ["dashscope.aliyuncs.com", "api.deepseek.com"])
def test_separate_fallback(tmp_path, monkeypatch, failed_host):
    """一个服务不可用时，另一个仍按原配置工作。"""
    c = make(tmp_path, embedding_key="a", cloud_embedding=True, chat_key="b")
    def respond(self, request):
        if request.url.host == failed_host:
            return httpx.Response(503)
        if request.url.host == "api.deepseek.com":
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"三楼 [1]"}}]}\n\ndata: [DONE]\n')
        return httpx.Response(200, json={"data":[{"index":0,"embedding":[1,0]}]})
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    assert put(c, "速查.txt", "科学教室位于三楼。").status_code == 200
    result = events(c, "科学教室在哪")
    if failed_host == "api.deepseek.com":
        assert result[0]["embedding"] == "text-embedding-v3"
        assert result[-1]["mode"] == "fallback" and "DeepSeek" in result[-1]["warning"]
    else:
        assert result[0]["embedding"] == "本地 TF-IDF"
        assert result[-1]["mode"] == "cloud" and "百炼" in result[-1]["warning"]


def test_pdf_text_with_page_number(tmp_path):
    """使用仅含文字的两页 PDF，防止 PDF 解析成功却丢失页码。"""
    from pypdf import PdfWriter
    from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject

    writer = PdfWriter()
    for title in ("Lesson One", "Lesson Two"):
        page = writer.add_blank_page(300, 200)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        content = DecodedStreamObject()
        content.set_data(f"BT /F1 12 Tf 12 150 Td ({title}) Tj ET".encode())
        page.replace_contents(content)
    buffer = io.BytesIO()
    writer.write(buffer)
    c = make(tmp_path)
    result = put(c, "课堂.pdf", buffer.getvalue()).json()
    detail = c.get("/api/documents/" + result["id"]).json()
    assert detail["chunks"][1]["text"] == "Lesson Two"
    assert detail["chunks"][1]["location"] == "第 2 页"


def test_failed_publish_keeps_old_version(tmp_path, monkeypatch):
    lib = Library(tmp_path)
    lib.upload("课件.md", "讲义第一版".encode())
    def fail(*args):
        raise OSError("模拟无法写入")
    monkeypatch.setattr("edumind.library.save_json", fail)
    with pytest.raises(OSError):
        lib.upload("课件.md", "讲义第二版".encode())
    assert lib.chunks(True)[0]["text"] == "讲义第一版"
    assert Library(tmp_path).chunks(True)[0]["version"] == 1


def test_disable_generation_and_stream_interruption(tmp_path, monkeypatch):
    c = make(tmp_path, chat_key="dummy")
    put(c, "天文.md", "望远镜可以用来观察星空。")
    attempts = []
    def interrupted(messages):
        attempts.append(1)
        yield "前半句"
        raise TimeoutError()
    monkeypatch.setattr(c.app.state.service.cloud, "generate", interrupted)
    assert events(c, "望远镜", generate=False)[-1]["mode"] == "offline"
    assert not attempts
    result = events(c, "望远镜")
    assert result[-1]["mode"] == "fallback" and attempts == [1]
    assert "原文" in str(result) and "星空" in result[-2]["text"]
