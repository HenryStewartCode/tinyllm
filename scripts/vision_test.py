"""Send a picture to a tinyllm server in each API's format, and a video given as frames, and
check that a picture and a text request give the same replies together as alone.

    python3 scripts/vision_test.py PICTURE.png PORT [URL_OF_THE_SAME_PICTURE] [FRAME.png ...]

Without frames, the video is the picture four times over.

Needs only the standard library."""
import base64, json, sys, threading, time, urllib.request
picture, port = sys.argv[1], sys.argv[2]
page = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].endswith(".png") else None
frame_files = [a for a in sys.argv[3:] if a.endswith(".png")] or [picture] * 4
url = "data:image/png;base64," + base64.b64encode(open(picture, "rb").read()).decode()
def call(body, path="/v1/chat/completions"):
    req = urllib.request.Request(f"http://localhost:{port}" + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        out = json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        out = json.load(e)
    return out, time.time() - t
def content(out):
    return out["choices"][0]["message"]["content"] if "choices" in out else out
body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Describe this picture in one sentence."}]}], "temperature": 0, "max_tokens": 40}
out, t = call(body)
print(f"{t:.1f}s", repr(content(out)), out.get("usage"))
out, t = call(body)
print(f"{t:.1f}s again (cached)", repr(content(out)), out.get("usage"))
body["messages"] += [{"role": "assistant", "content": content(out)}, {"role": "user", "content": "What colour is the circle?"}]
out, t = call(body)
print(f"{t:.1f}s follow-up", repr(content(out)))
b64 = url.split(",", 1)[1]
out, t = call({"model": "x", "max_tokens": 30, "temperature": 0, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}, {"type": "text", "text": "How many shapes are there?"}]}]}, "/v1/messages")
print(f"{t:.1f}s anthropic", out.get("content", out))
out, t = call({"model": "x", "stream": False, "options": {"temperature": 0}, "messages": [{"role": "user", "content": "What shape is red?", "images": [b64]}]}, "/api/chat")
print(f"{t:.1f}s ollama chat", out.get("message", out))
out, t = call({"model": "x", "stream": False, "options": {"temperature": 0}, "prompt": "What shape is green?", "images": [b64]}, "/api/generate")
print(f"{t:.1f}s ollama generate", out.get("response", out))
if page:
    # The same picture by URL (a server started with --fetch-images) reads the same.
    by_url = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": page}}, {"type": "text", "text": "Describe this picture in one sentence."}]}], "temperature": 0, "max_tokens": 40}
    print("by URL same as sent:", content(call(by_url)[0]) == content(call(body | {"messages": body["messages"][:1]})[0]))
    out, _ = call({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": page + ".missing"}}]}]})
    print("a URL with nothing there:", out)
else:
    out, _ = call({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}]}]})
    print("a URL:", out)
out, _ = call({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]})
print("not an image:", out)

# A video, as its frames, in Qwen's form and OpenAI's: the same reply either way.
frames = ["data:image/png;base64," + base64.b64encode(open(f, "rb").read()).decode() for f in frame_files]
ask = {"type": "text", "text": "What happens in this video? Answer in one sentence."}
qwen = {"messages": [{"role": "user", "content": [{"type": "video", "video": frames, "fps": 2}, ask]}], "temperature": 0, "max_tokens": 40}
openai = {"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": frames, "fps": 2}}, ask]}], "temperature": 0, "max_tokens": 40}
out, t = call(qwen)
print(f"{t:.1f}s video of {len(frames)} frames", repr(content(out)), out.get("usage"))
print("video as video_url same:", content(call(openai)[0]) == content(out))
out, _ = call({"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAAIGZ0eXA="}}]}]})
print("a video file:", out)

# Batching changes nothing: each reply is the same whether the other request shares its batch.
text = {"messages": [{"role": "user", "content": "Write a short poem about the sea."}], "temperature": 0, "max_tokens": 60}
qwen["max_tokens"] = 60
picture_body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "List every shape you can see, with its colour."}]}], "temperature": 0, "max_tokens": 60}
bodies = (text, picture_body, qwen)
alone = [content(call(b)[0]) for b in bodies]
together = [None] * len(bodies)
def run(i, b):
    together[i] = content(call(b)[0])
threads = [threading.Thread(target=run, args=(i, b)) for i, b in enumerate(bodies)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("together same as alone:", together == alone)
if together != alone:
    print(" alone:", alone, "\n together:", together)
