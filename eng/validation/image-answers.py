#!/usr/bin/env python3
# Sends one greedy OpenAI chat request per image (a data-URI image_url beside a fixed question) to a running TensorSharp server
# and records each answer, its prompt token count and its finish reason: the image-answer arm of a migration A/B, run once
# against each host (the same images, the same question, plain greedy sampling: temperature 0, top_k 1, top_p 1, repeat penalty
# 1; start the host with --sampling-precedence request). Compare two arms' JSON files with --compare.
#
#   eng/validation/image-answers.py --url http://127.0.0.1:5120 --images DIR --out legacy.json [--max-tokens 128]
#   eng/validation/image-answers.py --compare legacy.json runtime.json
import argparse, base64, json, mimetypes, os, sys, time, urllib.request

QUESTION = "What is in this image? Answer in one or two sentences."


def ask(url, path, max_tokens, think):
    mime = mimetypes.guess_type(path)[0] or "image/png"
    data = base64.b64encode(open(path, "rb").read()).decode()
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
            {"type": "text", "text": QUESTION}]}],
        "max_tokens": max_tokens, "temperature": 0, "top_p": 1, "top_k": 1, "repeat_penalty": 1, "stream": False,
        "chat_template_kwargs": {"enable_thinking": think},
    }
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        reply = json.load(r)
    choice = reply["choices"][0]
    return {"image": os.path.basename(path), "answer": choice["message"].get("content") or "",
            "reasoning": choice["message"].get("reasoning_content") or "", "finish": choice.get("finish_reason"),
            "prompt_tokens": reply.get("usage", {}).get("prompt_tokens"), "seconds": round(time.time() - t0, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url")
    p.add_argument("--images")
    p.add_argument("--out")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--think", choices=["on", "off"], default="off")
    p.add_argument("--compare", nargs=2)
    a = p.parse_args()
    if a.compare:
        x, y = (json.load(open(f)) for f in a.compare)
        same = 0
        for i, j in zip(x["answers"], y["answers"]):
            eq = i["answer"] == j["answer"] and i["prompt_tokens"] == j["prompt_tokens"]
            same += eq
            print(f"{i['image']}: {'identical' if eq else 'DIFFERENT'} (prompt {i['prompt_tokens']} / {j['prompt_tokens']})")
            if not eq:
                print(f"   {a.compare[0]}: {i['answer']!r}\n   {a.compare[1]}: {j['answer']!r}")
        print(f"identical answers: {same}/{len(x['answers'])}")
        return 0 if same == len(x["answers"]) else 1
    images = sorted(os.path.join(a.images, f) for f in os.listdir(a.images)
                    if f.lower().endswith((".png", ".jpg", ".jpeg")))
    answers = []
    for path in images:
        r = ask(a.url, path, a.max_tokens, a.think == "on")
        print(f"{r['image']}: {r['prompt_tokens']} prompt tokens, {r['seconds']} s: {r['answer']!r}")
        answers.append(r)
    json.dump({"url": a.url, "question": QUESTION, "think": a.think, "answers": answers}, open(a.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
