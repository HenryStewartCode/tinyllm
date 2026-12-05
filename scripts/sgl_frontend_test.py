"""SGLang's frontend language (`sglang`'s Python package: gen, select, fork, regex, streaming,
batches) with a tinyllm server as its backend.

usage: sgl_frontend_test.py BASE_URL     (with `sglang` importable; its frontend needs only
requests, aiohttp, tqdm, numpy, pydantic, pybase64 and IPython beside it)"""
import re, sys
import sglang as sgl

sgl.set_default_backend(sgl.RuntimeEndpoint(sys.argv[1]))


@sgl.function
def answer(s, question):
    s += sgl.system("You are a helpful assistant. Answer in a few words.")
    s += sgl.user(question)
    s += sgl.assistant(sgl.gen("answer", max_tokens=24, temperature=0))


@sgl.function
def capital(s, country):
    s += "The capital of " + country + " is " + sgl.select("city", choices=["Paris", "Tokyo", "Cairo"])


@sgl.function
def number(s):
    s += "A phone number: " + sgl.gen("digits", max_tokens=16, temperature=0, regex=r"\d{3}-\d{4}")


@sgl.function
def tips(s, topic):
    s += "Two short tips about " + topic + ".\n"
    forks = s.fork(2)
    for i, fork in enumerate(forks):
        fork += f"Tip {i + 1}:" + sgl.gen("tip", max_tokens=16, temperature=0, stop="\n")
    forks.join()
    s += "Tip 1:" + forks[0]["tip"] + "\nTip 2:" + forks[1]["tip"] + "\nIn short:"
    s += sgl.gen("summary", max_tokens=16, temperature=0, stop="\n")


state = answer.run(question="What is the capital of France?")
print("gen:", repr(state["answer"]))
assert "Paris" in state["answer"], state["answer"]

for country, city in [("France", "Paris"), ("Japan", "Tokyo"), ("Egypt", "Cairo")]:
    got = capital.run(country=country)["city"]
    print(f"select: {country} -> {got}")
    assert got == city, (country, got)

digits = number.run()["digits"]
print("regex:", repr(digits))
assert re.fullmatch(r"\d{3}-\d{4}", digits), digits

state = tips.run(topic="sleep")
print("fork:", repr(state["summary"]))
assert state["summary"].strip()

pieces = list(answer.run(question="Name the three primary colours.", stream=True).text_iter(var_name="answer"))
print("stream:", len(pieces), "pieces:", repr("".join(pieces)))
assert len(pieces) > 1 and "".join(pieces).strip()

states = answer.run_batch([{"question": f"What is {n} plus {n}?"} for n in (1, 2, 3)], progress_bar=False)
print("batch:", [s["answer"] for s in states])
assert [str(2 * n) in s["answer"] for n, s in zip((1, 2, 3), states)] == [True] * 3
print("SGLang's frontend runs against this server")
