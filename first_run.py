import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen3-4B-Thinking-2507"
print("Using GPU:", torch.cuda.get_device_name(0), flush=True)

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16
).to("cuda").eval()

messages = [
    {"role": "user", "content": sys.argv[1]}
]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")

with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=512, do_sample=False)

new_tokens = output[0, inputs["input_ids"].shape[1]:]
reply = tokenizer.decode(new_tokens, skip_special_tokens=False)
print("Closed reasoning on its own:", "</think>" in reply)
print(reply)

if "</think>" not in reply:
    closing_cue = tokenizer(
        "\n</think>\n\n", return_tensors="pt", add_special_tokens=False
    )["input_ids"].to("cuda")

    continued = torch.cat([output, closing_cue], dim=1)

    with torch.inference_mode():
        forced_output = model.generate(
            input_ids=continued,
            attention_mask=torch.ones_like(continued),
            max_new_tokens=512,
            do_sample=False,
        )

    answer_tokens = forced_output[0, continued.shape[1]:]
    print("\nAnswer after forced closure:")
    print(tokenizer.decode(answer_tokens, skip_special_tokens=True))
