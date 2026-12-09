from pathlib import Path

source = Path("train_s.py").read_text()

old_loss = """    loss = model(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        labels=labels,
        use_cache=False,
    ).loss"""

new_loss = """    scores = torch.load(
        score_folder / f'{row["task_id"]}.pt',
        map_location="cpu",
        weights_only=True,
    )
    if scores["response_ids"] != response:
        raise RuntimeError("Teacher scores do not match the response tokens.")

    output = model(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        use_cache=False,
    )
    predictions = output.logits[0, len(prompt)-1:-1]
    if predictions.shape[0] != len(response):
        raise RuntimeError("Response position alignment failed.")

    ce_sum = predictions.new_zeros((), dtype=torch.float32)
    kl_sum = predictions.new_zeros((), dtype=torch.float32)

    for start in range(0, len(response), 32):
        stop = start + 32
        logits = predictions[start:stop].float()
        targets = inputs[0, len(prompt)+start:len(prompt)+stop]
        ce_sum = ce_sum + torch.nn.functional.cross_entropy(
            logits, targets, reduction="sum"
        )

        student_logp = logits.log_softmax(-1)
        top_ids = scores["top_ids"][start:stop].to("cuda")
        teacher_top = scores["top_logp"][start:stop].to("cuda")
        teacher_close = scores["close_logp"][start:stop].to("cuda")
        teacher_tail = scores["tail_logp"][start:stop].to("cuda")

        student_top = student_logp.gather(1, top_ids)
        student_close = student_logp[:, close_id]

        tail_mask = torch.zeros_like(student_logp, dtype=torch.bool)
        tail_mask.scatter_(1, top_ids, True)
        tail_mask[:, close_id] = True
        student_tail = student_logp.masked_fill(
            tail_mask, -torch.inf
        ).logsumexp(-1)

        per_token_kl = (
            (teacher_top.exp() * (teacher_top - student_top)).sum(-1)
            + teacher_close.exp() * (teacher_close - student_close)
            + teacher_tail.exp() * (teacher_tail - student_tail)
        )
        kl_sum = kl_sum + per_token_kl.sum()

    ce_loss = ce_sum / len(response)
    kl_loss = kl_sum / len(response)
    loss = 0.75 * ce_loss + 0.25 * kl_loss
    print(
        f"CE={ce_loss.item():.4f} KL={kl_loss.item():.4f}",
        flush=True,
    )"""

setup = '''
score_folder = Path("results/d1_teacher_scores")
teacher_manifest = json.loads(
    (score_folder / "manifest.json").read_text()
)
s_manifest = json.loads(
    Path("results/S_adapter_2593999/run_manifest.json").read_text()
)
actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()

if actual_hash != s_manifest["training_data_sha256"]:
    raise RuntimeError("Training data changed since S.")
if actual_hash != teacher_manifest["training_data_sha256"]:
    raise RuntimeError("Teacher scores use different training data.")
if [r["task_id"] for r in rows] != teacher_manifest["task_ids_in_order"]:
    raise RuntimeError("Teacher scoring order does not match S.")
if s_manifest["base_revision"] != teacher_manifest["student_revision"]:
    raise RuntimeError("Student revisions do not match.")
for row in rows:
    if not (score_folder / f'{row["task_id"]}.pt').is_file():
        raise RuntimeError(f'Missing teacher scores for {row["task_id"]}')
'''

changes = {
    "revision = model_info(model_id).sha":
        'revision = s_manifest["base_revision"]',
    old_loss: new_loss,
    "f'S_adapter_":
        "f'D1_adapter_",
    '"arm": "S"':
        '"arm": "D1"',
    '"loss": "Response-token cross-entropy on verified student rollouts"':
        '"loss": "0.75 CE + 0.25 bucketed forward KL, temperature 1"',
    '"step_losses": losses,':
        '"teacher_scoring_manifest": teacher_manifest,\n'
        '    "step_losses": losses,',
    "Saved S adapter":
        "Saved D1 adapter",
    "Mean training CE":
        "Mean training D1 loss",
    '| CE {loss.item():.4f}':
        '| D1 loss {loss.item():.4f}',
}

marker = 'model_id = "Qwen/Qwen3-4B-Thinking-2507"'
if source.count(marker) != 1:
    raise SystemExit("Could not locate model setup.")
source = source.replace(marker, setup + "\n" + marker, 1)

for old, new in changes.items():
    if source.count(old) != 1:
        raise SystemExit(f"Expected one occurrence of: {old}")
    source = source.replace(old, new, 1)

compile(source, "train_d1.py", "exec")
Path("train_d1.py").write_text(source)
print("Created train_d1.py")
