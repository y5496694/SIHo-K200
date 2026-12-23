"""CPU-only graph validation against the independent Transformers implementation."""
import json
import torch
import torch.nn.functional as F

from .model_graph import MODEL, Qwen, tokenizer, encode


class TorchReference:
    """Test double. The production CLI never constructs this class."""
    tensor = staticmethod(lambda x: x)
    add = staticmethod(torch.add)
    mul = staticmethod(torch.mul)
    silu = staticmethod(F.silu)
    linear = staticmethod(F.linear)
    concat = staticmethod(torch.cat)
    peer = staticmethod(torch.clone)
    scale = staticmethod(lambda x, alpha, beta=0.0: x * alpha + beta)
    transpose = staticmethod(lambda x, perm: x.permute(perm).contiguous())
    embedding = staticmethod(lambda table, ids: table[ids])
    slice = staticmethod(lambda x, axis, start, end: x.narrow(axis, start, end - start).contiguous())
    bmm = staticmethod(lambda x, y, trans_b=False: torch.bmm(x, y.transpose(1, 2) if trans_b else y))
    softmax = staticmethod(lambda x: F.softmax(x, -1))
    rms_norm = staticmethod(lambda x, w, eps: w * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)))
    argmax = staticmethod(lambda x: x.argmax(-1).item())
    sync = staticmethod(lambda: None)


@torch.inference_mode()
def main():
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(2)
    tok = tokenizer()
    prompt = "대한민국의 수도는 어디인가요?"
    ids = encode(tok, prompt)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True, dtype=torch.float32,
        trust_remote_code=False, attn_implementation="eager").eval()
    report = []
    expected_tokens = []
    for count, chunk in ((1, 64), (2, 13)):
        graph = Qwen([TorchReference() for _ in range(count)], 96, chunk=chunk)
        history = list(ids)
        for offset in range(0, len(ids), chunk):
            batch = ids[offset:offset+chunk]
            actual = graph.step(batch)
        errors = []
        predicted = []
        for i in range(16):
            reference = model(torch.tensor([history]), use_cache=False).logits[:, -1, :]
            if i:
                actual = graph.step([history[-1]])
            errors.append((reference - actual).abs().max().item())
            torch.testing.assert_close(reference, actual, atol=5e-4, rtol=5e-4)
            token = graph.d.argmax(actual)
            if token != reference.argmax(dim=-1).item():
                raise AssertionError(f"HF argmax mismatch at step {i}")
            predicted.append(token)
            if token == model.config.eos_token_id:
                break
            history.append(token)
        if expected_tokens and predicted != expected_tokens:
            raise AssertionError("Stage layouts produced different responses")
        expected_tokens = predicted
        reply, stats = graph.generate(ids, tokens=16)
        if reply != predicted[:-1] or stats["stop"] != "eos":
            raise AssertionError("Generation diverged from the full-prompt reference")
        report.append(dict(reference="cpu", stages=count, chunk=chunk, prompt_ids=ids,
                           max_abs_per_step=errors, hf_tokens_including_eos=predicted, answer_ids=reply,
                           answer=tok.decode(reply, skip_special_tokens=True), stop=stats["stop"]))
        del graph
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
