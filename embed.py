"""Sentence embeddings with all-MiniLM-L6-v2 (ONNX, CPU). Texts are truncated to 128 tokens."""

import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer


class Embedder:
    def __init__(self, model, tok, max_len=128, threads=2):
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.s = ort.InferenceSession(model, o, providers=["CPUExecutionProvider"])
        self.t = self._tok(tok, max_len)
        self.names = {i.name for i in self.s.get_inputs()}

    @staticmethod
    def _tok(path, max_len):
        import json

        cfg = json.load(open(path))
        cfg["padding"] = None
        cfg["truncation"] = None  # pad per batch, not to a fixed 128
        t = Tokenizer.from_str(json.dumps(cfg))
        t.enable_truncation(max_len)
        return t

    def __call__(self, texts, bs=64, log=None):
        enc = self.t.encode_batch([str(x) for x in texts])
        L = np.array([len(e.ids) for e in enc])
        order = np.argsort(L)
        out = np.zeros((len(texts), 384), np.float32)
        for k in range(0, len(order), bs):
            ix = order[k : k + bs]
            m = L[ix].max()
            ids = np.zeros((len(ix), m), np.int64)
            att = np.zeros_like(ids)
            for r, i in enumerate(ix):
                ids[r, : L[i]] = enc[i].ids
                att[r, : L[i]] = 1
            f = {"input_ids": ids, "attention_mask": att}
            if "token_type_ids" in self.names:
                f["token_type_ids"] = np.zeros_like(ids)
            h = self.s.run(None, f)[0]
            v = (h * att[..., None]).sum(1) / att.sum(1, keepdims=True)
            out[ix] = v / np.linalg.norm(v, axis=1, keepdims=True)
            if log and (k // bs) % 400 == 0:
                print(log, k, len(order), flush=True)
        return out
