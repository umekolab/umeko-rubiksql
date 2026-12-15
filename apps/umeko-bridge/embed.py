"""Local BGE v1.5 OpenAI adapter. No model downloads on the request path."""
import asyncio
import base64
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from tokenizers import Tokenizer


class Request(BaseModel):
    input: str | list[str]
    model: str = ''
    dimensions: int | None = None
    encoding_format: str | None = 'float'


def normalize(v):
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("BGE returned a zero or non-finite embedding")
    return v / norms


class BGE:
    def __init__(self, directory):
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        self.tokens = Tokenizer.from_file(str(directory / 'tokenizer.json'))
        self.tokens.enable_truncation(max_length=512)
        self.tokens.enable_padding(pad_id=self.tokens.token_to_id('[PAD]'), pad_token='[PAD]')
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory / 'model.onnx'), opts,
                                            providers=['CPUExecutionProvider'])
        self.fields = {i.name for i in self.session.get_inputs()}
        v, _ = self.encode(['今天天气怎么样', '今天的天气如何', '年度财务报表'])
        self.dim = v.shape[1]
        if self.dim not in (512, 768) or not np.allclose(np.linalg.norm(v, axis=1), 1.0):
            raise ValueError('Invalid BGE output')
        if v[0] @ v[1] <= v[0] @ v[2]:
            raise ValueError('BGE warmup similarity failed')

    def encode(self, texts):
        enc = self.tokens.encode_batch(texts)
        features = {k: np.asarray([getattr(e, attr) for e in enc], dtype=np.int64)
                    for k, attr in [('input_ids', 'ids'), ('attention_mask', 'attention_mask'),
                                    ('token_type_ids', 'type_ids')] if k in self.fields}
        hidden = self.session.run(['last_hidden_state'], features)[0]
        v = hidden[:, 0, :]
        return normalize(v), int(features['attention_mask'].sum())


def serve(port, directory, name):
    import uvicorn
    model = BGE(Path(directory))
    app = FastAPI()
    queue = asyncio.Queue(maxsize=16)

    @app.on_event('startup')
    async def start():
        async def worker():
            while True:
                rows, done = await queue.get()
                try:
                    result = await asyncio.to_thread(model.encode, rows)
                    if not done.done():
                        done.set_result(result)
                except Exception as e:
                    if not done.done():
                        done.set_exception(e)
                finally:
                    queue.task_done()
        app.state.worker = asyncio.create_task(worker())

    @app.get('/v1/models')
    async def models():
        return dict(object='list', data=[dict(id=name, object='model', owned_by='local',
                                              created=0, dimensions=model.dim)])

    @app.post('/v1/embeddings')
    async def embeddings(request: Request):
        rows = [request.input] if isinstance(request.input, str) else request.input
        if not rows or request.dimensions not in (None, model.dim):
            raise HTTPException(400, f'Expected nonempty input and dimension {model.dim}')
        if request.encoding_format not in (None, 'float', 'base64'):
            raise HTTPException(400, 'Unsupported encoding_format')
        data, count = [], 0
        for offset in range(0, len(rows), 10):
            done = asyncio.get_running_loop().create_future()
            await queue.put((rows[offset:offset+10], done))
            vectors, used = await done
            count += used
            for v in vectors:
                body = (base64.b64encode(v.astype('<f4').tobytes()).decode('ascii')
                        if request.encoding_format == 'base64' else v.tolist())
                data.append(dict(index=len(data), object='embedding', embedding=body))
        return dict(object='list', model=name, data=data,
                    usage=dict(prompt_tokens=count, total_tokens=count))

    uvicorn.run(app, host='127.0.0.1', port=port, access_log=False, log_level='warning')
