"""Local BGE v1.5 OpenAI adapter. No model downloads on the request path."""
import asyncio
import base64
import os
from itertools import count

import psutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Response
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


def concurrency():
    physical = psutil.cpu_count(logical=False) or 1
    # Host affinity limits are not reflected by cpu_count().
    limit = min(4, physical, max(1, int(os.environ.get('RUBIK_EMBED_CORES', '4'))))
    workers = int(os.environ.get('RUBIK_EMBED_WORKERS', '1'))
    if limit < 4 or workers not in (1, 2, 4):
        workers = 1
    return workers, limit // workers


class BGE:
    def __init__(self, directory):
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        self.tokens = Tokenizer.from_file(str(directory / 'tokenizer.json'))
        self.tokens.enable_truncation(max_length=512)
        self.tokens.no_padding()
        self.workers, self.intra = concurrency()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.intra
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

    def prepare(self, text):
        enc = self.tokens.encode(text)
        return {k: np.asarray([getattr(enc, attr)], dtype=np.int64)
                for k, attr in [('input_ids', 'ids'), ('attention_mask', 'attention_mask'),
                                ('token_type_ids', 'type_ids')] if k in self.fields}, len(enc.ids)

    def infer(self, features):
        # Dynamic quantization shares one scale over the input tensor.
        hidden = self.session.run(['last_hidden_state'], features)[0]
        return normalize(hidden[:, 0, :])[0]

    def encode(self, texts):
        prepared = [self.prepare(text) for text in texts]
        return np.stack([self.infer(x) for x, _ in prepared]), sum(n for _, n in prepared)


class InferenceQueue:
    def __init__(self, model):
        self.model = model
        self.items = asyncio.PriorityQueue()
        self.sequence = count()
        self.batches = asyncio.Semaphore(16)
        self.texts = 0

    async def worker(self):
        while True:
            _, _, text, done = await self.items.get()
            try:
                if done.cancelled():
                    continue
                # Only the event loop owns the tokenizer. No executor backlog:
                # take the next highest priority text after each Run finishes.
                features, used = self.model.prepare(text)
                vector = await asyncio.to_thread(self.model.infer, features)
                if not done.done():
                    done.set_result((vector, used))
            except Exception as exc:
                if not done.done():
                    done.set_exception(exc)
            finally:
                self.items.task_done()

    async def submit(self, rows):
        if len(rows)==1:
            return await self._submit(rows, 0)
        async with self.batches:
            return await self._submit(rows, 1)

    async def _submit(self, rows, priority):
        vectors, total = [], 0
        for offset in range(0, len(rows), 10):
            futures = []
            for text in rows[offset:offset+10]:
                done = asyncio.get_running_loop().create_future()
                self.items.put_nowait((priority, next(self.sequence), text, done))
                self.texts += 1
                futures.append(done)
            for vector, used in await asyncio.gather(*futures):
                vectors.append(vector)
                total += used
        return vectors, total


def _kernel32():
    import ctypes
    return ctypes.WinDLL('kernel32', use_last_error=True)


def request_high_qos():
    """Opt out of execution-speed throttling for latency-sensitive inference."""
    if os.name != 'nt':
        return
    import ctypes as ct
    import sys

    process_power_throttling = 4
    current_version = 1
    execution_speed = 0x1
    try:
        api = _kernel32()
        api.GetCurrentProcess.restype = ct.c_void_p
        apply = api.SetProcessInformation
        apply.argtypes = (ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_uint32)
        apply.restype = ct.c_int
        # PROCESS_POWER_THROTTLING_STATE: Version, ControlMask, StateMask.
        state = (ct.c_uint32 * 3)(current_version, execution_speed, 0)
        if not apply(api.GetCurrentProcess(), process_power_throttling, ct.byref(state), ct.sizeof(state)):
            raise ct.WinError(ct.get_last_error())
    except (AttributeError, OSError) as exc:
        print('embed: HighQoS unavailable', getattr(exc, 'winerror', None) or type(exc).__name__,
              file=sys.stderr, flush=True)


def serve(port, directory, name):
    import uvicorn
    request_high_qos()
    model = BGE(Path(directory))
    app = FastAPI()
    queue = InferenceQueue(model)

    @app.on_event('startup')
    async def start():
        app.state.workers = [asyncio.create_task(queue.worker()) for _ in range(model.workers)]

    @app.get('/v1/models')
    async def models(response: Response):
        response.headers.update({'X-Embed-Workers': str(model.workers),
                                 'X-Embed-Intra': str(model.intra),
                                 'X-Embed-Texts': str(queue.texts)})
        return dict(object='list', data=[dict(id=name, object='model', owned_by='local',
                                              created=0, dimensions=model.dim)])

    @app.post('/v1/embeddings')
    async def embeddings(request: Request):
        rows = [request.input] if isinstance(request.input, str) else request.input
        if not rows or request.dimensions not in (None, model.dim):
            raise HTTPException(400, f'Expected nonempty input and dimension {model.dim}')
        if request.encoding_format not in (None, 'float', 'base64'):
            raise HTTPException(400, 'Unsupported encoding_format')
        vectors, count = await queue.submit(rows)
        data = []
        for v in vectors:
            body = (base64.b64encode(v.astype('<f4').tobytes()).decode('ascii')
                    if request.encoding_format == 'base64' else v.tolist())
            data.append(dict(index=len(data), object='embedding', embedding=body))
        return dict(object='list', model=name, data=data,
                    usage=dict(prompt_tokens=count, total_tokens=count))

    uvicorn.run(app, host='127.0.0.1', port=port, access_log=False, log_level='warning')
