"""Shared text backends: frozen base Qwen and metered Flash; no answer access."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import resource
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'external/models/qwen3-4b-instruct-2507'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def clean_tag(tag):
    return re.sub(r'[^a-zA-Z0-9_.-]', '_', str(tag))[:160]


class LocalModel:
    def __init__(self, output, *, base=BASE, input_limit=24000, context_limit=32768,
                 batch_size=2, batch_token_slots=32768):
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                          HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
        import torch
        import transformers
        self.torch = torch
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.tokenizer_lock = threading.RLock()
        self.input_limit, self.context_limit = input_limit, context_limit
        self.batch_size, self.batch_token_slots = batch_size, batch_token_slots
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(base), local_files_only=True, trust_remote_code=False, padding_side='left')
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        start, cpu = time.perf_counter(), time.process_time()
        torch.cuda.reset_peak_memory_stats()
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            str(base), local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, attn_implementation='sdpa', low_cpu_mem_usage=True).to('cuda')
        self.model.eval()
        self.context_limit = min(context_limit, self.model.config.max_position_embeddings)
        torch.cuda.synchronize()
        self.load_meter = self._meter(start, cpu)
        self.batches, self.generations, self.prompt_tokens, self.generated_tokens = 0, 0, 0, 0
        self.decode_wall_seconds = 0.0
        write_json(self.output / 'LOAD.json', self.load_meter)

    def _meter(self, start, cpu):
        return {'wall_seconds': time.perf_counter()-start,
                'host_cpu_seconds': time.process_time()-cpu,
                'peak_allocated_bytes': self.torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes': self.torch.cuda.max_memory_reserved(),
                'host_maxrss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}

    def encode(self, messages):
        with self.tokenizer_lock:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False,
                        add_generation_prompt=True, enable_thinking=False)
            return self.tokenizer(text, add_special_tokens=False, truncation=False)['input_ids']

    def encode_text(self, text):
        with self.tokenizer_lock:
            return self.tokenizer(text, add_special_tokens=False, truncation=False)['input_ids']

    def generate(self, messages, max_new_tokens=8192, request_tag='request'):
        return self.generate_batch([messages], max_new_tokens, [request_tag])[0]

    def generate_batch(self, messages_batch, max_new_tokens=8192, request_tags=None):
        tags = request_tags or [f'request_{self.generations+i+1}' for i in range(len(messages_batch))]
        if len(tags) != len(messages_batch):
            raise ValueError('tag_count_mismatch')
        with self.lock:
            encoded = [self.encode(m) for m in messages_batch]
            for ids in encoded:
                if len(ids)>self.input_limit or len(ids)+max_new_tokens>self.context_limit:
                    raise ValueError('full_context_limit_exceeded_no_truncation')
            results, begin = [], 0
            while begin < len(encoded):
                end = begin+1
                while end < len(encoded) and end-begin < self.batch_size:
                    slots = (max(map(len, encoded[begin:end+1]))+max_new_tokens)*(end+1-begin)
                    if slots > self.batch_token_slots:
                        break
                    end += 1
                results.extend(self._batch(encoded[begin:end], messages_batch[begin:end],
                                           tags[begin:end], max_new_tokens))
                begin = end
            return results

    def _batch(self, encoded, messages, tags, cap):
        torch = self.torch
        self.batches += 1
        batch_id = f'batch_{self.batches:05d}'
        with self.tokenizer_lock:
            x = self.tokenizer.pad({'input_ids': encoded}, padding=True, return_tensors='pt').to('cuda')
        torch.cuda.reset_peak_memory_stats()
        start, cpu = time.perf_counter(), time.process_time()
        with torch.inference_mode():
            y = self.model.generate(**x, do_sample=False, num_beams=1, max_new_tokens=cap,
                    pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=True)
        torch.cuda.synchronize()
        meter = self._meter(start, cpu)
        self.decode_wall_seconds += meter['wall_seconds']
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos, self.tokenizer.eos_token_id])
        results = []
        for i, row in enumerate(y[:, x['input_ids'].shape[1]:].tolist()):
            stop = next((j+1 for j, token in enumerate(row) if token in eos_ids), len(row))
            tokens = row[:stop]
            with self.tokenizer_lock:
                raw_text = self.tokenizer.decode(tokens, skip_special_tokens=True,
                        clean_up_tokenization_spaces=False)
            result = {'raw_text': raw_text, 'prompt_tokens': len(encoded[i]),
                      'generated_tokens': len(tokens), 'stopped_by_eos': bool(tokens and tokens[-1] in eos_ids),
                      'status': 'ok' if tokens and tokens[-1] in eos_ids else 'length',
                      'request_tag': tags[i], 'model': 'Qwen3-4B-Instruct-2507-base-no-adapter',
                      'meter': {'batch_id': batch_id, 'batch_size': len(encoded),
                                'batch_wall_seconds': meter['wall_seconds'],
                                'wall_seconds': meter['wall_seconds']/len(encoded),
                                'wall_allocation': 'equal_share_of_actual_batch_not_individual_latency'}}
            self.generations += 1
            self.prompt_tokens += result['prompt_tokens']
            self.generated_tokens += result['generated_tokens']
            write_json(self.output/f'{self.generations:05d}_{clean_tag(tags[i])}.json',
                       {'messages': messages[i], **result})
            results.append(result)
        write_json(self.output/f'{batch_id}.json', {'tags': tags, 'physical_meter': meter,
                   'prompt_tokens': sum(map(len, encoded)),
                   'generated_tokens': sum(r['generated_tokens'] for r in results)})
        write_json(self.output/'SUMMARY.json', self.summary())
        return results

    def summary(self):
        return {'backend': 'local_base_Qwen3-4B-Instruct-2507', 'load': self.load_meter,
                'physical_batches': self.batches, 'generations': self.generations,
                'prompt_tokens': self.prompt_tokens, 'generated_tokens': self.generated_tokens,
                'decode_wall_seconds': self.decode_wall_seconds, 'money': None,
                'batching_wall_allocation_not_latency': True}


class FlashModel:
    def __init__(self, output, *, max_requests=108, timeout=180, client=None,
                 token_counter=None, input_limit=24000):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.max_requests, self.timeout, self.client = max_requests, timeout, client
        self.token_counter, self.input_limit = token_counter, input_limit
        self.lock = threading.RLock()
        self.requests, self.known_tokens, self.unknown_usage_requests = 0, 0, 0
        self.prompt_tokens, self.generated_tokens, self.wall_seconds = 0, 0, 0.0

    def generate(self, messages, max_new_tokens=8192, request_tag='request'):
        if self.token_counter is not None and len(self.token_counter(messages)) > self.input_limit:
            raise ValueError('full_context_limit_exceeded_no_truncation')
        payload = {'model': 'deepseek-flash', 'messages': copy.deepcopy(messages),
                   'temperature': 0, 'max_tokens': max_new_tokens,
                   'extra_body': {'thinking': {'type': 'disabled'}}}
        with self.lock:
            if self.requests >= self.max_requests:
                raise RuntimeError('qualification_request_limit')
            if self.client is None:
                from scripts.tau2_native_20261026.native_deepseek import NativeDeepSeek
                self.client = NativeDeepSeek({'request_timeout_seconds': self.timeout}, self.output)._client()
            self.requests += 1
            number = self.requests
        path = self.output/f'{number:05d}_{clean_tag(request_tag)}'
        write_json(path.with_suffix('.request.json'), payload)
        start = time.perf_counter()
        result = {'request_tag': request_tag, 'request_number': number, 'raw_text': None,
                  'prompt_tokens': None, 'generated_tokens': None, 'usage': None, 'status': 'error',
                  'automatic_retries': 0, 'money': None}
        try:
            response = self.client.chat.completions.create(**payload, timeout=self.timeout)
            usage = response.usage.model_dump(exclude_none=True) if response.usage else None
            choice = response.choices[0]
            result.update(raw_text=choice.message.content, usage=usage, request_id=response.id,
                          response_model=response.model, finish_reason=choice.finish_reason,
                          status='ok' if choice.finish_reason=='stop' else choice.finish_reason,
                          prompt_tokens=(usage or {}).get('prompt_tokens'),
                          generated_tokens=(usage or {}).get('completion_tokens'))
            write_json(path.with_suffix('.response.json'), response.model_dump(exclude_none=True))
        except Exception as exc:
            result['error_type'] = type(exc).__name__
        finally:
            result['meter'] = {'wall_seconds': time.perf_counter()-start}
            with self.lock:
                self.wall_seconds += result['meter']['wall_seconds']
                usage = result['usage'] or {}
                if usage.get('total_tokens') is None:
                    self.unknown_usage_requests += 1
                else:
                    self.known_tokens += int(usage['total_tokens'])
                    self.prompt_tokens += int(usage.get('prompt_tokens') or 0)
                    self.generated_tokens += int(usage.get('completion_tokens') or 0)
                write_json(path.with_suffix('.meter.json'), result)
                write_json(self.output/'SUMMARY.json', self.summary())
        return result

    def summary(self):
        return {'backend': 'deepseek-flash', 'thinking': 'disabled', 'requests': self.requests,
                'known_total_tokens': self.known_tokens, 'prompt_tokens': self.prompt_tokens,
                'generated_tokens': self.generated_tokens, 'unknown_usage_requests': self.unknown_usage_requests,
                'sum_request_wall_seconds': self.wall_seconds, 'money': None, 'automatic_retries': 0}
