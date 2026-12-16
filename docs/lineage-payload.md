# The inspectai lineage payload (version 1)

A small JSON record that travels **with** a request through an agentic system and comes back **with** the response. Every agent adds one entry for itself, so the caller gets the whole call tree back without any shared storage. That works across machines, containers, languages and vendors.

Python services started with `inspectai lineage serve` follow these rules automatically. Anything else (another language, a hosted agent, an LLM agent) can follow them by hand. The rules fit in a prompt: see `--instruct` below.

## Format

```json
{
  "v": 1,
  "id": "428ae103457f",
  "t0": 1797446046535,
  "c": "a1b2c3",
  "n": [
    ["a1b2c3", null,     "mock request", 0,  488, "ok", "body={'goal': 'Brief…'}", "HTTP 200", "laptop"],
    ["d4e5f6", "a1b2c3", "orchestrator", 25, 431, "ok", "task=Task(goal=…)",       "{'draft': …}", "orchestrator-svc"]
  ],
  "x": 0
}
```

| Field | Meaning |
| --- | --- |
| `v` | Format version, always `1`. |
| `id` | Trace id, the same for everything this request causes. |
| `t0` | Unix time in milliseconds when the trace started. |
| `c` | Entry id of the agent that sent this copy. Use it as the parent of your own entry. |
| `n` | Entries. Each is `[id, parent, agent, start_ms, dur_ms, status, input, output, where]`. |
| `x` | How many entries were dropped to stay under the size cap (optional). |

In each entry, `id` is a short random id (6 hex characters is enough). `parent` is the caller's entry id, or `null`. `start_ms` counts from `t0`. `dur_ms` stays `null` until the agent finishes. `status` is `"ok"` or `"err"`. `input` and `output` are previews of at most 60 characters. `where` names the service or host and is optional.

## Rules for an agent

1. When a request arrives, read the record from the `X-Inspectai-Lineage` header or from the `"_lineage"` field of the JSON body.
2. Append your entry, using `c` as its parent.
3. Whenever you call another agent or tool, send it the whole record with `c` set to your entry id.
4. Add every entry from the record you get back whose `id` you don't have yet.
5. Before you respond, fill in your `dur_ms` and `output`, then return the record the same way it came: in the response header or in `"_lineage"` in the response body.

## Size

The record stays small. With 60-character previews, an entry takes about 100 to 150 bytes, so 4 KB holds about 30 entries with previews, or about 100 without them. To stay under the cap, which defaults to 4096 bytes and is set with `--budget` or `INSPECTAI_LINEAGE_BUDGET`, inspectai first drops previews, longest first. It then drops finished leaf entries, oldest first, and counts them in `x`. In a header, a value that starts with `z:` is zlib-compressed JSON in base64url, which is usually 2 to 3 times smaller.

## LLM agents

`inspectai lineage request URL --carry body --instruct prompt -d '{"prompt": "..."}'` puts the record into the body as `"_lineage"` and appends instructions to the `prompt` field. The instructions tell the model to add its entry, pass the record and these same instructions to every agent it calls, merge what comes back, and return the record. inspectai also finds a record that the model wrote inside its text answer. How reliable this is depends on the model and the framework, so prefer automatic propagation (Python services) or code, as in `examples/foreign_agent.py`, wherever you control the agent.

## Queues and custom transports

```python
from inspectai import carry

message = carry.attach({"job": 42})            # producer: put the current record into the message
with carry.continue_from(message) as record:   # consumer: continue it
    handle(message)
reply = {"result": ..., "_lineage": record.to_dict()}
carry.merge_from(reply)                         # producer, when the reply arrives
```
