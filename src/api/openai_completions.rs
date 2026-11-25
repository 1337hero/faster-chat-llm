//! OpenAI legacy Completions API: /v1/completions
//!
//! Accepts prompt as string or token array, returns text_completion objects.

use std::io::Write;
use std::net::TcpStream;
use std::sync::mpsc::Receiver;

use serde_json::{Value, json};

use crate::sampler::SampleParams;
use crate::sched::{Done, Event};
use crate::tokenizer::Tokenizer;

use super::internal::{
    GenRequest, Thinking, extract_sampling, extract_stop, finite_logprob, openai_error,
    parse_top_logprobs,
};
use crate::sampler::TokenLogprob;

/// Parse a completions request into a GenRequest.
pub fn parse_request(
    req: &Value,
    tok: &Tokenizer,
    defaults: &SampleParams,
) -> Result<GenRequest, String> {
    // Validate n parameter
    if let Some(n) = req.get("n").and_then(Value::as_u64)
        && n > 1
    {
        return Err("n > 1 is not supported; this model serves one completion per request".into());
    }

    let (prompt_text, prompt_ids) = match req.get("prompt") {
        Some(Value::String(s)) => (s.clone(), None),
        Some(Value::Array(arr)) => {
            // Check if it's an array of token IDs (all numbers)
            let all_numbers = arr.iter().all(Value::is_number);
            if all_numbers {
                let ids = arr
                    .iter()
                    .map(|value| super::internal::parse_token_id(value, tok))
                    .collect::<Result<Vec<_>, _>>()?;
                (String::new(), Some(ids))
            } else {
                // Array of strings - concatenate
                let text = arr
                    .iter()
                    .map(|value| {
                        value
                            .as_str()
                            .ok_or("prompt must contain only strings or only token IDs")
                    })
                    .collect::<Result<Vec<_>, _>>()?
                    .join("");
                (text, None)
            }
        }
        _ => return Err("missing or invalid prompt".into()),
    };

    let sampling = extract_sampling(req, defaults);
    let stop = extract_stop(req);
    let max_tokens = req
        .get("max_tokens")
        .and_then(Value::as_u64)
        .map_or(16, |v| v as usize); // Default 16 for completions
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let echo = req.get("echo").and_then(Value::as_bool).unwrap_or(false);
    let logprobs = parse_top_logprobs(req, "logprobs")?;

    Ok(GenRequest {
        prompt_text,
        prompt_ids,
        max_tokens,
        sampling,
        stop,
        thinking: Thinking::Disabled, // No thinking for raw completions
        stream,
        stream_include_usage: false,
        echo,
        return_tokens: false,
        has_tools: false,
        logprobs,
    })
}

/// Generate response ID and timestamp.
fn gen_ids() -> (String, u64) {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let id = format!("cmpl-{:x}", now);
    let created = (now / 1_000_000_000) as u64;
    (id, created)
}

/// Build usage object.
fn usage(d: &Done) -> Value {
    json!({
        "prompt_tokens": d.prompt_tokens,
        "completion_tokens": d.completion_tokens,
        "total_tokens": d.prompt_tokens + d.completion_tokens
    })
}

/// Legacy `logprobs` object, built up token by token. `text_offset` counts characters from the
/// start of the returned text, echoed prompt included.
struct LegacyLogprobs<'a> {
    tok: &'a Tokenizer,
    offset: usize,
}

impl LegacyLogprobs<'_> {
    fn take(&mut self, scored: &[TokenLogprob]) -> Value {
        let piece = |id: u32| String::from_utf8_lossy(self.tok.decode_id(id)).into_owned();
        let (mut tokens, mut token_logprobs, mut top_logprobs, mut text_offset) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for lp in scored {
            let token = piece(lp.token);
            text_offset.push(self.offset);
            self.offset += token.chars().count();
            tokens.push(token);
            token_logprobs.push(finite_logprob(lp.logprob));
            top_logprobs.push(Value::Object(
                lp.top
                    .iter()
                    .map(|&(id, l)| (piece(id), json!(finite_logprob(l))))
                    .collect(),
            ));
        }
        json!({
            "tokens": tokens,
            "token_logprobs": token_logprobs,
            "top_logprobs": top_logprobs,
            "text_offset": text_offset,
        })
    }
}

/// Handle non-streaming completion. `logprobs` holds the tokenizer when the request asked for
/// log-probabilities.
pub fn handle_sync(
    rx: Receiver<Event>,
    model: &str,
    echo_prefix: &str, // The prompt text to echo if echo=true
    logprobs: Option<&Tokenizer>,
) -> Value {
    let (id, created) = gen_ids();
    let mut text = String::new();

    if !echo_prefix.is_empty() {
        text.push_str(echo_prefix);
    }

    let mut scored = Vec::new();
    let mut done_info = None;

    for ev in rx {
        match ev {
            Event::Text(t) => text.push_str(&t),
            Event::Logprobs(l) => scored.extend(l),
            Event::Done(d) => done_info = Some(d),
        }
    }

    let Some(d) = done_info else {
        return openai_error("engine stopped", "server_error", None);
    };

    json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "text": text,
            "finish_reason": d.finish_reason,
            "logprobs": logprobs.map_or(Value::Null, |tok| {
                let offset = echo_prefix.chars().count();
                LegacyLogprobs { tok, offset }.take(&scored)
            })
        }],
        "usage": usage(&d)
    })
}

/// Handle streaming completion. With `logprobs` (see `handle_sync`), each chunk carries the
/// tokens scored since the previous chunk.
pub fn handle_stream(
    mut conn: TcpStream,
    rx: Receiver<Event>,
    model: &str,
    echo_prefix: &str,
    logprobs: Option<&Tokenizer>,
) -> std::io::Result<()> {
    let (id, created) = gen_ids();

    write!(
        conn,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
    )?;

    let mut legacy = logprobs.map(|tok| LegacyLogprobs {
        tok,
        offset: echo_prefix.chars().count(),
    });
    let mut scored: Vec<TokenLogprob> = Vec::new();
    let mut chunk = |text: &str, finish: Value, scored: &mut Vec<TokenLogprob>| -> Value {
        let logprobs = match &mut legacy {
            Some(legacy) if !scored.is_empty() => legacy.take(&std::mem::take(scored)),
            _ => Value::Null,
        };
        json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "text": text, "finish_reason": finish, "logprobs": logprobs}]
        })
    };

    let send = |conn: &mut TcpStream, v: &Value| -> std::io::Result<()> {
        write!(conn, "data: {v}\n\n")?;
        conn.flush()
    };

    // Echo prefix if requested
    if !echo_prefix.is_empty() {
        send(&mut conn, &chunk(echo_prefix, Value::Null, &mut Vec::new()))?;
    }

    for ev in rx {
        match ev {
            Event::Text(t) => {
                send(&mut conn, &chunk(&t, Value::Null, &mut scored))?;
            }
            Event::Logprobs(l) => scored.extend(l),
            Event::Done(d) => {
                send(&mut conn, &chunk("", json!(d.finish_reason), &mut scored))?;
            }
        }
    }

    write!(conn, "data: [DONE]\n\n")?;
    conn.flush()
}
