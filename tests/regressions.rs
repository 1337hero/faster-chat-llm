//! CPU-only regression checks exercise the binary's real adapters and scheduler.
//! Only the GPU engine is replaced, with a deterministic A/B/C token source.
#![expect(
    dead_code,
    reason = "CPU checks import binary modules without GPU entry points"
)]
#[path = "../src/api/mod.rs"]
mod api;
#[path = "../src/chat.rs"]
mod chat;
#[path = "../src/gguf/mod.rs"]
mod gguf;
#[path = "../src/sampler.rs"]
mod sampler;
#[path = "../src/sched.rs"]
mod sched;
#[path = "../src/tokenizer.rs"]
mod tokenizer;

mod hip {
    pub const BMAX: usize = 16;
}
mod engine {
    pub struct RowOut {
        pub token: u32,
    }
    pub struct Engine {
        pub calls: u32,
        pub logit_reads: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }
    impl Engine {
        pub fn reset(&mut self, _: usize) {}
        pub fn accept(&mut self, _: usize, _: usize) {}
        /// Logit 2 on the token the last step chose, 1 on the next id, 0 elsewhere.
        pub fn logits(&self, _: usize) -> Vec<f32> {
            self.logit_reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let chosen = (64 + self.calls) as usize;
            let mut logits = vec![0.0; 256];
            logits[chosen] = 2.0;
            logits[chosen + 1] = 1.0;
            logits
        }
        pub fn draft(&mut self, _: &[(usize, u32)], _: usize) -> Vec<Vec<u32>> {
            unreachable!()
        }
        pub fn step(&mut self, _: &[(usize, &[u32], bool)]) -> Vec<RowOut> {
            let token = 65 + self.calls;
            self.calls += 1;
            vec![RowOut { token }]
        }
    }
}
fn defaults() -> sampler::SampleParams {
    sampler::SampleParams {
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        seed: 1,
    }
}
static NEXT_FIXTURE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
fn fixture() -> gguf::Gguf {
    fn string(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }
    let mut b = Vec::new();
    b.extend(gguf::GGUF_MAGIC.to_le_bytes());
    b.extend(3u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.extend(2u64.to_le_bytes());
    string(&mut b, "tokenizer.ggml.tokens");
    b.extend(9u32.to_le_bytes());
    b.extend(8u32.to_le_bytes());
    b.extend(256u64.to_le_bytes());
    for v in 0..=255u8 {
        string(&mut b, &tokenizer::byte_level_encode(&[v]));
    }
    string(&mut b, "tokenizer.ggml.merges");
    b.extend(9u32.to_le_bytes());
    b.extend(8u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.resize(b.len().next_multiple_of(32), 0);
    let path = std::env::temp_dir().join(format!(
        "fcl-review-fixture-{}-{}.gguf",
        std::process::id(),
        NEXT_FIXTURE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::write(&path, b).unwrap();
    let g = gguf::Gguf::open(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    g
}
#[test]
fn whitespace_matches_documented_regex() {
    assert_eq!(tokenizer::pretokenise("a  b"), ["a", " ", " b"]);
}
#[test]
fn malformed_tool_call_does_not_panic() {
    let mut p = api::toolcall::ToolCallParser::new();
    let _ = p.push("<tool_call></function><function=x></tool_call>", true);
}
#[test]
fn oversized_token_ids_are_rejected() {
    let tok = tokenizer::Tokenizer::from_gguf(&fixture()).unwrap();
    let r = api::openai_completions::parse_request(
        &serde_json::json!({"prompt":[4294967295u64]}),
        &tok,
        &defaults(),
    );
    assert!(
        r.is_err(),
        "accepted token IDs: {:?}",
        r.unwrap().prompt_ids
    );
}
fn run_driver(max_tokens: usize, stop: Vec<String>, ctx: usize) -> (String, usize) {
    let run = run_job(max_tokens, stop, ctx, None);
    assert!(run.logprobs.is_empty());
    assert_eq!(run.logit_reads, 0, "greedy decode downloaded logits");
    (run.text, run.completion_tokens)
}
struct Run {
    text: String,
    completion_tokens: usize,
    logprobs: Vec<sampler::TokenLogprob>,
    logit_reads: usize,
}
fn run_job(max_tokens: usize, stop: Vec<String>, ctx: usize, logprobs: Option<usize>) -> Run {
    let tok = tokenizer::Tokenizer::from_gguf(&fixture()).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let (events, out) = std::sync::mpsc::channel();
    tx.send(sched::Job {
        prompt: vec![1],
        max_tokens,
        sampling: defaults(),
        stop,
        logprobs,
        tx: events,
    })
    .unwrap();
    let logit_reads = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let driver = sched::Driver::new(
        engine::Engine {
            calls: 0,
            logit_reads: logit_reads.clone(),
        },
        tok,
        1,
        sched::Config {
            draft_n: 0,
            ctx,
            chunk: 16,
        },
    );
    let thread = std::thread::spawn(move || driver.run(rx));
    let mut text = String::new();
    let mut scored = Vec::new();
    let completion_tokens;
    loop {
        match out.recv_timeout(std::time::Duration::from_secs(2)).unwrap() {
            sched::Event::Text(t) => {
                text.push_str(&t);
                // Fixture tokens are one byte each: sent text never runs ahead of its tokens.
                assert!(logprobs.is_none() || scored.len() >= text.len());
            }
            sched::Event::Logprobs(l) => scored.extend(l),
            sched::Event::Done(d) => {
                completion_tokens = d.completion_tokens;
                break;
            }
        }
    }
    drop(tx);
    thread.join().unwrap();
    Run {
        text,
        completion_tokens,
        logprobs: scored,
        logit_reads: logit_reads.load(std::sync::atomic::Ordering::Relaxed),
    }
}
#[test]
fn context_limit_flushes_held_text() {
    let (text, n) = run_driver(100, vec!["ZZZZ".into()], 3);
    assert_eq!(n, 3);
    assert_eq!(text, "ABC");
}
#[test]
fn zero_max_tokens_generates_nothing() {
    let (text, n) = run_driver(0, vec![], 16);
    assert_eq!((text, n), (String::new(), 0));
}
fn done() -> sched::Done {
    sched::Done {
        finish_reason: "stop",
        prompt_tokens: 1,
        cached_tokens: 0,
        completion_tokens: 1,
        prefill_s: 0.0,
        decode_s: 0.0,
        drafted: 0,
        accepted: 0,
    }
}
#[test]
fn streaming_tool_calls_have_indexes() {
    use std::io::Read;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(2)))
        .unwrap();
    let (server, _) = listener.accept().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    tx.send(sched::Event::Text(
        "<tool_call><function=f></function></tool_call>".into(),
    ))
    .unwrap();
    tx.send(sched::Event::Done(done())).unwrap();
    drop(tx);
    let t = std::thread::spawn(move || {
        api::openai_chat::handle_stream(server, rx, "test", false, true, false, None).unwrap()
    });
    let mut wire = String::new();
    client.read_to_string(&mut wire).unwrap();
    t.join().unwrap();
    let chunks: Vec<serde_json::Value> = wire
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    let call = chunks
        .iter()
        .find_map(|c| c.pointer("/choices/0/delta/tool_calls/0"))
        .unwrap();
    assert_eq!(call.get("index"), Some(&serde_json::json!(0)));
}
#[test]
fn zero_gguf_alignment_returns_an_error() {
    let mut b = Vec::new();
    b.extend(gguf::GGUF_MAGIC.to_le_bytes());
    b.extend(3u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    let key = "general.alignment";
    b.extend((key.len() as u64).to_le_bytes());
    b.extend(key.as_bytes());
    b.extend(4u32.to_le_bytes());
    b.extend(0u32.to_le_bytes());
    b.resize(64, 0);
    let path =
        std::env::temp_dir().join(format!("fcl-review-zero-align-{}.gguf", std::process::id()));
    std::fs::write(&path, b).unwrap();
    let result = gguf::Gguf::open(&path);
    std::fs::remove_file(path).unwrap();
    assert!(result.is_err());
}

#[test]
fn token_id_arrays_are_checked_in_both_adapters() {
    use serde_json::json;
    let tok = tokenizer::Tokenizer::from_gguf(&fixture()).unwrap();
    for prompt in [
        json!([-1]),
        json!([256]),
        json!([4294967296u64]),
        json!([1.5]),
        json!(["A", -1]),
        json!([true]),
    ] {
        let request = json!({"prompt": prompt});
        assert!(
            api::openai_completions::parse_request(&request, &tok, &defaults()).is_err(),
            "{request}"
        );
        assert!(
            api::llama_native::parse_completion_request(&request, &tok, &defaults()).is_err(),
            "{request}"
        );
    }
    let request = json!({"prompt": [0, 255]});
    assert_eq!(
        api::openai_completions::parse_request(&request, &tok, &defaults())
            .unwrap()
            .prompt_ids,
        Some(vec![0, 255])
    );
    assert_eq!(
        api::llama_native::parse_completion_request(&request, &tok, &defaults())
            .unwrap()
            .prompt_ids,
        Some(vec![0, 255])
    );
}

#[test]
fn native_zero_generation_limit_is_preserved() {
    let tok = tokenizer::Tokenizer::from_gguf(&fixture()).unwrap();
    let req = api::llama_native::parse_completion_request(
        &serde_json::json!({"prompt": "A", "n_predict": 0}),
        &tok,
        &defaults(),
    )
    .unwrap();
    assert_eq!(req.max_tokens, 0);
}

#[test]
fn whitespace_keeps_trailing_and_newline_behavior() {
    for (input, expected) in [
        ("a   b", vec!["a", "  ", " b"]),
        ("a\t\tb", vec!["a", "\t", "\tb"]),
        ("a  ", vec!["a", "  "]),
        ("a \nb", vec!["a", " \n", "b"]),
    ] {
        assert_eq!(tokenizer::pretokenise(input), expected, "{input:?}");
    }
}

#[test]
fn normal_length_completion_does_not_duplicate_text() {
    assert_eq!(run_driver(3, vec!["ZZZZ".into()], 16), ("ABC".into(), 3));
    assert_eq!(run_driver(3, vec![], 16), ("ABC".into(), 3));
}

#[test]
fn matched_stop_and_its_prefix_are_not_flushed() {
    assert_eq!(run_driver(20, vec!["BC".into()], 16).0, "A");
    assert_eq!(run_driver(20, vec!["ABC".into()], 16).0, "");
}

/// Log-probability of logit `v` under the stub engine's distribution.
fn stub_logprob(v: f64) -> f32 {
    (v - (2f64.exp() + 1f64.exp() + 254.0).ln()) as f32
}

#[test]
fn logprobs_score_each_generated_token_from_its_own_row() {
    let run = run_job(3, vec![], 16, Some(3));
    assert_eq!((run.text.as_str(), run.completion_tokens), ("ABC", 3));
    assert_eq!(run.logit_reads, 3);
    let ids: Vec<u32> = run.logprobs.iter().map(|l| l.token).collect();
    assert_eq!(ids, [65, 66, 67]);
    for lp in &run.logprobs {
        assert!((lp.logprob - stub_logprob(2.0)).abs() < 1e-6, "{lp:?}");
        // Descending, and equal logits keep vocabulary order (id 0 leads the zeros).
        let top_ids: Vec<u32> = lp.top.iter().map(|t| t.0).collect();
        assert_eq!(top_ids, [lp.token, lp.token + 1, 0]);
        assert!((lp.top[1].1 - stub_logprob(1.0)).abs() < 1e-6, "{lp:?}");
        assert!((lp.top[2].1 - stub_logprob(0.0)).abs() < 1e-6, "{lp:?}");
    }
    assert!(run_job(3, vec![], 16, Some(0)).logprobs[0].top.is_empty());
}

#[test]
fn logprobs_follow_stop_strings_and_held_text() {
    let ids = |r: Run| r.logprobs.iter().map(|l| l.token).collect::<Vec<_>>();
    // Tokens inside a matched stop string are not reported.
    assert_eq!(ids(run_job(20, vec!["BC".into()], 16, Some(1))), [65]);
    assert!(ids(run_job(20, vec!["ABC".into()], 16, Some(1))).is_empty());
    // Text held for an unmatched stop string is flushed with its tokens, once each.
    assert_eq!(
        ids(run_job(3, vec!["ZZZZ".into()], 16, Some(1))),
        [65, 66, 67]
    );
    assert_eq!(
        ids(run_job(100, vec!["ZZZZ".into()], 3, Some(1))),
        [65, 66, 67]
    );
}

fn scored(token: u32) -> sched::Event {
    sched::Event::Logprobs(vec![sampler::TokenLogprob {
        token,
        logprob: -0.5,
        top: vec![(token, -0.5), (token + 1, f32::NEG_INFINITY)],
    }])
}

#[test]
fn logprobs_requests_are_validated() {
    use serde_json::json;
    let tok = tokenizer::Tokenizer::from_gguf(&fixture()).unwrap();
    let template = chat::ChatTemplate::new("{{ messages[0].content }}".into()).unwrap();
    let chat = |extra: serde_json::Value| {
        let mut req = json!({"messages": [{"role": "user", "content": "A"}]});
        req.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        api::openai_chat::parse_request(&req, &template, &tok, &Default::default(), &defaults())
            .map(|r| r.logprobs)
    };
    assert_eq!(chat(json!({})), Ok(None));
    assert_eq!(chat(json!({"logprobs": false})), Ok(None));
    assert_eq!(chat(json!({"logprobs": true})), Ok(Some(0)));
    assert_eq!(
        chat(json!({"logprobs": true, "top_logprobs": 20})),
        Ok(Some(20))
    );
    for bad in [
        json!({"top_logprobs": 2}),
        json!({"logprobs": false, "top_logprobs": 2}),
        json!({"logprobs": true, "top_logprobs": 21}),
        json!({"logprobs": true, "top_logprobs": -1}),
        json!({"logprobs": true, "top_logprobs": "2"}),
        json!({"logprobs": 1}),
    ] {
        assert!(chat(bad.clone()).is_err(), "{bad}");
    }

    let legacy = |v: serde_json::Value| {
        api::openai_completions::parse_request(
            &json!({"prompt": "A", "logprobs": v}),
            &tok,
            &defaults(),
        )
        .map(|r| r.logprobs)
    };
    assert_eq!(legacy(json!(null)), Ok(None));
    assert_eq!(legacy(json!(0)), Ok(Some(0)));
    assert_eq!(legacy(json!(5)), Ok(Some(5)));
    assert!(legacy(json!(21)).is_err());
    assert!(legacy(json!(true)).is_err());

    let native = |v: serde_json::Value| {
        api::llama_native::parse_completion_request(
            &json!({"prompt": "A", "n_probs": v}),
            &tok,
            &defaults(),
        )
        .map(|r| r.logprobs)
    };
    assert_eq!(native(json!(0)), Ok(None));
    assert_eq!(native(json!(3)), Ok(Some(3)));
    assert!(native(json!(1000)).is_err());
}

#[test]
fn chat_logprobs_serialize_in_sync_and_stream_shapes() {
    use serde_json::json;
    use std::io::Read;
    let tok = tokenizer::Tokenizer::from_gguf(&fixture()).unwrap();
    let events = || {
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(scored(65)).unwrap();
        tx.send(sched::Event::Text("A".into())).unwrap();
        tx.send(scored(66)).unwrap();
        tx.send(sched::Event::Done(done())).unwrap();
        rx
    };
    let entry = |id: u32| {
        let piece = char::from(id as u8).to_string();
        json!({
            "id": id, "token": piece, "bytes": [id], "logprob": -0.5,
            "top_logprobs": [
                {"id": id, "token": piece, "bytes": [id], "logprob": -0.5},
                // JSON has no infinity: an impossible token is reported as -9999.
                {"id": id + 1, "token": char::from(id as u8 + 1).to_string(), "bytes": [id + 1], "logprob": -9999.0},
            ],
        })
    };

    let sync = api::openai_chat::handle_sync(events(), "test", false, false, Some(&tok));
    assert_eq!(
        sync.pointer("/choices/0/logprobs"),
        Some(&json!({"content": [entry(65), entry(66)], "refusal": null}))
    );
    let off = api::openai_chat::handle_sync(events(), "test", false, false, None);
    assert_eq!(off.pointer("/choices/0/logprobs"), Some(&json!(null)));

    let stream = |rx: std::sync::mpsc::Receiver<sched::Event>| -> Vec<serde_json::Value> {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .unwrap();
        let (server, _) = listener.accept().unwrap();
        let t = std::thread::spawn(move || {
            let tok = tokenizer::Tokenizer::from_gguf(&fixture()).unwrap();
            api::openai_chat::handle_stream(server, rx, "test", false, false, false, Some(&tok))
                .unwrap()
        });
        let mut wire = String::new();
        client.read_to_string(&mut wire).unwrap();
        t.join().unwrap();
        wire.lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .filter_map(|c| c.pointer("/choices/0").cloned())
            .collect()
    };
    let delivered = |choices: &[serde_json::Value]| -> Vec<serde_json::Value> {
        choices
            .iter()
            .filter_map(|c| c.pointer("/logprobs/content")?.as_array().cloned())
            .flatten()
            .collect()
    };

    // Every chunk has the key; tokens ride the chunk that carries text, in order, once.
    let choices = stream(events());
    assert!(choices.iter().all(|c| c.get("logprobs").is_some()));
    assert_eq!(choices[0]["logprobs"], json!(null));
    assert_eq!(delivered(&choices), [entry(65), entry(66)]);

    // With no text chunk to ride on, the finishing chunk delivers them.
    let (tx, rx) = std::sync::mpsc::channel();
    tx.send(scored(65)).unwrap();
    tx.send(sched::Event::Done(done())).unwrap();
    drop(tx);
    let choices = stream(rx);
    assert_eq!(choices.len(), 2);
    assert_eq!(choices[1]["finish_reason"], json!("stop"));
    assert_eq!(choices[1]["logprobs"]["content"], json!([entry(65)]));
}

#[test]
fn completion_and_native_logprobs_serialize() {
    use serde_json::json;
    let tok = tokenizer::Tokenizer::from_gguf(&fixture()).unwrap();
    let events = || {
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(scored(65)).unwrap();
        tx.send(scored(66)).unwrap();
        tx.send(sched::Event::Text("AB".into())).unwrap();
        tx.send(sched::Event::Done(done())).unwrap();
        rx
    };
    let legacy = api::openai_completions::handle_sync(events(), "test", "é:", Some(&tok));
    assert_eq!(
        legacy.pointer("/choices/0/logprobs"),
        Some(&json!({
            "tokens": ["A", "B"],
            "token_logprobs": [-0.5, -0.5],
            "top_logprobs": [{"A": -0.5, "B": -9999.0}, {"B": -0.5, "C": -9999.0}],
            // characters, counted after the echoed two-character prompt
            "text_offset": [2, 3],
        }))
    );
    let off = api::openai_completions::handle_sync(events(), "test", "", None);
    assert_eq!(off.pointer("/choices/0/logprobs"), Some(&json!(null)));

    let native = api::llama_native::handle_completion_sync(events(), "test", false, true, &tok);
    let probs = native["completion_probabilities"].as_array().unwrap();
    assert_eq!(probs.len(), 2);
    assert_eq!(probs[1]["id"], json!(66));
    assert_eq!(probs[1]["top_logprobs"][0]["token"], json!("B"));
    let off = api::llama_native::handle_completion_sync(events(), "test", false, false, &tok);
    assert!(off.get("completion_probabilities").is_none());
}
