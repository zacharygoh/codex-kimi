//! Parse Chat Completions SSE stream and emit ResponseEvents.

use crate::common::ResponseEvent;
use crate::common::ResponseStream;
use crate::error::ApiError;
use codex_client::ByteStream;
use codex_client::StreamResponse;
use codex_protocol::models::ContentItem;
use codex_protocol::models::ResponseItem;
use codex_protocol::protocol::TokenUsage;
use eventsource_stream::Eventsource;
use futures::StreamExt;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Debug, Deserialize)]
struct ChatChunkChoice {
    delta: ChatChunkDelta,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ChatChunkDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    role: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ChatStreamToolCall>>,
}

#[derive(Debug, Default, Deserialize)]
struct ChatStreamToolCall {
    #[serde(default)]
    index: Option<usize>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    r#type: Option<String>,
    #[serde(default)]
    function: Option<ChatStreamToolCallFunction>,
}

#[derive(Debug, Default, Deserialize)]
struct ChatStreamToolCallFunction {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatStreamEvent {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    choices: Vec<ChatChunkChoice>,
    #[serde(default)]
    usage: Option<ChatUsage>,
}

#[derive(Debug, Deserialize)]
struct ChatUsage {
    prompt_tokens: Option<i64>,
    completion_tokens: Option<i64>,
    total_tokens: Option<i64>,
}

pub fn spawn_chat_response_stream(
    stream_response: StreamResponse,
    idle_timeout: Duration,
    turn_state: Option<Arc<OnceLock<String>>>,
) -> ResponseStream {
    let (tx_event, rx_event) = mpsc::channel::<Result<ResponseEvent, ApiError>>(1600);

    tokio::spawn(async move {
        process_chat_sse(
            stream_response.bytes,
            stream_response.headers,
            tx_event,
            idle_timeout,
            turn_state,
        )
        .await;
    });

    ResponseStream { rx_event }
}

async fn process_chat_sse(
    stream: ByteStream,
    headers: http::HeaderMap,
    tx_event: mpsc::Sender<Result<ResponseEvent, ApiError>>,
    idle_timeout: Duration,
    turn_state: Option<Arc<OnceLock<String>>>,
) {
    use tokio::time::Instant;
    use tokio::time::timeout;

    if let Some(ts) = turn_state.as_ref() {
        if let Some(val) = headers
            .get("x-codex-turn-state")
            .and_then(|v| v.to_str().ok())
        {
            let _ = ts.set(val.to_string());
        }
    }

    let mut stream = stream.eventsource();
    let mut content_acc = String::new();
    #[derive(Default)]
    struct ToolCallAcc {
        id: String,
        name: String,
        arguments: String,
    }
    let mut tool_calls_acc: HashMap<usize, ToolCallAcc> = HashMap::new();
    let mut assistant_item_added = false;
    let mut response_id = String::new();

    loop {
        let _start = Instant::now();
        let response = timeout(idle_timeout, stream.next()).await;
        let response = match response {
            Ok(Some(Ok(sse))) => sse,
            Ok(Some(Err(e))) => {
                let _ = tx_event.send(Err(ApiError::Stream(e.to_string()))).await;
                return;
            }
            Ok(None) => {
                let _ = tx_event
                    .send(Err(ApiError::Stream(
                        "stream closed before completion".into(),
                    )))
                    .await;
                return;
            }
            Err(_) => {
                let _ = tx_event
                    .send(Err(ApiError::Stream("idle timeout waiting for SSE".into())))
                    .await;
                return;
            }
        };

        if !response.data.starts_with('{') {
            continue;
        }
        let event: ChatStreamEvent = match serde_json::from_str(&response.data) {
            Ok(e) => e,
            Err(_) => continue,
        };

        if let Some(usage) = &event.usage {
            if response_id.is_empty() {
                response_id = "chat-".to_string();
            }
            let _ = tx_event
                .send(Ok(ResponseEvent::Completed {
                    response_id: response_id.clone(),
                    token_usage: Some(TokenUsage {
                        input_tokens: usage.prompt_tokens.unwrap_or(0),
                        cached_input_tokens: 0,
                        output_tokens: usage.completion_tokens.unwrap_or(0),
                        reasoning_output_tokens: 0,
                        total_tokens: usage.total_tokens.unwrap_or(0),
                    }),
                }))
                .await;
            return;
        }

        let Some(choice) = event.choices.into_iter().next() else {
            continue;
        };

        if let Some(id) = event.id {
            response_id = id;
        }

        let delta = choice.delta;

        if let Some(content) = delta.content {
            if !content.is_empty() {
                if !assistant_item_added {
                    assistant_item_added = true;
                    let _ = tx_event
                        .send(Ok(ResponseEvent::OutputItemAdded(ResponseItem::Message {
                            id: None,
                            role: "assistant".to_string(),
                            content: vec![],
                            end_turn: None,
                            phase: None,
                        })))
                        .await;
                }
                content_acc.push_str(&content);
                if tx_event
                    .send(Ok(ResponseEvent::OutputTextDelta(content)))
                    .await
                    .is_err()
                {
                    return;
                }
            }
        }

        if let Some(tc_list) = delta.tool_calls {
            for tc in tc_list {
                let index = tc.index.unwrap_or(0);
                let entry = tool_calls_acc.entry(index).or_default();
                if let Some(id) = tc.id {
                    entry.id = id;
                }
                if let Some(ref f) = tc.function {
                    if let Some(n) = f.name.clone() {
                        entry.name = n;
                    }
                    if let Some(ref a) = f.arguments {
                        entry.arguments.push_str(a);
                    }
                }
            }
        }

        if let Some(reason) = choice.finish_reason {
            if reason == "tool_calls" || reason == "stop" {
                if !assistant_item_added && !content_acc.is_empty() {
                    let _ = tx_event
                        .send(Ok(ResponseEvent::OutputItemAdded(ResponseItem::Message {
                            id: None,
                            role: "assistant".to_string(),
                            content: vec![],
                            end_turn: None,
                            phase: None,
                        })))
                        .await;
                }

                let mut indices: Vec<_> = tool_calls_acc.keys().copied().collect();
                indices.sort_unstable();
                for idx in indices {
                    if let Some(acc) = tool_calls_acc.remove(&idx) {
                        if tx_event
                            .send(Ok(ResponseEvent::OutputItemDone(
                                ResponseItem::FunctionCall {
                                    id: None,
                                    name: acc.name,
                                    arguments: acc.arguments,
                                    call_id: acc.id,
                                },
                            )))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                }

                if !content_acc.is_empty() {
                    let text = std::mem::take(&mut content_acc);
                    if tx_event
                        .send(Ok(ResponseEvent::OutputItemDone(ResponseItem::Message {
                            id: None,
                            role: "assistant".to_string(),
                            content: vec![ContentItem::OutputText { text: text.clone() }],
                            end_turn: None,
                            phase: None,
                        })))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }

                if response_id.is_empty() {
                    response_id = "chat-".to_string();
                }
                let _ = tx_event
                    .send(Ok(ResponseEvent::Completed {
                        response_id: response_id.clone(),
                        token_usage: None,
                    }))
                    .await;
                return;
            }
        }
    }
}
