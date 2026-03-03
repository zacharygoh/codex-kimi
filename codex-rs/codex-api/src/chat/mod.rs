//! Chat Completions API (`/v1/chat/completions`) adapter.
//!
//! Converts from Codex's prompt format (instructions + `ResponseItem` input) to
//! OpenAI-style chat messages and streams, and maps streaming chunks back to
//! `ResponseEvent` so the rest of Codex can consume the stream unchanged.

mod messages;
mod stream;

pub use messages::response_items_to_chat_messages;

/// Chat APIs expect each tool as { "type": "function", "function": { "name", "description", "parameters" } }.
/// Codex sends flat or Responses-only shapes; normalize so every tool has that structure.
fn normalize_tools_for_chat(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .filter_map(|t| {
            let obj = t.as_object()?;
            let function = if let Some(f) = obj.get("function").and_then(Value::as_object) {
                f.clone()
            } else {
                let name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .or_else(|| obj.get("type").and_then(Value::as_str))
                    .unwrap_or("unknown")
                    .to_string();
                let description = obj
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let parameters = obj
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({ "type": "object", "properties": {} }));
                let mut m = serde_json::map::Map::new();
                m.insert("name".into(), Value::String(name));
                m.insert("description".into(), Value::String(description));
                m.insert("parameters".into(), parameters);
                m
            };
            let mut out = serde_json::map::Map::new();
            out.insert("type".into(), Value::String("function".into()));
            out.insert("function".into(), Value::Object(function));
            Some(Value::Object(out))
        })
        .collect()
}

/// Merge keys from `extra` into `target`. If both are objects, keys in `extra` are inserted/overwrite.
fn merge_json_into(target: &mut Value, extra: &Value) {
    let Some(target_obj) = target.as_object_mut() else {
        return;
    };
    let Some(extra_obj) = extra.as_object() else {
        return;
    };
    for (k, v) in extra_obj {
        target_obj.insert(k.clone(), v.clone());
    }
}

pub use stream::spawn_chat_response_stream;

use crate::auth::AuthProvider;
use crate::common::Prompt as ApiPrompt;
use crate::common::ResponseStream;
use crate::endpoint::session::EndpointSession;
use crate::error::ApiError;
use codex_client::HttpTransport;
use codex_client::RequestCompression;
use http::HeaderMap;
use http::HeaderValue;
use http::Method;
use serde_json::Value;
use std::sync::Arc;
use std::sync::OnceLock;

pub struct ChatClient<T: HttpTransport, A: AuthProvider> {
    session: EndpointSession<T, A>,
}

impl<T: HttpTransport, A: AuthProvider> ChatClient<T, A> {
    pub fn new(transport: T, provider: crate::provider::Provider, auth: A) -> Self {
        Self {
            session: EndpointSession::new(transport, provider, auth),
        }
    }

    /// Stream a turn using the Chat Completions API.
    ///
    /// Builds a `messages` array from `prompt.instructions` and `prompt.input`,
    /// POSTs to `/v1/chat/completions` with `stream: true`, and maps the SSE
    /// stream to `ResponseEvent`s so the core session sees the same event types
    /// as with the Responses API.
    pub async fn stream_prompt(
        &self,
        model: &str,
        prompt: &ApiPrompt,
        extra_headers: HeaderMap,
        turn_state: Option<Arc<OnceLock<String>>>,
        extra_body: Option<&Value>,
    ) -> Result<ResponseStream, ApiError> {
        let messages = response_items_to_chat_messages(&prompt.instructions, &prompt.input)?;
        let tools = normalize_tools_for_chat(&prompt.tools);
        let mut body = serde_json::json!({
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "stream": true,
        });
        if let Some(extra) = extra_body {
            merge_json_into(&mut body, extra);
        }

        let stream_response = self
            .session
            .stream_with(
                Method::POST,
                "chat/completions",
                extra_headers,
                Some(body),
                |req| {
                    req.headers.insert(
                        http::header::ACCEPT,
                        HeaderValue::from_static("text/event-stream"),
                    );
                    req.compression = RequestCompression::None;
                },
            )
            .await?;

        let idle_timeout = self.session.provider().stream_idle_timeout;
        Ok(spawn_chat_response_stream(
            stream_response,
            idle_timeout,
            turn_state,
        ))
    }
}
