//! Convert Codex prompt input (instructions + ResponseItems) to Chat API messages.

use crate::error::ApiError;
use codex_protocol::models::ContentItem;
use codex_protocol::models::ResponseItem;
use serde_json::Value;

/// Build the `messages` array for a Chat Completions request from system
/// instructions and Codex input items.
///
/// Supports: Message (system/user/assistant), FunctionCall, FunctionCallOutput.
/// CustomToolCall/CustomToolCallOutput are mapped to function/tool. Other
/// item types (Reasoning, LocalShellCall, etc.) are skipped so chat-only
/// providers can still run.
pub fn response_items_to_chat_messages(
    instructions: &str,
    input: &[ResponseItem],
) -> Result<Vec<Value>, ApiError> {
    let mut messages: Vec<Value> = Vec::new();

    if !instructions.is_empty() {
        messages.push(serde_json::json!({
            "role": "system",
            "content": instructions,
        }));
    }

    let mut pending_assistant_content: Option<String> = None;
    let mut pending_tool_calls: Vec<Value> = Vec::new();

    let flush_assistant =
        |messages: &mut Vec<Value>, content: Option<String>, tool_calls: Vec<Value>| {
            if content.is_none() && tool_calls.is_empty() {
                return;
            }
            let content_val = content.and_then(|s| if s.is_empty() { None } else { Some(s) });
            let mut msg = serde_json::map::Map::new();
            msg.insert("role".into(), Value::String("assistant".into()));
            if let Some(c) = content_val {
                msg.insert("content".into(), Value::String(c));
            } else if tool_calls.is_empty() {
                return;
            } else {
                msg.insert("content".into(), Value::Null);
            }
            if !tool_calls.is_empty() {
                msg.insert("tool_calls".into(), Value::Array(tool_calls));
            }
            messages.push(Value::Object(msg));
        };

    for item in input {
        match item {
            ResponseItem::Message { role, content, .. } => {
                flush_assistant(
                    &mut messages,
                    pending_assistant_content.take(),
                    std::mem::take(&mut pending_tool_calls),
                );

                let role = role.to_lowercase();
                match role.as_str() {
                    "system" => {
                        let text = content_items_to_string(content);
                        if !text.is_empty() {
                            messages.push(serde_json::json!({ "role": "system", "content": text }));
                        }
                    }
                    "user" => {
                        let content_value = content_items_to_chat_content(content);
                        messages
                            .push(serde_json::json!({ "role": "user", "content": content_value }));
                    }
                    "assistant" => {
                        pending_assistant_content = Some(content_items_to_string(content));
                    }
                    "tool" => {
                        // Tool messages are not created from Message items; they come from FunctionCallOutput.
                        let text = content_items_to_string(content);
                        if !text.is_empty() {
                            messages.push(serde_json::json!({ "role": "tool", "content": text }));
                        }
                    }
                    _ => {
                        // Chat APIs only accept system, user, assistant, tool. Map others to system
                        // (e.g. "developer" is instruction-like and commonly used by Codex).
                        let text = content_items_to_string(content);
                        if !text.is_empty() {
                            messages.push(serde_json::json!({ "role": "system", "content": text }));
                        }
                    }
                }
            }
            ResponseItem::FunctionCall {
                name,
                arguments,
                call_id,
                ..
            } => {
                if pending_assistant_content.is_none() && pending_tool_calls.is_empty() {
                    pending_assistant_content = Some(String::new());
                }
                pending_tool_calls.push(serde_json::json!({
                    "id": call_id,
                    "type": "function",
                    "function": { "name": name, "arguments": arguments },
                }));
            }
            ResponseItem::FunctionCallOutput { call_id, output } => {
                flush_assistant(
                    &mut messages,
                    pending_assistant_content.take(),
                    std::mem::take(&mut pending_tool_calls),
                );
                let text = output.body.to_text().unwrap_or_else(|| String::new());
                messages.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": text,
                }));
            }
            ResponseItem::CustomToolCall {
                name,
                input: args,
                call_id,
                ..
            } => {
                if pending_assistant_content.is_none() && pending_tool_calls.is_empty() {
                    pending_assistant_content = Some(String::new());
                }
                pending_tool_calls.push(serde_json::json!({
                    "id": call_id,
                    "type": "function",
                    "function": { "name": name, "arguments": args },
                }));
            }
            ResponseItem::CustomToolCallOutput { call_id, output } => {
                flush_assistant(
                    &mut messages,
                    pending_assistant_content.take(),
                    std::mem::take(&mut pending_tool_calls),
                );
                messages.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": output,
                }));
            }
            _ => {}
        }
    }

    flush_assistant(
        &mut messages,
        pending_assistant_content.take(),
        std::mem::take(&mut pending_tool_calls),
    );

    Ok(messages)
}

fn content_items_to_string(content: &[ContentItem]) -> String {
    content
        .iter()
        .filter_map(|c| match c {
            ContentItem::InputText { text } | ContentItem::OutputText { text } => {
                Some(text.as_str())
            }
            ContentItem::InputImage { .. } => None,
        })
        .collect::<Vec<_>>()
        .join("")
}

fn content_items_to_chat_content(content: &[ContentItem]) -> Value {
    if content.is_empty() {
        return Value::String(String::new());
    }
    let has_image = content
        .iter()
        .any(|c| matches!(c, ContentItem::InputImage { .. }));
    if has_image {
        let parts: Vec<Value> = content
            .iter()
            .map(|c| match c {
                ContentItem::InputText { text } => {
                    serde_json::json!({ "type": "text", "text": text })
                }
                ContentItem::InputImage { image_url } => {
                    serde_json::json!({ "type": "image_url", "image_url": { "url": image_url } })
                }
                ContentItem::OutputText { text } => {
                    serde_json::json!({ "type": "text", "text": text })
                }
            })
            .collect();
        Value::Array(parts)
    } else {
        Value::String(content_items_to_string(content))
    }
}
