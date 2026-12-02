// audio/transcription/network_provider.rs
//
// Transcription provider that sends audio to an OpenAI-compatible server on the
// user's own network (LiteLLM, vLLM, faster-whisper-server, OpenAI itself...)
// through `POST {endpoint}/audio/transcriptions`.

use super::provider::{TranscriptionError, TranscriptionProvider, TranscriptResult};
use async_trait::async_trait;
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION};
use serde::Deserialize;
use std::time::Duration;

const SAMPLE_RATE: u32 = 16_000;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);

/// Normalize a user-entered endpoint to the OpenAI-style base URL (ending in `/v1`
/// or whatever the server uses), stripping a trailing slash or a pasted full path.
pub fn normalize_base_url(endpoint: &str) -> String {
    let mut base = endpoint.trim().trim_end_matches('/').to_string();
    for suffix in [
        "/audio/transcriptions",
        "/chat/completions",
        "/models",
    ] {
        if let Some(stripped) = base.strip_suffix(suffix) {
            base = stripped.trim_end_matches('/').to_string();
        }
    }
    base
}

/// Clean an API key pasted by the user: surrounding whitespace, quotes and an
/// accidental `Bearer ` prefix are removed.
pub fn clean_api_key(key: &str) -> String {
    let trimmed = key.trim().trim_matches(|c| c == '"' || c == '\'').trim();
    let without_bearer = trimmed
        .strip_prefix("Bearer ")
        .or_else(|| trimmed.strip_prefix("bearer "))
        .unwrap_or(trimmed);
    without_bearer.trim().to_string()
}

fn auth_headers(api_key: Option<&str>) -> Result<HeaderMap, String> {
    let mut headers = HeaderMap::new();
    if let Some(key) = api_key.map(clean_api_key).filter(|k| !k.is_empty()) {
        let value = HeaderValue::from_str(&format!("Bearer {}", key))
            .map_err(|_| "API key contains characters that are not allowed in a header".to_string())?;
        headers.insert(AUTHORIZATION, value);
    }
    Ok(headers)
}

/// Encode 16 kHz mono f32 samples as a 16-bit PCM WAV file in memory.
pub fn encode_wav_pcm16(samples: &[f32]) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + samples.len() * 2);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        wav.extend_from_slice(&((clamped * i16::MAX as f32) as i16).to_le_bytes());
    }
    wav
}

/// Turn an HTTP error from the server into a short, user-friendly message.
fn describe_http_error(status: reqwest::StatusCode, body: &str) -> String {
    let detail: String = body.chars().take(300).collect();
    let hint = match status.as_u16() {
        401 => " (the API key was rejected - check that it was generated for this model/team)",
        403 => " (the key has no access to this model - ask the service admin or pick another model)",
        404 => " (endpoint or model not found - the endpoint should end with /v1)",
        _ => "",
    };
    format!("Server returned {}{}: {}", status.as_u16(), hint, detail)
}

fn describe_send_error(error: &reqwest::Error) -> String {
    let text = error.to_string();
    if error.is_timeout() {
        "The request timed out".to_string()
    } else if text.to_lowercase().contains("certificate") {
        format!(
            "TLS certificate could not be verified (install your organization's CA certificate in Windows): {}",
            text
        )
    } else {
        format!("Could not reach the server: {}", text)
    }
}

#[derive(Deserialize)]
struct ModelsResponse {
    data: Vec<ModelEntry>,
}

#[derive(Deserialize)]
struct ModelEntry {
    id: String,
}

/// List model ids from `GET {endpoint}/models` of an OpenAI-compatible server.
pub async fn list_openai_models(
    endpoint: &str,
    api_key: Option<&str>,
) -> Result<Vec<String>, String> {
    let base = normalize_base_url(endpoint);
    if !base.starts_with("http://") && !base.starts_with("https://") {
        return Err("Endpoint must start with http:// or https://".to_string());
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| format!("Failed to create HTTP client: {}", e))?;
    let response = client
        .get(format!("{}/models", base))
        .headers(auth_headers(api_key)?)
        .send()
        .await
        .map_err(|e| describe_send_error(&e))?;
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(describe_http_error(status, &body));
    }
    let parsed: ModelsResponse = serde_json::from_str(&body)
        .map_err(|_| "The server answered, but not with an OpenAI-style model list".to_string())?;
    let mut ids: Vec<String> = parsed.data.into_iter().map(|m| m.id).collect();
    ids.sort();
    ids.dedup();
    Ok(ids)
}

#[derive(Deserialize)]
struct TranscriptionResponse {
    text: String,
}

/// Transcribe a WAV buffer through `POST {endpoint}/audio/transcriptions`.
pub async fn transcribe_wav(
    endpoint: &str,
    api_key: Option<&str>,
    model: &str,
    wav: Vec<u8>,
    language: Option<&str>,
) -> Result<String, String> {
    let base = normalize_base_url(endpoint);
    let client = reqwest::Client::builder()
        .timeout(REQUEST_TIMEOUT)
        .build()
        .map_err(|e| format!("Failed to create HTTP client: {}", e))?;

    let file_part = reqwest::multipart::Part::bytes(wav)
        .file_name("audio.wav")
        .mime_str("audio/wav")
        .map_err(|e| e.to_string())?;
    let mut form = reqwest::multipart::Form::new()
        .part("file", file_part)
        .text("model", model.to_string())
        .text("response_format", "json");
    if let Some(lang) = language.filter(|l| !l.is_empty() && !l.starts_with("auto")) {
        form = form.text("language", lang.to_string());
    }

    let response = client
        .post(format!("{}/audio/transcriptions", base))
        .headers(auth_headers(api_key)?)
        .multipart(form)
        .send()
        .await
        .map_err(|e| describe_send_error(&e))?;
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(describe_http_error(status, &body));
    }
    let parsed: TranscriptionResponse = serde_json::from_str(&body)
        .map_err(|_| "The server answered, but not with a transcription".to_string())?;
    Ok(parsed.text)
}

/// Quick connection test: sends one second of silence.
pub async fn test_transcription(
    endpoint: &str,
    api_key: Option<&str>,
    model: &str,
) -> Result<(), String> {
    let wav = encode_wav_pcm16(&vec![0.0f32; SAMPLE_RATE as usize]);
    transcribe_wav(endpoint, api_key, model, wav, None).await.map(|_| ())
}

/// Transcription provider backed by an OpenAI-compatible `/audio/transcriptions` server.
pub struct NetworkWhisperProvider {
    endpoint: String,
    api_key: Option<String>,
    model: String,
}

impl NetworkWhisperProvider {
    pub fn new(endpoint: String, api_key: Option<String>, model: String) -> Self {
        Self { endpoint, api_key, model }
    }
}

#[async_trait]
impl TranscriptionProvider for NetworkWhisperProvider {
    async fn transcribe(
        &self,
        audio: Vec<f32>,
        language: Option<String>,
    ) -> std::result::Result<TranscriptResult, TranscriptionError> {
        let wav = encode_wav_pcm16(&audio);
        let text = transcribe_wav(
            &self.endpoint,
            self.api_key.as_deref(),
            &self.model,
            wav,
            language.as_deref(),
        )
        .await
        .map_err(TranscriptionError::EngineFailed)?;
        Ok(TranscriptResult {
            text: text.trim().to_string(),
            confidence: None,
            is_partial: false,
        })
    }

    async fn is_model_loaded(&self) -> bool {
        !self.endpoint.trim().is_empty() && !self.model.trim().is_empty()
    }

    async fn get_current_model(&self) -> Option<String> {
        Some(self.model.clone())
    }

    fn provider_name(&self) -> &'static str {
        "Network (OpenAI-compatible)"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn normalizes_endpoints() {
        assert_eq!(normalize_base_url(" https://h/v1/ "), "https://h/v1");
        assert_eq!(normalize_base_url("https://h/v1/chat/completions"), "https://h/v1");
        assert_eq!(normalize_base_url("https://h/v1/audio/transcriptions/"), "https://h/v1");
        assert_eq!(normalize_base_url("https://h/v1/models"), "https://h/v1");
    }

    #[test]
    fn cleans_api_keys() {
        assert_eq!(clean_api_key("  sk-abc \n"), "sk-abc");
        assert_eq!(clean_api_key("\"sk-abc\""), "sk-abc");
        assert_eq!(clean_api_key("Bearer sk-abc"), "sk-abc");
    }

    #[test]
    fn wav_header_is_valid() {
        let wav = encode_wav_pcm16(&[0.0, 1.0, -1.0, 2.0]);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + 8);
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 36 + 8);
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 16_000);
        assert_eq!(i16::from_le_bytes(wav[46..48].try_into().unwrap()), i16::MAX);
        assert_eq!(i16::from_le_bytes(wav[48..50].try_into().unwrap()), -i16::MAX);
        // out-of-range input is clamped
        assert_eq!(i16::from_le_bytes(wav[50..52].try_into().unwrap()), i16::MAX);
    }

    /// Minimal fake OpenAI/LiteLLM server: records each raw request and answers by path.
    async fn spawn_fake_server(requests: Arc<Mutex<Vec<String>>>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let requests = requests.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 8192];
                    // read until headers complete and the body (Content-Length) is in
                    loop {
                        let n = socket.read(&mut chunk).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        let text = String::from_utf8_lossy(&buf).to_string();
                        if let Some(idx) = text.find("\r\n\r\n") {
                            let lower = text[..idx].to_lowercase();
                            let len = lower
                                .lines()
                                .find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap_or(0)))
                                .unwrap_or(0);
                            if buf.len() >= idx + 4 + len {
                                break;
                            }
                        }
                    }
                    let text = String::from_utf8_lossy(&buf).to_string();
                    requests.lock().unwrap().push(text.clone());
                    let authorized = text.contains("authorization: Bearer sk-good")
                        || text.contains("Authorization: Bearer sk-good");
                    let (status, body) = if !authorized {
                        ("401 Unauthorized", r#"{"error":{"message":"bad key"}}"#.to_string())
                    } else if text.starts_with("GET /v1/models") {
                        ("200 OK", r#"{"data":[{"id":"whisper-large-v3-turbo"},{"id":"Qwen/Qwen3.6-27B-FP8"}]}"#.to_string())
                    } else if text.starts_with("POST /v1/audio/transcriptions") {
                        if text.contains("forbidden-model") {
                            ("403 Forbidden", r#"{"error":{"message":"team_model_access_denied"}}"#.to_string())
                        } else {
                            ("200 OK", r#"{"text":" שלום עולם "}"#.to_string())
                        }
                    } else {
                        ("404 Not Found", "{}".to_string())
                    };
                    let response = format!(
                        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        status,
                        body.len(),
                        body
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        format!("http://{}/v1", addr)
    }

    #[tokio::test]
    async fn lists_models_from_server() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let base = spawn_fake_server(requests.clone()).await;
        // pasted-with-extras key and a pasted full path both work
        let models = list_openai_models(&format!("{}/chat/completions", base), Some(" Bearer sk-good "))
            .await
            .unwrap();
        assert_eq!(models, vec!["Qwen/Qwen3.6-27B-FP8", "whisper-large-v3-turbo"]);
    }

    #[tokio::test]
    async fn bad_key_gives_friendly_error() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let base = spawn_fake_server(requests).await;
        let err = list_openai_models(&base, Some("80a8xxxx")).await.unwrap_err();
        assert!(err.contains("401"), "{}", err);
    }

    #[tokio::test]
    async fn provider_transcribes_and_sends_expected_form() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let base = spawn_fake_server(requests.clone()).await;
        let provider = NetworkWhisperProvider::new(
            base,
            Some("sk-good".to_string()),
            "whisper-large-v3-turbo".to_string(),
        );
        assert!(provider.is_model_loaded().await);
        let result = provider
            .transcribe(vec![0.1; 16_000], Some("he".to_string()))
            .await
            .unwrap();
        assert_eq!(result.text, "שלום עולם");
        let req = requests.lock().unwrap().last().unwrap().clone();
        assert!(req.starts_with("POST /v1/audio/transcriptions"));
        assert!(req.contains("name=\"model\""));
        assert!(req.contains("whisper-large-v3-turbo"));
        assert!(req.contains("name=\"language\""));
        assert!(req.contains("RIFF"));
    }

    #[tokio::test]
    async fn auto_language_is_not_sent_and_403_is_explained() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let base = spawn_fake_server(requests.clone()).await;
        let ok = NetworkWhisperProvider::new(base.clone(), Some("sk-good".into()), "whisper".into());
        ok.transcribe(vec![0.0; 1600], Some("auto".into())).await.unwrap();
        assert!(!requests.lock().unwrap().last().unwrap().contains("name=\"language\""));

        let err = test_transcription(&base, Some("sk-good"), "forbidden-model").await.unwrap_err();
        assert!(err.contains("403") && err.contains("no access"), "{}", err);
    }
}
