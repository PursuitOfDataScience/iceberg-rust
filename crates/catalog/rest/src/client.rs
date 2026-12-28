// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

// Changed for the R package icebergr, from apache/iceberg-rust at 8fde49e2 (2026-12-24).
// The history of the branch icebergr-0.4 says what was changed, and why:
// https://github.com/PursuitOfDataScience/iceberg-rust

use std::collections::HashMap;
use std::error::Error as StdError;
use std::fmt::{Debug, Formatter};
use std::time::{Duration, SystemTime};

use chrono::{DateTime, Utc};
use http::StatusCode;
use iceberg::{Error, ErrorKind, Result};
use reqwest::header::{HeaderMap, RETRY_AFTER};
use reqwest::{Client, IntoUrl, Method, RequestBuilder};
use serde::de::DeserializeOwned;

use crate::auth::AuthSession;
use crate::properties::RestCatalogProperties;
use crate::request::HttpRequest;
use crate::response::HttpResponse;

/// The longest wait that a server can ask for. A request that has to wait longer fails.
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);

/// How long to wait before a request is repeated, or `None` if `outcome` stands.
///
/// These are the rules of Java's client, but for `500`, which seldom passes. A request that
/// is `safe` changes nothing, and is repeated after any failure that may pass. Any other is
/// repeated only after `429`, with which a server says that it did not act on it: after the
/// rest, nobody knows.
fn wait_before_retry(safe: bool, outcome: &Result<HttpResponse>, retries: u32) -> Option<Duration> {
    let may_pass = match outcome {
        Ok(response) => match response.status() {
            StatusCode::TOO_MANY_REQUESTS => true,
            StatusCode::REQUEST_TIMEOUT
            | StatusCode::BAD_GATEWAY
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::GATEWAY_TIMEOUT => safe,
            _ => false,
        },
        // A connection that broke, and not one that could not be made.
        Err(err) => {
            safe && err
                .source()
                .and_then(|source| source.downcast_ref::<reqwest::Error>())
                .is_some_and(|e| {
                    !(e.is_builder() || e.is_connect() || e.is_redirect() || e.is_timeout())
                })
        }
    };
    if !may_pass {
        return None;
    }
    let asked = outcome.as_ref().ok().and_then(retry_after);
    if let Some(asked) = asked.filter(|asked| !asked.is_zero()) {
        return (asked <= MAX_RETRY_AFTER).then_some(asked);
    }
    let wait = Duration::from_secs(1) * 2u32.saturating_pow(retries.min(6));
    // Clients that were turned away together do not come back together.
    let clock = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
    let jitter = clock.map_or(0, |now| now.subsec_micros() % 100);
    Some(wait + wait * jitter / 1000)
}

/// The wait that a `Retry-After` header asks for, in seconds or until a date.
fn retry_after(response: &HttpResponse) -> Option<Duration> {
    let value = response.headers().get(RETRY_AFTER)?.to_str().ok()?.trim();
    match value.parse::<u64>() {
        Ok(seconds) => Some(Duration::from_secs(seconds)),
        Err(_) => {
            let date = DateTime::parse_from_rfc2822(value).ok()?;
            Some(
                (date.with_timezone(&Utc) - Utc::now())
                    .to_std()
                    .unwrap_or_default(),
            )
        }
    }
}

/// The catalog's HTTP client, handed to an [`AuthManager`] so its own
/// requests share the catalog's connection pool and configuration.
///
/// [`AuthManager`]: crate::auth::AuthManager
#[derive(Clone)]
pub struct HttpClient {
    client: Client,

    /// Extra headers to be added to each request.
    extra_headers: HeaderMap,
    /// Whether to disable header redaction in error logs (defaults to false for security).
    disable_header_redaction: bool,
    /// Whether sessions sign requests.
    signs_requests: bool,
    /// How often a request is repeated while the server is busy.
    max_retries: u32,
}

impl Debug for HttpClient {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        // The inner client is omitted: an injected one may carry secrets in
        // its default headers.
        f.debug_struct("HttpClient")
            .field(
                // `header.*` values may hold secrets (e.g. `authorization`).
                "extra_headers",
                &format_headers_redacted(&self.extra_headers, self.disable_header_redaction),
            )
            .finish_non_exhaustive()
    }
}

impl HttpClient {
    /// Sends an unauthenticated form-encoded POST and returns the response,
    /// which is what an [`AuthManager`] needs to exchange a credential for a
    /// token.
    ///
    /// Only `headers` are sent: neither the catalog's extra headers nor
    /// any session's authentication is applied, so a token request carries
    /// exactly the credentials its caller puts into `headers` or `form`.
    ///
    /// [`AuthManager`]: crate::auth::AuthManager
    pub async fn post_form(
        &self,
        url: &str,
        headers: &HeaderMap,
        form: &HashMap<&str, &str>,
    ) -> Result<HttpResponse> {
        let mut request = HttpRequest::build(
            self.client
                .request(Method::POST, url)
                .headers(headers.clone())
                .form(form),
        )?;
        // `headers` may carry a `content-type: application/json` that `form`
        // leaves in place.
        request.headers_mut().insert(
            reqwest::header::CONTENT_TYPE,
            reqwest::header::HeaderValue::from_static("application/x-www-form-urlencoded"),
        );
        // A token that nobody gets to see changes nothing.
        self.send(request, None, true).await
    }

    /// Sends `request`, and again while the server is busy (see
    /// [`REST_CATALOG_PROP_MAX_RETRIES`](crate::REST_CATALOG_PROP_MAX_RETRIES)). `safe`
    /// says that it changes nothing.
    async fn send(
        &self,
        mut request: HttpRequest,
        auth_session: Option<&dyn AuthSession>,
        safe: bool,
    ) -> Result<HttpResponse> {
        let mut retries = 0;
        loop {
            // Kept as it was: each attempt is authenticated anew, because a signature is
            // for one moment and a token may end while waiting.
            let again = request.try_clone();
            if let Some(auth_session) = auth_session {
                // Configured headers are set in `request()`, before authentication.
                auth_session.authenticate(&mut request).await?;
                if !self.signs_requests {
                    request.headers_mut().extend(self.extra_headers.clone());
                }
            }
            accept_gzip(request.headers_mut());
            let outcome = match self.client.execute(request.into_inner()).await {
                Ok(response) => HttpResponse::read(response).await,
                Err(err) => Err(err.into()),
            };
            match (again, wait_before_retry(safe, &outcome, retries)) {
                (Some(again), Some(wait)) if retries < self.max_retries => {
                    tokio::time::sleep(wait).await;
                    request = again;
                    retries += 1;
                }
                _ => return outcome,
            }
        }
    }

    /// Creates an HTTP client with typed catalog settings.
    pub(crate) fn new(client: Client, cfg: &RestCatalogProperties) -> Self {
        HttpClient {
            client,
            extra_headers: cfg.extra_headers().clone(),
            disable_header_redaction: cfg.disable_header_redaction(),
            signs_requests: false,
            max_retries: cfg.max_retries(),
        }
    }

    /// Sets whether sessions sign requests.
    pub(crate) fn with_signed_requests(mut self, signs_requests: bool) -> Self {
        self.signs_requests = signs_requests;
        self
    }

    /// Applies resolved catalog settings to the shared HTTP transport.
    pub(crate) fn update_with(self, cfg: &RestCatalogProperties) -> Self {
        HttpClient {
            client: self.client,
            extra_headers: cfg.extra_headers().clone(),
            disable_header_redaction: cfg.disable_header_redaction(),
            signs_requests: self.signs_requests,
            max_retries: cfg.max_retries(),
        }
    }

    /// Testing only: the bearer token `session` would attach.
    ///
    /// Authenticates a throwaway request (never sent) and reads the header
    /// back, so it works for any [`AuthSession`].
    #[cfg(test)]
    pub(crate) async fn token(&self, auth_session: &dyn AuthSession) -> Option<String> {
        let mut request = HttpRequest::build(
            self.client
                .request(Method::GET, "http://localhost/token-probe"),
        )
        .ok()?;
        auth_session.authenticate(&mut request).await.ok()?;
        let request = request.into_inner();
        request
            .headers()
            .get(reqwest::header::AUTHORIZATION)?
            .to_str()
            .ok()?
            .strip_prefix("Bearer ")
            .map(str::to_string)
    }

    #[inline]
    pub(crate) fn request<U: IntoUrl>(&self, method: Method, url: U) -> RequestBuilder {
        self.client
            .request(method, url)
            .headers(self.extra_headers.clone())
    }

    /// Sends `request` to the Iceberg REST catalog, authenticated by this
    /// client's session.
    pub(crate) async fn query_catalog(
        &self,
        auth_session: &dyn AuthSession,
        request: HttpRequest,
    ) -> Result<HttpResponse> {
        let safe = [Method::GET, Method::HEAD].contains(request.method());
        self.send(request, Some(auth_session), safe).await
    }

    /// Returns whether header redaction is disabled for this client.
    pub(crate) fn disable_header_redaction(&self) -> bool {
        self.disable_header_redaction
    }
}

/// Asks for a gzip-compressed response unless the caller already chose an encoding.
fn accept_gzip(headers: &mut HeaderMap) {
    headers
        .entry(reqwest::header::ACCEPT_ENCODING)
        .or_insert(reqwest::header::HeaderValue::from_static("gzip"));
}

/// Deserializes a catalog response into the given [`DeserializeOwned`] type.
///
/// Returns an error if unable to parse the response bytes.
pub(crate) fn deserialize_catalog_response<R: DeserializeOwned>(
    response: HttpResponse,
) -> Result<R> {
    serde_json::from_slice::<R>(response.body()).map_err(response_parse_error)
}

/// Returns the error for a successful response whose body failed to parse.
///
/// The body is left out of the error because it may carry credentials, such
/// as the storage credentials a `loadTable` response vends or the token a
/// token endpoint issues, and redacting them by key name can't be made
/// complete.
pub(crate) fn response_parse_error(source: serde_json::Error) -> Error {
    Error::new(
        ErrorKind::Unexpected,
        "Failed to parse response from rest catalog server; the body is omitted because it may contain credentials",
    )
    .with_source(source)
}

/// Returns true if the header may carry a secret (matched by substring, so
/// e.g. `x-client-secret` is covered along with `authorization`).
fn is_sensitive_header(name: &str) -> bool {
    let name_lower = name.to_lowercase();
    [
        "auth",
        "token",
        "secret",
        "key",
        "password",
        "cookie",
        "credential",
    ]
    .iter()
    .any(|pattern| name_lower.contains(pattern))
}

/// Redacts sensitive headers and returns a debug-formatted string.
///
/// If `disable_redaction` is true, returns all headers without redaction.
/// Otherwise, replaces sensitive header values with `[REDACTED]`.
pub(crate) fn format_headers_redacted(headers: &HeaderMap, disable_redaction: bool) -> String {
    if disable_redaction {
        // Return all headers as-is without redaction
        let all: HashMap<&str, &str> = headers
            .iter()
            .filter_map(|(name, value)| value.to_str().ok().map(|v| (name.as_str(), v)))
            .collect();
        return format!("{all:?}");
    }

    // Redact sensitive headers by replacing their values with "[REDACTED]"
    let redacted: HashMap<&str, &str> = headers
        .iter()
        .filter_map(|(name, value)| {
            if is_sensitive_header(name.as_str()) {
                Some((name.as_str(), "[REDACTED]"))
            } else {
                value.to_str().ok().map(|v| (name.as_str(), v))
            }
        })
        .collect();
    format!("{redacted:?}")
}

/// Deserializes a unexpected catalog response into an error.
pub(crate) fn deserialize_unexpected_catalog_error(
    response: HttpResponse,
    disable_header_redaction: bool,
) -> Error {
    let err = Error::new(
        ErrorKind::Unexpected,
        "Received response with unexpected status code",
    )
    .with_context("status", response.status().to_string())
    .with_context(
        "headers",
        format_headers_redacted(response.headers(), disable_header_redaction),
    );

    let bytes = response.body();
    if bytes.is_empty() {
        return err;
    }
    err.with_context("json", String::from_utf8_lossy(bytes))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;
    use crate::REST_CATALOG_PROP_MAX_RETRIES;
    use crate::catalog::RestCatalogTestFixture;

    #[tokio::test]
    async fn test_a_truncated_body_error_names_the_url() {
        // `bytes()` builds its error without a URL, so `read` attaches the one
        // the response came from; otherwise a failure can't be attributed to a
        // catalog. Needs a raw socket: the body has to be cut short.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = std::io::Read::read(&mut stream, &mut buf);
            // Promise more than is sent, then hang up.
            let _ = std::io::Write::write_all(
                &mut stream,
                b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nshort",
            );
        });

        let url = format!("http://{addr}/token");
        let err = RestCatalogTestFixture::builder()
            .uri(url.clone())
            .build()
            .http_client()
            .unwrap()
            .post_form(&url, &HeaderMap::new(), &HashMap::new())
            .await
            .unwrap_err();

        assert!(format!("{err:?}").contains(&url), "{err:?}");
    }

    /// A server that gives `answers` in turn, one per connection, and counts them. An
    /// empty answer closes the connection.
    async fn server_with(answers: Vec<String>) -> (String, Arc<AtomicUsize>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let count = Arc::new(AtomicUsize::new(0));
        let asked = Arc::clone(&count);
        tokio::spawn(async move {
            for answer in answers {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf).await;
                asked.fetch_add(1, Ordering::SeqCst);
                let _ = stream.write_all(answer.as_bytes()).await;
                let _ = stream.shutdown().await;
            }
        });
        (url, count)
    }

    fn answer(status: &str, headers: &str) -> String {
        format!("HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: 0\r\n{headers}\r\n")
    }

    /// Sends one request and returns its outcome, how often it was sent and how long it
    /// waited. The clock is paused, so no test waits.
    async fn ask(
        method: Method,
        max_retries: Option<&str>,
        answers: Vec<String>,
    ) -> (Result<HttpResponse>, usize, Duration) {
        let (url, count) = server_with(answers).await;
        let props = max_retries.map(|n| (REST_CATALOG_PROP_MAX_RETRIES.to_string(), n.to_string()));
        let client = RestCatalogTestFixture::builder()
            .uri(url.clone())
            .props(props.into_iter().collect())
            .build()
            .http_client()
            .unwrap();
        let start = tokio::time::Instant::now();
        let request = HttpRequest::build(client.request(method, &url)).unwrap();
        let outcome = client.query_catalog(&NoSession, request).await;
        (outcome, count.load(Ordering::SeqCst), start.elapsed())
    }

    #[derive(Debug)]
    struct NoSession;

    #[async_trait::async_trait]
    impl AuthSession for NoSession {
        async fn authenticate(&self, _request: &mut HttpRequest) -> Result<()> {
            Ok(())
        }
    }

    #[tokio::test(start_paused = true)]
    async fn test_a_request_that_changes_nothing_is_repeated_while_the_server_is_busy() {
        for status in [408, 429, 502, 503, 504] {
            let busy = answer(&format!("{status} Busy"), "");
            let answers = vec![busy.clone(), busy, answer("200 OK", "")];
            let (outcome, sent, waited) = ask(Method::GET, None, answers).await;
            assert_eq!(outcome.unwrap().status(), 200, "{status}");
            assert_eq!(sent, 3, "{status}");
            // One second and then two, and up to a tenth more.
            assert!(waited >= Duration::from_secs(3), "{status}: {waited:?}");
            assert!(waited < Duration::from_millis(3400), "{status}: {waited:?}");
        }
        // The connection breaks before there is an answer.
        let answers = vec![String::new(), answer("200 OK", "")];
        let (outcome, sent, _) = ask(Method::HEAD, None, answers).await;
        assert_eq!((outcome.unwrap().status().as_u16(), sent), (200, 2));
    }

    #[tokio::test(start_paused = true)]
    async fn test_a_request_is_repeated_a_limited_number_of_times() {
        for (max_retries, sent) in [(None, 6), (Some("2"), 3), (Some("0"), 1)] {
            let answers = vec![answer("503 Busy", ""); 10];
            let (outcome, count, _) = ask(Method::GET, max_retries, answers).await;
            assert_eq!(outcome.unwrap().status(), 503);
            assert_eq!(count, sent, "{max_retries:?}");
        }
        for status in [
            "400 Bad Request",
            "401 Unauthorized",
            "404 Not Found",
            "500 Internal Server Error",
        ] {
            let answers = vec![answer(status, ""), answer("200 OK", "")];
            let (outcome, count, _) = ask(Method::GET, None, answers).await;
            assert_ne!(outcome.unwrap().status(), 200, "{status}");
            assert_eq!(count, 1, "{status}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn test_a_change_is_repeated_only_if_the_server_did_not_act_on_it() {
        let ok = answer("200 OK", "");
        let answers = vec![answer("429 Too Many Requests", ""), ok.clone()];
        let (outcome, sent, _) = ask(Method::POST, None, answers).await;
        assert_eq!((outcome.unwrap().status().as_u16(), sent), (200, 2));
        for status in ["500 Error", "502 Bad Gateway", "503 Busy", "504 Timeout"] {
            for method in [Method::POST, Method::DELETE] {
                let answers = vec![answer(status, "Retry-After: 1\r\n"), ok.clone()];
                let (outcome, sent, _) = ask(method, None, answers).await;
                assert_ne!(outcome.unwrap().status(), 200, "{status}");
                assert_eq!(sent, 1, "{status}");
            }
        }
        let (outcome, sent, _) = ask(Method::POST, None, vec![String::new(), ok]).await;
        assert!(outcome.is_err());
        assert_eq!(sent, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn test_a_server_says_when_to_ask_again() {
        let busy = |wait: &str| answer("503 Busy", &format!("Retry-After: {wait}\r\n"));
        let ok = answer("200 OK", "");
        let (outcome, sent, waited) = ask(Method::GET, None, vec![busy("7"), ok.clone()]).await;
        assert_eq!((outcome.unwrap().status().as_u16(), sent), (200, 2));
        assert!(
            waited >= Duration::from_secs(7) && waited < Duration::from_secs(8),
            "{waited:?}"
        );
        // Until a date.
        let date = (Utc::now() + Duration::from_secs(30)).to_rfc2822();
        let (outcome, sent, waited) = ask(Method::GET, None, vec![busy(&date), ok.clone()]).await;
        assert_eq!((outcome.unwrap().status().as_u16(), sent), (200, 2));
        assert!(waited > Duration::from_secs(20), "{waited:?}");
        assert!(waited <= Duration::from_secs(30), "{waited:?}");
        // At once, which would be the end of all repeats in no time.
        for now in ["0", "Wed, 21 Oct 2015 07:28:00 GMT"] {
            let (outcome, sent, waited) = ask(Method::GET, None, vec![busy(now), ok.clone()]).await;
            assert_eq!((outcome.unwrap().status().as_u16(), sent), (200, 2));
            assert!(waited >= Duration::from_secs(1), "{now}: {waited:?}");
        }
        // Nobody waits for an hour.
        let (outcome, sent, _) = ask(Method::GET, None, vec![busy("3600"), ok]).await;
        assert_eq!((outcome.unwrap().status().as_u16(), sent), (503, 1));
    }

    #[tokio::test]
    async fn test_reading_a_response_keeps_status_headers_and_body() {
        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("POST", "/token")
            .with_status(418)
            .with_header("x-request-id", "abc123")
            .with_body("brewing")
            .create_async()
            .await;

        let response = RestCatalogTestFixture::builder()
            .uri(server.url())
            .build()
            .http_client()
            .unwrap()
            .post_form(
                &format!("{}/token", server.url()),
                &HeaderMap::new(),
                &HashMap::new(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), 418);
        assert_eq!(response.headers().get("x-request-id").unwrap(), "abc123");
        assert_eq!(response.body(), b"brewing");
        mock.assert_async().await;
    }

    #[test]
    fn test_unexpected_error_carries_status_headers_and_body() {
        // Everything a user needs to diagnose an unexpected status, with the
        // sensitive headers held back.
        let mut headers = HeaderMap::new();
        headers.insert("authorization", "Bearer leaked".parse().unwrap());
        headers.insert("x-request-id", "abc123".parse().unwrap());
        let response = HttpResponse::new(
            StatusCode::IM_A_TEAPOT,
            headers,
            br#"{"error": "nope"}"#.to_vec(),
        );

        let err = format!(
            "{:?}",
            deserialize_unexpected_catalog_error(response, false)
        );

        assert!(err.contains("418"), "{err}");
        assert!(err.contains("x-request-id"), "{err}");
        assert!(err.contains("abc123"), "{err}");
        assert!(err.contains("nope"), "{err}");
        assert!(!err.contains("leaked"), "{err}");
    }

    #[tokio::test]
    async fn test_post_form_is_never_authenticated() {
        // A token request carries no authentication, not even a
        // user-configured `header.authorization` meant for the catalog.
        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("POST", "/token")
            .match_header("authorization", mockito::Matcher::Missing)
            .with_status(200)
            .create_async()
            .await;

        RestCatalogTestFixture::builder()
            .uri(server.url())
            .props(HashMap::from([(
                "header.authorization".to_string(),
                "Basic xyz".to_string(),
            )]))
            .build()
            .http_client()
            .unwrap()
            .post_form(
                &format!("{}/token", server.url()),
                &HeaderMap::new(),
                &HashMap::new(),
            )
            .await
            .unwrap();

        mock.assert_async().await;
    }

    #[test]
    fn test_format_headers_redacted_empty() {
        let headers = HeaderMap::new();
        let result = format_headers_redacted(&headers, false);
        assert_eq!(result, "{}");
    }

    #[test]
    fn test_format_headers_redacted_non_sensitive() {
        let mut headers = HeaderMap::new();
        headers.insert("content-type", "application/json".parse().unwrap());
        headers.insert("x-request-id", "abc123".parse().unwrap());

        let result = format_headers_redacted(&headers, false);

        assert!(result.contains("content-type"));
        assert!(result.contains("application/json"));
        assert!(result.contains("x-request-id"));
        assert!(result.contains("abc123"));
    }

    #[tokio::test]
    async fn test_http_client_debug_redacts_headers() {
        let config = RestCatalogTestFixture::builder()
            .uri("http://localhost".to_string())
            .props(HashMap::from([
                ("header.authorization".to_string(), "Basic xyz".to_string()),
                (
                    "header.x-client-secret".to_string(),
                    "shh-secret".to_string(),
                ),
                (
                    "header.x-client-credential".to_string(),
                    "cred-value".to_string(),
                ),
            ]))
            .build();
        let client = config.http_client().unwrap();

        let out = format!("{client:?}");
        assert!(!out.contains("Basic xyz"));
        assert!(!out.contains("shh-secret"));
        assert!(!out.contains("cred-value"));
        assert!(out.contains("[REDACTED]"));
    }

    #[test]
    fn test_format_headers_redacted_filters_sensitive() {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", "Bearer secret-token".parse().unwrap());
        headers.insert("content-type", "application/json".parse().unwrap());

        let result = format_headers_redacted(&headers, false);

        // Sensitive header should be present but with redacted value
        assert!(result.contains("authorization"));
        assert!(result.contains("[REDACTED]"));
        // Sensitive value should NOT be present
        assert!(!result.contains("secret-token"));
        // Non-sensitive header should be present with actual value
        assert!(result.contains("content-type"));
        assert!(result.contains("application/json"));
    }

    #[test]
    fn test_format_headers_redacted_filters_set_cookie() {
        let mut headers = HeaderMap::new();
        headers.insert(
            "set-cookie",
            "CF_Authorization=sensitive-session-token; Path=/; Secure;"
                .parse()
                .unwrap(),
        );
        headers.insert("server", "cloudflare".parse().unwrap());

        let result = format_headers_redacted(&headers, false);

        // Sensitive header should be present but with redacted value
        assert!(result.contains("set-cookie"));
        assert!(result.contains("[REDACTED]"));
        // Sensitive value should NOT be present
        assert!(!result.contains("sensitive-session-token"));
        // Non-sensitive header should be present with actual value
        assert!(result.contains("server"));
        assert!(result.contains("cloudflare"));
    }

    #[test]
    fn test_format_headers_redacted_filters_all_sensitive() {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", "Bearer token".parse().unwrap());
        headers.insert("proxy-authorization", "Basic creds".parse().unwrap());
        headers.insert("set-cookie", "session=abc".parse().unwrap());
        headers.insert("cookie", "session=abc".parse().unwrap());
        headers.insert("x-api-key", "api-key-123".parse().unwrap());
        headers.insert("x-auth-token", "auth-token-456".parse().unwrap());
        headers.insert("x-request-id", "req-123".parse().unwrap());

        let result = format_headers_redacted(&headers, false);

        // All sensitive headers should be present but with redacted values
        assert!(result.contains("authorization"));
        assert!(result.contains("proxy-authorization"));
        assert!(result.contains("set-cookie"));
        assert!(result.contains("cookie"));
        assert!(result.contains("x-api-key"));
        assert!(result.contains("x-auth-token"));
        assert!(result.contains("[REDACTED]"));

        // Ensure no sensitive values leaked
        assert!(!result.contains("Bearer token"));
        assert!(!result.contains("Basic creds"));
        assert!(!result.contains("session=abc"));
        assert!(!result.contains("api-key-123"));
        assert!(!result.contains("auth-token-456"));

        // Non-sensitive header should be present with actual value
        assert!(result.contains("x-request-id"));
        assert!(result.contains("req-123"));
    }

    #[test]
    fn test_format_headers_with_redaction_disabled() {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", "Bearer secret-token".parse().unwrap());
        headers.insert("x-api-key", "api-key-123".parse().unwrap());
        headers.insert("content-type", "application/json".parse().unwrap());

        let result = format_headers_redacted(&headers, true);

        // When redaction is disabled, all headers and values should be present
        assert!(result.contains("authorization"));
        assert!(result.contains("Bearer secret-token"));
        assert!(result.contains("x-api-key"));
        assert!(result.contains("api-key-123"));
        assert!(result.contains("content-type"));
        assert!(result.contains("application/json"));
        // [REDACTED] should NOT be present when redaction is disabled
        assert!(!result.contains("[REDACTED]"));
    }
}
