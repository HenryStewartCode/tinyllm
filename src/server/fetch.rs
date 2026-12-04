//! Fetching a picture a request named by URL (`--fetch-images`).

use anyhow::{Context, Result, bail, ensure};
use axum::body::Bytes;
use http_body_util::{BodyExt, Empty};
use hyper::header::LOCATION;
use hyper::{Request, Uri};
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use std::time::Duration;

/// The most bytes a picture may be.
const LIMIT: usize = 20 << 20;
const TIMEOUT: Duration = Duration::from_secs(20);
const REDIRECTS: usize = 4;

/// The bytes at an `http://` or `https://` URL, following a few redirects.
pub async fn fetch(url: &str) -> Result<Vec<u8>> {
    match tokio::time::timeout(TIMEOUT, get(url)).await {
        Ok(result) => result,
        Err(_) => bail!("fetching it took over {} seconds", TIMEOUT.as_secs()),
    }
}

async fn get(url: &str) -> Result<Vec<u8>> {
    let connector = hyper_rustls::HttpsConnectorBuilder::new()
        .with_webpki_roots()
        .https_or_http()
        .enable_http1()
        .build();
    let client: Client<_, Empty<Bytes>> = Client::builder(TokioExecutor::new()).build(connector);
    let mut uri: Uri = url.parse().context("not a URL")?;
    for _ in 0..=REDIRECTS {
        let request = Request::get(uri.clone())
            .header("user-agent", "tinyllm")
            .header("accept", "image/*")
            .body(Empty::new())?;
        let response = client.request(request).await.context("couldn't fetch it")?;
        let status = response.status();
        if status.is_redirection() {
            let to = (response.headers().get(LOCATION))
                .and_then(|value| value.to_str().ok())
                .context("a redirect without a location")?;
            uri = redirected(&uri, to)?;
            continue;
        }
        ensure!(status.is_success(), "its server answered {status}");
        let mut body = response.into_body();
        let mut bytes = Vec::new();
        while let Some(frame) = body.frame().await {
            if let Some(data) = frame.context("the download broke off")?.data_ref() {
                ensure!(
                    bytes.len() + data.len() <= LIMIT,
                    "it's over {} MB",
                    LIMIT >> 20
                );
                bytes.extend_from_slice(data);
            }
        }
        return Ok(bytes);
    }
    bail!("more than {REDIRECTS} redirects")
}

/// Where a redirect from `from` to `to` (a whole URL, or a path on the same server) leads.
fn redirected(from: &Uri, to: &str) -> Result<Uri> {
    if to.starts_with("http://") || to.starts_with("https://") {
        return to
            .parse()
            .context("a redirect to something that isn't a URL");
    }
    ensure!(to.starts_with('/'), "a redirect to {to:?}");
    let mut parts = from.clone().into_parts();
    parts.path_and_query = Some(to.parse().context("a redirect to a bad path")?);
    Ok(Uri::from_parts(parts)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redirects_resolve() {
        let from: Uri = "https://example.com/a/b.png?x=1".parse().unwrap();
        assert_eq!(
            redirected(&from, "/c.png").unwrap(),
            "https://example.com/c.png"
        );
        assert_eq!(
            redirected(&from, "http://other.test/d").unwrap(),
            "http://other.test/d"
        );
        assert!(redirected(&from, "c.png").is_err());
        assert!(redirected(&from, "ftp://x/y").is_err());
    }
}
