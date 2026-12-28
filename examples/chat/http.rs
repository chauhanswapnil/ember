//! Just enough of HTTP for one page on this computer.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use ember::error::{Error, Result};
use serde_json::Value;

pub const PORT: u16 = 8091;
/// The most that the page may send.
const MOST_BYTES: u64 = 64 * 1024;

/// The path with its query, and the body if it is a POST. Turns away what does not come
/// from the page itself, because any site that is open in the browser can send requests
/// here.
pub fn read_request(client: &TcpStream) -> Option<(String, Option<String>)> {
    let patience = Some(Duration::from_secs(10));
    client.set_read_timeout(patience).ok()?;
    let mut reader = BufReader::new(client.take(2 * MOST_BYTES));
    let mut line = String::new();
    reader.read_line(&mut line).ok()?;
    let mut words = line.split(' ');
    let (method, path) = (words.next()?.to_owned(), words.next()?.to_owned());

    let ours =
        |host: &str| host == format!("localhost:{PORT}") || host == format!("127.0.0.1:{PORT}");
    let (mut allowed, mut length) = (false, 0);
    loop {
        line.clear();
        reader.read_line(&mut line).ok()?;
        let header = line.trim_end();
        if header.is_empty() {
            break;
        }
        let (name, value) = header.split_once(':')?;
        let value = value.trim();
        match name.to_ascii_lowercase().as_str() {
            "host" => allowed = ours(value),
            "origin" if !value.strip_prefix("http://").is_some_and(ours) => return None,
            "content-length" => length = value.parse().ok()?,
            _ => {}
        }
    }
    if !allowed || length > MOST_BYTES {
        return None;
    }
    match method.as_str() {
        "GET" => Some((path, None)),
        "POST" => {
            let mut body = vec![0; length as usize];
            reader.read_exact(&mut body).ok()?;
            Some((path, Some(String::from_utf8(body).ok()?)))
        }
        _ => None,
    }
}

pub fn respond(client: &mut TcpStream, status: &str, kind: &str, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {kind}; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    // Fails if the browser no longer wants it.
    let _ = client
        .write_all(head.as_bytes())
        .and_then(|()| client.write_all(body));
}

pub fn respond_json(client: &mut TcpStream, value: &Value) {
    let body = value.to_string();
    respond(client, "200 OK", "application/json", body.as_bytes());
}

/// Starts an answer that comes in lines of JSON, one [`send`] at a time.
pub fn start_lines(client: &mut TcpStream) -> Result<()> {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n";
    client.write_all(head.as_bytes()).map_err(gone)
}

pub fn send(client: &mut TcpStream, line: &Value) -> Result<()> {
    client
        .write_all(format!("{line}\n").as_bytes())
        .map_err(gone)
}

fn gone(error: std::io::Error) -> Error {
    Error::new(format!("the page is gone: {error}"))
}
