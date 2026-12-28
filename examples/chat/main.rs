//! A chat with a model on this computer, as a page in the browser.
//!
//! The page is visualiser/chat.html. It sends what you write to the engine and gets a
//! line of JSON for every piece of the reply. "See how it answered" opens a reply in
//! visualiser/index.html, which asks for one word at a time: see [`inside`].
//!
//! scripts/chat.sh, or
//! cargo run --release --example chat -- cpu|metal MODELS_DIR

use std::fs;
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use ember::backend::Backend;
use ember::config::Config;
use ember::error::{Error, Result};
use ember::model::Model;
use serde_json::{Value, json};

mod conversation;
mod http;
mod inside;
#[path = "../shared/mod.rs"]
mod shared;

use conversation::Conversation;
use http::{PORT, read_request, respond, respond_json, send};

const USAGE: &str = "usage: chat cpu|metal MODELS_DIR";
/// The model to start with, if it is there.
const FAVOURITE: &str = "Qwen3-4B-4bit";

/// What the page asks for, and where the answer goes.
struct Request {
    ask: Ask,
    client: TcpStream,
}

enum Ask {
    Say(String),
    NewChat,
    UseModel(String),
    Look(Look),
}

/// What can be answered between two words of a reply.
enum Look {
    /// Everything that a page needs when it opens.
    State,
    /// Ends the reply. Does nothing if there is none.
    Stop,
    /// The numbers of a chat and of a reply in it.
    Reply(usize, usize),
    /// The same, and the number of a word.
    Word(usize, usize, usize),
}

/// A model on disk.
struct Choice {
    name: String,
    directory: PathBuf,
    bytes: u64,
}

/// What the page shows besides the conversation.
struct About {
    hardware: &'static str,
    device: String,
    models: Value,
}

impl About {
    /// Everything that a page needs when it opens.
    fn state<B: Backend>(&self, chat: &Conversation<B>) -> Value {
        json!({"hardware": self.hardware, "device": self.device, "models": self.models,
            "chat": chat.state()})
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [backend, models] = &args[..] else {
        return Err(Error::new(USAGE));
    };
    let choices = find_models(Path::new(models))?;
    match backend.as_str() {
        "cpu" => serve("CPU", choices, Model::load),
        #[cfg(target_os = "macos")]
        "metal" => serve("GPU", choices, |directory| {
            Model::load_on(ember::metal::Metal::new()?, directory)
        }),
        _ => Err(Error::new(USAGE)),
    }
}

/// The models in a folder that the page can show the inside of, the favourite first.
fn find_models(folder: &Path) -> Result<Vec<Choice>> {
    let mut choices = Vec::new();
    for entry in fs::read_dir(folder).map_err(|e| Error::in_file(folder, e))? {
        let directory = entry.map_err(|e| Error::in_file(folder, e))?.path();
        // Other things may be in there too, such as a download that isn't complete.
        let (Ok(config), Ok(weights)) = (
            Config::load(&directory.join("config.json")),
            fs::metadata(directory.join("model.safetensors")),
        ) else {
            continue;
        };
        let name = directory.file_name().and_then(|name| name.to_str());
        if let (Some(name), None) = (name, config.hybrid) {
            choices.push(Choice {
                name: name.to_owned(),
                bytes: weights.len(),
                directory,
            });
        }
    }
    if choices.is_empty() {
        return Err(Error::in_file(
            folder,
            "no Qwen3 model here. scripts/download_4b.sh gets one.",
        ));
    }
    choices.sort_by(|a, b| {
        let key = |c: &Choice| (c.name != FAVOURITE, c.name.clone());
        key(a).cmp(&key(b))
    });
    Ok(choices)
}

/// Everything about the model happens on this thread, one request at a time, except that
/// a reply in progress lets others in between two words.
fn serve<B: Backend>(
    hardware: &'static str,
    choices: Vec<Choice>,
    load: impl Fn(&Path) -> Result<Model<B>>,
) -> Result<()> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, PORT))
        .map_err(|e| Error::new(format!("cannot serve the page on port {PORT}: {e}")))?;
    let (sender, requests) = mpsc::channel();
    thread::spawn(move || {
        for client in listener.incoming().flatten() {
            let sender = sender.clone();
            // Browsers open connections that they may never use.
            thread::spawn(move || handle(client, &sender));
        }
    });

    let about = About {
        hardware,
        device: device(),
        models: choices
            .iter()
            .map(|c| json!({"name": c.name, "bytes": c.bytes}))
            .collect(),
    };
    let mut current = 0;
    // Someone who waits for another model, and the one that was used before.
    let mut switching: Option<(TcpStream, usize)> = None;
    let mut chats = 0;
    'model: loop {
        let Choice {
            name,
            directory,
            bytes,
        } = &choices[current];
        chats += 1;
        let opened = load(directory)
            .and_then(|model| Conversation::new(model, directory, name, *bytes, chats));
        let mut chat = match (opened, switching.take()) {
            (Ok(chat), Some((mut client, _))) => {
                respond_json(&mut client, &about.state(&chat));
                chat
            }
            (Ok(chat), None) => {
                println!("Open http://localhost:{PORT} in a browser. Ctrl-C stops it.");
                chat
            }
            (Err(error), Some((mut client, before))) => {
                respond_json(&mut client, &json!({"error": error.to_string()}));
                current = before;
                continue;
            }
            (Err(error), None) => return Err(error),
        };

        // What came in during a reply and ended it.
        let mut next = None;
        while let Some(request) = next.take().or_else(|| requests.recv().ok()) {
            let Request { ask, mut client } = request;
            match ask {
                Ask::Say(text) => next = say(&mut chat, &text, &mut client, &requests, &about),
                Ask::NewChat => {
                    chats += 1;
                    chat.start_again(chats)?;
                    respond_json(&mut client, &about.state(&chat));
                }
                Ask::UseModel(name) => match choices.iter().position(|c| c.name == name) {
                    Some(wanted) => {
                        switching = Some((client, current));
                        current = wanted;
                        // Frees this model before the next one is loaded.
                        continue 'model;
                    }
                    None => respond_json(&mut client, &json!({"error": "There is no such model."})),
                },
                Ask::Look(look) => answer(&mut chat, look, &mut client, &about),
            }
        }
        return Ok(());
    }
}

/// Sends a reply while the model writes it. Returns a request that ended it early.
fn say<B: Backend>(
    chat: &mut Conversation<B>,
    text: &str,
    client: &mut TcpStream,
    requests: &Receiver<Request>,
    about: &About,
) -> Option<Request> {
    // If a line cannot be sent, the page is gone and nobody waits for the rest.
    http::start_lines(client).ok()?;
    if let Err(error) = chat.read(text) {
        let _ = send(client, &json!({"error": error.to_string()}));
        return None;
    }
    let mut unsent = String::new();
    loop {
        let line = json!({"text": unsent, "cost": chat.cost()});
        if send(client, &line).is_err() {
            chat.stop();
            return None;
        }
        while let Ok(Request { ask, client: other }) = requests.try_recv() {
            let mut other = other;
            match ask {
                Ask::Look(look) => {
                    if matches!(look, Look::Stop) {
                        chat.stop();
                    }
                    answer(chat, look, &mut other, about);
                }
                ask => {
                    chat.stop();
                    let _ = send(client, &chat.ending());
                    return Some(Request { ask, client: other });
                }
            }
        }
        match chat.write() {
            Ok(Some(text)) => unsent = text,
            Ok(None) => {
                let _ = send(client, &chat.ending());
                return None;
            }
            Err(error) => {
                chat.stop();
                let _ = send(client, &json!({"error": error.to_string()}));
                return None;
            }
        }
    }
}

/// Answers what does not change the conversation.
fn answer<B: Backend>(
    chat: &mut Conversation<B>,
    look: Look,
    client: &mut TcpStream,
    about: &About,
) {
    let answer = match look {
        Look::State => Ok(about.state(chat)),
        Look::Stop => Ok(json!({})),
        Look::Reply(number, reply) => chat.reply(number, reply).map(|mut found| {
            found["hardware"] = json!(about.hardware);
            found["device"] = json!(about.device);
            found
        }),
        Look::Word(number, reply, word) => chat.word(number, reply, word),
    };
    let answer = answer.unwrap_or_else(|error| json!({"error": error.to_string()}));
    respond_json(client, &answer);
}

fn handle(mut client: TcpStream, requests: &Sender<Request>) {
    let Some((path, body)) = read_request(&client) else {
        return respond(&mut client, "400 Bad Request", "text/plain", b"bad request");
    };
    if let Some(ask) = parse(&path, body) {
        // Fails only when Ember is about to stop.
        let _ = requests.send(Request { ask, client });
        return;
    }
    let (file, kind) = match path.split('?').next() {
        Some("/") => ("chat.html", "text/html"),
        Some("/visualiser") => ("index.html", "text/html"),
        Some("/record-16.js") => ("record-16.js", "text/javascript"),
        Some("/record-8.js") => ("record-8.js", "text/javascript"),
        Some("/time-16.js") => ("time-16.js", "text/javascript"),
        Some("/time-8.js") => ("time-8.js", "text/javascript"),
        _ => return respond(&mut client, "404 Not Found", "text/plain", b"not found"),
    };
    let pages = Path::new(env!("CARGO_MANIFEST_DIR")).join("visualiser");
    match fs::read(pages.join(file)) {
        Ok(content) => respond(&mut client, "200 OK", kind, &content),
        Err(_) => respond(&mut client, "404 Not Found", "text/plain", b"not found"),
    }
}

/// Paths are `/reply/CHAT/REPLY`, `/word/CHAT/REPLY/WORD`, or one word.
fn parse(path: &str, body: Option<String>) -> Option<Ask> {
    let mut parts = path.strip_prefix('/')?.split('/');
    let name = parts.next()?;
    let numbers: Option<Vec<usize>> = parts.map(|n| n.parse().ok()).collect();
    Some(match (name, &numbers?[..], body) {
        ("state", [], None) => Ask::Look(Look::State),
        ("reply", &[chat, reply], None) => Ask::Look(Look::Reply(chat, reply)),
        ("word", &[chat, reply, word], None) => Ask::Look(Look::Word(chat, reply, word)),
        ("stop", [], Some(_)) => Ask::Look(Look::Stop),
        ("say", [], Some(text)) => Ask::Say(text),
        ("new", [], Some(_)) => Ask::NewChat,
        ("model", [], Some(name)) => Ask::UseModel(name),
        _ => return None,
    })
}

/// What the page calls this computer.
fn device() -> String {
    let chip = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output();
    match chip {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).trim().to_owned(),
        _ => "this computer".to_owned(),
    }
}
