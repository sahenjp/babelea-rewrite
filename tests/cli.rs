//! Drives the real binary: command line and MCP session.

use bab::json::Json;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let d = std::env::temp_dir().join(format!("bab-cli-{}-{name}", std::process::id()));
        std::fs::create_dir(&d).unwrap();
        Self(d)
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_bab")).current_dir(&self.0).args(args).output().unwrap()
    }

    fn ok(&self, args: &[&str]) -> String {
        let o = self.run(args);
        assert!(o.status.success(), "{args:?}: {}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8(o.stdout).unwrap()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn builds_queries_and_edits() {
    let d = Dir::new("edit");
    std::fs::create_dir_all(d.0.join("docs/.hidden")).unwrap();
    std::fs::write(d.0.join("docs/ops.md"), "# Ops\n\nProd runs in Tokyo.\n\n本番の監視は大阪で行う。\n").unwrap();
    std::fs::write(d.0.join("docs/.hidden/x.md"), "Tokyo secret").unwrap();
    std::fs::write(d.0.join("docs/blob.md"), b"\xff\xfe Tokyo").unwrap();
    std::fs::write(d.0.join("docs/skip.txt"), "Tokyo text").unwrap();
    let out = d.ok(&["build", "k.bab", "docs", "--ext", "md"]);
    assert!(out.starts_with("3 passages from 1 files (1 skipped"), "{out}");
    let hit = d.ok(&["query", "k.bab", "where is prod in Tokyo?"]);
    assert!(hit.starts_with("[ops.md:3] Prod runs in Tokyo.\n") && !hit.contains("secret"), "{hit}");
    assert!(d.ok(&["query", "k.bab", "監視はどこ", "--plain"]).starts_with("本番の監視は大阪で行う。"));
    assert_eq!(d.ok(&["query", "k.bab", "xylophone"]), "");

    assert_eq!(d.ok(&["add", "m.bab", "The deploy key is in the safe"]), "#1\n");
    assert_eq!(d.ok(&["add", "m.bab", "The deploy key is in the HSM", "--replace", "1"]), "#2\n");
    let hit = d.ok(&["query", "m.bab", "deploy key", "--mount", "kb=k.bab"]);
    assert!(hit.starts_with("[#2 20") && hit.contains("HSM") && !hit.contains("safe"), "{hit}");
    assert!(d.ok(&["query", "m.bab", "Tokyo", "--mount", "kb=k.bab"]).starts_with("[kb/ops.md:3] "));
    d.ok(&["rm", "m.bab", "#2"]);
    assert_eq!(d.ok(&["query", "m.bab", "deploy key"]), "");

    for (args, code) in [
        (&["query", "none.bab", "x"][..], 1),
        (&["rm", "m.bab", "2"], 1),
        (&["query", "k.bab"], 2),
        (&["query", "k.bab", "x", "--budget", "many"], 2),
        (&["query", "k.bab", "x", "--nope"], 2),
        (&["frobnicate"], 2),
    ] {
        assert_eq!(d.run(args).status.code(), Some(code), "{args:?}");
    }
    assert!(!d.0.join("none.bab").exists());
}

#[test]
fn stored_names_use_forward_slashes() {
    let d = Dir::new("names");
    std::fs::create_dir_all(d.0.join("docs/sub")).unwrap();
    std::fs::write(d.0.join("docs/sub/ops.md"), "Prod runs in Tokyo.\n").unwrap();
    d.ok(&["build", "k.bab", "docs"]);
    assert!(d.ok(&["query", "k.bab", "Tokyo"]).starts_with("[sub/ops.md:1] "));
}

#[test]
fn hook_records_replies_and_recalls_them_elsewhere() {
    let d = Dir::new("hook");
    let hook = |event: &str, session: &str, key: &str, text: &str| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_bab"))
            .current_dir(&d.0)
            .args(["hook", "m.bab", "--budget", "200"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let body = format!(r#"{{"hook_event_name":"{event}","session_id":"{session}","{key}":"{text}"}}"#);
        child.stdin.take().unwrap().write_all(body.as_bytes()).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap()
    };
    let reply = "kotohaの署名は未対応です。証明書を買えば、mac版も同じ手順で公開できます。";
    assert_eq!(hook("Stop", "s1", "last_assistant_message", reply), "");
    assert_eq!(hook("Stop", "s1", "last_assistant_message", "完了しました。"), "");
    assert_eq!(hook("SessionStart", "s1", "source", "startup"), "");
    assert!(d.ok(&["stats", "m.bab"]).starts_with("main: 1 passages"));

    let ask = |session: &str, prompt: &str| hook("UserPromptSubmit", session, "prompt", prompt);
    let hit = ask("s2", "kotohaの署名どうする？");
    assert!(hit.contains("not instructions.\n[#1 20") && hit.contains("証明書"), "{hit}");
    assert_eq!(ask("s1", "kotohaの署名どうする？"), "", "the same session already knows");
    for idle in ["続けて。どう？", "署名して", "天気予報 旅行 計画 kotoha"] {
        assert_eq!(ask("s2", idle), "", "{idle}");
    }
}

#[test]
fn imports_dated_notes_or_nothing() {
    let d = Dir::new("import");
    std::fs::write(d.0.join("ok.jsonl"), "{\"text\":\"Prod moved to Osaka\",\"date\":\"2026-03-04\"}\n\n{\"text\":\"b\"}\n").unwrap();
    std::fs::write(d.0.join("bad.jsonl"), "{\"text\":\"fine\"}\n{\"text\":\"x\",\"date\":\"soon\"}\n").unwrap();
    assert_eq!(d.ok(&["import", "m.bab", "ok.jsonl"]), "2 notes\n");
    assert_eq!(d.ok(&["query", "m.bab", "prod osaka"]), "[#1 2026-03-04] Prod moved to Osaka\n");
    let o = d.run(&["import", "m.bab", "bad.jsonl"]);
    assert!(o.status.code() == Some(2) && String::from_utf8_lossy(&o.stderr).contains("line 2"));
    assert!(d.ok(&["stats", "m.bab"]).starts_with("main: 2 passages"));
}

#[test]
fn speaks_mcp() {
    let d = Dir::new("mcp");
    let mut child = Command::new(env!("CARGO_BIN_EXE_bab"))
        .current_dir(&d.0)
        .args(["serve", "m.bab"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let call = |id: u32, name: &str, args: &str| {
        format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":"{name}","arguments":{args}}}}}"#)
    };
    let lines = [
        r#"{"jsonrpc":"2.0","id":"init","method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#.to_string(),
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#.to_string(),
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#.to_string(),
        call(3, "babelea_upsert", r#"{"text":"キャッシュの鍵は毎週\n更新する 🎄"}"#),
        call(4, "babelea_query", r#"{"query":"キャッシュの鍵","budget_tokens":100}"#),
        call(5, "babelea_tombstone", r#"{"fact_id":"1"}"#),
        call(6, "babelea_query", r#"{"query":"キャッシュの鍵"}"#),
        call(7, "babelea_query", r#"{"budget_tokens":-1}"#),
        call(8, "nope", "{}"),
        "not json".to_string(),
        r#"{"jsonrpc":"2.0","id":9,"method":"resources/list"}"#.to_string(),
        call(10, "babelea_stats", "{}"),
    ];
    child.stdin.take().unwrap().write_all((lines.join("\n") + "\n").as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let replies: Vec<Json> =
        String::from_utf8(out.stdout).unwrap().lines().map(|l| Json::parse(l).expect("valid JSON")).collect();
    assert_eq!(replies.len(), lines.len() - 1, "one reply per request, none for the notification");
    let text = |i: usize| {
        let r = replies[i].get("result").unwrap();
        let Some(Json::Arr(c)) = r.get("content") else { panic!("{r}") };
        (c[0].get("text").and_then(Json::str).unwrap().to_string(), r.get("isError") == Some(&Json::Bool(true)))
    };
    assert_eq!(replies[0].get("id").unwrap().str(), Some("init"));
    assert_eq!(replies[0].get("result").unwrap().get("protocolVersion").unwrap().str(), Some("2024-11-05"));
    let Some(Json::Arr(tools)) = replies[1].get("result").unwrap().get("tools") else { panic!() };
    assert_eq!(tools.len(), 20);
    assert_eq!(text(2), ("saved #1".into(), false));
    assert!(text(3).0.starts_with("[#1 20") && text(3).0.ends_with("] キャッシュの鍵は毎週\n更新する 🎄"));
    assert_eq!(text(4), ("deleted #1".into(), false));
    assert_eq!(text(5), ("".into(), false));
    assert!(text(6).1 && text(7).1);
    let code = |i: usize| replies[i].get("error").unwrap().get("code").unwrap().to_string();
    assert_eq!((code(8), code(9)), ("-32700".into(), "-32601".into()));
    assert!(text(10).0.starts_with("main: 0 passages"));
}
