use palito_dive::os::{BridgeOsAdapter, MouseButton, NormalizedCoord, OsAdapter, OsError, UiAction};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

fn spawn_mock_bridge<F>(handler: F) -> (String, thread::JoinHandle<()>)
where
    F: FnMut(Value) -> Value + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral loopback port");
    let addr = listener.local_addr().unwrap().to_string();
    let handle = thread::spawn(move || {
        let mut handler = handler;
        if let Ok((stream, _)) = listener.accept() {
            let mut writer = stream.try_clone().expect("clone stream");
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let req: Value =
                            serde_json::from_str(line.trim()).expect("valid JSON request");
                        let resp = handler(req);
                        let mut out = serde_json::to_string(&resp).unwrap();
                        out.push('\n');
                        if writer.write_all(out.as_bytes()).is_err() {
                            break;
                        }
                        let _ = writer.flush();
                    }
                }
            }
        }
    });
    (addr, handle)
}

#[test]
fn bridge_connect_and_capture_reads_rgba_frame() {
    let rgba_path = std::env::temp_dir().join(format!(
        "palito_eval_test_capture_{}.rgba",
        std::process::id()
    ));
    let expected_rgba: Vec<u8> = (0u8..32).collect();
    std::fs::write(&rgba_path, &expected_rgba).expect("write test rgba frame");
    let rgba_path_str = rgba_path.to_string_lossy().into_owned();

    let (addr, server) = spawn_mock_bridge(move |req| match req["op"].as_str() {
        Some("hello") => json!({
            "ok": true,
            "width": 3840,
            "height": 2160,
            "scale": 1.0
        }),
        Some("capture") => json!({
            "ok": true,
            "width": 4,
            "height": 2,
            "scale": 1.0,
            "sequence": 7,
            "rgba_path": rgba_path_str
        }),
        other => panic!("unexpected op: {other:?}"),
    });

    let adapter = BridgeOsAdapter::connect(&addr).expect("connect to mock bridge");
    let frame = adapter.capture_frame().expect("capture rgba frame");

    assert_eq!(frame.width, 4);
    assert_eq!(frame.height, 2);
    assert_eq!(frame.sequence, 7);
    assert_eq!(frame.rgba.len(), 32);
    assert_eq!(frame.rgba, expected_rgba);

    drop(adapter);
    let _ = server.join();
    let _ = std::fs::remove_file(&rgba_path);
}

#[test]
fn bridge_capture_rejects_truncated_shm_file() {
    let rgba_path = std::env::temp_dir().join(format!(
        "palito_eval_test_truncated_{}.rgba",
        std::process::id()
    ));
    // 4x4 RGBA requires 64 bytes; write only 10 bytes.
    std::fs::write(&rgba_path, [0xABu8; 10]).expect("write truncated rgba file");
    let rgba_path_str = rgba_path.to_string_lossy().into_owned();

    let (addr, server) = spawn_mock_bridge(move |req| match req["op"].as_str() {
        Some("hello") => json!({
            "ok": true,
            "width": 3840,
            "height": 2160,
            "scale": 1.0
        }),
        Some("capture") => json!({
            "ok": true,
            "width": 4,
            "height": 4,
            "scale": 1.0,
            "sequence": 1,
            "rgba_path": rgba_path_str
        }),
        other => panic!("unexpected op: {other:?}"),
    });

    let adapter = BridgeOsAdapter::connect(&addr).expect("connect to mock bridge");
    let result = adapter.capture_frame();
    assert!(
        matches!(result, Err(OsError::CaptureFailed(_))),
        "expected CaptureFailed for truncated rgba file, got {result:?}"
    );

    drop(adapter);
    let _ = server.join();
    let _ = std::fs::remove_file(&rgba_path);
}

#[test]
fn bridge_surfaces_server_error_and_respects_kill_switch() {
    let request_count = Arc::new(AtomicUsize::new(0));
    let server_count = Arc::clone(&request_count);

    let (addr, server) = spawn_mock_bridge(move |req| {
        server_count.fetch_add(1, Ordering::SeqCst);
        match req["op"].as_str() {
            Some("hello") => json!({
                "ok": true,
                "width": 3840,
                "height": 2160,
                "scale": 1.0
            }),
            Some("inject") => json!({
                "ok": false,
                "error": "cdpboom"
            }),
            other => panic!("unexpected op after error/cancel: {other:?}"),
        }
    });

    let adapter = BridgeOsAdapter::connect(&addr).expect("connect to mock bridge");
    let err = adapter
        .inject_action(&UiAction::Wait { millis: 10 })
        .expect_err("server ok:false must surface InjectionFailed");
    assert!(
        matches!(err, OsError::InjectionFailed(ref msg) if msg.contains("cdpboom")),
        "expected InjectionFailed containing 'cdpboom', got {err:?}"
    );

    let count_before_cancel = request_count.load(Ordering::SeqCst);
    assert_eq!(count_before_cancel, 2); // hello + inject

    adapter.kill_switch_flag().cancel();

    let cap_err = adapter
        .capture_frame()
        .expect_err("cancelled adapter must reject capture_frame");
    assert!(
        matches!(cap_err, OsError::CaptureFailed(_)),
        "expected CaptureFailed after kill switch, got {cap_err:?}"
    );

    let inj_err = adapter
        .inject_action(&UiAction::Wait { millis: 10 })
        .expect_err("cancelled adapter must reject inject_action");
    assert!(
        matches!(inj_err, OsError::InjectionFailed(_)),
        "expected InjectionFailed after kill switch, got {inj_err:?}"
    );

    // Ensure neither call touched the TCP socket after cancellation.
    assert_eq!(request_count.load(Ordering::SeqCst), count_before_cancel);

    drop(adapter);
    let _ = server.join();
}

#[test]
fn bridge_inject_maps_normalized_coords_to_4k_pixels() {
    let recorded = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
    let server_recorded = Arc::clone(&recorded);

    let (addr, server) = spawn_mock_bridge(move |req| {
        if req["op"].as_str() == Some("hello") {
            return json!({
                "ok": true,
                "width": 3840,
                "height": 2160,
                "scale": 1.0
            });
        }
        server_recorded.lock().unwrap().push(req);
        json!({ "ok": true })
    });

    let adapter = BridgeOsAdapter::connect(&addr).expect("connect to mock bridge");
    adapter
        .inject_action(&UiAction::Click {
            coord: NormalizedCoord::new(500, 250).unwrap(),
            button: MouseButton::Left,
        })
        .expect("inject click");
    adapter
        .inject_action(&UiAction::KeyCombo {
            keys: vec!["ctrl".to_string(), "t".to_string()],
        })
        .expect("inject key_combo");
    adapter.flush_pending_input().expect("flush");

    drop(adapter);
    let _ = server.join();

    let reqs = recorded.lock().unwrap();
    assert_eq!(reqs.len(), 3);
    assert_eq!(
        reqs[0],
        json!({
            "op": "inject",
            "action": {
                "kind": "click",
                "x": 1920.0,
                "y": 540.0,
                "button": "left"
            }
        })
    );
    assert_eq!(
        reqs[1],
        json!({
            "op": "inject",
            "action": {
                "kind": "key_combo",
                "keys": ["ctrl", "t"]
            }
        })
    );
    assert_eq!(reqs[2], json!({ "op": "flush" }));
}

#[test]
fn cli_eval_bridge_no_gui_exits_cleanly_on_stdin_eof() {
    let (addr, server) = spawn_mock_bridge(move |req| match req["op"].as_str() {
        Some("hello") => json!({
            "ok": true,
            "width": 3840,
            "height": 2160,
            "scale": 1.0
        }),
        _ => json!({ "ok": true }),
    });

    let mut child = Command::new(env!("CARGO_BIN_EXE_palito-dive"))
        .args(["--eval-bridge", &addr, "--no-gui"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn palito-dive --eval-bridge --no-gui");

    let stdout = child.stdout.take().expect("capture child stdout");
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    let mut ready = false;
    let deadline = Instant::now() + Duration::from_secs(10);

    while Instant::now() < deadline {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                if line.contains("Headless interactive mode ready") {
                    ready = true;
                    break;
                }
            }
            Err(_) => break,
        }
    }
    assert!(
        ready,
        "palito-dive did not print 'Headless interactive mode ready' on stdout"
    );

    // Close stdin and verify clean exit within < 2s.
    let t_close = Instant::now();
    drop(child.stdin.take());

    let status = child.wait().expect("wait for palito-dive exit");
    let elapsed = t_close.elapsed();
    assert!(
        status.success(),
        "palito-dive exited with non-zero status: {status}"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "palito-dive took too long to exit after stdin EOF: {elapsed:?}"
    );

    let _ = server.join();
}

#[test]
fn bridge_rejects_zero_dimensions_in_hello_and_capture() {
    // 1. hello returning width == 0 must fail connect() with OsError::Unavailable.
    let (addr_bad_hello, server_bad_hello) = spawn_mock_bridge(move |req| match req["op"].as_str() {
        Some("hello") => json!({
            "ok": true,
            "width": 0,
            "height": 2160,
            "scale": 1.0
        }),
        other => panic!("unexpected op after invalid hello: {other:?}"),
    });

    let err = match BridgeOsAdapter::connect(&addr_bad_hello) {
        Ok(_) => panic!("hello with width=0 must fail"),
        Err(e) => e,
    };
    assert!(
        matches!(err, OsError::Unavailable(ref msg) if msg.contains("width")),
        "expected Unavailable mentioning 'width', got {err:?}"
    );
    let _ = server_bad_hello.join();

    // 2. capture returning height == 0 must fail capture_frame() with OsError::CaptureFailed
    //    even if rgba_path exists as a 0-byte file.
    let rgba_path = std::env::temp_dir().join(format!(
        "palito_eval_test_zero_dim_{}.rgba",
        std::process::id()
    ));
    std::fs::write(&rgba_path, []).expect("write empty rgba file");
    let rgba_path_str = rgba_path.to_string_lossy().into_owned();

    let (addr_bad_cap, server_bad_cap) = spawn_mock_bridge(move |req| match req["op"].as_str() {
        Some("hello") => json!({
            "ok": true,
            "width": 3840,
            "height": 2160,
            "scale": 1.0
        }),
        Some("capture") => json!({
            "ok": true,
            "width": 4,
            "height": 0,
            "scale": 1.0,
            "sequence": 0,
            "rgba_path": rgba_path_str
        }),
        other => panic!("unexpected op: {other:?}"),
    });

    let adapter = BridgeOsAdapter::connect(&addr_bad_cap).expect("connect to mock bridge");
    let cap_err = adapter
        .capture_frame()
        .expect_err("capture with height=0 must fail");
    assert!(
        matches!(cap_err, OsError::CaptureFailed(ref msg) if msg.contains("height")),
        "expected CaptureFailed mentioning 'height', got {cap_err:?}"
    );

    drop(adapter);
    let _ = server_bad_cap.join();
    let _ = std::fs::remove_file(&rgba_path);
}
