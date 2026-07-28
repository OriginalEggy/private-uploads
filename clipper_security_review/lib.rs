// lib.rs — Clipper Tauri application entry point.
//
// Responsibilities:
//   1. Spawn the Python/FastAPI backend before the window is shown.
//   2. Show the main window once the backend is ready.
//   3. Kill the backend process cleanly when the user closes the window.
//   4. Silently check for updates in the background on every launch (release
//      builds only).  The update is downloaded and staged; it takes effect on
//      next restart.  Nothing is shown to the user during this process.
//
// Phase 7 additions:
//   - save_clip_to_downloads: Tauri command that copies a clip file from its
//     source path in the app data directory to the user's Downloads folder.
//     No file picker is shown — the file lands silently in ~/Downloads/.
//
// Dev mode  (cargo tauri dev)
//   Uses a raw std::process::Command to launch `python3 -m uvicorn` from the
//   project root.  This matches the Phase 1 behaviour and lets the developer
//   iterate without rebuilding the PyInstaller sidecar.
//
// Release mode  (cargo tauri build)
//   Uses Tauri's shell plugin sidecar mechanism to launch the PyInstaller
//   binary bundled at `binaries/clipper-backend`.  Tauri copies the binary
//   into the .app bundle and resolves its path at runtime.
//   Auto-updates are also only active in release builds.

use std::sync::{Arc, Mutex};
use tauri::{Manager, RunEvent};
#[cfg(not(debug_assertions))]
use tauri::AppHandle;

// ---------------------------------------------------------------------------
// BackendKiller — shared kill handle.
//
// Stores a one-shot closure that kills whatever backend process was spawned,
// regardless of whether that process is a raw std::process::Child (dev) or a
// tauri_plugin_shell CommandChild (release).  Using a closure avoids having
// two separate managed-state types behind a cfg flag.
// ---------------------------------------------------------------------------

type KillFn = Box<dyn FnOnce() + Send + 'static>;

struct BackendKiller(Arc<Mutex<Option<KillFn>>>);

impl BackendKiller {
    fn new(f: KillFn) -> Self {
        Self(Arc::new(Mutex::new(Some(f))))
    }

    fn kill(&self) {
        if let Ok(mut guard) = self.0.lock() {
            if let Some(kill_fn) = guard.take() {
                kill_fn();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dev mode: spawn `python3 -m uvicorn server:app` from the project root.
//
// Compiled only in debug builds so it is entirely absent from release
// binaries — the PyInstaller sidecar path is used there instead.
// ---------------------------------------------------------------------------

#[cfg(debug_assertions)]
fn spawn_dev_backend() -> BackendKiller {
    use std::process::Command;

    // CARGO_MANIFEST_DIR → src-tauri/; project root is its parent.
    let project_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("src-tauri/ must have a parent (project root)")
        .to_path_buf();

    // Windows ships "python" or "py"; Unix/macOS ship "python3".
    #[cfg(target_os = "windows")]
    let python = "python";
    #[cfg(not(target_os = "windows"))]
    let python = "python3";

    let result = Command::new(python)
        .args(["-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", "8000"])
        .current_dir(&project_root)
        // In dev mode, inherit stdout/stderr so backend logs and errors are
        // visible in the terminal alongside the Tauri/Vite output.  This
        // makes startup failures (e.g. port already in use, import errors)
        // immediately visible rather than silently timing out.
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::inherit())
        .spawn();

    match result {
        Ok(mut child) => {
            let pid = child.id();
            println!("[Clipper] Dev backend started (pid {pid}).");
            BackendKiller::new(Box::new(move || {
                if let Err(e) = child.kill() {
                    eprintln!("[Clipper] WARNING: could not kill dev backend (pid {pid}): {e}");
                } else {
                    println!("[Clipper] Dev backend terminated (pid {pid}).");
                }
            }))
        }
        Err(e) => {
            eprintln!(
                "[Clipper] WARNING: could not start dev backend: {e}\n\
                 Make sure `python3` and `uvicorn` are available in PATH and\n\
                 that you are running from the project root."
            );
            // Return a no-op killer so the rest of the app still starts.
            BackendKiller::new(Box::new(|| {}))
        }
    }
}

// ---------------------------------------------------------------------------
// Release mode: spawn the PyInstaller sidecar via tauri-plugin-shell.
//
// Tauri resolves the sidecar path from the .app bundle at runtime.
// The sidecar name "clipper-backend" matches the externalBin entry in
// tauri.conf.json.
// ---------------------------------------------------------------------------

#[cfg(not(debug_assertions))]
fn spawn_release_backend(app: &AppHandle) -> BackendKiller {
    use tauri_plugin_shell::ShellExt;

    let shell = app.shell();

    match shell.sidecar("clipper-backend") {
        Err(e) => {
            eprintln!("[Clipper] ERROR: could not prepare sidecar: {e}");
            BackendKiller::new(Box::new(|| {}))
        }
        Ok(sidecar_cmd) => {
            match sidecar_cmd.spawn() {
                Err(e) => {
                    eprintln!("[Clipper] ERROR: could not spawn sidecar: {e}");
                    BackendKiller::new(Box::new(|| {}))
                }
                Ok((_rx, child)) => {
                    println!("[Clipper] Release backend sidecar spawned.");
                    BackendKiller::new(Box::new(move || {
                        if let Err(e) = child.kill() {
                            eprintln!("[Clipper] WARNING: could not kill release backend: {e}");
                        } else {
                            println!("[Clipper] Release backend terminated.");
                        }
                    }))
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Auto-update: silent background check (release builds only).
//
// Called once from setup via tauri::async_runtime::spawn.  Any errors are
// logged internally and swallowed — the user never sees an update-related
// message.  If an update is available it is downloaded and staged; the new
// version takes effect the next time Clipper is launched.
// ---------------------------------------------------------------------------

#[cfg(not(debug_assertions))]
async fn check_for_update_silently(app: AppHandle) {
    use tauri_plugin_updater::UpdaterExt;

    let updater = match app.updater() {
        Ok(u) => u,
        Err(e) => {
            eprintln!("[Clipper] Updater init error: {e}");
            return;
        }
    };

    let update = match updater.check().await {
        Ok(u) => u,
        Err(e) => {
            eprintln!("[Clipper] Update check failed: {e}");
            return;
        }
    };

    if let Some(update) = update {
        println!(
            "[Clipper] Update available: {} → {}. Downloading silently.",
            app.package_info().version,
            update.version
        );

        let result = update
            .download_and_install(
                |_bytes_downloaded, _total| {
                    // Progress is intentionally not surfaced to the user.
                },
                || {
                    // Download complete; update is staged for next launch.
                    println!("[Clipper] Update staged. Will apply on next launch.");
                },
            )
            .await;

        if let Err(e) = result {
            eprintln!("[Clipper] Update download/install error: {e}");
        }
    } else {
        println!("[Clipper] No update available.");
    }
}

// ---------------------------------------------------------------------------
// wait_for_backend — poll TCP port 8000 until the Python backend is ready.
//
// Replaces the old fixed sleep(2000ms).  Python needs to import whisper,
// torch, sentence-transformers, etc. before uvicorn starts listening; the
// time this takes varies widely by machine.  Polling a TCP connect is the
// lightest possible health check: as soon as uvicorn binds the socket it is
// ready to serve requests, so a successful connect means the backend is up.
//
// timeout_secs: give up and show the window anyway after this long (so the
// app doesn't hang forever if the backend fails to start).
// ---------------------------------------------------------------------------

fn wait_for_backend(timeout_secs: u64) {
    use std::net::TcpStream;
    use std::time::{Duration, Instant};

    let deadline = Instant::now() + Duration::from_secs(timeout_secs);

    // Brief initial pause — gives the OS time to fork the process before
    // we start hammering the connect loop.
    std::thread::sleep(Duration::from_millis(200));

    loop {
        if TcpStream::connect("127.0.0.1:8000").is_ok() {
            println!("[Clipper] Backend ready.");
            return;
        }

        if Instant::now() >= deadline {
            eprintln!(
                "[Clipper] WARNING: backend did not become ready within \
                 {timeout_secs}s — showing window anyway."
            );
            return;
        }

        std::thread::sleep(Duration::from_millis(300));
    }
}

// ---------------------------------------------------------------------------
// Phase 7 — Tauri command: save a clip to the system Downloads folder.
//
// The Python backend exports clips to ~/.clipper/clips/<transcriptId>/.
// The frontend passes the absolute clip path (received from the backend's
// clip data) and the desired filename; this command copies the file to
// ~/Downloads/<filename> without showing any file picker.
//
// Phase 11.5 (bugfix): if a file with the requested name already exists in
// Downloads, a numeric suffix is appended before the extension rather than
// silently overwriting it.  clip_01.mp4 → clip_01_1.mp4 → clip_01_2.mp4 …
//
// Returns Ok(actual_filename) so the frontend can display the name that was
// actually used (which may differ from the requested name).
//
// Invoked from the frontend as:
//   invoke('save_clip_to_downloads', { sourcePath: '...', filename: 'clip_01.mp4' })
//   → resolves to the string "clip_01.mp4" or "clip_01_1.mp4" etc.
// ---------------------------------------------------------------------------

/// Find the first non-existent path in ~/Downloads for the given filename.
/// Probes <stem>.<ext>, then <stem>_1.<ext>, <stem>_2.<ext>, and so on.
fn resolve_unique_dest(downloads: &std::path::Path, filename: &str) -> std::path::PathBuf {
    let candidate = downloads.join(filename);
    if !candidate.exists() {
        return candidate;
    }

    let file_path = std::path::Path::new(filename);
    let stem = file_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(filename);
    let ext = file_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    let mut counter: u32 = 1;
    loop {
        let new_name = if ext.is_empty() {
            format!("{}_{}", stem, counter)
        } else {
            format!("{}_{}.{}", stem, counter, ext)
        };
        let candidate = downloads.join(&new_name);
        if !candidate.exists() {
            return candidate;
        }
        counter += 1;
    }
}

#[tauri::command]
fn save_clip_to_downloads(source_path: String, filename: String) -> Result<String, String> {
    // Resolve the user's home directory cross-platform:
    //   macOS / Linux  → HOME         (e.g. /Users/kaitlin)
    //   Windows        → USERPROFILE  (e.g. C:\Users\Kaitlin)
    // We try HOME first so macOS behaviour is unchanged, then fall back to
    // USERPROFILE so Windows users can save clips.
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .map_err(|_| {
            "Could not determine your home directory. \
             Please contact support."
                .to_string()
        })?;

    let downloads = std::path::PathBuf::from(&home).join("Downloads");

    // Create the Downloads folder if it somehow doesn't exist.
    if !downloads.exists() {
        std::fs::create_dir_all(&downloads)
            .map_err(|e| format!("Could not create Downloads folder: {e}"))?;
    }

    // Resolve a unique destination — never overwrites an existing file.
    let dest = resolve_unique_dest(&downloads, &filename);
    let actual_filename = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(&filename)
        .to_string();

    std::fs::copy(&source_path, &dest)
        .map_err(|e| format!("Could not save clip to Downloads: {e}"))?;

    // Return the name actually used so the frontend can display it.
    Ok(actual_filename)
}

// ---------------------------------------------------------------------------
// Application entry point.
// ---------------------------------------------------------------------------

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let mut builder = tauri::Builder::default();

    // Register the shell plugin (required for sidecar in release builds;
    // harmless in dev builds).
    builder = builder.plugin(tauri_plugin_shell::init());

    // Register the dialog plugin so the frontend can open native OS file pickers.
    // Required for Phase 4 (path-based video selection — no file upload).
    builder = builder.plugin(tauri_plugin_dialog::init());

    // Register the updater plugin (release builds only).
    // In debug builds the plugin is not registered to avoid spurious update
    // checks during development.
    #[cfg(not(debug_assertions))]
    {
        builder = builder.plugin(tauri_plugin_updater::Builder::new().build());
    }

    builder
        .invoke_handler(tauri::generate_handler![save_clip_to_downloads])
        .setup(|app| {
            // ── 1. Spawn the backend ─────────────────────────────────────
            #[cfg(debug_assertions)]
            let killer = spawn_dev_backend();

            #[cfg(not(debug_assertions))]
            let killer = spawn_release_backend(app.handle());

            app.manage(killer);

            // ── 2. Wait for the backend to become ready ──────────────────
            // Poll TCP port 8000 until uvicorn accepts connections, then
            // show the window.  This replaces the old fixed 2-second sleep,
            // which was too short on machines where Python + ML imports take
            // several seconds to load.
            //
            // Phase 9 will replace this with a proper loading screen that
            // gives the user visual feedback while models warm up.
            wait_for_backend(60);

            // ── 3. Show the main window ──────────────────────────────────
            // The window is created `visible: false` in tauri.conf.json so
            // it does not flash before the backend is ready.
            if let Some(window) = app.get_webview_window("main") {
                // On macOS, closing the last window normally keeps the app
                // alive in the Dock.  For Clipper we want close = quit.
                let app_handle = app.handle().clone();
                window.on_window_event(move |event| {
                    if let tauri::WindowEvent::CloseRequested { .. } = event {
                        app_handle.exit(0);
                    }
                });

                window.show().ok();
            }

            // ── 4. Kick off a silent background update check ────────────
            // Only active in release builds.  Runs after the window is shown
            // so it does not delay startup.  Any errors are swallowed.
            #[cfg(not(debug_assertions))]
            {
                let handle = app.handle().clone();
                tauri::async_runtime::spawn(async move {
                    check_for_update_silently(handle).await;
                });
            }

            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Clipper")
        .run(|app_handle, event| {
            // Kill the backend whenever the app exits.
            match event {
                RunEvent::ExitRequested { .. } | RunEvent::Exit => {
                    if let Some(killer) = app_handle.try_state::<BackendKiller>() {
                        killer.kill();
                    }
                }
                _ => {}
            }
        });
}
