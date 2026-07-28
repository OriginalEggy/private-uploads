// Prevents an extra console window from appearing on Windows in release.
// DO NOT REMOVE.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    clipper_lib::run()
}
