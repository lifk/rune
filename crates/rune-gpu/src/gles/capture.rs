//! Opt-in GLES frame capture for live TV visual & timing analysis.
//!
//! Enabled only when `RUNE_GLES_CAPTURE_PORT` is set to a TCP port (e.g. `19877`). When unset,
//! `maybe_capture_frame` is a single cached `OnceLock` check with zero GL or allocation overhead.
//! When enabled and a client connects on `127.0.0.1:<port>` (forwarded via `sdb forward`), each
//! presented frame is GPU-downscaled to 640×360 and streamed as:
//!   `[timestamp_us: u64 LE][width: u32 LE][height: u32 LE][RGBA8 pixels]`

use std::io::Write as _;
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::Instant;

use glow::HasContext as _;

pub(crate) const CAPTURE_W: i32 = 640;
pub(crate) const CAPTURE_H: i32 = 360;

struct CaptureFrame {
    timestamp_us: u64,
    rgba: Vec<u8>,
}

struct CaptureSink {
    connected: Arc<AtomicBool>,
    tx: mpsc::SyncSender<CaptureFrame>,
    start: Instant,
    fbo: Mutex<Option<(glow::NativeFramebuffer, glow::NativeTexture)>>,
}

fn capture_port() -> Option<u16> {
    static PORT: OnceLock<Option<u16>> = OnceLock::new();
    *PORT.get_or_init(|| {
        std::env::var("RUNE_GLES_CAPTURE_PORT")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .filter(|&p| p > 0)
    })
}

fn sink() -> Option<&'static CaptureSink> {
    let port = capture_port()?;
    static SINK: OnceLock<CaptureSink> = OnceLock::new();
    Some(SINK.get_or_init(|| {
        let connected = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<CaptureFrame>(4);
        let conn_flag = Arc::clone(&connected);
        std::thread::spawn(move || {
            let Ok(listener) = TcpListener::bind(("127.0.0.1", port)) else {
                return;
            };
            for stream in listener.incoming().flatten() {
                let _ = stream.set_nodelay(true);
                let mut stream = stream;
                conn_flag.store(true, Ordering::Release);
                // Drain any stale frames from before the client connected.
                while rx.try_recv().is_ok() {}
                while let Ok(frame) = rx.recv() {
                    let mut hdr = [0u8; 16];
                    hdr[0..8].copy_from_slice(&frame.timestamp_us.to_le_bytes());
                    hdr[8..12].copy_from_slice(&(CAPTURE_W as u32).to_le_bytes());
                    hdr[12..16].copy_from_slice(&(CAPTURE_H as u32).to_le_bytes());
                    if stream.write_all(&hdr).is_err() || stream.write_all(&frame.rgba).is_err() {
                        break;
                    }
                }
                conn_flag.store(false, Ordering::Release);
            }
        });
        CaptureSink {
            connected,
            tx,
            start: Instant::now(),
            fbo: Mutex::new(None),
        }
    }))
}

/// Captures a 640×360 upright RGBA snapshot of `src_fbo` (size `src_w`×`src_h`, stored with
/// WebGPU row 0 at GL row 0) if `RUNE_GLES_CAPTURE_PORT` is active and a client is connected.
pub(crate) unsafe fn maybe_capture_frame(
    gl: &glow::Context,
    src_fbo: glow::NativeFramebuffer,
    src_w: i32,
    src_h: i32,
) {
    let Some(s) = sink() else {
        return;
    };
    if !s.connected.load(Ordering::Acquire) {
        return;
    }
    let mut slot = s.fbo.lock().unwrap_or_else(|e| e.into_inner());
    let (cap_fbo, _) = match *slot {
        Some(pair) => pair,
        None => {
            let Ok(tex) = (unsafe { gl.create_texture() }) else {
                return;
            };
            let Ok(fbo) = (unsafe { gl.create_framebuffer() }) else {
                unsafe { gl.delete_texture(tex) };
                return;
            };
            unsafe {
                gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    glow::RGBA8 as i32,
                    CAPTURE_W,
                    CAPTURE_H,
                    0,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelUnpackData::Slice(None),
                );
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::LINEAR as i32);
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::LINEAR as i32);
                gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(fbo));
                gl.framebuffer_texture_2d(
                    glow::DRAW_FRAMEBUFFER,
                    glow::COLOR_ATTACHMENT0,
                    glow::TEXTURE_2D,
                    Some(tex),
                    0,
                );
                gl.bind_texture(glow::TEXTURE_2D, None);
            }
            *slot = Some((fbo, tex));
            (fbo, tex)
        }
    };
    let mut rgba = vec![0u8; (CAPTURE_W * CAPTURE_H * 4) as usize];
    unsafe {
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(src_fbo));
        gl.read_buffer(glow::COLOR_ATTACHMENT0);
        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(cap_fbo));
        // src_fbo already has WebGPU row 0 (top) at GL row 0, so a non-flipped blit produces
        // top-down RGBA rows directly for ffmpeg!
        gl.blit_framebuffer(
            0,
            0,
            src_w,
            src_h,
            0,
            0,
            CAPTURE_W,
            CAPTURE_H,
            glow::COLOR_BUFFER_BIT,
            glow::LINEAR,
        );
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(cap_fbo));
        gl.read_buffer(glow::COLOR_ATTACHMENT0);
        gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
        gl.read_pixels(
            0,
            0,
            CAPTURE_W,
            CAPTURE_H,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            glow::PixelPackData::Slice(Some(&mut rgba)),
        );
        gl.pixel_store_i32(glow::PACK_ALIGNMENT, 4);
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(src_fbo));
        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, None);
    }
    let _ = s.tx.try_send(CaptureFrame {
        timestamp_us: s.start.elapsed().as_micros() as u64,
        rgba,
    });
}
