//! XSpeechSynthesizer, written from public Windows gaming API documentation, in its PC form:
//! Windows' own speech synthesizer (WinRT Windows.Media.SpeechSynthesis). The voices are the
//! PC's installed ones, and a stream is the synthesized speech as WAV bytes, which the game
//! plays as its narration. Runtime interface 3e241977/d722b373 (exe: SYSTEM-SLOTS.md, X-485,
//! X-486). The voice information's fields are read where the game copies them
//! (description, display name, gender u32 at +0x10, voice id, language).
//!
//! Every WinRT call runs on a short-lived thread of ours in the multithreaded apartment, so
//! the game's threads keep whatever COM apartment they choose. Only plain bytes and strings
//! cross back.

use super::c_void;
use std::ffi::{CStr, CString};
use windows::core::HSTRING;
use windows::Media::SpeechSynthesis::SpeechSynthesizer;
use windows::Storage::Streams::DataReader;
use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_MULTITHREADED};

const S_OK: i32 = 0;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const E_FAIL: i32 = 0x8000_4005u32 as i32;
const E_NOT_SUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;

static STREAMS: host::Counter = host::Counter::new("sys: speech streams synthesized (Windows' speech synthesizer)");
static FAILED: host::Counter = host::Counter::new("sys: speech synthesis refused by Windows (named in the log)");

/// Run `f` on a thread of ours in the multithreaded apartment.
fn on_winrt<T: Send>(f: impl FnOnce() -> windows::core::Result<T> + Send) -> windows::core::Result<T> {
    std::thread::scope(|s| {
        s.spawn(|| {
            let init = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
            let r = f();
            if init.is_ok() {
                unsafe { CoUninitialize() };
            }
            r
        })
        .join()
        .unwrap()
    })
}

struct Synth {
    /// The voice asked for by id (None: Windows' default voice).
    voice: Option<String>,
}

struct Stream {
    wav: Vec<u8>,
}

#[repr(C)]
pub(crate) struct VoiceInfo {
    description: *const i8,
    display_name: *const i8,
    gender: u32,
    voice_id: *const i8,
    language: *const i8,
}

pub(crate) type VoiceCallback = unsafe extern "system" fn(*const VoiceInfo, *mut c_void) -> bool;

fn text(s: windows::core::Result<HSTRING>) -> CString {
    CString::new(s.map(|h| h.to_string()).unwrap_or_default().replace('\0', "")).unwrap()
}

// Slot 8: XSpeechSynthesizerEnumerateInstalledVoices(context, callback).
pub(crate) unsafe extern "system" fn enumerate_voices(_this: usize, ctx: *mut c_void, cb: Option<VoiceCallback>) -> i32 {
    let Some(cb) = cb else { return E_INVALIDARG };
    let voices = on_winrt(|| {
        let all = SpeechSynthesizer::AllVoices()?;
        let mut v = Vec::new();
        for x in &all {
            v.push((text(x.Description()), text(x.DisplayName()), x.Gender().map_or(0, |g| g.0 as u32), text(x.Id()), text(x.Language())));
        }
        Ok(v)
    });
    let voices = match voices {
        Ok(v) => v,
        Err(e) => {
            host::log!("sys: the PC's speech voices could not be listed: {e}");
            FAILED.hit();
            return E_FAIL;
        }
    };
    for (d, n, g, id, l) in &voices {
        let info = VoiceInfo { description: d.as_ptr(), display_name: n.as_ptr(), gender: *g, voice_id: id.as_ptr(), language: l.as_ptr() };
        if !cb(&info, ctx) {
            break;
        }
    }
    S_OK
}

// Slot 9: XSpeechSynthesizerCreate(out synthesizer).
pub(crate) unsafe extern "system" fn create(_this: usize, out: *mut usize) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    *out = Box::into_raw(Box::new(Synth { voice: None })) as usize;
    S_OK
}
// Slot 10: XSpeechSynthesizerCloseHandle(synthesizer).
pub(crate) unsafe extern "system" fn close(_this: usize, h: usize) -> i32 {
    if h != 0 {
        drop(Box::from_raw(h as *mut Synth));
    }
    S_OK
}
// Slot 11: XSpeechSynthesizerSetDefaultVoice(synthesizer).
pub(crate) unsafe extern "system" fn set_default_voice(_this: usize, h: usize) -> i32 {
    match (h as *mut Synth).as_mut() {
        Some(s) => {
            s.voice = None;
            S_OK
        }
        None => E_INVALIDARG,
    }
}
// Slot 12: XSpeechSynthesizerSetCustomVoice(synthesizer, voice id).
pub(crate) unsafe extern "system" fn set_custom_voice(_this: usize, h: usize, id: *const i8) -> i32 {
    match ((h as *mut Synth).as_mut(), id.is_null()) {
        (Some(s), false) => {
            s.voice = Some(CStr::from_ptr(id).to_string_lossy().into_owned());
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

fn synthesize(voice: Option<String>, input: String, ssml: bool) -> windows::core::Result<Vec<u8>> {
    on_winrt(move || {
        let s = SpeechSynthesizer::new()?;
        if let Some(id) = voice {
            if let Some(v) = (&SpeechSynthesizer::AllVoices()?).into_iter().find(|v| v.Id().is_ok_and(|x| x.to_string() == id)) {
                s.SetVoice(&v)?;
            }
        }
        let h = HSTRING::from(input);
        let stream = if ssml { s.SynthesizeSsmlToStreamAsync(&h)?.join()? } else { s.SynthesizeTextToStreamAsync(&h)?.join()? };
        let size = stream.Size()? as u32;
        let r = DataReader::CreateDataReader(&stream.GetInputStreamAt(0)?)?;
        r.LoadAsync(size)?.join()?;
        let mut wav = vec![0u8; size as usize];
        r.ReadBytes(&mut wav)?;
        Ok(wav)
    })
}

unsafe fn make_stream(h: usize, input: *const i8, out: *mut usize, ssml: bool) -> i32 {
    let (Some(s), false, false) = ((h as *const Synth).as_ref(), input.is_null(), out.is_null()) else { return E_INVALIDARG };
    let input = CStr::from_ptr(input).to_string_lossy().into_owned();
    match synthesize(s.voice.clone(), input, ssml) {
        Ok(wav) => {
            STREAMS.hit();
            *out = Box::into_raw(Box::new(Stream { wav })) as usize;
            S_OK
        }
        Err(e) => {
            if FAILED.hit() <= 4 {
                host::log!("sys: Windows' speech synthesizer refused a stream: {e}");
            }
            e.code().0
        }
    }
}

// Slot 13: XSpeechSynthesizerCreateStreamFromText(synthesizer, text, out stream).
pub(crate) unsafe extern "system" fn stream_from_text(_this: usize, h: usize, t: *const i8, out: *mut usize) -> i32 {
    make_stream(h, t, out, false)
}
// Slot 21: XSpeechSynthesizerCreateStreamFromSsml(synthesizer, ssml, out stream).
pub(crate) unsafe extern "system" fn stream_from_ssml(_this: usize, h: usize, t: *const i8, out: *mut usize) -> i32 {
    make_stream(h, t, out, true)
}
// Slot 14: XSpeechSynthesizerCloseStreamHandle(stream).
pub(crate) unsafe extern "system" fn close_stream(_this: usize, s: usize) -> i32 {
    if s != 0 {
        drop(Box::from_raw(s as *mut Stream));
    }
    S_OK
}
// Slot 15: XSpeechSynthesizerGetStreamDataSize(stream, out size).
pub(crate) unsafe extern "system" fn stream_size(_this: usize, s: usize, out: *mut usize) -> i32 {
    match ((s as *const Stream).as_ref(), out.is_null()) {
        (Some(s), false) => {
            *out = s.wav.len();
            S_OK
        }
        _ => E_INVALIDARG,
    }
}
// Slot 16: XSpeechSynthesizerGetStreamData(stream, buffer size, buffer, out used).
pub(crate) unsafe extern "system" fn stream_data(_this: usize, s: usize, size: usize, buf: *mut u8, used: *mut usize) -> i32 {
    let Some(s) = (s as *const Stream).as_ref() else { return E_INVALIDARG };
    if !used.is_null() {
        *used = s.wav.len();
    }
    if buf.is_null() || size < s.wav.len() {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    std::ptr::copy_nonoverlapping(s.wav.as_ptr(), buf, s.wav.len());
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    static VOICES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    unsafe extern "system" fn note(i: *const VoiceInfo, _: *mut c_void) -> bool {
        VOICES.lock().unwrap().push(CStr::from_ptr((*i).voice_id).to_string_lossy().into_owned());
        true
    }

    /// The PC's voices are listed and a sentence becomes WAV bytes (a RIFF header), through
    /// the same calls the game makes. Skipped, saying so, on a PC with no voices installed.
    #[test]
    fn a_sentence_becomes_speech() {
        unsafe {
            assert_eq!(enumerate_voices(0, std::ptr::null_mut(), Some(note)), S_OK);
            let voices = VOICES.lock().unwrap().clone();
            if voices.is_empty() {
                println!("skipped: no speech voices on this PC");
                return;
            }
            let mut h = 0;
            assert_eq!(create(0, &mut h), S_OK);
            let id = CString::new(voices[0].clone()).unwrap();
            assert_eq!(set_custom_voice(0, h, id.as_ptr()), S_OK);
            let t = CString::new("Press A to continue.").unwrap();
            let mut s = 0;
            assert_eq!(stream_from_text(0, h, t.as_ptr(), &mut s), S_OK);
            let mut n = 0;
            assert_eq!(stream_size(0, s, &mut n), S_OK);
            assert!(n > 44, "more than a WAV header: {n}");
            let mut b = vec![0u8; n];
            let mut used = 0;
            assert_eq!(stream_data(0, s, 4, b.as_mut_ptr(), &mut used), E_NOT_SUFFICIENT_BUFFER);
            assert_eq!(stream_data(0, s, n, b.as_mut_ptr(), &mut used), S_OK);
            assert_eq!(&b[..4], b"RIFF");
            assert_eq!(close_stream(0, s), S_OK);
            assert_eq!(close(0, h), S_OK);
        }
    }
}
