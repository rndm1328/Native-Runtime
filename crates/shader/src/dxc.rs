//! Microsoft's DXC, loaded in-process from a chosen folder (`dxcompiler.dll` and `dxil.dll`, so
//! the validator signs the output). Discovery order:
//! 1. `VICTORY_DXC` (folder holding `dxcompiler.dll` and `dxil.dll`)
//! 2. The parent folder of `VICTORY_DXIL` (if `dxcompiler.dll` sits beside it)
//! 3. The newest Windows 10/11 SDK (`%ProgramFiles(x86)%\Windows Kits\10\bin\*\x64`)
//! 4. The newest Microsoft PIX install (`%ProgramFiles%\Microsoft PIX\*\AgilitySDK`)
//! 5. Bare `dxil.dll` / `dxcompiler.dll` on the standard Windows DLL search path (`PATH`)

use std::path::{Path, PathBuf};
use windows::core::{Interface, GUID, HSTRING, PCWSTR};
use windows::Win32::Graphics::Direct3D::Dxc::*;
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

type CreateInstance = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut core::ffi::c_void) -> windows::core::HRESULT;

fn has_dxc_pair(dir: &Path) -> bool {
    dir.join("dxil.dll").is_file() && dir.join("dxcompiler.dll").is_file()
}

fn newest_subdir_with(root: &Path, tail: &str, pred: impl Fn(&Path) -> bool) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(root)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| if tail.is_empty() { e.path() } else { e.path().join(tail) })
        .filter(|p| pred(p))
        .collect();
    dirs.sort();
    dirs.pop()
}

/// Locate a folder containing both `dxil.dll` and `dxcompiler.dll`, or `None` to fall back to `PATH`.
pub fn find_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("VICTORY_DXC").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    if let Some(dxil) = std::env::var_os("VICTORY_DXIL").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(dxil);
        let dir = if p.is_dir() { Some(p) } else { p.parent().map(Path::to_path_buf) };
        if let Some(d) = dir.filter(|d| has_dxc_pair(d)) {
            return Some(d);
        }
    }
    let pf86 = std::env::var_os("ProgramFiles(x86)")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Program Files (x86)"));
    if let Some(d) = newest_subdir_with(&pf86.join(r"Windows Kits\10\bin"), "x64", has_dxc_pair) {
        return Some(d);
    }
    let pf = std::env::var_os("ProgramFiles")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"));
    if let Some(d) = newest_subdir_with(&pf.join(r"Microsoft PIX"), "AgilitySDK", has_dxc_pair) {
        return Some(d);
    }
    None
}

fn create() -> Result<CreateInstance, String> {
    let (dxil_path, comp_path, hint) = match find_dir() {
        Some(dir) => {
            let label = dir.display().to_string();
            (dir.join("dxil.dll").into_os_string(), dir.join("dxcompiler.dll").into_os_string(), format!("in {label}"))
        }
        None => (
            std::ffi::OsString::from("dxil.dll"),
            std::ffi::OsString::from("dxcompiler.dll"),
            "on PATH (install the Windows SDK or set VICTORY_DXC to a folder containing dxcompiler.dll and dxil.dll)".into(),
        ),
    };
    unsafe {
        // dxil.dll first, so dxcompiler's own load of "dxil.dll" finds this one.
        LoadLibraryW(&HSTRING::from(dxil_path)).map_err(|e| format!("dxc: dxil.dll {hint}: {e}"))?;
        let m = LoadLibraryW(&HSTRING::from(comp_path)).map_err(|e| format!("dxc: dxcompiler.dll {hint}: {e}"))?;
        let f = GetProcAddress(m, windows::core::s!("DxcCreateInstance")).ok_or("dxc: no DxcCreateInstance")?;
        Ok(std::mem::transmute::<_, CreateInstance>(f))
    }
}

/// One compiler per thread (DXC objects are not shared between threads).
pub struct Dxc {
    c: IDxcCompiler3,
}

impl Dxc {
    pub fn new() -> Result<Dxc, String> {
        let f = create()?;
        let mut p = std::ptr::null_mut();
        unsafe { f(&CLSID_DxcCompiler, &IDxcCompiler3::IID, &mut p) }.ok().map_err(|e| format!("dxc: {e}"))?;
        Ok(Dxc { c: unsafe { IDxcCompiler3::from_raw(p) } })
    }

    /// Compile and validate; Ok(DXIL container) or Err(DXC's messages).
    pub fn compile(&self, hlsl: &str, profile: &str, args: &[&str]) -> Result<Vec<u8>, String> {
        let mut all: Vec<HSTRING> = vec!["-E".into(), "main".into(), "-T".into(), profile.into()];
        all.extend(args.iter().map(|a| HSTRING::from(*a)));
        let ptrs: Vec<PCWSTR> = all.iter().map(|h| PCWSTR(h.as_ptr())).collect();
        let buf = DxcBuffer { Ptr: hlsl.as_ptr() as _, Size: hlsl.len(), Encoding: DXC_CP_UTF8.0 };
        unsafe {
            let r: IDxcResult = self.c.Compile(&buf, Some(&ptrs), None).map_err(|e| format!("dxc: {e}"))?;
            let status = r.GetStatus().map_err(|e| e.to_string())?;
            let mut name = None;
            let mut errs: Option<IDxcBlobUtf8> = None;
            let _ = r.GetOutput(DXC_OUT_ERRORS, &mut name, &mut errs);
            let msg = errs.map(|b| String::from_utf8_lossy(std::slice::from_raw_parts(b.GetStringPointer().0, b.GetStringLength())).into_owned()).unwrap_or_default();
            if status.is_err() {
                return Err(msg);
            }
            let mut name = None;
            let mut obj: Option<IDxcBlob> = None;
            r.GetOutput(DXC_OUT_OBJECT, &mut name, &mut obj).map_err(|e| e.to_string())?;
            let obj = obj.ok_or("dxc: no object")?;
            Ok(std::slice::from_raw_parts(obj.GetBufferPointer() as *const u8, obj.GetBufferSize()).to_vec())
        }
    }
}

impl Dxc {
    /// DXC's text disassembly of a compiled container.
    pub fn disassemble(&self, obj: &[u8]) -> Result<String, String> {
        let buf = DxcBuffer { Ptr: obj.as_ptr() as _, Size: obj.len(), Encoding: 0 };
        unsafe {
            let r: IDxcResult = self.c.Disassemble(&buf).map_err(|e| format!("dxc: {e}"))?;
            let mut name = None;
            let mut t: Option<IDxcBlobUtf8> = None;
            r.GetOutput(DXC_OUT_DISASSEMBLY, &mut name, &mut t).map_err(|e| e.to_string())?;
            let t = t.ok_or("dxc: no disassembly")?;
            Ok(String::from_utf8_lossy(std::slice::from_raw_parts(t.GetStringPointer().0, t.GetStringLength())).into_owned())
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn compiles_and_validates_a_pixel_shader_and_reports_errors() {
        let d = super::Dxc::new().unwrap();
        let ok = d.compile("float4 main() : SV_Target0 { return float4(1, 0, 0, 1); }", "ps_6_6", &["-Gis", "-denorm", "ftz"]).unwrap();
        assert_eq!(&ok[..4], b"DXBC");
        assert!(d.compile("float4 main() : SV_Target0 { return nope; }", "ps_6_6", &[]).unwrap_err().contains("nope"));
    }

    #[test]
    fn newest_subdir_picks_latest_complete_dxc_pair() {
        let root = std::env::temp_dir().join(format!("victory-dxc-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let old = root.join("10.0.19041.0").join("x64");
        let mid = root.join("10.0.26100.0").join("x64");
        let incomplete = root.join("10.0.99999.0").join("x64");
        std::fs::create_dir_all(&old).unwrap();
        std::fs::create_dir_all(&mid).unwrap();
        std::fs::create_dir_all(&incomplete).unwrap();
        std::fs::write(old.join("dxil.dll"), b"").unwrap();
        std::fs::write(old.join("dxcompiler.dll"), b"").unwrap();
        std::fs::write(mid.join("dxil.dll"), b"").unwrap();
        std::fs::write(mid.join("dxcompiler.dll"), b"").unwrap();
        std::fs::write(incomplete.join("dxil.dll"), b"").unwrap();
        assert_eq!(super::newest_subdir_with(&root, "x64", super::has_dxc_pair), Some(mid));
        let _ = std::fs::remove_dir_all(&root);
    }
}
