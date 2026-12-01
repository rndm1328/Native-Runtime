//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

// Regression fixtures adapted from Belobug PR #299.
// Preserve the original scalar-count expectations on wave32 hardware.

fn pr299_scalar_probe(body: &[u32], expected: u32) {
    scalar_loop_probe(body, true, &[expected; 64], Some(32));
}

fn scalar_loop_probe(body: &[u32], wave64: bool, expected: &[u32], wave_size: Option<u32>) {
    let native = scalar_loop_program(body, wave64, expected.len() as u32);
    let p = crate::spill::build(&native).expect("IR");
    check_scalar_loop(&native, &p, expected, wave_size);
}

fn scalar_loop_program(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = body.to_vec();
    words.extend_from_slice(&[
        0x3412_1482,
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 9,
    ]);
    native_of(&words, wave64, threads)
}

fn emit_scalar_loop(
    native: &NativeProgram,
    p: &ir::Program,
    host_wave: u32,
) -> Result<HostShader, ShaderError> {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(p, native).expect("IO");
    let bytes = crate::dxbc::build(&[]);
    let container = crate::Container::parse(&bytes).expect("container");
    let previous = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let result = super::emit_with_retries(&container, native, p, &st, &io, &res);
    lower::TEST_HOST_WAVE.set(previous);
    result
}

fn scalar_loop_wave_range(shader: &HostShader) -> (u32, u32) {
    let dxil = crate::Container::parse(&shader.dxil).expect("emitted container");
    let psv = dxil.part(crate::dxbc::FourCC::PSV0).expect("PSV0").data;
    (
        u32::from_le_bytes(psv[20..24].try_into().unwrap()),
        u32::from_le_bytes(psv[24..28].try_into().unwrap()),
    )
}

fn check_scalar_loop(
    native: &NativeProgram,
    p: &ir::Program,
    expected: &[u32],
    wave_size: Option<u32>,
) {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };

    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // Exercise production selection even on CI without a physical GPU.
    let shader = emit_scalar_loop(native, p, 32).expect("production emission for a Wave32-only host");
    let range = wave_size.map_or((0, u32::MAX), |n| (n, n));
    assert_eq!(scalar_loop_wave_range(&shader), range);
    eprintln!("CPU PASS: production emission for max wave 32; PSV0 range {range:?}");

    let mut validator = match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut validator) => {
            validator.validate(&mut shader.dxil.clone()).expect("DXIL validation");
            eprintln!("CPU PASS: DXIL validation for max wave 32");
            Some(validator)
        }
        Err(error) => {
            eprintln!("CPU SKIP: DXIL validator unavailable: {error:?}");
            None
        }
    };

    if std::env::var("VICTORY_WARP").as_deref() == Ok("1") {
        eprintln!("GPU SKIP: VICTORY_WARP=1 requests a software adapter");
        return;
    }
    let host = match Host::new(false) {
        Ok(host) => host,
        Err(error) => {
            eprintln!("GPU SKIP: no eligible physical SM 6.6 adapter: {error}");
            return;
        }
    };
    let name = host.adapter_name().expect("adapter name");
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the output points at a feature structure of the specified size.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1,
            (&raw mut waves).cast(),
            size_of_val(&waves) as u32,
        )
    }
    .expect("query adapter wave capabilities");
    let max_wave = waves.WaveLaneCountMax;
    eprintln!("Adapter: {name}; max wave: {max_wave}; wave ops: {}", waves.WaveOps.as_bool());
    if !waves.WaveOps.as_bool() {
        eprintln!("GPU SKIP: the selected adapter does not support wave operations");
        return;
    }
    if wave_size == Some(32) && max_wave != 32 {
        eprintln!("GPU SKIP: the synchronized route requires a physical adapter with max wave 32");
        return;
    }
    let shader = if max_wave == 32 {
        shader
    } else {
        // These controls have no fixed host wave requirement. Use the actual
        // adapter's target for the hardware run and retain the CPU check above.
        let shader = emit_scalar_loop(native, p, max_wave).expect("production emission for the selected adapter");
        assert_eq!(scalar_loop_wave_range(&shader), range);
        if let Some(validator) = &mut validator {
            validator.validate(&mut shader.dxil.clone()).expect("DXIL validation for the selected adapter");
        }
        shader
    };

    let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];

    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(expected.len() as u32)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch");

    let got = &out[0][..expected.len()];
    eprintln!("GPU readback: {got:?}");
    assert_eq!(got, expected);
    eprintln!("GPU PASS: {name}; all {} readback dwords matched", got.len());
}

#[test]
fn pr299_divergent_scalar_loop() {
    pr299_scalar_probe(&[
        0x7E14_0300, 0x4A02_0081,
        0xBE82_0480, 0xBE86_0380,
        0x8106_8106, 0x4E02_0281,
        0x7D84_0280, 0x8882_026A,
        0x8AFE_027E, 0xBF89_FFFA,
        0x88FE_027E, 0x7E00_0206,
    ], 64);
}

#[test]
fn pr299_nested_divergent_scalar_loops() {
    pr299_scalar_probe(&[
        0x7E14_0300, 0x3602_0083,
        0x4A02_0281, 0x2C08_0084,
        0x4A08_0881, 0xBE86_0380,
        0xBE82_0480, 0xBE8C_0480,
        0x7E06_0304, 0x8106_8106,
        0x4E06_0681, 0x7D84_0680,
        0x888C_0C6A, 0x8AFE_0C7E,
        0xBF89_FFFA, 0x88FE_0C7E,
        0x4E02_0281, 0x7D84_0280,
        0x8882_026A, 0x8AFE_027E,
        0xBF89_FFF2, 0x88FE_027E,
        0x7E00_0206,
    ], 16);
}

#[test]
fn scalar_loop_control_uniform_exit() {
    scalar_loop_probe(
        &[
            0x7E14_0300, // v_mov_b32 v10, v0
            0xBE86_0380, // s_mov_b32 s6, 0
            0x8106_8106, // loop: s_add_i32 s6, s6, 1
            0xBF0A_8406, // s_cmp_lt_u32 s6, 4
            0xBF85_FFFD, // s_cbranch_scc1 loop
            0x7E00_0206, // v_mov_b32 v0, s6
        ],
        true,
        &[4; 64],
        None,
    );
}

fn vector_loop_control(shared: bool) -> Vec<u32> {
    let mut body = vec![
        0x7E14_0300, // v_mov_b32 v10, v0
        0x4A02_0081, // v_add_nc_u32 v1, 1, v0
        0x7E16_0280, // v_mov_b32 v11, 0
        0xBE82_0480, // s_mov_b64 s[2:3], 0
    ];
    if shared {
        body.extend([0xBE86_0387, 0x8106_8306]); // s6 = 7; loop: s6 += 3
    }
    body.extend([
        0x4A16_1681, // v_add_nc_u32 v11, 1, v11
        0x4E02_0281, // v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
        0x8882_026A, // s_or_b64 s[2:3], vcc, s[2:3]
        0x8AFE_027E, // s_andn2_b64 exec, exec, s[2:3]
        if shared { 0xBF89_FFF9 } else { 0xBF89_FFFA },
        0x88FE_027E,                                    // s_or_b64 exec, exec, s[2:3]
        if shared { 0x4A00_1606 } else { 0x7E00_030B }, // v0 = v11 + s6 or v11
    ]);
    body
}

#[test]
fn scalar_loop_control_divergent_vector_only() {
    let want: Vec<_> = (1..=64).collect();
    scalar_loop_probe(&vector_loop_control(false), true, &want, None);
}

#[test]
fn scalar_loop_control_shared_scalar_and_lane_local_vector() {
    let want: Vec<_> = (1..=64).map(|t| 7 + 3 * 64 + t).collect();
    scalar_loop_probe(&vector_loop_control(true), true, &want, Some(32));
}

#[test]
fn scalar_loop_control_native_wave32() {
    let body = [
        0x7E14_0300, // v_mov_b32 v10, v0
        0x4A02_0081, // v_add_nc_u32 v1, 1, v0
        0x7E16_0280, // v_mov_b32 v11, 0
        0xBE82_0380, // s_mov_b32 s2, 0
        0x4A16_1681, // loop: v_add_nc_u32 v11, 1, v11
        0x4E02_0281, // v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc_lo, 0, v1
        0x8802_026A, // s_or_b32 s2, vcc_lo, s2
        0x8A7E_027E, // s_andn2_b32 exec_lo, exec_lo, s2
        0xBF89_FFFA, // s_cbranch_execnz loop
        0x887E_027E, // s_or_b32 exec_lo, exec_lo, s2
        0x7E00_030B, // v_mov_b32 v0, v11
    ];
    let want: Vec<_> = (1..=64).collect();
    scalar_loop_probe(&body, false, &want, None);
}

#[test]
fn scalar_loop_control_inner_scalar_read_each_outer_iteration() {
    let body = [
        0x7E14_0300, // v_mov_b32 v10, v0
        0x3602_0083, // v_and_b32 v1, 3, v0
        0x4A02_0281, // v_add_nc_u32 v1, 1, v1 (outer trip count)
        0x2C08_0084, // v_lshrrev_b32 v4, 4, v0
        0x4A08_0881, // v_add_nc_u32 v4, 1, v4 (inner trip count)
        0x7E16_0280, // v_mov_b32 v11, 0
        0xBE82_0480, // s_mov_b64 s[2:3], 0
        0xBE8C_0480, // outer: s_mov_b64 s[12:13], 0
        0xBE86_0380, // s_mov_b32 s6, 0
        0x7E06_0304, // v_mov_b32 v3, v4
        0x8106_8306, // inner: s_add_i32 s6, s6, 3
        0x4E06_0681, // v_subrev_nc_u32 v3, 1, v3
        0x7D84_0680, // v_cmp_eq_u32 vcc, 0, v3
        0x888C_0C6A, // s_or_b64 s[12:13], vcc, s[12:13]
        0x8AFE_0C7E, // s_andn2_b64 exec, exec, s[12:13]
        0xBF89_FFFA, // s_cbranch_execnz inner
        0x88FE_0C7E, // s_or_b64 exec, exec, s[12:13]
        0x4A16_1606, // v_add_nc_u32 v11, s6, v11
        0x4E02_0281, // v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
        0x8882_026A, // s_or_b64 s[2:3], vcc, s[2:3]
        0x8AFE_027E, // s_andn2_b64 exec, exec, s[2:3]
        0xBF89_FFF0, // s_cbranch_execnz outer
        0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
        0x7E00_030B, // v_mov_b32 v0, v11
    ];
    // Lane 63 keeps the inner counter running four steps in every outer
    // iteration. Other lanes add that scalar only while their own EXEC bit is set.
    let want: Vec<_> = (0..64).map(|t| 12 * ((t & 3) + 1)).collect();
    scalar_loop_probe(&body, true, &want, Some(32));
}

#[test]
fn scalar_loop_control_consecutive_loops_carry_scalars_through_a_phi() {
    let body = [
        0x7E14_0300, // v_mov_b32 v10, v0
        0x4A02_0081, // v_add_nc_u32 v1, 1, v0
        0xBE86_0380, // s_mov_b32 s6, 0
        0xBE87_038B, // s_mov_b32 s7, 11
        0xBE82_0480, // s_mov_b64 s[2:3], 0
        0x8106_8106, // first loop: s6 += 1
        0x4E02_0281, // v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
        0x8882_026A, // s_or_b64 s[2:3], vcc, s[2:3]
        0x8AFE_027E, // s_andn2_b64 exec, exec, s[2:3]
        0xBF89_FFFA, // s_cbranch_execnz first loop
        0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
        0x3602_1483, // v_and_b32 v1, 3, v10
        0x4A02_0281, // v_add_nc_u32 v1, 1, v1
        0xBE82_0480, // s_mov_b64 s[2:3], 0
        0x8106_8306, // second loop: s6 += 3, starting at the first loop's result
        0x8107_8207, // s7 += 2
        0x4E02_0281, // v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
        0x8882_026A, // s_or_b64 s[2:3], vcc, s[2:3]
        0x8AFE_027E, // s_andn2_b64 exec, exec, s[2:3]
        0xBF89_FFF9, // s_cbranch_execnz second loop
        0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
        0x8106_0706, // s_add_i32 s6, s6, s7
        0x7E00_0206, // v_mov_b32 v0, s6
    ];
    let native = scalar_loop_program(&body, true, 64);
    let p = crate::spill::build(&native).expect("IR");
    let st = structure::structure(&p).expect("structure");
    let latches: Vec<_> = ir::reverse_postorder(&p.blocks)
        .into_iter()
        .filter(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz"))
        .collect();
    let &[first, second] = latches.as_slice() else {
        panic!("expected two loop latches, got {latches:?}");
    };
    let reg = ir::Reg::S(6);
    let first_result = p.blocks[first]
        .insts
        .iter()
        .find_map(|i| i.write(reg))
        .expect("first loop's s6");
    let structure::LaneExit::Branch {
        taken: second_header,
        not_taken: after_second,
        ..
    } = st.exits[second]
    else {
        panic!("expected the second loop branch");
    };
    assert!(p.blocks[second_header]
        .phis
        .iter()
        .any(|phi| phi.reg == reg && phi.args.contains(&first_result)));
    assert!(!p.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| i.reads.iter().any(|&(_, value)| value == first_result)));
    for reg in [reg, ir::Reg::S(7)] {
        let result = p.blocks[second]
            .insts
            .iter()
            .find_map(|i| i.write(reg))
            .expect("second loop scalar write");
        assert!(p.blocks[after_second].insts.iter().any(|i| i.read(reg) == Some(result)));
    }
    assert_eq!(lower::scalar_loop_latches(&p, &st), HashSet::from([first, second]));
    eprintln!("CPU PASS: two latches selected, first scalar escapes through a phi, two scalars escape the second loop");
    check_scalar_loop(&native, &p, &[64 + 3 * 4 + 11 + 2 * 4; 64], Some(32));
}

#[test]
fn scalar_loop_control_excludes_multiple_console_waves() {
    let body = vector_loop_control(true);
    for (threads, range) in [(64, (32, 32)), (128, (0, u32::MAX))] {
        let native = scalar_loop_program(&body, true, threads);
        let p = crate::spill::build(&native).expect("IR");
        let st = structure::structure(&p).expect("structure");
        assert_eq!(lower::scalar_loop_latches(&p, &st).len(), 1);
        let shader = emit_scalar_loop(&native, &p, 32).expect("production emission");
        assert_eq!(scalar_loop_wave_range(&shader), range, "group size {threads}");
    }
    eprintln!("CPU PASS: the same loop selects Wave32 for 64 threads and stays unpinned for 128 threads");
}

#[test]
fn scalar_loop_control_early_exit_cannot_enter_the_synchronized_path() {
    let body = vector_loop_control(true);
    let mut words = vec![
        0x7D88_00A0,                           // v_cmp_gt_u32 vcc, 32, v0
        0xBE8C_246A,                           // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | (body.len() + 3) as u32, // s_cbranch_execz past body and store to s_endpgm
    ];
    words.extend(body);
    let native = scalar_loop_program(&words, true, 64);
    let p = crate::spill::build(&native).expect("IR");
    let st = structure::structure(&p).expect("structure");
    assert_eq!(branches_named(&p, "s_cbranch_execz"), 1);
    assert!(lower::scalar_loop_latches(&p, &st).is_empty());
    let shader = emit_scalar_loop(&native, &p, 32).expect("production emission without synchronized latches");
    assert_eq!(scalar_loop_wave_range(&shader), (0, u32::MAX));
    eprintln!("CPU PASS: bypassing control flow excludes the synchronized route");
}

#[test]
fn scalar_loop_control_refuses_without_group_sync() {
    // group_sync() is cached per process. Use a clean libtest process to
    // exercise the actual setting without changing other tests' environment.
    const PASSED: &str = "CPU PASS: VICTORY_GROUP_SYNC=0 rejected the synchronized scalar loop";
    if super::group_sync() != 0 {
        let name = concat!(module_path!(), "::scalar_loop_control_refuses_without_group_sync");
        let test = name.split_once("::").unwrap().1;
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args(["--exact", test, "--nocapture", "--test-threads=1"])
            .env("VICTORY_GROUP_SYNC", "0")
            .output()
            .expect("run the group synchronization control");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success() && stderr.contains(PASSED), "{stdout}\n{stderr}");
        eprint!("{stderr}");
        return;
    }
    let native = scalar_loop_program(&vector_loop_control(true), true, 64);
    let p = crate::spill::build(&native).expect("IR");
    assert!(matches!(
        emit_scalar_loop(&native, &p, 32),
        Err(ShaderError::Unsupported {
            what: "a divergent loop's scalar result without group synchronization",
            ..
        })
    ));
    eprintln!("{PASSED}");
}

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
fn lowered(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> Result<HostShader, ShaderError> {
    lowered_on(native, p, wide, 32)
}

/// [`lowered`] for a host whose waves have at most `host_wave` lanes.
fn lowered_on(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
) -> Result<HostShader, ShaderError> {
    lowered_counted(native, p, wide, host_wave, false)
}

fn lowered_counted(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
    counted: bool,
) -> Result<HostShader, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower_counted(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        packing: None,
    }, counted);
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        written_root_uavs: lowered.written_root_uavs,
        written_table_uavs: lowered.written_table_uavs,
        root_indexed_views: res.root_indexed_views,
    })
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(tree[0], in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree[0]), "tree {:#x}, in a row {in_a_row:#x}", tree[0]);
    eprintln!("ran on the hardware device: the sum {:#x} of the console's tree", tree[0]);
}

/// "Some lane is left" of a mask operation as a number: an upscaler's programs wait for
/// other groups in a loop that ends when every lane saw its flag, or after enough rounds:
/// both tests become -1 or 0 and SCC of `timeout | ~waiting` ends it.
#[test]
fn some_lane_of_a_mask_is_a_number_the_whole_wave_agrees_on() {
    let native = native(&[
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7D84_0200, // v_cmp_eq_u32 vcc, s0, v1
        0x8792_7E6A, // s_and_b64 s[18:19], vcc, exec
        0x8592_80C1, // s_cselect_b64 s[18:19], -1, 0
        0xBF09_8501, // s_cmp_ge_u32 s1, 5
        0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
        0x8B92_1214, // s_orn2_b64 s[18:19], s[20:21], s[18:19]
        0x8506_8081, // s_cselect_b32 s6, 1, 0
        0x7E04_0206, // v_mov_b32 v2, s6
        0xE070_0000,
        0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    // (lane s0 waits, if there is one; s1 rounds)
    for (wait, rounds, done) in [(0, 0, 0), (37, 4, 0), (63, 4, 0), (64, 0, 1), (37, 5, 1), (64, 9, 1)] {
        let Some(out) = dispatched(&shader, &[wait, rounds]) else {
            return;
        };
        assert_eq!(out, done, "lane {wait} after {rounds} rounds");
    }
}

/// `native` for a host of 64-lane waves.
fn on_64_lanes(native: &NativeProgram, p: &ir::Program) -> HostShader {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        packing: None,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    assert_eq!(lowered.wave_size, Some(64));
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        written_root_uavs: lowered.written_root_uavs,
        written_table_uavs: lowered.written_table_uavs,
        root_indexed_views: res.root_indexed_views,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// Dword 0 of the UAV after `shader` ran with root constants `constants`; none without a
/// device that takes it.
fn dispatched(shader: &HostShader, constants: &[u32]) -> Option<u32> {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 64?): {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Constants {
            ud[u.index as usize] = constants.get(u.dword as usize).copied().unwrap_or(0);
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// The same sum inside `if (t >= s0) { ... }` on a host of 64-lane waves: the lanes below s0
/// are elsewhere, and count as +0 in the console's tree.
#[test]
fn a_sum_of_halves_where_not_every_lane_runs_on_a_wave_of_64() {
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz to the restore of EXEC
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    let wide = |h: u16| match h {
        0 => 0.0,
        h => f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13),
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    for from in [0u32, 1, 5, 31, 32, 37, 63] {
        let mut tree: Vec<u16> = (0..64u16).map(|t| if u32::from(t) < from { 0 } else { 0x3C00 + 37 * t }).collect();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| narrow(wide(c[0]) + wide(c[1]))).collect();
        }
        let Some(out) = dispatched(&shader, &[from]) else {
            return;
        };
        assert_eq!(out, u32::from(tree[0]), "lanes from {from}");
    }
}

/// The console's 16-bit wave sum where the lanes at or past s0 have left the program (a
/// thread past the end of the data): on the console they add +0, and after each step of the
/// tree they hold their run's partial sum all the same. On a host of 64-lane waves (AMD) the
/// lanes that are here read each partner run's sum from a lane of it that is here.
#[test]
fn a_sum_of_halves_where_lanes_have_left_is_the_consoles_tree_bit_for_bit() {
    let mut words = vec![
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: the lanes below s0 stay
        0, // s_cbranch_execz to the end (filled in below)
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    // past every word after it, to the program's end
    words[1] = 0xBF88_0000 | (words.len() as u32 - 2);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 64).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let wide = |h: u16| {
        if h == 0 {
            0.0
        } else {
            f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13)
        }
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = false;
    for stay in [64u32, 63, 40, 33, 32, 17, 5, 1] {
        let terms: Vec<u16> = (0..64u32)
            .map(|t| if t < stay { (0x3C00 + 37 * t) as u16 } else { 0 })
            .collect();
        let mut tree = terms.clone();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        let Some(got) = on_the_card(&shader, [stay, 0]) else {
            return;
        };
        ran = true;
        // (the high half is lane 0's term's: zero)
        assert_eq!(got, u32::from(tree[0]), "{stay} lanes stay: got {got:#x}, the console's tree {:#x}", tree[0]);
    }
    if ran {
        eprintln!("ran on the hardware device: the console's tree with lanes gone, in every case");
    }
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `VICTORY_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    whole_uav(shader, constants, 1).map(|out| out[0])
}

/// As [`on_the_card`], and gives the first `dwords` dwords of the UAV.
fn whole_uav(shader: &HostShader, constants: [u32; 2], dwords: u32) -> Option<Vec<u32>> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0].clone())
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// A dispatch counted in threads: of the last group only the lanes below the
/// count store (after DexNom/VIctory bc3cd4b0).
#[test]
fn the_lanes_past_a_count_of_threads_do_not_run() {
    // Each lane that runs adds 1 to counter[local x].
    let native = native(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7e04_0281, // v_mov_b32 v2, 1
        0xe0c8_1000, 0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let shader = lowered_counted(&native, &p, &HashSet::new(), 64, true).unwrap();
    let limit = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .unwrap();
    assert_eq!((limit.slot, limit.dword), (0, 64));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    for count in [0u32, 1, 7, 63, 64, 65, 74, 77, 127, 128] {
        let mut constants = vec![0; shader.user_data_dwords() as usize];
        constants[limit.index as usize] = count;
        let result = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(constants))],
                views: &[View::RawUav(68)],
                samplers: &[],
                groups: [2, 1, 1],
            })
            .unwrap();
        let active = if count == 0 { 128 } else { count };
        for (i, &word) in result[0].iter().enumerate().take(64) {
            let i = i as u32;
            assert_eq!(word, u32::from(i < active) + u32::from(i + 64 < active), "count {count}, word {i}");
        }
    }
}

/// The prefix of wave totals the console's structure builder computes: each console
/// wave of a 256-thread group writes its total (10 + its index) to LDS, then, under
/// `if (id >> 6 != 0)`, loops over the totals of the waves before it with lanes leaving at their
/// own wave's index, reading the running sum's first lane (`v_readfirstlane`) every iteration.
/// (The total is read from the wave's last lane first, as the builder's scan does: a read
/// across the two host waves, which makes them exchange.)
/// The condition and the sum are the same in every lane of a console wave, so each host wave
/// takes its own first lane; before, the read was refused ("a first-lane read where not every
/// lane runs"), which kept the builder off on 32-lane GPUs. Every thread stores the sum of the
/// waves before its own: 0, 10, 10 + 11, 10 + 11 + 12.
fn wave_prefix_program(lane_dependent: bool) -> NativeProgram {
    let lds_address = if lane_dependent {
        0x3410_0082 // v_lshlrev_b32 v8, 2, v0
    } else {
        0x7E10_0210 // v_mov_b32 v8, s16
    };
    let words = [
        0x2C0E_0086, // v_lshrrev_b32 v7, 6, v0             (the console wave's index)
        0x3410_0E82, // v_lshlrev_b32 v8, 2, v7
        0x4A12_0E8A, // v_add_nc_u32 v9, 10, v7
        0xD760_0013,
        0x0201_7F09, // v_readlane_b32 s19, v9, 63   (the wave's last lane: the other host wave)
        0x7E12_0213, // v_mov_b32 v9, s19
        0xD834_0000,
        0x0000_0908, // ds_write_b32 v8, v9
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x7E10_0280, // v_mov_b32 v8, 0
        0xBE80_047E, // s_mov_b64 s[0:1], exec
        0x7DAA_0E80, // v_cmpx_ne_u32 0, v7
        0xBF88_0011, // s_cbranch_execz END
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0xBE92_0380, // s_mov_b32 s18, 0
        0xBE91_0380, // s_mov_b32 s17, 0
        0xBF82_0002, // s_branch BODY
        0x87FE_0614, // LOOPTOP: s_and_b64 exec, s[20:21], s[6:7]
        0x7E22_0508, // v_readfirstlane_b32 s17, v8
        0x8F10_8212, // BODY: s_lshl_b32 s16, s18, 2
        0x8112_8112, // s_add_i32 s18, s18, 1
        lds_address, // LDS address for the next subtotal
        0xD8D8_0000,
        0x0800_0008, // ds_read_b32 v8, v8
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A10_1011, // v_add_nc_u32 v8, s17, v8
        0xBE94_047E, // s_mov_b64 s[20:21], exec
        0x7DA4_0E12, // v_cmpx_eq_u32 s18, v7
        0x8A86_7E06, // s_andn2_b64 s[6:7], s[6:7], exec
        0xBF85_FFF3, // s_cbranch_scc1 LOOPTOP
        0xBEFE_0400, // END: s_mov_b64 exec, s[0:1]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE070_1000,
        0x8002_0801, // buffer_store_dword v8, v1, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, true, 256);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 2 << 15; // 1 KiB covers the lane-varying address as well.
    }
    native
}

#[test]
fn a_first_lane_read_of_a_wave_alike_sum_under_a_wave_alike_loop() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };

    let native = wave_prefix_program(false);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(
        p.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "v_readfirstlane_b32")
    );
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
        eprintln!("DXIL validator accepted the wave32 prefix shader");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the output has the layout and size required by OPTIONS1.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1,
            (&raw mut waves).cast(),
            size_of_val(&waves) as u32,
        )
    }.expect("query wave capabilities");
    if !(waves.WaveLaneCountMin..=waves.WaveLaneCountMax).contains(&32) {
        eprintln!("the device does not support wave32; hardware dispatch skipped");
        return;
    }
    let (root, pso) = host.compute_pipeline(&shader).expect("wave32 prefix pipeline");
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(256)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    let expected = |t: u32| (0..(t >> 6)).map(|w| 10 + w).sum::<u32>();
    let got: Vec<u32> = (0..256).map(|t| out[0][t]).collect();
    for t in 0..256u32 {
        assert_eq!(got[t as usize], expected(t), "thread {t}: {got:?}");
    }
    eprintln!("ran on the hardware device: every console wave got the sum of the waves before it");
}

#[test]
fn a_lane_dependent_prefix_cannot_take_its_own_first_lane() {
    let native = wave_prefix_program(true);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let Err(error) = lowered(&native, &p, &HashSet::new()) else {
        panic!("the two host waves may read different subtotals");
    };
    assert!(error.to_string().contains("a first-lane read where not every lane runs"), "{error}");
}

/// A wave64 program of 128 threads (two console waves) that leaves early when no lane of its
/// wave is below s0, as the console's compiler does when the end of the program is too far for
/// a branch: `s_cbranch_execnz` over a far jump to the end. `extra` are words that go into the
/// far jump's block before it, and `work_at_end` puts an instruction between the jump's target
/// and the end of the program. Then the gate: every thread stores 1, or 2 when some lane of its
/// console wave that is still running has the thread number s1 (the lanes that fail a test).
fn far_early_out(extra: &[u32], work_at_end: bool) -> NativeProgram {
    let gate = [
        0x7D84_0001, // v_cmp_eq_u32 vcc, s1, v0
        0xBE90_106A, // s_bcnt1_i32_b64 s16, vcc
        0xBF06_8010, // s_cmp_eq_u32 s16, 0
        0x8511_8281, // s_cselect_b32 s17, 1, 2
        0x7E02_0211, // v_mov_b32 v1, s17
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 1 << 8 | 2, // buffer_store_dword v1, v2, s[8:11], 0 offen
    ];
    let jump = [
        0xBE8E_1F00, // s_getpc_b64 s[14:15]
        0x800E_FF0E,
        4 * (4 + gate.len() as u32), // s_add_u32 s14, s14, the way to the end
        0x820F_800F, // s_addc_u32 s15, s15, 0
        0xBE80_200E, // s_setpc_b64 s[14:15]
    ];
    let mut words = vec![
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF89_0000 | (extra.len() + jump.len()) as u32, // s_cbranch_execnz over the jump
    ];
    words.extend_from_slice(extra);
    words.extend_from_slice(&jump);
    words.extend_from_slice(&gate);
    if work_at_end {
        words.push(0x7E06_0281); // v_mov_b32 v3, 1
    }
    native_of(&words, true, 128)
}

fn branches_named(p: &ir::Program, name: &str) -> usize {
    p.blocks.iter().filter(|b| b.insts.last().is_some_and(|i| i.name() == name)).count()
}

/// What the gate of [`far_early_out`] stores in each of 128 threads.
fn gate_expected(below: u32, failing: u32) -> Vec<u32> {
    (0..128u32)
        .map(|t| {
            let some_fail = failing < below && failing / 64 == t / 64;
            match (t < below, some_fail) {
                (false, _) => 0,
                (true, false) => 1,
                (true, true) => 2,
            }
        })
        .collect()
}

#[test]
fn a_far_early_out_is_left_out_and_the_gate_counts_the_lanes_of_both_halves() {
    let native = far_early_out(&[], false);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(branches_named(&p, "s_cbranch_execnz"), 1);
    lower::take_needs();
    let kept = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&kept, Err(ShaderError::Unsupported { what, .. }) if what.ends_with("where not every lane runs")),
        "{:?}",
        kept.err()
    );
    for (name, form) in [("early-outs", ir::without_early_outs(&p)), ("skips", ir::without_skips(&p, false))] {
        let form = form.unwrap_or_else(|| panic!("without {name}: the far early-out stays"));
        assert_eq!(branches_named(&form, "s_cbranch_execnz"), 0, "without {name}");
    }
    let form = ir::without_early_outs(&p).expect("left out");
    let shader = lowered(&native, &form, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (threads below s0 are in bounds; the one thread s1 fails the test) A failing thread of the
    // upper half gives 2 to the lower half's threads as well, and a failing thread out of
    // bounds counts for nothing
    for (below, failing) in [(128u32, 40u32), (128, 100), (128, 63), (40, 50), (40, 10), (33, 32), (1, 0), (0, 5)] {
        let Some(got) = whole_uav(&shader, [below, failing], 128) else { return };
        assert_eq!(got, gate_expected(below, failing), "{below} threads in bounds, thread {failing} fails");
    }
    eprintln!("ran on the hardware device: the gate's count over both halves of each console wave");
}

#[test]
fn a_far_jump_that_does_work_is_not_an_early_out() {
    // work in the jump's block, and work between the jump's target and the end
    for (name, native) in [
        ("work in the jump", far_early_out(&[0xBE94_0385], false)), // s_mov_b32 s20, 5
        ("work at the target", far_early_out(&[], true)),
    ] {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        assert_eq!(branches_named(&p, "s_cbranch_execnz"), 1, "{name}");
        assert!(ir::without_early_outs(&p).is_none(), "{name}");
        assert!(ir::without_skips(&p, false).is_none(), "{name}");
        assert!(ir::without_skips(&p, true).is_none(), "{name}");
    }
}

/// `if (t < s0) { park s[20:21]; if (s1 == 0) {..} else {..}; take it back }` and a read of
/// s[20:21] after the join, as the console's compiler leaves a parked scalar across an inner
/// branch. `then` is the inner branch's first arm; the second one leaves the parked scalar alone.
fn parked_across_an_inner_branch(then: u32) -> ir::Program {
    let body = [
        0xBE96_0414, // s_mov_b64 s[22:23], s[20:21]
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0002, // s_cbranch_scc1 to the second arm
        then,
        0xBF82_0001, // s_branch to the join
        0xBE98_0382, // s_mov_b32 s24, 2
        0xBE94_0416, // s_mov_b64 s[20:21], s[22:23]
    ];
    let mut words = vec![
        0xBE94_0406, // s_mov_b64 s[20:21], s[6:7]
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | body.len() as u32, // s_cbranch_execz past the body
    ];
    words.extend_from_slice(&body);
    words.extend_from_slice(&[
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E02_0214, // v_mov_b32 v1, s20
    ]);
    let native = native(&words);
    ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build")
}

#[test]
fn a_skip_whose_parked_scalars_pass_an_inner_branch_unchanged_is_left_out() {
    let p = parked_across_an_inner_branch(0xBE96_0314); // s_mov_b32 s22, s20
    assert_eq!(branches_named(&p, "s_cbranch_execz"), 1);
    // (s22 comes back through a phi of the inner join whose two arguments are copies of one
    // value: only `deep` follows it)
    assert!(ir::without_skips(&p, false).is_none());
    let deep = ir::without_skips(&p, true).expect("left out");
    assert_eq!(branches_named(&deep, "s_cbranch_execz"), 0);
}

#[test]
fn a_skip_whose_parked_scalar_an_inner_branch_changes_is_kept() {
    let p = parked_across_an_inner_branch(0xBE96_0387); // s_mov_b32 s22, 7
    assert_eq!(branches_named(&p, "s_cbranch_execz"), 1);
    assert!(ir::without_skips(&p, false).is_none());
    assert!(ir::without_skips(&p, true).is_none());
}

/// `v_writelane_b32 vN, sX, K`.
fn writelane(n: u32, x: u32, lane: u32) -> Vec<u32> {
    vec![0xD761_0000 | n, (128 + lane) << 9 | x]
}

/// `v_readlane_b32 sX, vN, K`.
fn readlane(x: u32, n: u32, lane: u32) -> Vec<u32> {
    vec![0xD760_0000 | x, (128 + lane) << 9 | (256 + n)]
}

fn parked(words: &[Vec<u32>]) -> ir::Program {
    let native = native(&words.concat());
    ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build")
}

fn instructions<'a>(p: &'a ir::Program, name: &str) -> Vec<&'a ir::Inst> {
    p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == name).collect()
}

fn regs<T>(of: &[(ir::Reg, T)]) -> Vec<ir::Reg> {
    of.iter().map(|r| r.0).collect()
}

#[test]
fn a_pair_parked_in_lanes_that_hold_other_scalars_elsewhere_moves_as_a_pair() {
    // s[20:21] goes into lanes 4 and 5 of v10 and comes back into s[22:23]; later lane 4
    // holds s30 for a while: no lane of the two is the pair's alone
    let p = parked(&[
        writelane(10, 20, 4),
        writelane(10, 21, 5),
        vec![0x7E04_0281], // v_mov_b32 v2, 1
        readlane(22, 10, 4),
        readlane(23, 10, 5),
        writelane(10, 30, 4),
        readlane(31, 10, 4),
    ]);
    let wide = instructions(&p, "s_mov_b64");
    let [save, restore] = wide[..] else { panic!("one pair save and one pair restore: {} moves", wide.len()) };
    assert_eq!(regs(&save.reads), [ir::Reg::S(20), ir::Reg::S(21)]);
    assert_eq!(regs(&restore.writes), [ir::Reg::S(22), ir::Reg::S(23)]);
    assert_eq!(regs(&restore.reads), regs(&save.writes));
    // the single scalar has its own lane register, not the pair's
    let narrow = instructions(&p, "s_mov_b32");
    let lone_save = narrow.iter().find(|i| regs(&i.reads) == [ir::Reg::S(30)]).expect("the save of s30");
    let lone_restore = narrow.iter().find(|i| regs(&i.writes) == [ir::Reg::S(31)]).expect("the restore into s31");
    assert_eq!(regs(&lone_restore.reads), regs(&lone_save.writes));
    assert!(regs(&lone_save.writes).iter().all(|r| !regs(&save.writes).contains(r)));
}

#[test]
fn a_parked_pair_another_save_or_restore_shares_stays_two_scalars() {
    let cases = [
        (
            "a lone restore of the lane",
            vec![
                writelane(10, 20, 4),
                writelane(10, 21, 5),
                readlane(22, 10, 4),
                readlane(23, 10, 5),
                readlane(24, 10, 4),
            ],
        ),
        (
            "another save of the lane on one path to the restore",
            vec![
                writelane(10, 20, 4),
                writelane(10, 21, 5),
                vec![0xBF06_8001, 0xBF85_0002], // s_cmp_eq_u32 s1, 0 and s_cbranch_scc1 over the save
                writelane(10, 30, 4),
                readlane(22, 10, 4),
                readlane(23, 10, 5),
            ],
        ),
    ];
    for (name, words) in cases {
        let p = parked(&words);
        assert!(instructions(&p, "s_mov_b64").is_empty(), "{name}");
        assert!(!instructions(&p, "s_mov_b32").is_empty(), "{name}");
    }
}

/// A spilled 64-thread wave64 compute program in a partial final group
/// (`partial`, `USER_DISPATCH_THREADS_X`), as the structure builder's Box
/// rehydration kernels are: it reads `s_bcnt1_i32_b64(exec)` on entry,
/// takes a whole-wave OR of `1 << (lane >> 1)` (which crosses the 32-lane
/// halves), and stores `(count, or)` at `uav[lane * 2..+2]` for every lane.
///
/// On a host of 32-lane waves it must run as two host waves (waves of 32,
/// so the pipeline is made: NVIDIA refuses `WaveSize(64)`), and both must
/// stay alive for the barriers of the halves' exchange while the lanes past
/// the limit count for nothing and store nothing (adapted from
/// fxceless/victory-fork#646's test).
#[test]
fn partial_dispatch_with_a_cross_half_wave_op_runs_in_32_lane_waves() {
    let mut words = vec![
        // Read descriptor-table offset (user_data 16) from spilled table s[0:1] + 0.
        0x8703_FF01,
        0x0000_00FF, // s_and_b32 s3, s1, 0xff
        0xBE82_0300, // s_mov_b32 s2, s0
        0x3D << 26 | 4 << 6 | 1,
        125 << 25, // s_load_dword s4, s[2:3], 0
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBE86_107E, // s_bcnt1_i32_b64 s6, exec
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x3402_0083, // v_lshlrev_b32 v1, 3, v0 (lane * 8 bytes)
        0x7E04_0206, // v_mov_b32 v2, s6 (popcnt(exec))
        0x7E06_0207, // v_mov_b32 v3, s7 (wave OR)
        0x38 << 26 | 0x1D << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 2 << 8 | 1, // buffer_store_dwordx2 v[2:3], v1, s[8:11], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 16,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 16,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = crate::spill::build(&native).expect("spill::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(
        &lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            packing: None,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.unwrap_or_else(|e| panic!("lower: {e}"));
    // NVIDIA (32 lanes) refuses WaveSize(64): the program must not keep the console's.
    assert_eq!(lowered.wave_size, Some(32), "the partial program kept 64-lane waves");
    let limit = *lowered
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .expect("USER_DISPATCH_THREADS_X");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        written_root_uavs: lowered.written_root_uavs,
        written_table_uavs: lowered.written_table_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).unwrap_or_else(|e| panic!("DXIL validation: {e}"));
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    if !host.runs_wave32() {
        eprintln!("the device does not support wave32; hardware dispatch skipped");
        return;
    }
    let (root, pso) = host.compute_pipeline(&shader).expect("the host makes the 32-lane pipeline");
    for (count, active, expected_or) in [(45u32, 45usize, 0x007F_FFFFu32), (1, 1, 1), (33, 33, 0x1_FFFF), (0, 64, u32::MAX)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        ud[limit.index as usize] = count;
        let out = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(128)],
                samplers: &[],
                groups: [1, 1, 1],
            })
            .unwrap_or_else(|e| panic!("dispatch (count {count}): {e}"));
        for lane in 0..64 {
            let got = (out[0][lane * 2], out[0][lane * 2 + 1]);
            let want = if lane < active { (active as u32, expected_or) } else { (0, 0) };
            assert_eq!(got, want, "count {count}, lane {lane}");
        }
    }
    eprintln!("ran on the hardware device: partial counts 45, 1, 33, 0 exact in 32-lane waves");
}

/// One console wave of 64 threads with 512 bytes of LDS. The threads clear
/// the flag, then the threads below s0 raise it and read it back inside
/// their branch. Every thread stores the final flag plus one at its own
/// UAV offset. `second` adds another write in the branch after the read.
fn flag_program(second: Option<u32>) -> NativeProgram {
    let mut body = vec![
        0x7E12_0280, // v_mov_b32 v9, 0
    ];
    body.extend_from_slice(&ds(DS_WRITE_B32, 0, 9, 9)); // ds_write_b32 v9, v9
    let mut branch = vec![0x7E04_0281]; // v_mov_b32 v2, 1
    branch.extend_from_slice(&ds(DS_WRITE_B32, 0, 9, 2)); // ds_write_b32 v9, v2
    // (a scalar exit from the branch makes it blocks of their own, which only its lanes run)
    let mut rest = ds(DS_READ_B32, 3, 9, 0).to_vec(); // ds_read_b32 v3, v9
    if let Some(k) = second {
        rest.push(0x7E0C_02FF); // v_mov_b32 v6, lit
        rest.push(k);
        rest.extend_from_slice(&ds(DS_WRITE_B32, 0, 9, 6)); // ds_write_b32 v9, v6
    }
    branch.extend_from_slice(&[
        0xBF07_8001,                       // s_cmp_lg_u32 s1, 0
        0xBF85_0000 | rest.len() as u32, // s_cbranch_scc1 past the rest
    ]);
    branch.extend_from_slice(&rest);
    body.extend_from_slice(&[
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | branch.len() as u32, // s_cbranch_execz past the branch
    ]);
    body.extend_from_slice(&branch);
    body.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    body.extend_from_slice(&ds(DS_READ_B32, 5, 9, 0)); // ds_read_b32 v5, v9
    body.extend_from_slice(&[
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 1, // buffer_store_dword v5, v1, s[8:11], 0 offen
    ]);
    let mut native = native(&body);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    native
}

/// DS `op vdst, addr, data0` at offset 0.
const fn ds(op: u8, vdst: u8, addr: u8, data0: u8) -> [u32; 2] {
    [0x36 << 26 | (op as u32) << 18, (vdst as u32) << 24 | (data0 as u32) << 8 | addr as u32]
}

const DS_WRITE_B32: u8 = 0x0D;
const DS_READ_B32: u8 = 0x36;

/// The wave size `native` lowers to on a host of 32-lane waves.
fn flag_wave(native: &NativeProgram) -> Option<u32> {
    let p = crate::spill::build(native).expect("build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        packing: None,
    });
    lower::TEST_HOST_WAVE.set(was);
    lowered.expect("lower").wave_size
}

#[test]
fn a_branch_that_only_raises_an_lds_flag_runs_in_waves_of_32() {
    // a read that misses the other host wave's write changes nothing the branch leaves behind
    assert_eq!(flag_wave(&flag_program(None)), Some(32));
    // after the read the branch writes the flag again, with the same constant
    assert_eq!(flag_wave(&flag_program(Some(1))), Some(32));
}

#[test]
fn a_branch_that_writes_lds_two_different_values_keeps_64_lanes() {
    // a second value after the read: what the flag ends up holding depends on what was read
    assert_eq!(flag_wave(&flag_program(Some(2))), Some(64));
}

#[test]
fn both_host_waves_observe_the_lds_flag_after_the_join() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };

    let native = flag_program(Some(1));
    let p = crate::spill::build(&native).expect("build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut validator) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut dxil = shader.dxil.clone();
        validator.validate(&mut dxil).expect("validate the split wave shader");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware adapter, skipping flag dispatches");
        return;
    };
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the output points at a feature structure of the specified size.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1,
            (&raw mut waves).cast(),
            size_of_val(&waves) as u32,
        )
    }
    .expect("query host wave sizes");
    if !waves.WaveOps.as_bool() || waves.WaveLaneCountMax != 32 {
        eprintln!("not a 32-lane host, skipping flag dispatches");
        return;
    }
    let (root, pso) = host.compute_pipeline(&shader).expect("create the split wave pipeline");
    for active in [0, 1, 31, 32, 33, 63, 64] {
        // Exercise both sides of the branch's scalar skip.
        for skip in [0, 1] {
            let mut ud = vec![0; shader.user_data_dwords() as usize];
            for u in &shader.user_data {
                if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
                    ud[u.index as usize] = [active, skip][d as usize];
                }
            }
            let out = host
                .dispatch(&root, &pso, &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                })
                .expect("dispatch the split wave pipeline");
            assert_eq!(out[0], [1 + u32::from(active != 0); 64], "{active} active lanes, skip {skip}");
        }
    }
    eprintln!("all 14 flag dispatches passed on a 32-lane hardware adapter");
}

/// `ds_bpermute_b32` in a console wave of 64 reads within the lane's own 32-lane half: GFX10
/// permutes the two halves on their own (LLVM's `supportsWaveWideBPermute`, Mesa ACO's
/// `emit_bpermute`). Lane t names lane t ^ 33, in the other half, and reads lane t ^ 1. Run on
/// 64-lane and 32-lane host waves alike; before, the first read t ^ 33 and the second refused.
#[test]
fn a_backward_permute_reads_within_the_lanes_half() {
    let body = [
        0x3A08_00A1, // v_xor_b32 v4, 33, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0xDACC_0000,
        0x0200_0004, // ds_bpermute_b32 v2, v4, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ];
    let mut ran = Vec::new();
    for threads in [64, 128] {
        let native = native_of(&body, true, threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        for host_wave in [64, 32] {
            let shader = lowered_on(&native, &p, &HashSet::new(), host_wave)
                .unwrap_or_else(|e| panic!("{threads} threads, host waves of {host_wave}: {e:?}"));
            if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
                v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
            }
            let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(out) = whole_uav(&shader, [0, 0], threads) {
                let want: Vec<u32> = (0..threads).map(|t| t ^ 1).collect();
                assert_eq!(out, want, "{threads} threads, host waves of {host_wave}");
                ran.push((threads, host_wave));
            }
        }
    }
    eprintln!("ran on the hardware device (threads, host wave): {ran:?}");
}

/// The two halves of a console mask keep their bit positions after a divergent branch.
#[test]
fn a_branch_mask_preserves_both_words_on_the_host() {
    let body = [
        0x7D88_0085, // v_cmp_gt_u32 vcc, 5, v0: bits 0..4
        0xBE82_046A, // s_mov_b64 s[2:3], vcc
        0x7D86_0001, // v_cmp_le_u32 vcc, s1, v0: lanes at or above the threshold
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0002, // s_cbranch_execz -> join
        0x7D88_00B7, // v_cmp_gt_u32 vcc, 55, v0: add active lanes below 55
        0x8882_026A, // s_or_b64 s[2:3], vcc, s[2:3]
        0x88FE_047E, // join: s_or_b64 exec, exec, s[4:5]
        0x7E08_0202, // v_mov_b32 v4, s2
        0x7E0A_0203, // v_mov_b32 v5, s3
        0x3412_0083, // v_lshlrev_b32 v9, 3, v0
        0xE070_1000, 0x8002_0409, // buffer_store_dword v4, v9, s[8:11], 0 offen
        0xE070_1004, 0x8002_0509, // buffer_store_dword v5, v9, s[8:11], 0 offen offset:4
    ];
    let native = native(&body);
    let p = crate::spill::build(&native).expect("IR");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("IO");
    let container = crate::Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no hardware device with SM 6.6; skipped");
        return;
    };
    let (wave, _) = host.translation_caps().expect("host wave capabilities");
    if wave < 32 {
        eprintln!("this fixture needs at least 32 lanes per host wave; skipped");
        return;
    }
    let was = lower::TEST_HOST_WAVE.replace(Some(wave));
    let result = super::emit_with_retries(&container, &native, &p, &st, &io, &res);
    lower::TEST_HOST_WAVE.set(was);
    let shader = result.expect("translation");
    let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
    for (threshold, expected) in [
        (0, [u32::MAX, 0x007f_ffff]), // all lanes enter
        (32, [0x0000_001f, 0x007f_ffff]), // only the upper half enters
        (48, [0x0000_001f, 0x007f_0000]), // only the top 16 enter
        (64, [0x0000_001f, 0]), // no lanes enter; the old mask survives
    ] {
        let mut ud = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if (u.root, u.slot, u.dword) == (RootType::Constants, 0, 1) {
                ud[u.index as usize] = threshold;
            }
        }
        let out = host.dispatch(&root, &pso, &Dispatch {
            roots: vec![(0, Root::Constants(ud))],
            views: &[View::RawUav(128)],
            samplers: &[],
            groups: [1, 1, 1],
        }).expect("dispatch");
        for (lane, pair) in out[0][..128].chunks_exact(2).enumerate() {
            assert_eq!(pair, expected, "threshold {threshold}, lane {lane}");
        }
    }
    eprintln!("{:?}: wave{wave}; four thresholds, both words correct in all 64 lanes", host.adapter_name());
}

/// Two console lanes per host lane (`VICTORY_WAVE_TWO_PER_LANE`; ported from our kyty-pairs
/// 398542da, whose card test against the interpreter this is, on WARP with the expected values
/// written out by hand). 128 threads (two console waves), console lane `L = t & 63` in v10: a
/// mask read as a number (`s_bcnt1` of a compare), `v_readlane` of a lane in the upper half,
/// `v_readfirstlane` with EXEC only in the upper half of wave 0; then with lane 37 out of EXEC:
/// DPP `row_shr:1` writing rows 2 and 3 only (a source outside EXEC or its row leaves the lane as
/// it was), DPP8 pair swaps (a source outside EXEC reads 0), `ds_bpermute_b32` of lane `L + 33`
/// (each half permutes on its own; a source outside EXEC gives 0) and `v_mbcnt` of EXEC. Seven
/// columns of 128 dwords. (Registers moved off the UAV descriptor in s[8:11].)
#[test]
fn cross_lane_code_with_two_console_lanes_per_host_lane_runs_as_the_console() {
    let body = [
        0x3420_0082, // v_lshlrev_b32 v16, 2, v0
        0x3614_00BF, // v_and_b32 v10, 63, v0
        0x7E12_02FF,
        0x0000_FFFF, // v_mov_b32 v9, 0xffff
        0x7E16_02FF,
        0x0000_FFFF, // v_mov_b32 v11, 0xffff
        0x7E18_02FF,
        0x0000_FFFF, // v_mov_b32 v12, 0xffff
        0x7E1E_02FF,
        0x0000_FFFF, // v_mov_b32 v15, 0xffff
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE96_106A, // s_bcnt1_i32_b64 s22, vcc
        0x7E0C_0216, // v_mov_b32 v6, s22
        0xD760_0017,
        0x0001_5B00, // v_readlane_b32 s23, v0, 45
        0x7E0E_0217, // v_mov_b32 v7, s23
        0xBE94_047E, // s_mov_b64 s[20:21], exec
        0x7DA6_00B2, // v_cmpx_le_u32 exec, 50, v0
        0x7E30_0500, // v_readfirstlane_b32 s24, v0
        0xBEFE_0414, // s_mov_b64 exec, s[20:21]
        0x7E10_0218, // v_mov_b32 v8, s24
        0x7DAA_14A5, // v_cmpx_ne_u32 exec, 37, v10
        0x7E12_02FA,
        0xCF01_1100, // v_mov_b32_dpp v9, v0 row_shr:1 row_mask:0xc bank_mask:0xf
        0x7E16_02E9,
        0xDE54_C100, // v_mov_b32_dpp8 v11, v0 dpp8:[1,0,3,2,5,4,7,6]
        0x4A1A_14A1, // v_add_nc_u32 v13, 33, v10
        0x361A_1ABF, // v_and_b32 v13, 63, v13
        0x341A_1A82, // v_lshlrev_b32 v13, 2, v13
        0xDACC_0000,
        0x0C00_000D, // ds_bpermute_b32 v12, v13, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD765_000F,
        0x0001_007E, // v_mbcnt_lo_u32_b32 v15, exec_lo, 0
        0xD766_000F,
        0x0002_1E7F, // v_mbcnt_hi_u32_b32 v15, exec_hi, v15
        0xBEFE_0414, // s_mov_b64 exec, s[20:21]
        0xE070_1000,
        0x8002_0610, // buffer_store_dword v6, v16, s[8:11], 0 offen
        0xE070_1200,
        0x8002_0710, // ... v7 offset:0x200
        0xE070_1400,
        0x8002_0810, // ... v8 offset:0x400
        0xE070_1600,
        0x8002_0910, // ... v9 offset:0x600
        0xE070_1800,
        0x8002_0B10, // ... v11 offset:0x800
        0xE070_1A00,
        0x8002_0C10, // ... v12 offset:0xa00
        0xE070_1C00,
        0x8002_0F10, // ... v15 offset:0xc00
    ];
    let mut want = Vec::new();
    for column in 0..7 {
        for t in 0..128u32 {
            let (w, l) = (t >> 6, t & 63);
            let keep = 0xFFFF;
            want.push(match column {
                0 => if w == 0 { 40 } else { 0 },
                1 => 64 * w + 45,
                2 => if w == 0 { 50 } else { 64 },
                3 if l < 32 || l == 37 || l & 15 == 0 || l == 38 => keep,
                3 => 64 * w + l - 1,
                4 if l == 37 => keep,
                4 if l == 36 => 0,
                4 => 64 * w + (l ^ 1),
                5 if l == 37 => keep,
                5 => match (l & 32) | (l + 1) & 31 {
                    37 => 0,
                    s => 64 * w + s,
                },
                _ if l == 37 => keep,
                _ => if l < 37 { l } else { l - 1 },
            });
        }
    }
    let native = native_of(&body, true, 128);
    let p = crate::spill::build(&native).expect("IR");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("IO");
    let bytes = crate::dxbc::build(&[]);
    let container = crate::Container::parse(&bytes).expect("container");
    let previous = lower::TEST_HOST_WAVE.replace(Some(32));
    let shader = super::with_two_per_lane_asked(2, || super::emit_with_retries(&container, &native, &p, &st, &io, &res));
    lower::TEST_HOST_WAVE.set(previous);
    let shader = shader.expect("translates for a 32-lane host");
    assert!(lower::TPL_USED.get(), "not translated with two console lanes per host lane");
    assert_eq!(scalar_loop_wave_range(&shader), (32, 32), "a 32-lane program");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // WARP only: never the card.
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; not run");
        return;
    };
    // WARP refuses a pipeline that declares WaveSize(32) (as `valu_tests` notes); the run
    // against `want` was made on the card (kyty-pairs, scratch\kpairs\FINDINGS.md).
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("WARP: compute_pipeline skipped ({e})");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(&root, &pso, &Dispatch {
            roots: vec![(0, Root::Constants(ud))],
            views: &[View::RawUav(want.len() as u32)],
            samplers: &[],
            groups: [1, 1, 1],
        })
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    for (k, (&got, &w)) in out[0].iter().zip(&want).enumerate() {
        assert_eq!(got, w, "column {} thread {}", k / 128, k % 128);
    }
    eprintln!("two console lanes per host lane: ran on WARP as the console runs it");
}

// ported from Belobug/VIctory-Belobug-AMD a023216a (GPL-3.0-or-later)
/// `VICTORY_CONSOLE_THREAD_TICKETS`: console lanes in a 2-D or 3-D group of more than one host
/// wave. Each thread computes its flat id f from v0..v2, reads lane 0's (`v_readlane`, so the
/// program gets console lanes) and adds that + 1 to dword f. As on the console, every dword gets
/// exactly one add, of 1 + its wave's first id. A GPU may fill such a group in 2 x 2 quads, where
/// rounding a host wave's first flat id down to the wave size gave two waves the same ids;
/// 10 x 10, 12 x 12 and 24 x 8 end in a partial wave. Console waves of 32 and 64 on host waves of
/// their size, and console waves of 64 on host waves of 32. Every program lowers and validates;
/// it runs where the device takes it (`card`: the hardware device, else WARP, which refuses a
/// fixed wave size and so skips).
fn console_threads_of_multidimensional_groups(card: bool) {
    let was = super::TEST_TICKETS.replace(true);
    let mut ran = Vec::new();
    for (wave64, host_wave) in [(false, 32), (true, 64), (true, 32)] {
        let w: u32 = if wave64 { 64 } else { 32 };
        for threads in [[w, 2, 1], [32, 2, 2], [10, 10, 1], [12, 12, 1], [24, 8, 1]] {
            let [x, y, _] = threads;
            let n: u32 = threads.iter().product();
            let body = [
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0xD569_0005,
                0x0001_FF01,
                x, // v_mul_lo_u32 v5, v1, X
                0xD569_0006,
                0x0001_FF02,
                x * y,       // v_mul_lo_u32 v6, v2, XY
                0x4A08_0B00, // v_add_nc_u32 v4, v0, v5
                0x4A08_0D04, // v_add_nc_u32 v4, v4, v6
                0xD760_000C,
                0x0001_0104, // v_readlane_b32 s12, v4, 0
                0x7E04_020C, // v_mov_b32 v2, s12
                0x4A04_0481, // v_add_nc_u32 v2, 1, v2
                0x3406_0882, // v_lshlrev_b32 v3, 2, v4
                0xE0C8_1000,
                0x8002_0203, // buffer_atomic_add v2, v3, s[8:11], 0 offen
            ];
            let mut native = native_of(&body, wave64, 1);
            // (thread ids x, y and z in v0..v2)
            native.io = StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1 | 2 << 11,
                threads,
            });
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let what = format!("console wave{w}, host waves of {host_wave}, {threads:?}");
            let shader = lowered_on(&native, &p, &HashSet::new(), host_wave)
                .unwrap_or_else(|e| panic!("{what}: {e:?}"));
            if let Ok(mut v) =
                validator::Validator::load(validator::Validator::default_path().as_deref())
            {
                v.validate(&mut shader.dxil.clone())
                    .expect("DXIL validation failed");
            }
            let _one = super::valu_tests::ONE_AT_A_TIME
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let out = if card { whole_uav(&shader, [0, 0], n) } else { whole_uav_warp(&shader, n) };
            if let Some(out) = out {
                let want: Vec<u32> = (0..n).map(|t| 1 + (t & !(w - 1))).collect();
                assert_eq!(out, want, "{what}");
                ran.push(what);
            }
        }
    }
    super::TEST_TICKETS.set(was);
    eprintln!("ran: {ran:#?}");
}

#[test]
fn console_threads_of_multidimensional_groups_are_one_each_on_warp() {
    console_threads_of_multidimensional_groups(false);
}

/// The same on the hardware device (the card: run alone, when it is free).
#[test]
#[ignore]
fn console_threads_of_multidimensional_groups_are_one_each_on_the_card() {
    console_threads_of_multidimensional_groups(true);
}

/// [`whole_uav`] on WARP; None (and a line) where WARP does not take the program.
fn whole_uav_warp(shader: &HostShader, dwords: u32) -> Option<Vec<u32>> {
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("WARP does not take this program (a fixed wave size); not run");
        return None;
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("WARP: dispatch failed: {e}"));
    Some(out[0].clone())
}

/// (lane G) The step budget ([`super::step_budget`]) on WARP: nested per-lane loops whose trip
/// counts come from user data (s0 outer, s1 inner). 3 x 5 runs to its end (15 in every lane);
/// 200 x 200, each loop under its own cap but 40,000 steps together, stops at a budget of 10,000
/// (the thread returns before its store: 0); counts of 0 (2^32 trips each, a count that would
/// never end) stop the same way. Without the budget the program has no counter of its own.
#[test]
fn a_thread_stops_at_its_step_budget_however_its_loops_nest() {
    let body = [
        0x7E14_0300, // v_mov_b32 v10, v0
        0x7E02_0200, // v_mov_b32 v1, s0 (outer trip count)
        0x7E08_0201, // v_mov_b32 v4, s1 (inner trip count)
        0x7E16_0280, // v_mov_b32 v11, 0
        0xBE82_0380, // s_mov_b32 s2, 0
        0xBE8C_0380, // outer: s_mov_b32 s12, 0
        0x7E06_0304, // v_mov_b32 v3, v4
        0x4A16_1681, // inner: v_add_nc_u32 v11, 1, v11
        0x4E06_0681, // v_subrev_nc_u32 v3, 1, v3
        0x7D84_0680, // v_cmp_eq_u32 vcc_lo, 0, v3
        0x880C_0C6A, // s_or_b32 s12, vcc_lo, s12
        0x8A7E_0C7E, // s_andn2_b32 exec_lo, exec_lo, s12
        0xBF89_FFFA, // s_cbranch_execnz inner
        0x887E_0C7E, // s_or_b32 exec_lo, exec_lo, s12
        0x4E02_0281, // v_subrev_nc_u32 v1, 1, v1
        0x7D84_0280, // v_cmp_eq_u32 vcc_lo, 0, v1
        0x8802_026A, // s_or_b32 s2, vcc_lo, s2
        0x8A7E_027E, // s_andn2_b32 exec_lo, exec_lo, s2
        0xBF89_FFF2, // s_cbranch_execnz outer
        0x887E_027E, // s_or_b32 exec_lo, exec_lo, s2
        0x7E00_030B, // v_mov_b32 v0, v11
    ];
    let native = scalar_loop_program(&body, false, 32);
    let p = crate::spill::build(&native).expect("IR");
    let made = |budget: u32| {
        let was = super::TEST_STEP_BUDGET.replace(Some(budget));
        let s = emit_scalar_loop(&native, &p, 32).expect("lowers");
        super::TEST_STEP_BUDGET.set(was);
        s
    };
    let (plain, shader) = (made(0), made(10_000));
    assert_ne!(plain.dxil, shader.dxil, "the budget is in the program");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; skipped");
        return;
    };
    let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
    for (outer, inner, want) in [(3u32, 5u32, 15u32), (200, 200, 0), (0, 0, 0)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if (u.root, u.slot) == (RootType::Constants, 0) && u.dword < 2 {
                ud[u.index as usize] = [outer, inner][u.dword as usize];
            }
        }
        let started = std::time::Instant::now();
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch { roots: vec![(0, Root::Constants(ud))], views: &[View::RawUav(32)], samplers: &[], groups: [1, 1, 1] },
            )
            .expect("dispatch");
        eprintln!("{outer} x {inner}: {:?} in {:?}", &out[0][..4], started.elapsed());
        assert_eq!(&out[0][..32], &[want; 32][..], "{outer} x {inner}");
    }
}

/// (lane I2) A console wave64 program on a host of 32-lane waves: the translator keeps words
/// of its own after the program's LDS (`halves`, the exchange, tickets, the group form). The
/// program's accesses are bounded by its own allocation, never the array with those words (run
/// 16/17: CS_CalcRasterClassificationListCounts, 3,300 bytes, cleared 4,096 and wrote into the
/// translator's words; its counts came out as other data). Every LDS place of the program's
/// accesses is a constant inside its 128 dwords or a pick of the address's dword below 128.
#[test]
fn a_wave64_programs_lds_accesses_never_reach_the_translators_words() {
    let mut body = vec![
        0xD765_0007,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v7, -1, 0 (lanes across halves: the translator keeps words)
        0xD766_0007,
        0x0002_0EC1, // v_mbcnt_hi_u32_b32 v7, -1, v7
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x4A04_02FF,
        0x0000_0200, // v_add_nc_u32 v2, 0x200, v1 (past the 512 bytes)
        0x4A06_00FF,
        0x0000_0064, // v_add_nc_u32 v3, 100, v0
        0x7E08_02FF,
        0x0000_03E7, // v_mov_b32 v4, 999
    ];
    body.extend_from_slice(&ds(DS_WRITE_B32, 0, 1, 3)); // ds_write_b32 v1, v3
    body.extend_from_slice(&ds(DS_WRITE_B32, 0, 2, 4)); // ds_write_b32 v2, v4 (past: dropped)
    body.extend_from_slice(&[0xBF8C_C07F]);
    body.extend_from_slice(&ds(DS_READ_B32, 5, 1, 0)); // ds_read_b32 v5, v1
    body.extend_from_slice(&ds(DS_READ_B32, 6, 2, 0)); // ds_read_b32 v6, v2 (past: 0)
    body.extend_from_slice(&[0xBF8C_C07F, 0x4A00_0D05]);
    let mut native = scalar_loop_program(&body, true, 128);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let built = super::intersect_tests::build_compute_shader(&native);
    lower::TEST_HOST_WAVE.set(was);
    let shader = built.expect("lowers").0;
    let Ok(dxc) = ::shader::dxc::Dxc::new() else {
        eprintln!("no dxc; the program's form not checked");
        return;
    };
    let dis = dxc.disassemble(&shader.dxil).expect("disassembles");
    let decl = dis.lines().find(|l| l.starts_with("@lds") || l.contains("@lds = ")).unwrap_or_default().to_string();
    let words: u32 = decl.split('[').nth(1).and_then(|s| s.split(" x").next()).and_then(|s| s.trim().parse().ok()).unwrap_or(0);
    assert!(words > 128, "the translator keeps words after the program's 128: {decl}");
    let def = |v: &str| dis.lines().find(|l| l.trim_start().starts_with(&format!("{v} = "))).unwrap_or_default().to_string();
    let mut places = 0;
    for l in dis.lines().filter(|l| l.contains("getelementptr") && l.contains("@lds")) {
        let index = l.rsplit("i32 ").next().unwrap().trim_end_matches(|c: char| !c.is_ascii_alphanumeric()).to_string();
        if let Ok(k) = index.parse::<u32>() {
            // (the translator's own words are constants at 128 and up: not the program's)
            if k >= 128 {
                continue;
            }
            places += 1;
            continue;
        }
        let pick = def(&index);
        if !pick.contains(" select i1 ") {
            // (the translator's own places, picked otherwise, are not the program's accesses)
            continue;
        }
        places += 1;
        let cond = pick.split("select i1 ").nth(1).unwrap().split(',').next().unwrap().trim().to_string();
        assert!(def(&cond).contains("icmp ult") && def(&cond).trim_end().ends_with(", 128"), "bounded by the program's 128 dwords, not the array's {words}: {}", def(&cond));
    }
    assert!(places >= 2, "{places} LDS places of the program's");
}

/// (lane G) No LDS access leaves the group's LDS whatever its address: with 512 bytes of LDS,
/// each of 64 threads (two console waves) writes 100 + id at 4 x id and 999 at 512 + 4 x id (past the end: dropped),
/// then reads both (past the end: 0) and stores their sum, 100 + id, on WARP.
#[test]
fn an_lds_access_past_the_programs_lds_reads_0_and_writes_nothing() {
    let mut body = vec![
        0x7E14_0300, // v_mov_b32 v10, v0 (the store's thread index)
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x4A04_02FF,
        0x0000_0200, // v_add_nc_u32 v2, 0x200, v1 (past the 512 bytes)
        0x4A06_00FF,
        0x0000_0064, // v_add_nc_u32 v3, 100, v0
        0x7E08_02FF,
        0x0000_03E7, // v_mov_b32 v4, 999
    ];
    body.extend_from_slice(&ds(DS_WRITE_B32, 0, 1, 3)); // ds_write_b32 v1, v3
    body.extend_from_slice(&ds(DS_WRITE_B32, 0, 2, 4)); // ds_write_b32 v2, v4 (dropped)
    body.extend_from_slice(&[0xBF8C_C07F]); // s_waitcnt lgkmcnt(0) (each thread reads its own dwords)
    body.extend_from_slice(&ds(DS_READ_B32, 5, 1, 0)); // ds_read_b32 v5, v1
    body.extend_from_slice(&ds(DS_READ_B32, 6, 2, 0)); // ds_read_b32 v6, v2 (0)
    body.extend_from_slice(&[0xBF8C_C07F, 0x4A00_0D05]); // s_waitcnt; v_add_nc_u32 v0, v5, v6
    let mut native = scalar_loop_program(&body, false, 64);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    let shader = super::intersect_tests::build_compute_shader(&native).expect("lowers").0;
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => v.validate(&mut shader.dxil.clone()).expect("DXIL validation"),
        Err(e) => eprintln!("no validator: {e:?}"),
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; skipped");
        return;
    };
    let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(&root, &pso, &Dispatch { roots: vec![(0, Root::Constants(ud))], views: &[View::RawUav(64)], samplers: &[], groups: [1, 1, 1] })
        .expect("dispatch");
    let want: Vec<u32> = (0..64).map(|t| 100 + t).collect();
    assert_eq!(&out[0][..64], &want[..]);
    // WARP drops such accesses itself (unbounded, the test above passes there too): the program
    // must not rely on it. Every LDS place is a constant inside the 128 dwords, or a pick of
    // the address's dword where it is below 128 and 0 where not.
    let Ok(dxc) = ::shader::dxc::Dxc::new() else {
        eprintln!("no dxc; the program's form not checked");
        return;
    };
    let dis = dxc.disassemble(&shader.dxil).expect("disassembles");
    let def = |v: &str| dis.lines().find(|l| l.trim_start().starts_with(&format!("{v} = "))).unwrap_or_default().to_string();
    let mut places = 0;
    for l in dis.lines().filter(|l| l.contains("getelementptr") && l.contains("@lds")) {
        places += 1;
        let index = l.rsplit("i32 ").next().unwrap().trim_end_matches(|c: char| !c.is_ascii_alphanumeric()).to_string();
        if let Ok(k) = index.parse::<u32>() {
            assert!(k < 128, "a constant place past the LDS: {l}");
            continue;
        }
        let pick = def(&index);
        assert!(pick.contains(" select i1 ") && pick.trim_end().ends_with("i32 0"), "an LDS place not picked: {l} <- {pick}");
        let cond = pick.split("select i1 ").nth(1).unwrap().split(',').next().unwrap().trim().to_string();
        assert!(def(&cond).contains("icmp ult") && def(&cond).trim_end().ends_with(", 128"), "picked by {}", def(&cond));
    }
    assert!(places >= 2, "{places} LDS places");
}

/// Native SM 6.6 `half` lowering (`rdna::F16`): verifies DXIL validation, native `half`
/// IR emission (no `f16_nearest` emulation), and bit-exact RTNE on the hardware card for
/// midpoint ties, tie-to-even, overflow to infinity, subnormal preservation, signed zero,
/// and true fused 1-rounding `v_fma_f16` / `v_pk_fma_f16`.
#[test]
fn native_f16_alu_matches_console_rtne_on_card() {
    let lit = |vreg: u32, val: u32| -> [u32; 2] { [0x7E00_02FF | (vreg << 17), val] };
    // VOP3 helper: op(10) in bits 16..25, vdst in 0..7; word1: src0(0..8), src1(9..17), src2(18..26).
    let vop3 = |op: u32, dst: u32, s0: u32, s1: u32, s2: u32| -> [u32; 2] {
        [0xD400_0000 | (op << 16) | dst, s0 | (s1 << 9) | (s2 << 18)]
    };
    let mut words: Vec<u32> = Vec::new();
    // 0: v_add_f16 0x3C03 + 0x4000 -> 0x4202 (midpoint tie rounds up to even)
    words.extend(lit(1, 0x3C03));
    words.extend(lit(2, 0x4000));
    words.push(0x6400_0501 | (10 << 17)); // v_add_f16 v10, v1, v2
    // 1: v_add_f16 0x3C01 + 0x4000 -> 0x4200 (midpoint tie rounds down to even)
    words.extend(lit(1, 0x3C01));
    words.push(0x6400_0501 | (11 << 17)); // v_add_f16 v11, v1, v2
    // 2: v_add_f16 0x7BFF + 0x4C00 -> 0x7C00 (65504 + 16 overflows to +inf)
    words.extend(lit(1, 0x7BFF));
    words.extend(lit(2, 0x4C00));
    words.push(0x6400_0501 | (12 << 17)); // v_add_f16 v12, v1, v2
    // 3: v_add_f16 0x0001 + 0x0001 -> 0x0002 (subnormal preserved)
    words.extend(lit(1, 0x0001));
    words.extend(lit(2, 0x0001));
    words.push(0x6400_0501 | (13 << 17)); // v_add_f16 v13, v1, v2
    // 4: v_add_f16 0x8000 + 0x8000 -> 0x8000 (signed zero preserved)
    words.extend(lit(1, 0x8000));
    words.extend(lit(2, 0x8000));
    words.push(0x6400_0501 | (14 << 17)); // v_add_f16 v14, v1, v2
    // 5: v_fma_f16 (1+2^-10)*(1-2^-11) + (-1.0) = 2^-11 - 2^-21 = 0x0FFE (true fused witness; unfused -> 0x0000)
    //    VOP3 v_fma_f16 = op 843 = 0x34B (GFX10)
    words.extend(lit(1, 0x3C01));
    words.extend(lit(2, 0x3BFF));
    words.extend(lit(3, 0xBC00));
    words.extend(vop3(0x34B, 15, 256 + 1, 256 + 2, 256 + 3));
    // 6: v_pk_fma_f16 packed two lanes:
    //    lo: 0x3C01 * 0x3BFF + 0xBC00 = 0x0FFE (fused cancel; unfused -> 0x0000)
    //    hi: 0x5C00 * 0x5C00 + 0xF400 = 256*256 - 16384 = 49152 = 0x7A00 (fused overflow-cancel; unfused -> +inf)
    //    VOP3P v_pk_fma_f16 = op 0x0E (0xCC00_0000 | (0x0E << 16) | opsel_hi=7<<7 | dst)
    words.extend(lit(4, 0x5C00_3C01));
    words.extend(lit(5, 0x5C00_3BFF));
    words.extend(lit(6, 0xF400_BC00));
    words.extend([
        0xCC0E_0000 | (1 << 14) | 16, // v_pk_fma_f16 v16, v4, v5, v6 (opsel_hi=0b111: w0[14] & w1[27:28])
        (256 + 4) | ((256 + 5) << 9) | ((256 + 6) << 18) | (0b11 << 27),
    ]);
    // Store v10..v16 into UAV buffer at byte offsets 0..24.
    for (idx, reg) in (10u32..=16).enumerate() {
        words.extend([
            (0x38 << 26) | (0x1C << 18) | (idx as u32 * 4),
            (0x80 << 24) | (2 << 16) | (reg << 8),
        ]);
    }
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let was = lower::TEST_RDNA.replace(Some(super::rdna::ALL));
    let shader = lowered(&native, &p, &HashSet::new());
    lower::TEST_RDNA.set(was);
    let shader = shader.expect("lower with rdna::F16");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    if let Ok(dxc) = ::shader::dxc::Dxc::new() {
        let dis = dxc.disassemble(&shader.dxil).expect("disassemble");
        assert!(dis.contains("fadd half"), "expected native fadd half");
        assert!(dis.contains("dx.op.tertiary.f16"), "expected native tertiary.f16 FMad");
        assert!(!dis.contains("legacyF32ToF16"), "expected zero legacyF32ToF16 fallback");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; skipped card check");
        return;
    };
    let (root, pso) = host.compute_pipeline(&shader).expect("compute_pipeline");
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(8)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch");
    assert_eq!(out[0][0] & 0xFFFF, 0x4202, "tie up to even");
    assert_eq!(out[0][1] & 0xFFFF, 0x4200, "tie down to even");
    assert_eq!(out[0][2] & 0xFFFF, 0x7C00, "overflow to +inf");
    assert_eq!(out[0][3] & 0xFFFF, 0x0002, "subnormal preserved");
    assert_eq!(out[0][4] & 0xFFFF, 0x8000, "signed zero preserved");
    assert_eq!(out[0][5] & 0xFFFF, 0x0FFE, "true fused v_fma_f16");
    assert_eq!(out[0][6], 0x7A00_0FFE, "true fused v_pk_fma_f16 (fused cancel + overflow-cancel)");
}
