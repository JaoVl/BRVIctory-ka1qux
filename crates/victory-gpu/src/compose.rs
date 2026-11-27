//! A present of two planes (the Series S profile): the title shows its scene
//! in plane 0 (1920x1080) and everything drawn over it (the start screen,
//! the intro, loading screens, the HUD) in plane 1 (3840x2160, with alpha),
//! and the console's display hardware puts the second over the first. The
//! present showed plane 0 alone: no menus, no HUD. Here a compute pass puts
//! plane 1, filtered down to plane 0's size, over plane 0 into a texture of
//! our own, which is shown in its place. Plane 1 is taken as premultiplied
//! (colour plus the scene times one minus its alpha), as display planes are.
//! `VICTORY_PLANES=0`: plane 0 alone, as before.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::host::transition;

/// Whether a second plane is put over the first.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLANES").is_none_or(|v| v != "0"))
}

const SOURCE: &str = r#"
#define RS "RootFlags(0), DescriptorTable(SRV(t0, numDescriptors = 2), UAV(u0)), StaticSampler(s0, filter = FILTER_MIN_MAG_MIP_LINEAR, addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP)"
Texture2D<float4> scene : register(t0);
Texture2D<float4> over : register(t1);
RWTexture2D<float4> shown : register(u0);
SamplerState linear_clamp : register(s0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    shown.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float4 s = scene.Load(int3(at.xy, 0));
    float4 o = over.SampleLevel(linear_clamp, (float2(at.xy) + 0.5) / float2(w, h), 0);
    shown[at.xy] = float4(o.rgb + s.rgb * (1.0 - o.a), 1.0);
}
"#;

/// Sets of three views (scene, plane 1, ours), used in turn.
const SLOTS: u32 = 64;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    step: u32,
    next: AtomicU32,
    /// Our texture, its size; kept as a copy source between presents.
    out: Mutex<Option<(ID3D12Resource, u32, u32)>>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(device: &ID3D12Device) -> windows::core::Result<Pass> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            s!("planes"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    let bytes = |b: &ID3DBlob| {
        // SAFETY: the blob's own bytes.
        unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()) }.to_vec()
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            tracing::warn!("planes: {}", String::from_utf8_lossy(&bytes(&errors)));
        }
        return Err(e);
    }
    let code = bytes(&code.ok_or_else(windows::core::Error::empty)?);
    // SAFETY: the root signature is inside the shader; plain creations.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        })?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let views = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: SLOTS * 3,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        Ok(Pass { root, pso, views, step: device.GetDescriptorHandleIncrementSize(kind), next: AtomicU32::new(0), out: Mutex::new(None) })
    }
}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| match make(device) {
        Ok(p) => {
            tracing::info!("planes: a present's second plane (menus, HUD) is put over the first (VICTORY_PLANES=0: the first alone)");
            Some(p)
        }
        Err(e) => {
            tracing::warn!(error = %e, "planes: no pass; the first plane alone is shown");
            None
        }
    })
    .as_ref()
}

/// A format a view can read: a typeless one as its unsigned normalized form.
fn readable(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        f => f,
    }
}

/// Records on `list` plane `over` (in state `over_state`) put over `scene`
/// (in `scene_state`), both left in their states; the texture of ours it
/// went into, of the scene's size and in the copy-source state, or `None`
/// (nothing recorded).
pub(crate) fn record(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    scene: &ID3D12Resource,
    scene_state: D3D12_RESOURCE_STATES,
    over: &ID3D12Resource,
    over_state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let pass = pass(device)?;
    // SAFETY: live resources.
    let (sd, od) = unsafe { (scene.GetDesc(), over.GetDesc()) };
    let (width, height) = (sd.Width as u32, sd.Height);
    let mut out = pass.out.lock().unwrap_or_else(|e| e.into_inner());
    if out.as_ref().is_none_or(|(_, w, h)| (*w, *h) != (width, height)) {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation with out pointer ours.
        let r = unsafe {
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_SOURCE, None, &mut made)
        };
        if let Err(e) = r {
            tracing::warn!(error = %e, width, height, "planes: no texture to put them together in");
            return None;
        }
        *out = Some((made?, width, height));
    }
    let target = out.as_ref()?.0.clone();
    let slot = pass.next.fetch_add(1, Ordering::Relaxed) % SLOTS;
    // SAFETY: our heap, our list (open), live resources.
    unsafe {
        let cpu = pass.views.GetCPUDescriptorHandleForHeapStart();
        let gpu = pass.views.GetGPUDescriptorHandleForHeapStart();
        let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + ((slot * 3 + i) * pass.step) as usize };
        let srv = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: readable(format),
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
        };
        device.CreateShaderResourceView(scene, Some(&srv(sd.Format)), at(0));
        device.CreateShaderResourceView(over, Some(&srv(od.Format)), at(1));
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        device.CreateUnorderedAccessView(&target, None::<&ID3D12Resource>, Some(&uav), at(2));
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let mut before = vec![transition(&target, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)];
        let mut after = vec![transition(&target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)];
        if scene_state != read {
            before.push(transition(scene, scene_state, read));
            after.push(transition(scene, read, scene_state));
        }
        if over_state != read {
            before.push(transition(over, over_state, read));
            after.push(transition(over, read, over_state));
        }
        list.ResourceBarrier(&before);
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetComputeRootSignature(&pass.root);
        list.SetPipelineState(&pass.pso);
        list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu.ptr + u64::from(slot * 3 * pass.step) });
        list.Dispatch(width.div_ceil(8), height.div_ceil(8), 1);
        list.ResourceBarrier(&after);
    }
    Some(target)
}
