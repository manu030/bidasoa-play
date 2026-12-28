// Compute passes behind the clouds, spread over many frames:
//  - `light`: optical paths to the sun and to the open sky, on a grid around the camera
//  - `panorama`: distant cloud seen from one point, all round, in high quality
import super::cloud_field::{CloudParams, P, VOL_SLICES, march_light, march_clouds, pano_dir, PANO_SCALE};

struct Bake {
    // x first row or slice, y takes per texel, z march steps, w sun samples per point
    a: vec4<f32>,
}

@group(0) @binding(0) var<uniform> p: CloudParams;
@group(0) @binding(1) var noise_tex: texture_3d<f32>;
@group(0) @binding(2) var noise_smp: sampler;
@group(0) @binding(3) var<uniform> bk: Bake;
@group(0) @binding(4) var vol_out: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8, 4)
fn light(@builtin(global_invocation_id) gid: vec3<u32>) {
    P = p;
    let id = gid + vec3<u32>(0u, 0u, u32(bk.a.x));
    let size = textureDimensions(vol_out);
    if (any(id >= size)) {
        return;
    }
    let li = i32(id.z) / i32(VOL_SLICES);
    var v = vec2<f32>(0.0);
    if (li < i32(P.cfg.x)) {
        let L = P.layers[li];
        let h = (f32(id.z) - f32(li) * VOL_SLICES) / (VOL_SLICES - 1.0);
        let xz = P.vol.xy + (vec2<f32>(id.xy) + vec2<f32>(0.5)) / vec2<f32>(size.xy) * P.vol.z;
        v = march_light(vec3<f32>(xz.x, mix(L.x, L.y, h), xz.y), i32(bk.a.w), 4, noise_tex, noise_smp);
    }
    // Square roots keep precision for the thin paths that matter most.
    textureStore(vol_out, id, vec4<f32>(sqrt(v), 0.0, 1.0));
}

@group(1) @binding(0) var vol_tex: texture_3d<f32>;
@group(1) @binding(1) var pano_out: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn panorama(@builtin(global_invocation_id) gid: vec3<u32>) {
    P = p;
    let id = vec2<u32>(gid.x, gid.y + u32(bk.a.x));
    let size = textureDimensions(pano_out);
    if (any(id >= size)) {
        return;
    }
    let cam = P.pano_a.xyz;
    let ign = fract(52.9829189 * fract(dot(vec2<f32>(id), vec2<f32>(0.06711056, 0.00583715))));
    let takes = i32(bk.a.y);
    var c = vec4<f32>(0.0);
    var d = 0.0;
    for (var k = 0; k < takes; k++) {
        // Every take looks through another part of the texel and starts the march elsewhere, so
        // that together they average the slicing away.
        let f = (f32(k) + 0.5) / f32(takes);
        let sub = vec2<f32>(f, fract(f32(k) * 0.61803399 + 0.31));
        let dir = pano_dir((vec2<f32>(id) + sub) / vec2<f32>(size));
        var tmax = P.cfg.w;
        if (dir.y < -1e-4) {
            tmax = min(tmax, max(cam.y, 0.0) / -dir.y);
        }
        let m = march_clouds(cam, dir, P.pano.x - P.pano.y, tmax, tmax, fract(ign + f), 2, i32(bk.a.w), i32(bk.a.z), noise_tex, noise_smp, vol_tex);
        c += vec4<f32>(m.col * PANO_SCALE, 1.0 - m.trans);
        d += m.dist * 0.001;
    }
    textureStore(pano_out, id, 0, c / f32(takes));
    textureStore(pano_out, id, 1, vec4<f32>(d / f32(takes), 0.0, 0.0, 1.0));
}
