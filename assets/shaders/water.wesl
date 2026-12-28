// Ocean / estuary surface.
//
// Fragment-only sea on a flat camera-centred mesh: the wave field is a directional spectrum sampled
// on the CPU (swell + wind sea + chop, see water.rs) and summed here per pixel, with a horizontal
// "pinch" pass for sharp crests, analytic band-limiting (waves under the pixel footprint are moved
// from the normal into the roughness, which is what widens the sun road towards the horizon),
// Fresnel sky reflection, sun and moon glitter, scattering in sunlit crests, whitecaps from the
// surface compression, depth colour and surf lines from the terrain depth prepass, none in sheltered water.
import bevy_pbr::render::forward_io::VertexOutput;
import bevy_pbr::render::mesh_view_bindings::{view, globals};
import bevy_pbr::render::view_transformations::depth_ndc_to_view_z;
@if(DEPTH_PREPASS)
import bevy_pbr::prepass::utils::prepass_depth;

const NW: i32 = 24;

struct WaterParams {
    // (kx, kz, amplitude m, angular speed rad/s) per wave; world x = east, z = south.
    // Sorted long to short: 0..3 swell, 4..17 wind sea, 18..23 chop.
    waves: array<vec4<f32>, 24>,
    // xy: world offset of the render origin modulo the tiling period; z: quality; w: foam on/off
    origin: vec4<f32>,
    sun_dir: vec4<f32>,       // xyz towards the sun, w: daylight 0..1
    sun_lum: vec4<f32>,       // rgb illuminance (lux) of the direct beam, w: overcast 0..1
    zenith: vec4<f32>,        // sky luminance at the zenith (cd/m2)
    horizon: vec4<f32>,       // sky luminance at the horizon (cd/m2), w: fog distance m
    deep: vec4<f32>,          // deep water scattering albedo rgb, w: wind speed m/s
    moon: vec4<f32>,          // xyz towards the moon, w: illuminance lux
    // x: number of waves used, y: pinch (choppiness) 0..1, z: whitecap threshold in standard
    // deviations of the compression, w: 1 / standard deviation of the compression
    cfg: vec4<f32>,
    // xy: unit wind travel direction (x east, z south), z: significant wave height m, w: unused
    wind: vec4<f32>,
    // x: cloud cover 0..1 of the main deck, y: its base height m, z: rain 0..1, w: moon phase 0..1
    misc: vec4<f32>,
    // cloud layer casting shadows, as in surface.wesl
    cloud: vec4<f32>,
    cloud_o: vec4<f32>,
    cloud_sun: vec4<f32>,
    // sheltered water: centre x and z, radius m, how sheltered 0..1
    shelter: array<vec4<f32>, 10>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> p: WaterParams;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var cloud_noise: texture_3d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var cloud_smp: sampler;

// Unclamped density of the cloud field at one height in the lower part of the layer, about 1 per
// 60 m inwards from the edge: the coverage half of base_density() in cloud_field.wesl (same
// noise, cells, warp and drift). Keep the two in step. Three reads.
fn cloud_cover(xz: vec2<f32>, L: vec4<f32>) -> f32 {
    let thick = L.y - L.x;
    let hh = 0.20;
    let o = p.cloud_o.xy + p.cloud_o.zw * globals.time;
    let kind = L.w;
    let w = vec3<f32>(xz.x + o.x, L.x + thick * hh, xz.y + o.y);
    let cell = mix(clamp(thick * 6.0, 6500.0, 12000.0), 9000.0, kind);
    let q = vec3<f32>(w.x, w.y * mix(1.0, 3.0, kind), w.z) / cell;
    let bigs = textureSampleLevel(cloud_noise, cloud_smp, vec3<f32>(w.x, 0.0, w.z) / 31000.0 + vec3<f32>(0.0, 0.37, 0.0), 0.0);
    let warp = (bigs.rg - vec2<f32>(0.5)) * 0.9;
    let s1 = textureSampleLevel(cloud_noise, cloud_smp, q + vec3<f32>(warp.x, 0.0, warp.y), 0.0).r;
    let r2 = vec2<f32>(0.788 * w.x - 0.616 * w.z, 0.616 * w.x + 0.788 * w.z) / (cell * 1.873);
    let s2 = textureSampleLevel(cloud_noise, cloud_smp, vec3<f32>(r2.x + 0.37, q.y * 0.61 + 0.21, r2.y + 0.59) - vec3<f32>(warp.y, 0.0, warp.x) * 0.5, 0.0).r;
    let n = clamp(0.5 + ((s1 * 0.60 + s2 * 0.40) - 0.5) * 1.30, 0.0, 1.0);
    let cov = L.z;
    let c = clamp(cov * 0.78 + (bigs.b - 0.5) * 2.0 * min(cov, 1.0 - cov) * 1.5, 0.0, 1.0);
    let hb = hh - (s2 - 0.5) * 0.16;
    let deep = clamp((n - (1.0 - c)) / 0.30, 0.0, 1.0);
    let top = mix(0.34, 0.98, smoothstep(0.05, 0.85, deep) * smoothstep(0.12, 0.50, c));
    let x = clamp(hb / top, 0.0, 1.0);
    let cu = (n - (1.0 - c * (0.55 + 0.45 * sqrt(max(1.0 - x * x * x, 0.0))))) / 0.10;
    let ns = n * 0.80 + bigs.b * 0.20;
    var st = (ns - 0.045 - (1.0 - cov) * 0.75) / 0.22;
    st *= 0.22 + 0.78 * smoothstep(0.25, 0.75, s2 * 0.55 + s1 * 0.25 + bigs.b * 0.20);
    return mix(cu, st, kind);
}

// 1 where the swell does not arrive: behind breakwaters and up the rivers.
fn sheltered(q: vec2<f32>) -> f32 {
    var k = 0.0;
    for (var i = 0; i < 10; i++) {
        let c = p.shelter[i];
        k = max(k, c.w * smoothstep(c.z, c.z - 160.0, distance(q, c.xy)));
    }
    return k;
}

// Same function as in surface.wesl, so a shadow crosses the shoreline without a break.
fn cloud_shadow(wp: vec3<f32>) -> f32 {
    let strength = p.cloud_sun.w;
    if (strength <= 0.0) {
        return 0.0;
    }
    let L = p.cloud;
    let thick = L.y - L.x;
    let hh = 0.20;
    let y = L.x + thick * hh;
    if (wp.y >= y || thick < 1.0) {
        return 0.0;
    }
    let sun = p.cloud_sun.xyz;
    let pos = wp + sun * ((y - wp.y) / max(sun.y, 0.06));
    // Soft edge: the penumbra of a cloud a kilometre up is tens of metres wide.
    return smoothstep(-0.4, 2.0, cloud_cover(pos.xz, L)) * strength;
}


fn hash2(q: vec2<f32>) -> f32 {
    let h = dot(q, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453);
}

// Value noise with analytic derivatives: x = value 0..1, yz = d/dx, d/dz.
fn noised(q: vec2<f32>) -> vec3<f32> {
    let i = floor(q);
    let f = fract(q);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let a = hash2(i);
    let b = hash2(i + vec2<f32>(1.0, 0.0));
    let c = hash2(i + vec2<f32>(0.0, 1.0));
    let d = hash2(i + vec2<f32>(1.0, 1.0));
    let k1 = b - a;
    let k2 = c - a;
    let k4 = a - b - c + d;
    return vec3<f32>(a + k1 * u.x + k2 * u.y + k4 * u.x * u.y, du * vec2<f32>(k1 + k4 * u.y, k2 + k4 * u.x));
}

fn sky(dir: vec3<f32>) -> vec3<f32> {
    let t = pow(clamp(dir.y, 0.0, 1.0), 0.45);
    var c = mix(p.horizon.rgb, p.zenith.rgb, t);
    // Forward-scattering glow around the sun, strongest when it is low and the air is hazy.
    let mu = max(dot(dir, p.sun_dir.xyz), 0.0);
    let glow = pow(mu, 12.0) * 0.6 + pow(mu, 180.0) * 4.0;
    c += p.horizon.rgb * glow * p.sun_dir.w * (1.0 - p.sun_lum.w) * vec3<f32>(1.0, 0.82, 0.62);
    // Night: starlight and airglow, plus the sky brightened by the moon and a halo around it, so
    // the sea keeps a faint sheen instead of going to pure black.
    let night = 1.0 - p.sun_dir.w;
    let mm = max(dot(dir, p.moon.xyz), 0.0);
    c += vec3<f32>(0.62, 0.74, 1.0) * night * (1.0 - 0.8 * p.sun_lum.w) * (0.0009 + p.moon.w * (0.012 + 0.05 * pow(mm, 6.0)));
    return c;
}

// Two octaves of value noise, 0..1.
fn fbm2(q: vec2<f32>) -> f32 {
    return noised(q).x * 0.65 + noised(q * 2.37 + vec2<f32>(17.3, 5.1)).x * 0.35;
}

// Sky as the sea reflects it: clear-sky gradient plus the cloud deck, which is what stops the
// water from looking like a mirror of a cloudless sky. `at` is the surface point (tiling world xz).
fn sky_reflected(dir: vec3<f32>, wp: vec3<f32>, at: vec2<f32>, blur: f32) -> vec3<f32> {
    var c = sky(dir);
    let cover = p.misc.x;
    if (cover > 0.02) {
        let reach = p.misc.y / max(dir.y, 0.04);
        let q = (at + dir.xz * reach) / 2300.0 + p.wind.xy * (globals.time * 0.004);
        var nz = fbm2(q) * 0.75 + noised(q * 5.1).x * 0.25 * (1.0 - blur);
        var m = 0.0;
        if (p.cloud.y - p.cloud.x > 1.0) {
            // The clouds that are really there: where the reflected ray meets the layer.
            let h = p.cloud.x + (p.cloud.y - p.cloud.x) * 0.20 - wp.y;
            let d = cloud_cover(wp.xz + dir.xz * (h / max(dir.y, 0.04)), p.cloud);
            m = smoothstep(-0.3 - 2.2 * blur, 0.8 + 2.2 * blur, d + (nz - 0.5) * 1.5);
            // thick middles are darker underneath, edges glow
            nz = 0.9 - 0.5 * smoothstep(0.5, 3.5, d);
            // Waves smear the reflection over kilometres of deck: single clouds dissolve with the
            // distance and with the roughness, or the sea seems to have flat islands painted on it.
            let rough_sea = smoothstep(1.0, 5.0, p.deep.w);
            let smear = min(0.62 * rough_sea + 0.15 * blur + 0.38 * smoothstep(300.0, 4000.0, distance(wp, view.world_position)), 1.0);
            m = mix(m, 0.85 * p.cloud.z, smear);
            nz = mix(nz, 0.62, smear);
        } else {
            let edge = mix(0.10, 0.30, blur);
            m = smoothstep(1.0 - cover - edge, 1.0 - cover + edge, nz * 0.9 + 0.05);
        }
        m *= smoothstep(0.015, 0.12, dir.y);
        // Sunlit cumulus are much brighter than the blue sky; a solid deck is a dull grey.
        let sun_irr = p.sun_lum.rgb * max(p.sun_dir.y, 0.0) * (1.0 - p.sun_lum.w);
        let lit = (sun_irr * 0.22 + (p.zenith.rgb + p.horizon.rgb) * 0.55) * mix(1.0, 0.55, smoothstep(0.6, 1.0, cover));
        let shade_ = mix(0.55, 1.0, smoothstep(0.35, 0.8, nz));
        c = mix(c, lit * shade_, m * 0.92);
    }
    return c;
}

fn ggx(ndh: f32, a2: f32) -> f32 {
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / (3.14159265 * d * d);
}

struct Sea {
    slope: vec2<f32>,   // dh/dx, dh/dz of the resolved waves
    height: f32,        // m
    squeeze: f32,       // surface compression (positive where crests pinch), resolved part
    lost: f32,          // slope variance of the waves filtered out by the pixel footprint
    resolved: f32,      // 0..1 share of the whitecap-bearing waves still resolved
}

fn sea(xz_in: vec2<f32>, t: f32, footprint: f32, n: i32, pinch: f32) -> Sea {
    var xz = xz_in;
    // Pinch: evaluate the longer waves where the water came from (first-order inverse of the
    // trochoidal displacement) so crests sharpen and troughs flatten.
    if (pinch > 0.0) {
        var d = vec2<f32>(0.0);
        for (var i = 0; i < min(n, 18); i++) {
            let w = p.waves[i];
            let k = length(w.xy);
            let lambda = 6.2831853 / max(k, 1e-5);
            let fade = clamp((lambda - footprint * 2.5) / lambda, 0.0, 1.0);
            d += (w.xy / max(k, 1e-5)) * (w.z * sin(dot(w.xy, xz) - w.w * t) * fade);
        }
        xz += d * pinch;
    }
    var s: Sea;
    s.slope = vec2<f32>(0.0);
    s.height = 0.0;
    s.squeeze = 0.0;
    s.lost = 0.0;
    var res = 0.0;
    var res_w = 0.0;
    for (var i = 0; i < n; i++) {
        let w = p.waves[i];
        let k = length(w.xy);
        let lambda = 6.2831853 / max(k, 1e-5);
        let fade = clamp((lambda - footprint * 2.5) / lambda, 0.0, 1.0);
        let ph = dot(w.xy, xz) - w.w * t;
        let c = cos(ph);
        let ak = w.z * k;
        s.height += w.z * c * fade;
        s.slope += w.xy * (-w.z * sin(ph) * fade);
        s.lost += 0.5 * ak * ak * (1.0 - fade * fade);
        if (i < 18) {
            s.squeeze += ak * c * fade;
            res += ak * ak * fade;
            res_w += ak * ak;
        }
    }
    s.resolved = res / max(res_w, 1e-9);
    return s;
}

// Compression of the wind sea alone at another time: used for the foam left behind by crests
// that broke a moment ago (foam does not travel with the wave).
fn squeeze_past(xz: vec2<f32>, t: f32, footprint: f32) -> f32 {
    var q = 0.0;
    for (var i = 0; i < 14; i++) {
        let w = p.waves[i];
        let k = length(w.xy);
        let lambda = 6.2831853 / max(k, 1e-5);
        let fade = clamp((lambda - footprint * 2.5) / lambda, 0.0, 1.0);
        q += w.z * k * cos(dot(w.xy, xz) - w.w * t) * fade;
    }
    return q;
}

// Rain: expanding rings in a jittered grid; returns a slope perturbation.
fn rain_rings(xz: vec2<f32>, t: f32) -> vec2<f32> {
    var g = vec2<f32>(0.0);
    for (var l = 0; l < 2; l++) {
        let cell = 0.55 + 0.4 * f32(l);
        let q = xz / cell + vec2<f32>(13.7, 4.2) * f32(l);
        let id = floor(q);
        let h = hash2(id + vec2<f32>(3.1, 7.7) * f32(l + 1));
        let c = id + vec2<f32>(0.3 + 0.4 * hash2(id + 1.7), 0.3 + 0.4 * hash2(id + 9.2));
        let d = (q - c) * cell;
        let r = length(d);
        let age = fract(t * (0.9 + 0.5 * h) + h * 7.0);
        let ring = sin((r - age * 0.45) * 55.0) * smoothstep(0.07, 0.0, abs(r - age * 0.45)) * (1.0 - age);
        g += (d / max(r, 1e-3)) * ring;
    }
    return g;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let wp = in.world_position.xyz;
    let to_cam = view.world_position - wp;
    let dist = length(to_cam);
    let v = to_cam / dist;
    var xz = wp.xz + p.origin.xy;
    let t = globals.time;
    let wind = p.deep.w;
    let quality = p.origin.z;
    let n_waves = i32(p.cfg.x);
    let daylight = p.sun_dir.w;
    let overcast = p.sun_lum.w;
    let rain = p.misc.z;
    let drift = p.wind.xy;
    let hsig = max(p.wind.z, 0.15);

    // Size on the water of one pixel (pixel angle from the projection, stretched at grazing angles).
    let pix = 2.0 / (view.clip_from_view[1][1] * view.viewport.w);
    let footprint = dist * pix / max(v.y, 0.03);

    // Relief near the camera: one parallax step along the view ray using the long waves, so that
    // crests hide the troughs behind them when flying low (the mesh itself stays flat).
    if (quality > 1.5 && dist < 700.0) {
        var h0 = 0.0;
        for (var i = 0; i < 8; i++) {
            let w = p.waves[i];
            h0 += w.z * cos(dot(w.xy, xz) - w.w * t);
        }
        let k_par = smoothstep(700.0, 250.0, dist);
        xz -= (v.xz / max(v.y, 0.18)) * (h0 * k_par);
    }

    // Wind-aligned coordinates (a along the wind, b across) and slow large-scale fields.
    let wa = dot(xz, drift);
    let wb = dot(xz, vec2<f32>(-drift.y, drift.x));
    // Gust patches ("cat's paws") a few hundred metres across drifting downwind, and a larger
    // field for water colour; both tile with the 4096 m period only approximately, which is fine
    // because they are low contrast.
    let gust = fbm2(vec2<f32>(wa - t * wind * 0.6, wb) / vec2<f32>(520.0, 260.0));
    let gust_k = mix(0.55, 1.55, smoothstep(0.25, 0.8, gust));
    let tone = fbm2(xz / 1900.0 + vec2<f32>(4.3, 1.9));

    let s = sea(xz, t, footprint, n_waves, p.cfg.y);

    // Capillary / gravity-capillary detail below the shortest spectral wave: drifting noise
    // gradients at three scales, band-limited the same way.
    var slope = s.slope;
    var lost = s.lost;
    let rip_amp = clamp(wind / 7.0, 0.12, 1.6) * gust_k;
    var rip_h = 0.0;
    for (var o = 0; o < 3; o++) {
        let cell = 2.6 * pow(0.37, f32(o));                       // 2.6 m, 0.96 m, 0.36 m
        let amp = 0.022 * pow(0.42, f32(o)) * rip_amp;             // m
        let fade = clamp((cell - footprint * 1.5) / cell, 0.0, 1.0);
        let sp = 0.5 + 0.35 * f32(o);
        let rot = vec2<f32>(cos(1.1 * f32(o) + 0.4), sin(1.1 * f32(o) + 0.4));
        let q0 = vec2<f32>(xz.x * rot.x - xz.y * rot.y, xz.x * rot.y + xz.y * rot.x) / cell;
        let dq = vec2<f32>(drift.x * rot.x - drift.y * rot.y, drift.x * rot.y + drift.y * rot.x) * (t * sp / cell);
        let nz = noised(q0 - dq);
        let g = vec2<f32>(nz.y * rot.x + nz.z * rot.y, -nz.y * rot.y + nz.z * rot.x) * (amp / cell);
        slope += g * fade;
        rip_h += (nz.x - 0.5) * fade;
        let var_o = 0.33 * (amp / cell) * (amp / cell);
        lost += var_o * (1.0 - fade * fade);
        if (quality < 1.5 && o == 1) { break; }
    }
    if (rain > 0.01) {
        let near = clamp((0.12 - footprint) / 0.12, 0.0, 1.0);
        if (near > 0.0) {
            slope += rain_rings(xz, t) * (0.22 * rain * near);
        }
        lost += 0.004 * rain * (1.0 - near * 0.7);
    }
    let n = normalize(vec3<f32>(-slope.x, 1.0, -slope.y));

    // Water thickness from the depth prepass (terrain below the surface).
    var depth_v = 60.0;
@if(DEPTH_PREPASS) {
    let frag_z = depth_ndc_to_view_z(in.position.z);
    let scene_z = depth_ndc_to_view_z(prepass_depth(in.position, 0u));
    depth_v = max((frag_z - scene_z) * max(v.y, 0.03), 0.0);
}

    // --- reflection -------------------------------------------------------------------------
    // Roughness: micro-facets + everything the pixel can no longer resolve. Gusts roughen the
    // surface in patches, which is most of what gives the open sea its texture from altitude.
    let a2_base = (0.0006 + 0.00035 * wind) * gust_k + 0.002 * rain;
    let a2 = clamp(a2_base + 2.0 * lost * mix(1.0, gust_k, 0.6), 0.0004, 0.35);
    let ndv = max(dot(n, v), 0.001);
    // Fresnel averaged over the unresolved slopes: rough water is less mirror-like at grazing angles.
    let f_exp = 5.0 * exp(-2.69 * sqrt(a2));
    let fresnel = 0.02 + 0.98 * pow(1.0 - ndv, f_exp) / (1.0 + 22.7 * pow(a2, 0.75));
    var r = reflect(-v, n);
    r.y = abs(r.y);
    // Rough water reflects a patch of sky higher up than the mirror direction.
    r = normalize(r + vec3<f32>(0.0, sqrt(a2) * 0.9, 0.0));
    let refl = sky_reflected(r, in.world_position.xyz, xz, clamp(sqrt(a2) * 3.0, 0.0, 1.0));

    // Sun and moon glitter (GGX lobe of a small source; visibility folded into the constant).
    let sun_up = smoothstep(-0.02, 0.06, p.sun_dir.y);
    let hs_ = normalize(v + p.sun_dir.xyz);
    let ndl = max(dot(n, p.sun_dir.xyz), 0.0);
    let fh = 0.02 + 0.98 * pow(1.0 - max(dot(v, hs_), 0.0), 5.0);
    let spec_s = min(ggx(max(dot(n, hs_), 0.0), a2), 400.0) * fh * ndl / max(4.0 * ndv * ndl + 0.06, 0.06);
    // The clouds hide the sun from part of the sea: the same shadows that fall on the land.
    let sun_vis = 1.0 - 0.92 * cloud_shadow(in.world_position.xyz);
    var glint = p.sun_lum.rgb * (spec_s * sun_up * sun_vis);
    let hm = normalize(v + p.moon.xyz);
    let ndm = max(dot(n, p.moon.xyz), 0.0);
    let spec_m = min(ggx(max(dot(n, hm), 0.0), a2), 400.0) * ndm / max(4.0 * ndv * ndm + 0.06, 0.06);
    glint += vec3<f32>(0.75, 0.82, 1.0) * (p.moon.w * spec_m * (0.02 + 0.98 * pow(1.0 - max(dot(v, hm), 0.0), 5.0)));

    // --- water body -------------------------------------------------------------------------
    let sky_irr = (p.zenith.rgb + p.horizon.rgb) * 1.57;
    let sun_irr = p.sun_lum.rgb * max(p.sun_dir.y, 0.0) * mix(1.0, sun_vis, 0.7);
    let moon_irr = vec3<f32>(0.75, 0.82, 1.0) * p.moon.w * max(p.moon.y, 0.0);
    let irradiance = sun_irr + sky_irr + moon_irr;
    // Shallow water over sand is turquoise, the open Cantabrian is a dark blue-green.
    let k_depth = 1.0 - exp(-depth_v / 5.5);
    let shallow = vec3<f32>(0.075, 0.24, 0.20);
    let mid = vec3<f32>(0.022, 0.105, 0.115);
    var albedo = mix(shallow, mid, clamp(k_depth * 1.6, 0.0, 1.0));
    // Offshore colour wanders between blue-green and a greener, more turbid tone; overcast and
    // rain take the saturation out.
    var deep = p.deep.rgb * mix(vec3<f32>(0.8, 0.86, 1.08), vec3<f32>(1.25, 1.22, 0.95), smoothstep(0.3, 0.75, tone));
    let grey = dot(deep, vec3<f32>(0.3, 0.5, 0.2));
    deep = mix(deep, vec3<f32>(grey * 0.95, grey, grey * 1.02), clamp(overcast * 0.55 + rain * 0.3, 0.0, 0.8));
    albedo = mix(albedo, deep, clamp((k_depth - 0.55) * 2.2, 0.0, 1.0));
    var body = albedo * irradiance * 0.3183;
    // Swell relief: faces tilted towards the light are brighter (the upwelling light under a
    // tilted surface), which keeps the long waves readable from altitude where reflections flatten.
    let l_sun = normalize(vec3<f32>(p.sun_dir.x, 0.0, p.sun_dir.z) + vec3<f32>(0.0, 0.0001, 0.0));
    body *= 1.0 + clamp(dot(s.slope, -l_sun.xz) * 2.2, -0.3, 0.45) * sun_up * (1.0 - overcast);
    // Light entering the back of a crest and leaving towards the viewer: green-turquoise glow
    // on wave faces when looking towards a low or high sun alike.
    let crest_h = clamp(s.height / hsig + 0.35 + rip_h * 0.15, 0.0, 1.6);
    let toward = pow(clamp(dot(v, -l_sun) * 0.5 + 0.5, 0.0, 1.0), 3.0);
    let face = clamp(dot(vec3<f32>(n.x, 0.0, n.z), -l_sun) * 6.0 + 0.5, 0.0, 1.0);
    let sss = vec3<f32>(0.02, 0.21, 0.16) * p.sun_lum.rgb * (sun_up * sun_vis * toward * face * crest_h * crest_h * 0.07 * s.resolved);
    body += sss;

    var col = mix(body, refl, fresnel) + glint;

    // --- foam -------------------------------------------------------------------------------
    // Lace texture stretched along the wind: breaking crests leave elongated, torn patches.
    let lq = vec2<f32>(wa - t * 0.5, wb);
    let lace_a = noised(lq * vec2<f32>(0.15, 0.31)).x;
    let lace_b = noised(lq * vec2<f32>(0.62, 1.05) + vec2<f32>(7.1, 2.3)).x;
    let lace_c = noised(xz * 3.9 - drift * (t * 0.3)).x;
    let lace = lace_a * 0.45 + lace_b * 0.35 + lace_c * 0.2;
    let fine = clamp((1.2 - footprint) / 1.2, 0.0, 1.0);
    let foam_tex = mix(lace_a * 0.6 + 0.2, lace, fine);
    var caps = 0.0;
    if (n_waves > 0) {
        let zt = p.cfg.z - 0.35;
        let zs = p.cfg.w;
        // active breakers, then the foam they left 1.3 s and 3.2 s ago, thinner each time
        let z0 = s.squeeze * zs + (gust - 0.5) * 1.1;
        let live = smoothstep(zt, zt + 0.55, z0 + (lace_b - 0.5) * 0.9);
        var old = 0.0;
        if (quality > 1.5 && s.resolved > 0.05) {
            let z1 = squeeze_past(xz, t - 1.3, footprint) * zs * 1.12 + (gust - 0.5) * 1.1;
            let z2 = squeeze_past(xz, t - 3.2, footprint) * zs * 1.12 + (gust - 0.5) * 1.1;
            old = max(smoothstep(zt, zt + 0.6, z1) * 0.62, smoothstep(zt, zt + 0.6, z2) * 0.34);
        }
        // soft torn edges: the lace threshold falls as the foam gets denser
        let dens = max(live, old);
        let torn = smoothstep(0.78 - dens * 0.62, 0.98 - dens * 0.5, lace + live * 0.25);
        let caps_near = torn * (0.55 + 0.45 * dens);
        // long foam streaks lined up with the wind in a fresh breeze and above
        let streak_n = noised(vec2<f32>(wa * 0.012 - t * 0.02, wb * 0.33)).x;
        let streaks = smoothstep(0.66, 0.84, streak_n) * smoothstep(0.35, 0.7, lace) * clamp((wind - 8.0) / 9.0, 0.0, 1.0) * 0.38;
        let coverage = clamp(3.84e-6 * pow(max(wind, 0.1), 3.41) * 2.2, 0.0, 0.3) * gust_k;
        caps = mix(coverage, max(caps_near, streaks), s.resolved) * smoothstep(4.0, 7.0, wind);
    }
    // Shore: sets of surf lines running in over the shallows, each with a sharp bright front on
    // the beach side and torn lace trailing seaward, plus the swash pulsing at the waterline.
    let swell = 0.6 + 0.4 * clamp(hsig, 0.0, 2.0);
    let along = noised(xz * 0.035 + vec2<f32>(t * 0.01, 0.0)).x;
    let band = fract(depth_v * (0.95 / swell) + t * 0.11 + (along - 0.5) * 1.3);
    let front = smoothstep(0.0, 0.05, band) * pow(1.0 - band, 3.0) * 1.35;
    let surf_zone = smoothstep(3.6 * swell, 1.2 * swell, depth_v) * smoothstep(0.02, 0.2, depth_v);
    let surf_line = front * surf_zone * smoothstep(0.2, 0.55, foam_tex + front * 0.35) * (0.55 + 0.45 * smoothstep(0.25, 0.6, along));
    // residual foam sheet between the lines inside the break
    let sheet = smoothstep(1.5 * swell, 0.3, depth_v) * smoothstep(0.52, 0.8, foam_tex) * 0.5;
    let swash_w = (0.28 + 0.22 * sin(t * 0.45 + along * 9.0)) * swell;
    let wash = smoothstep(swash_w, 0.0, depth_v) * smoothstep(0.2, 0.5, foam_tex + 0.25);
    let calm = sheltered(in.world_position.xz);
    let shore = clamp(max(max(surf_line, sheet) * (1.0 - calm), wash * 0.9 * (1.0 - 0.75 * calm)), 0.0, 1.0);
    var foam = clamp(shore + caps * (1.0 - 0.6 * calm), 0.0, 1.0) * p.origin.w;
    foam *= clamp(1.0 - dist / 60000.0, 0.0, 1.0);
    // Foam is a bright diffuse surface; thin foam lets the water show through.
    let foam_col = vec3<f32>(0.82, 0.86, 0.87) * irradiance * 0.3183 * (0.72 + 0.28 * lace_c);
    col = mix(col, foam_col, foam);

    // Very shallow water is clear: let the aerial imagery of the sea bed show through, and fade
    // the surface out over the last centimetres so the waterline is not a hard edge.
    var alpha = clamp(1.0 - exp(-depth_v / 1.8), 0.0, 1.0);
    alpha = max(alpha, fresnel);
    alpha = max(alpha, foam);
    alpha *= smoothstep(0.0, 0.22, depth_v);

    // Aerial perspective towards the horizon (same exponential law and colour as the terrain haze).
    let fog = 1.0 - exp(-dist / p.horizon.w);
    col = mix(col, p.horizon.rgb, fog);

    return vec4<f32>(col * view.exposure, alpha);
}
